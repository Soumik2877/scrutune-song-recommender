"""Flask application factory and REST API routes for ScruTune."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

import config
from backend.db import Database, UserNotFoundError

API_INTERACT_ACTIONS = frozenset(
    {"like", "dislike", "play", "unlike", "mute_artist", "unmute_artist"}
)


class ValidationError(ValueError):
    """Raised when incoming API payload or query parameters fail validation."""


def _json_error(message: str, status_code: int):
    """Build a consistent JSON error response."""
    return jsonify({"error": message}), status_code


def _get_json_body(*, allow_empty: bool = False) -> dict[str, Any]:
    """Parse and validate a JSON object request body."""
    if allow_empty and not request.data:
        return {}
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a valid JSON object")
    return payload


def _require_non_empty_str(payload: dict[str, Any], key: str) -> str:
    """Extract a required non-empty string field from a JSON payload."""
    val = payload.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ValidationError(f"'{key}' must be a non-empty string")
    return val.strip()


def _optional_str_list(payload: dict[str, Any], key: str) -> list[str] | None:
    """Extract an optional list of strings from a JSON payload."""
    if key not in payload or payload[key] is None:
        return None
    val = payload[key]
    if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
        raise ValidationError(f"'{key}' must be a list of strings")
    return val


def _parse_int(
    raw: Any,
    name: str,
    *,
    default: int,
    min_val: int,
    max_val: int,
) -> int:
    """Parse and range-check an integer parameter."""
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValidationError(f"'{name}' must be an integer")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"'{name}' must be an integer") from exc
    if value < min_val or value > max_val:
        raise ValidationError(f"'{name}' must be between {min_val} and {max_val}")
    return value


def _parse_float(
    raw: Any,
    name: str,
    *,
    default: float | None,
    min_val: float,
    max_val: float,
    allow_none: bool = False,
) -> float | None:
    """Parse and range-check a floating-point parameter."""
    if raw is None:
        return default if allow_none or default is not None else None
    if isinstance(raw, bool):
        raise ValidationError(f"'{name}' must be a number")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"'{name}' must be a number") from exc
    if not math.isfinite(value):
        raise ValidationError(f"'{name}' must be a finite number")
    if value < min_val or value > max_val:
        raise ValidationError(f"'{name}' must be between {min_val} and {max_val}")
    return value


def _parse_bool(raw: Any, name: str, *, default: bool) -> bool:
    """Parse a strict boolean JSON parameter."""
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise ValidationError(f"'{name}' must be a boolean")
    return raw


def _parse_query_bool(raw: str | None, name: str, *, default: bool = False) -> bool:
    """Parse a boolean query string parameter."""
    if raw is None or raw == "":
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes"}:
        return True
    if lowered in {"0", "false", "no"}:
        return False
    raise ValidationError(f"Query parameter '{name}' must be a boolean")


def create_app(
    db_path: str | Path | None = None,
    recommender: Any | None = None,
) -> Flask:
    """Create and configure the ScruTune Flask application."""
    app = Flask(
        __name__,
        template_folder="../frontend/templates",
        static_folder="../frontend/static",
    )

    db = Database(db_path=db_path or config.DB_PATH)
    db.init_db()

    if recommender is None:
        from ml.recommender_service import RecommenderService

        recommender = RecommenderService(
            songs_csv=config.SONGS_CSV,
            interactions_csv=config.INTERACTIONS_CSV,
        )

    app.extensions["db"] = db
    app.extensions["recommender"] = recommender

    @app.errorhandler(ValidationError)
    def handle_validation_error(err: ValidationError):
        return _json_error(str(err), 400)

    @app.errorhandler(ValueError)
    def handle_value_error(err: ValueError):
        return _json_error(str(err), 400)

    @app.errorhandler(UserNotFoundError)
    def handle_user_not_found(err: UserNotFoundError):
        return _json_error(str(err), 404)

    @app.errorhandler(400)
    def handle_bad_request(err: HTTPException):
        if request.path.startswith("/api/"):
            return _json_error(err.description or "Bad request", 400)
        return err

    @app.errorhandler(404)
    def handle_not_found(err: HTTPException):
        if request.path.startswith("/api/"):
            return _json_error(err.description or "Resource not found", 404)
        return err

    @app.errorhandler(405)
    def handle_method_not_allowed(err: HTTPException):
        if request.path.startswith("/api/"):
            return _json_error(err.description or "Method not allowed", 405)
        return err

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def api_health():
        stats = recommender.get_catalog_stats()
        return jsonify({"status": "ok", "total_songs": stats.get("total_songs", 0)})

    @app.get("/api/meta")
    def api_meta():
        return jsonify(
            {
                "catalog": recommender.get_catalog_stats(),
                "users": db.list_users(),
            }
        )

    @app.get("/api/users")
    def api_list_users():
        return jsonify({"users": db.list_users()})

    @app.post("/api/users")
    def api_create_user():
        payload = _get_json_body()
        display_name = _require_non_empty_str(payload, "display_name")
        preferred_languages = _optional_str_list(payload, "preferred_languages")
        preferred_genres = _optional_str_list(payload, "preferred_genres")
        preferred_artists = _optional_str_list(payload, "preferred_artists")

        user = db.create_user(
            display_name=display_name,
            preferred_languages=preferred_languages,
            preferred_genres=preferred_genres,
            preferred_artists=preferred_artists,
        )
        return jsonify({"user": user}), 201

    @app.get("/api/profile")
    def api_get_profile():
        user_id = (request.args.get("user_id") or "demo_multilingual").strip()
        if not user_id:
            user_id = "demo_multilingual"

        user = db.get_user(user_id)
        if user is None:
            raise UserNotFoundError(f"User '{user_id}' not found")

        state = db.get_user_state(user_id)

        liked_songs = [
            recommender.get_song_by_id(sid) or {"song_id": sid}
            for sid in state["liked_song_ids"]
        ]
        disliked_songs = [
            recommender.get_song_by_id(sid) or {"song_id": sid}
            for sid in state["disliked_song_ids"]
        ]
        history = [
            {
                **entry,
                "song": recommender.get_song_by_id(entry["song_id"]),
            }
            for entry in state["history"]
        ]

        return jsonify(
            {
                "user": user,
                "liked_songs": liked_songs,
                "disliked_songs": disliked_songs,
                "muted_artists": state["muted_artists"],
                "history": history,
            }
        )

    @app.post("/api/profile/preferences")
    def api_update_preferences():
        payload = _get_json_body()
        user_id = _require_non_empty_str(payload, "user_id")
        preferred_languages = _optional_str_list(payload, "preferred_languages")
        preferred_genres = _optional_str_list(payload, "preferred_genres")
        preferred_artists = _optional_str_list(payload, "preferred_artists")

        updated_user = db.update_preferences(
            user_id=user_id,
            preferred_languages=preferred_languages,
            preferred_genres=preferred_genres,
            preferred_artists=preferred_artists,
        )
        return jsonify({"user": updated_user})

    @app.post("/api/recommend")
    def api_recommend():
        payload = _get_json_body(allow_empty=True)
        if "user_id" in payload:
            user_id = _require_non_empty_str(payload, "user_id")
        else:
            user_id = "demo_multilingual"

        top_k = _parse_int(
            payload.get("top_k"),
            "top_k",
            default=config.DEFAULT_TOP_K,
            min_val=1,
            max_val=50,
        )
        lambda_mmr = _parse_float(
            payload.get("lambda_mmr"),
            "lambda_mmr",
            default=config.DEFAULT_LAMBDA_MMR,
            min_val=0.0,
            max_val=1.0,
        )
        calibration_weight = _parse_float(
            payload.get("calibration_weight"),
            "calibration_weight",
            default=config.DEFAULT_CALIBRATION_WEIGHT,
            min_val=0.0,
            max_val=1.0,
        )
        popularity_penalty = _parse_float(
            payload.get("popularity_penalty"),
            "popularity_penalty",
            default=config.DEFAULT_POPULARITY_PENALTY,
            min_val=0.0,
            max_val=1.0,
        )
        target_valence = _parse_float(
            payload.get("target_valence"),
            "target_valence",
            default=None,
            min_val=0.0,
            max_val=1.0,
            allow_none=True,
        )
        target_energy = _parse_float(
            payload.get("target_energy"),
            "target_energy",
            default=None,
            min_val=0.0,
            max_val=1.0,
            allow_none=True,
        )
        mood_weight = _parse_float(
            payload.get("mood_weight"),
            "mood_weight",
            default=config.DEFAULT_MOOD_WEIGHT,
            min_val=0.0,
            max_val=1.0,
        )
        enable_calibration = _parse_bool(
            payload.get("enable_calibration"),
            "enable_calibration",
            default=True,
        )
        enable_mmr = _parse_bool(
            payload.get("enable_mmr"),
            "enable_mmr",
            default=True,
        )

        raw_seed = payload.get("seed_song_id")
        if raw_seed is None:
            seed_song_id = None
        elif isinstance(raw_seed, str):
            seed_song_id = raw_seed.strip() or None
        else:
            raise ValidationError("'seed_song_id' must be a string or null")

        if seed_song_id is not None and recommender.get_song_by_id(seed_song_id) is None:
            return _json_error(f"Seed song '{seed_song_id}' not found", 404)

        user_state = db.get_user_state(user_id)
        recommendations = recommender.recommend(
            user_state,
            top_k=top_k,
            lambda_mmr=lambda_mmr,
            calibration_weight=calibration_weight,
            popularity_penalty=popularity_penalty,
            target_valence=target_valence,
            target_energy=target_energy,
            mood_weight=mood_weight,
            seed_song_id=seed_song_id,
            enable_calibration=enable_calibration,
            enable_mmr=enable_mmr,
        )
        return jsonify(recommendations)

    @app.post("/api/interact")
    def api_interact():
        payload = _get_json_body()
        user_id = _require_non_empty_str(payload, "user_id")
        action = _require_non_empty_str(payload, "action").lower()
        if action not in API_INTERACT_ACTIONS:
            raise ValidationError(
                f"Unsupported action '{action}'. Expected one of {sorted(API_INTERACT_ACTIONS)}"
            )

        if db.get_user(user_id) is None:
            raise UserNotFoundError(f"User '{user_id}' not found")

        if action in {"mute_artist", "unmute_artist"}:
            artist_val = payload.get("artist")
            resolved_artist = (
                artist_val.strip() if isinstance(artist_val, str) else ""
            )
            if not resolved_artist:
                raw_song_id = payload.get("song_id")
                if not isinstance(raw_song_id, str) or not raw_song_id.strip():
                    raise ValidationError(
                        "'artist' or 'song_id' is required for mute/unmute actions"
                    )
                song = recommender.get_song_by_id(raw_song_id.strip())
                if song is None:
                    return _json_error(
                        f"Song '{raw_song_id.strip()}' not found", 404
                    )
                resolved_artist = str(song.get("artist") or "").strip()
                if not resolved_artist:
                    raise ValidationError(
                        f"Song '{raw_song_id.strip()}' has no artist metadata"
                    )

            if action == "mute_artist":
                db.mute_artist(user_id, resolved_artist)
            else:
                db.unmute_artist(user_id, resolved_artist)

            return jsonify(
                {
                    "ok": True,
                    "user_id": user_id,
                    "action": action,
                    "artist": resolved_artist,
                }
            )

        song_id = _require_non_empty_str(payload, "song_id")
        db.record_interaction(user_id, song_id, action)
        return jsonify(
            {
                "ok": True,
                "user_id": user_id,
                "action": action,
                "song_id": song_id,
            }
        )

    @app.post("/api/profile/reset")
    def api_reset_profile():
        payload = _get_json_body()
        user_id = _require_non_empty_str(payload, "user_id")
        db.reset_user(user_id)
        return jsonify({"ok": True, "user_id": user_id})

    @app.get("/api/songs")
    def api_songs():
        query = (request.args.get("q") or "").strip()
        language = (request.args.get("language") or "").strip()
        genre = (request.args.get("genre") or "").strip()
        limit = _parse_int(
            request.args.get("limit"),
            "limit",
            default=30,
            min_val=1,
            max_val=200,
        )
        songs = recommender.search_songs(
            query=query,
            language=language,
            genre=genre,
            limit=limit,
        )
        return jsonify({"songs": songs})

    @app.get("/api/benchmarks")
    def api_benchmarks():
        refresh = _parse_query_bool(
            request.args.get("refresh"),
            "refresh",
            default=False,
        )
        benchmarks = recommender.get_benchmarks(refresh=refresh)
        return jsonify(benchmarks)

    return app
