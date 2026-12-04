"""Integration test suite for ScruTune Flask REST API and SQLite layer."""

from __future__ import annotations

from pathlib import Path

import pytest

import config
from backend.app import create_app
from backend.db import Database
from ml.dataset_builder import ensure_datasets
from ml.recommender_service import RecommenderService


@pytest.fixture(scope="module")
def recommender() -> RecommenderService:
    """Initialize a shared RecommenderService backed by the project dataset."""
    ensure_datasets(songs_csv=config.SONGS_CSV, interactions_csv=config.INTERACTIONS_CSV)
    return RecommenderService(
        songs_csv=config.SONGS_CSV,
        interactions_csv=config.INTERACTIONS_CSV,
    )


@pytest.fixture()
def app(tmp_path: Path, recommender: RecommenderService):
    """Create a Flask app wired to an isolated temporary SQLite database."""
    db_path = tmp_path / "test.db"
    flask_app = create_app(db_path=db_path, recommender=recommender)
    flask_app.config.update(TESTING=True)
    return flask_app


@pytest.fixture()
def client(app):
    """Return a Flask test client for API requests."""
    return app.test_client()


def test_health_and_meta(client):
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data["status"] == "ok"
    assert isinstance(health_data["total_songs"], int)
    assert health_data["total_songs"] > 0

    meta_resp = client.get("/api/meta")
    assert meta_resp.status_code == 200
    meta_data = meta_resp.get_json()
    assert "catalog" in meta_data
    assert meta_data["catalog"]["total_songs"] == health_data["total_songs"]
    assert "languages" in meta_data["catalog"]
    assert "genres" in meta_data["catalog"]
    assert "moods" in meta_data["catalog"]
    assert "long_tail_count" in meta_data["catalog"]

    user_ids = {u["user_id"] for u in meta_data["users"]}
    assert {"demo_multilingual", "demo_workout", "demo_chill"}.issubset(user_ids)


def test_users_list_create_and_validation(client):
    list_resp = client.get("/api/users")
    assert list_resp.status_code == 200
    initial_users = list_resp.get_json()["users"]
    assert len(initial_users) >= 3

    create_resp = client.post(
        "/api/users",
        json={
            "display_name": "Ananya Indie Mix",
            "preferred_languages": ["Bengali", "Hindi"],
            "preferred_genres": ["Indie", "Folk"],
            "preferred_artists": ["Anirban Chatterjee"],
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.get_json()["user"]
    assert created["display_name"] == "Ananya Indie Mix"
    assert created["preferred_languages"] == ["Bengali", "Hindi"]
    assert created["preferred_genres"] == ["Indie", "Folk"]
    assert created["preferred_artists"] == ["Anirban Chatterjee"]
    assert created["user_id"].startswith("user_")

    updated_users = client.get("/api/users").get_json()["users"]
    assert any(u["user_id"] == created["user_id"] for u in updated_users)

    bad_resp = client.post("/api/users", json={"display_name": "   "})
    assert bad_resp.status_code == 400
    assert "error" in bad_resp.get_json()


def test_update_preferences_and_profile(client):
    pref_resp = client.post(
        "/api/profile/preferences",
        json={
            "user_id": "demo_multilingual",
            "preferred_languages": ["Tamil", "English"],
            "preferred_genres": ["Jazz", "Lo-Fi"],
            "preferred_artists": ["Clara Vance"],
        },
    )
    assert pref_resp.status_code == 200
    user = pref_resp.get_json()["user"]
    assert user["preferred_languages"] == ["Tamil", "English"]
    assert user["preferred_genres"] == ["Jazz", "Lo-Fi"]
    assert user["preferred_artists"] == ["Clara Vance"]

    profile_resp = client.get("/api/profile?user_id=demo_multilingual")
    assert profile_resp.status_code == 200
    profile = profile_resp.get_json()
    assert profile["user"]["preferred_languages"] == ["Tamil", "English"]

    missing_resp = client.post(
        "/api/profile/preferences",
        json={"user_id": "nonexistent_user", "preferred_genres": ["Pop"]},
    )
    assert missing_resp.status_code == 404

    invalid_resp = client.post(
        "/api/profile/preferences",
        json={"user_id": "demo_multilingual", "preferred_genres": "Pop"},
    )
    assert invalid_resp.status_code == 400


def test_songs_search_and_validation(client):
    resp = client.get("/api/songs?language=Hindi&limit=5")
    assert resp.status_code == 200
    songs = resp.get_json()["songs"]
    assert isinstance(songs, list)
    assert 0 < len(songs) <= 5
    assert all(song["language"] == "Hindi" for song in songs)

    bad_limit = client.get("/api/songs?limit=0")
    assert bad_limit.status_code == 400
    assert "error" in bad_limit.get_json()


def test_recommend_endpoint_and_validation(client):
    songs = client.get("/api/songs?limit=2").get_json()["songs"]
    seed_song_id = songs[0]["song_id"]

    resp = client.post(
        "/api/recommend",
        json={
            "user_id": "demo_workout",
            "top_k": 8,
            "lambda_mmr": 0.65,
            "calibration_weight": 0.35,
            "popularity_penalty": 0.25,
            "target_valence": 0.75,
            "target_energy": 0.85,
            "mood_weight": 0.30,
            "seed_song_id": seed_song_id,
            "enable_calibration": True,
            "enable_mmr": True,
        },
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert isinstance(payload, dict)
    items = payload.get("recommendations") or payload.get("items") or payload.get("tracks")
    assert isinstance(items, list)
    assert len(items) <= 8
    assert len(items) > 0

    bad_lambda = client.post(
        "/api/recommend",
        json={"user_id": "demo_workout", "lambda_mmr": 1.5},
    )
    assert bad_lambda.status_code == 400

    unknown_user = client.post(
        "/api/recommend",
        json={"user_id": "missing_user"},
    )
    assert unknown_user.status_code == 404

    unknown_seed = client.post(
        "/api/recommend",
        json={"user_id": "demo_workout", "seed_song_id": "NO_SUCH_SONG"},
    )
    assert unknown_seed.status_code == 404


def test_interactions_profile_and_reset_flow(client):
    songs = client.get("/api/songs?limit=3").get_json()["songs"]
    song_a, song_b, song_c = songs[0], songs[1], songs[2]

    # Like song_a, play song_a, then verify liked_songs keeps like across play
    assert (
        client.post(
            "/api/interact",
            json={"user_id": "demo_chill", "song_id": song_a["song_id"], "action": "like"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/interact",
            json={"user_id": "demo_chill", "song_id": song_a["song_id"], "action": "play"},
        ).status_code
        == 200
    )
    profile = client.get("/api/profile?user_id=demo_chill").get_json()
    assert [s["song_id"] for s in profile["liked_songs"]] == [song_a["song_id"]]
    assert len(profile["history"]) == 2

    # Dislike song_b
    assert (
        client.post(
            "/api/interact",
            json={"user_id": "demo_chill", "song_id": song_b["song_id"], "action": "dislike"},
        ).status_code
        == 200
    )

    # Unlike song_a -> removed from liked_songs cleanly
    assert (
        client.post(
            "/api/interact",
            json={"user_id": "demo_chill", "song_id": song_a["song_id"], "action": "unlike"},
        ).status_code
        == 200
    )
    profile = client.get("/api/profile?user_id=demo_chill").get_json()
    assert profile["liked_songs"] == []
    assert [s["song_id"] for s in profile["disliked_songs"]] == [song_b["song_id"]]

    # Mute artist via explicit artist name and via song_id resolution
    assert (
        client.post(
            "/api/interact",
            json={"user_id": "demo_chill", "artist": song_a["artist"], "action": "mute_artist"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/interact",
            json={"user_id": "demo_chill", "song_id": song_c["song_id"], "action": "mute_artist"},
        ).status_code
        == 200
    )
    profile = client.get("/api/profile?user_id=demo_chill").get_json()
    assert song_a["artist"] in profile["muted_artists"]
    assert song_c["artist"] in profile["muted_artists"]

    # Unmute artist
    assert (
        client.post(
            "/api/interact",
            json={"user_id": "demo_chill", "artist": song_a["artist"], "action": "unmute_artist"},
        ).status_code
        == 200
    )
    profile = client.get("/api/profile?user_id=demo_chill").get_json()
    assert song_a["artist"] not in profile["muted_artists"]

    # Invalid interaction action
    bad_action = client.post(
        "/api/interact",
        json={"user_id": "demo_chill", "song_id": song_a["song_id"], "action": "skip_forever"},
    )
    assert bad_action.status_code == 400

    # Reset profile clears interactions and muted artists
    reset_resp = client.post("/api/profile/reset", json={"user_id": "demo_chill"})
    assert reset_resp.status_code == 200
    assert reset_resp.get_json() == {"ok": True, "user_id": "demo_chill"}

    profile_after_reset = client.get("/api/profile?user_id=demo_chill").get_json()
    assert profile_after_reset["liked_songs"] == []
    assert profile_after_reset["disliked_songs"] == []
    assert profile_after_reset["muted_artists"] == []
    assert profile_after_reset["history"] == []


def test_benchmarks_and_api_404_handler(client):
    bench_resp = client.get("/api/benchmarks?refresh=false")
    assert bench_resp.status_code == 200
    bench_data = bench_resp.get_json()
    assert isinstance(bench_data, dict)
    assert len(bench_data) > 0

    bad_bench = client.get("/api/benchmarks?refresh=maybe")
    assert bad_bench.status_code == 400

    not_found_resp = client.get("/api/does-not-exist")
    assert not_found_resp.status_code == 404
    assert "error" in not_found_resp.get_json()


def test_database_demo_seeding_idempotent(tmp_path: Path):
    db = Database(db_path=tmp_path / "isolated.db")
    db.init_db()
    db.init_db()
    users = db.list_users()
    assert len(users) == 3
