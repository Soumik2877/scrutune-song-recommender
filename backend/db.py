"""Thread-safe SQLite persistence layer for ScruTune."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator
import uuid

import config

VALID_INTERACTION_ACTIONS = frozenset({"like", "dislike", "play", "unlike"})
SENTIMENT_ACTIONS = frozenset({"like", "dislike", "unlike"})

DEMO_USERS: tuple[dict[str, Any], ...] = (
    {
        "user_id": "demo_multilingual",
        "display_name": "Aarav (Hindi + Bengali Indie)",
        "preferred_languages": ["Hindi", "Bengali", "English"],
        "preferred_genres": ["Indie", "Pop", "Lo-Fi"],
        "preferred_artists": [],
    },
    {
        "user_id": "demo_workout",
        "display_name": "Riya (High-Energy Electronic & Punjabi)",
        "preferred_languages": ["Punjabi", "English", "Hindi"],
        "preferred_genres": ["Electronic", "Hip-Hop", "Pop"],
        "preferred_artists": [],
    },
    {
        "user_id": "demo_chill",
        "display_name": "Kabir (Acoustic, Sufi & Lo-Fi)",
        "preferred_languages": ["Hindi", "English", "Bengali"],
        "preferred_genres": ["Lo-Fi", "Sufi", "Folk", "Classical"],
        "preferred_artists": [],
    },
)


class UserNotFoundError(LookupError):
    """Raised when an operation references a non-existent user_id."""


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _normalize_str_list(values: list[str] | tuple[str, ...] | None) -> list[str]:
    """Strip, deduplicate (case-insensitively), and preserve order for string lists."""
    if not values:
        return []
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in values:
        text = str(item).strip()
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def _slugify_user_id(display_name: str) -> str:
    """Generate a URL-safe unique user_id from a display name."""
    slug = re.sub(r"[^a-z0-9]+", "_", display_name.lower()).strip("_")
    slug = slug[:24] if slug else "listener"
    return f"user_{slug}_{uuid.uuid4().hex[:6]}"


class Database:
    """SQLite database manager for users, interactions, and muted artists."""

    def __init__(self, db_path: str | Path = config.DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a thread-safe per-operation SQLite connection with WAL and FK enforcement."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> dict[str, Any]:
        """Convert a database user row into a serialized dictionary."""
        return {
            "user_id": row["user_id"],
            "display_name": row["display_name"],
            "preferred_languages": json.loads(row["preferred_languages"]),
            "preferred_genres": json.loads(row["preferred_genres"]),
            "preferred_artists": json.loads(row["preferred_artists"]),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _ensure_user_exists(conn: sqlite3.Connection, user_id: str) -> sqlite3.Row:
        """Fetch user row or raise UserNotFoundError."""
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            raise UserNotFoundError(f"User '{user_id}' not found")
        return row

    def init_db(self) -> None:
        """Create schema tables/indexes and seed default demo personas if users is empty."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    preferred_languages TEXT NOT NULL,
                    preferred_genres TEXT NOT NULL,
                    preferred_artists TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    song_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_interactions_user_id
                    ON interactions(user_id, id DESC);

                CREATE INDEX IF NOT EXISTS idx_interactions_user_song
                    ON interactions(user_id, song_id);

                CREATE TABLE IF NOT EXISTS muted_artists (
                    user_id TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(user_id, artist),
                    FOREIGN KEY(user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );
                """
            )

            existing_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if existing_count == 0:
                now = _utc_now_iso()
                for persona in DEMO_USERS:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO users (
                            user_id,
                            display_name,
                            preferred_languages,
                            preferred_genres,
                            preferred_artists,
                            created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            persona["user_id"],
                            persona["display_name"],
                            json.dumps(persona["preferred_languages"]),
                            json.dumps(persona["preferred_genres"]),
                            json.dumps(persona["preferred_artists"]),
                            now,
                        ),
                    )

    def list_users(self) -> list[dict[str, Any]]:
        """Return all users ordered by creation timestamp and user_id."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM users ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
            return [self._row_to_user(row) for row in rows]

    def create_user(
        self,
        display_name: str,
        preferred_languages: list[str] | None = None,
        preferred_genres: list[str] | None = None,
        preferred_artists: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create and persist a new listener profile."""
        clean_name = (display_name or "").strip()
        if not clean_name:
            raise ValueError("display_name must be a non-empty string")

        user_id = _slugify_user_id(clean_name)
        languages = _normalize_str_list(preferred_languages)
        genres = _normalize_str_list(preferred_genres)
        artists = _normalize_str_list(preferred_artists)
        created_at = _utc_now_iso()

        with self._connect() as conn:
            # Guard against the negligible chance of UUID collision
            while conn.execute(
                "SELECT 1 FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone():
                user_id = _slugify_user_id(clean_name)

            conn.execute(
                """
                INSERT INTO users (
                    user_id,
                    display_name,
                    preferred_languages,
                    preferred_genres,
                    preferred_artists,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    clean_name,
                    json.dumps(languages),
                    json.dumps(genres),
                    json.dumps(artists),
                    created_at,
                ),
            )
            row = self._ensure_user_exists(conn, user_id)
            return self._row_to_user(row)

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        """Return a single user dictionary or None if not found."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            return self._row_to_user(row) if row is not None else None

    def update_preferences(
        self,
        user_id: str,
        preferred_languages: list[str] | None = None,
        preferred_genres: list[str] | None = None,
        preferred_artists: list[str] | None = None,
    ) -> dict[str, Any]:
        """Update listener language, genre, and artist preferences."""
        with self._connect() as conn:
            existing = self._row_to_user(self._ensure_user_exists(conn, user_id))

            languages = (
                existing["preferred_languages"]
                if preferred_languages is None
                else _normalize_str_list(preferred_languages)
            )
            genres = (
                existing["preferred_genres"]
                if preferred_genres is None
                else _normalize_str_list(preferred_genres)
            )
            artists = (
                existing["preferred_artists"]
                if preferred_artists is None
                else _normalize_str_list(preferred_artists)
            )

            conn.execute(
                """
                UPDATE users
                SET preferred_languages = ?,
                    preferred_genres = ?,
                    preferred_artists = ?
                WHERE user_id = ?
                """,
                (
                    json.dumps(languages),
                    json.dumps(genres),
                    json.dumps(artists),
                    user_id,
                ),
            )
            updated = self._ensure_user_exists(conn, user_id)
            return self._row_to_user(updated)

    def record_interaction(self, user_id: str, song_id: str, action: str) -> None:
        """Record a user song interaction ('like', 'dislike', 'play', or 'unlike')."""
        clean_song_id = (song_id or "").strip()
        clean_action = (action or "").strip().lower()
        if not clean_song_id:
            raise ValueError("song_id must be a non-empty string")
        if clean_action not in VALID_INTERACTION_ACTIONS:
            raise ValueError(
                f"Unsupported interaction action '{action}'. "
                f"Expected one of {sorted(VALID_INTERACTION_ACTIONS)}"
            )

        now = _utc_now_iso()
        with self._connect() as conn:
            self._ensure_user_exists(conn, user_id)
            if clean_action == "unlike":
                # Clear prior like/dislike rows and record the explicit unlike event
                # so both sentiment state and interaction history remain accurate.
                conn.execute(
                    """
                    DELETE FROM interactions
                    WHERE user_id = ? AND song_id = ? AND action IN ('like', 'dislike')
                    """,
                    (user_id, clean_song_id),
                )
            conn.execute(
                """
                INSERT INTO interactions (user_id, song_id, action, timestamp)
                VALUES (?, ?, ?, ?)
                """,
                (user_id, clean_song_id, clean_action, now),
            )

    def mute_artist(self, user_id: str, artist: str) -> None:
        """Mute an artist for the specified user."""
        clean_artist = (artist or "").strip()
        if not clean_artist:
            raise ValueError("artist must be a non-empty string")

        now = _utc_now_iso()
        with self._connect() as conn:
            self._ensure_user_exists(conn, user_id)
            existing = conn.execute(
                """
                SELECT artist FROM muted_artists
                WHERE user_id = ? AND LOWER(artist) = LOWER(?)
                """,
                (user_id, clean_artist),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO muted_artists (user_id, artist, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (user_id, clean_artist, now),
                )

    def unmute_artist(self, user_id: str, artist: str) -> None:
        """Unmute an artist for the specified user."""
        clean_artist = (artist or "").strip()
        if not clean_artist:
            raise ValueError("artist must be a non-empty string")

        with self._connect() as conn:
            self._ensure_user_exists(conn, user_id)
            conn.execute(
                """
                DELETE FROM muted_artists
                WHERE user_id = ? AND LOWER(artist) = LOWER(?)
                """,
                (user_id, clean_artist),
            )

    def get_user_state(self, user_id: str) -> dict[str, Any]:
        """Build complete listener state for recommendation and profile inspection."""
        with self._connect() as conn:
            user = self._row_to_user(self._ensure_user_exists(conn, user_id))

            sentiment_rows = conn.execute(
                """
                SELECT song_id, action
                FROM interactions
                WHERE user_id = ? AND action IN ('like', 'dislike', 'unlike')
                ORDER BY id ASC
                """,
                (user_id,),
            ).fetchall()

            latest_sentiment: dict[str, str] = {}
            for row in sentiment_rows:
                # Re-insert key so ordering reflects the most recent sentiment update
                sid = row["song_id"]
                latest_sentiment.pop(sid, None)
                latest_sentiment[sid] = row["action"]

            liked_song_ids = [
                sid for sid, act in reversed(list(latest_sentiment.items())) if act == "like"
            ]
            disliked_song_ids = [
                sid
                for sid, act in reversed(list(latest_sentiment.items()))
                if act == "dislike"
            ]

            muted_rows = conn.execute(
                """
                SELECT artist
                FROM muted_artists
                WHERE user_id = ?
                ORDER BY created_at DESC, artist ASC
                """,
                (user_id,),
            ).fetchall()
            muted_artists = [row["artist"] for row in muted_rows]

            history_rows = conn.execute(
                """
                SELECT id, user_id, song_id, action, timestamp
                FROM interactions
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 50
                """,
                (user_id,),
            ).fetchall()
            history = [dict(row) for row in history_rows]

            return {
                "user_id": user["user_id"],
                "display_name": user["display_name"],
                "preferred_languages": user["preferred_languages"],
                "preferred_genres": user["preferred_genres"],
                "preferred_artists": user["preferred_artists"],
                "liked_song_ids": liked_song_ids,
                "disliked_song_ids": disliked_song_ids,
                "muted_artists": muted_artists,
                "history": history,
            }

    def reset_user(self, user_id: str) -> None:
        """Clear all recorded interactions and muted artists for the given user."""
        with self._connect() as conn:
            self._ensure_user_exists(conn, user_id)
            conn.execute("DELETE FROM interactions WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM muted_artists WHERE user_id = ?", (user_id,))
