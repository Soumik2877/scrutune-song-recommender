"""Entrypoint for running the ScruTune Flask application."""

from __future__ import annotations

import importlib
import os

import config
from backend.app import create_app
from backend.db import Database


def _ensure_datasets() -> None:
    """Invoke ML dataset generation if CSV artifacts do not yet exist."""
    if config.SONGS_CSV.exists() and config.INTERACTIONS_CSV.exists():
        return

    for module_name in ("ml.data_generator", "ml.dataset_builder", "ml.dataset"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for fn_name in ("ensure_datasets", "generate_datasets", "build_datasets", "main"):
            fn = getattr(module, fn_name, None)
            if callable(fn):
                fn()
                return


def main() -> None:
    """Initialize datasets, SQLite DB, recommender service, and start Flask."""
    _ensure_datasets()

    db = Database(db_path=config.DB_PATH)
    db.init_db()

    from ml.recommender_service import RecommenderService

    recommender = RecommenderService(
        songs_csv=config.SONGS_CSV,
        interactions_csv=config.INTERACTIONS_CSV,
    )
    # Warm up catalog metadata and cached benchmark metrics before serving requests
    recommender.get_catalog_stats()
    recommender.get_benchmarks(refresh=False)

    app = create_app(db_path=config.DB_PATH, recommender=recommender)
    port = int(os.environ.get("PORT", 5001))
    debug = os.environ.get("FLASK_DEBUG", "0").lower() in {"1", "true", "yes"}
    app.run(host="127.0.0.1", port=port, debug=debug)


if __name__ == "__main__":
    main()
