"""Comprehensive test suite for ScruTune ML & Data pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

import config
from ml.collaborative import CollaborativeScorer
from ml.dataset_builder import build_from_csv, ensure_datasets, generate_datasets
from ml.evaluate import run_evaluation
from ml.feature_pipeline import FeaturePipeline
from ml.recommender_service import RecommenderService
from ml.reranker import compute_ild, compute_kl_divergence
from ml.user_profile import build_user_profile


@pytest.fixture(scope="module")
def service() -> RecommenderService:
    """Ensure datasets exist and initialize a shared RecommenderService for tests."""
    ensure_datasets()
    return RecommenderService()


def test_dataset_generation_schema_and_realism(service: RecommenderService) -> None:
    songs = service.songs_df
    inter = service.interactions_df

    assert len(songs) >= 2400
    assert len(inter) >= 6000
    assert inter["user_id"].nunique() >= 150

    required_song_cols = {
        "song_id", "title", "artist", "genre", "subgenre", "language",
        "mood_label", "popularity", "is_long_tail", "year", *config.AUDIO_FEATURES,
    }
    assert required_song_cols.issubset(set(songs.columns))
    assert {"user_id", "song_id", "rating", "timestamp"}.issubset(set(inter.columns))

    # Rich long-tail representation (~40% <= 45)
    lt_ratio = float((songs["popularity"] <= config.LONG_TAIL_POPULARITY_THRESHOLD).mean())
    assert 0.30 <= lt_ratio <= 0.55
    assert (songs["is_long_tail"] == (songs["popularity"] <= config.LONG_TAIL_POPULARITY_THRESHOLD)).all()

    # Audio feature bounds
    assert songs["valence"].between(0.0, 1.0).all()
    assert songs["energy"].between(0.0, 1.0).all()
    assert songs["danceability"].between(0.0, 1.0).all()
    assert songs["tempo"].between(55.0, 185.0).all()
    assert songs["acousticness"].between(0.0, 1.0).all()
    assert songs["loudness"].between(-22.0, -2.0).all()
    assert songs["instrumentalness"].between(0.0, 1.0).all()

    # Ensure titles are varied and not generic "Song 1"
    assert not songs["title"].str.match(r"^Song\s+\d+$").any()
    assert songs["title"].nunique() > 1500
    assert songs["language"].nunique() >= 8
    assert songs["genre"].nunique() >= 10


def test_build_from_external_csv(tmp_path: Path) -> None:
    ext_csv = tmp_path / "kaggle_sample.csv"
    sample = pd.DataFrame(
        {
            "track_id": [f"K{i:03d}" for i in range(1, 36)],
            "track_name": [f"Sample Track {i}" for i in range(1, 36)],
            "artists": [f"Artist {i % 7}" for i in range(1, 36)],
            "track_genre": ["indie" if i % 2 == 0 else "pop" for i in range(1, 36)],
            "popularity": [(i * 7) % 95 + 5 for i in range(1, 36)],
            "valence": np.linspace(0.1, 0.9, 35),
            "energy": np.linspace(0.2, 0.95, 35),
            "danceability": np.linspace(0.3, 0.85, 35),
            "tempo": np.linspace(70, 150, 35),
            "acousticness": np.linspace(0.8, 0.1, 35),
            "loudness": np.linspace(-16, -4, 35),
            "instrumentalness": np.linspace(0.6, 0.0, 35),
        }
    )
    sample.to_csv(ext_csv, index=False)

    out_songs = tmp_path / "songs.csv"
    out_inter = tmp_path / "inter.csv"
    s_df, i_df = build_from_csv(ext_csv, output_songs_csv=out_songs, output_interactions_csv=out_inter)

    assert len(s_df) == 35
    assert out_songs.exists() and out_inter.exists()
    assert set(config.AUDIO_FEATURES).issubset(s_df.columns)
    assert "mood_label" in s_df.columns


def test_feature_pipeline_normalization_and_query(service: RecommenderService) -> None:
    vecs = service.pipeline.song_vectors
    assert vecs is not None
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    exclude = {0, 1, 2, 5, 10}
    idxs, sims = service.pipeline.query(vecs[0], top_n=120, exclude_indices=exclude)
    assert len(idxs) == 120
    assert len(sims) == 120
    assert not (set(idxs.tolist()) & exclude)
    assert np.all(np.diff(sims) <= 1e-5)

    # Verify NearestNeighbors fallback produces consistent top-K
    fallback_pipe = FeaturePipeline()
    fallback_pipe.fit_transform(service.songs_df)
    fallback_pipe._faiss_index = None
    fallback_pipe._build_index(fallback_pipe.song_vectors)
    # Force sklearn branch
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(metric="cosine", algorithm="brute").fit(fallback_pipe.song_vectors)
    fallback_pipe._faiss_index = None
    fallback_pipe._nn_index = nn
    f_idxs, f_sims = fallback_pipe.query(vecs[0], top_n=20, exclude_indices={0})
    assert len(f_idxs) == 20
    assert 0 not in set(f_idxs.tolist())
    assert f_sims[0] >= f_sims[-1]


def test_collaborative_alpha_and_scoring(service: RecommenderService) -> None:
    assert CollaborativeScorer.compute_alpha(0) == 0.0
    assert abs(CollaborativeScorer.compute_alpha(10) - 0.40) < 1e-6
    assert abs(CollaborativeScorer.compute_alpha(25) - 0.45) < 1e-6
    assert abs(CollaborativeScorer.compute_alpha(100) - 0.45) < 1e-6

    cand = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    cold_scores = service.collab.score_candidates(cand, interaction_weights={})
    np.testing.assert_allclose(cold_scores, 0.0)

    warm_scores = service.collab.score_candidates(cand, interaction_weights={10: 2.0, 20: 1.0})
    assert np.all((warm_scores >= 0.0) & (warm_scores <= 1.0))


def test_dynamic_profile_and_mood_steering(service: RecommenderService) -> None:
    user_state = {
        "preferred_languages": ["Hindi", "English"],
        "preferred_genres": ["Indie", "Pop", "Lo-Fi"],
        "liked_song_ids": ["S0001", "S0015"],
        "disliked_song_ids": [],
        "history": ["S0005", "S0020"],
    }

    energetic_res = service.recommend(
        user_state=user_state,
        top_k=10,
        target_valence=0.88,
        target_energy=0.90,
        mood_weight=0.75,
        enable_calibration=False,
    )
    calm_res = service.recommend(
        user_state=user_state,
        top_k=10,
        target_valence=0.25,
        target_energy=0.22,
        mood_weight=0.75,
        enable_calibration=False,
    )

    energetic_mean_e = np.mean([r["energy"] for r in energetic_res["recommendations"]])
    calm_mean_e = np.mean([r["energy"] for r in calm_res["recommendations"]])
    energetic_mean_v = np.mean([r["valence"] for r in energetic_res["recommendations"]])
    calm_mean_v = np.mean([r["valence"] for r in calm_res["recommendations"]])

    assert energetic_mean_e > calm_mean_e + 0.25
    assert energetic_mean_v > calm_mean_v + 0.20


def test_mmr_increases_diversity_as_lambda_decreases(service: RecommenderService) -> None:
    user_state = {
        "preferred_languages": ["English"],
        "preferred_genres": ["Indie"],
        "liked_song_ids": service.songs_df[service.songs_df["genre"] == "Indie"]["song_id"].head(4).tolist(),
        "history": [],
        "disliked_song_ids": [],
    }

    pure_rel = service.recommend(
        user_state=user_state,
        top_k=10,
        lambda_mmr=1.0,
        enable_mmr=True,
        enable_calibration=False,
        popularity_penalty=0.0,
    )
    diverse = service.recommend(
        user_state=user_state,
        top_k=10,
        lambda_mmr=0.20,
        enable_mmr=True,
        enable_calibration=False,
        popularity_penalty=0.0,
    )

    assert diverse["metrics"]["intra_list_diversity"] > pure_rel["metrics"]["intra_list_diversity"]


def test_calibration_reduces_kl_divergence(service: RecommenderService) -> None:
    # Multi-taste listener: 60% Hindi, 25% Bengali, 15% Lo-Fi (6 + 3 + 1 tracks)
    hindi_ids = service.songs_df[service.songs_df["language"] == "Hindi"]["song_id"].head(6).tolist()
    bengali_ids = service.songs_df[
        (service.songs_df["language"] == "Bengali") & (service.songs_df["genre"] == "Indie")
    ]["song_id"].head(3).tolist()
    lofi_ids = service.songs_df[service.songs_df["genre"] == "Lo-Fi"]["song_id"].head(2).tolist()

    user_state = {
        "liked_song_ids": hindi_ids + bengali_ids,
        "history": lofi_ids,
        "disliked_song_ids": [],
    }

    uncal = service.recommend(
        user_state=user_state,
        top_k=10,
        enable_calibration=False,
        lambda_mmr=0.75,
        popularity_penalty=0.0,
    )
    cal = service.recommend(
        user_state=user_state,
        top_k=10,
        enable_calibration=True,
        calibration_weight=0.55,
        lambda_mmr=0.75,
        popularity_penalty=0.0,
    )

    assert cal["metrics"]["calibration_kl"] < uncal["metrics"]["calibration_kl"]


def test_mute_artist_and_exclusions_and_schema(service: RecommenderService) -> None:
    target_artist = str(service.songs_df.iloc[0]["artist"])
    seed_id = str(service.songs_df.iloc[5]["song_id"])
    disliked_id = str(service.songs_df.iloc[6]["song_id"])
    liked_id = str(service.songs_df.iloc[7]["song_id"])

    user_state = {
        "preferred_languages": [str(service.songs_df.iloc[0]["language"])],
        "preferred_genres": [str(service.songs_df.iloc[0]["genre"])],
        "muted_artists": [target_artist.lower()],
        "liked_song_ids": [liked_id],
        "disliked_song_ids": [disliked_id],
        "history": [],
    }

    res = service.recommend(user_state=user_state, top_k=10, seed_song_id=seed_id)
    assert set(res.keys()) == {"recommendations", "metrics", "taste_distribution"}
    assert len(res["recommendations"]) == 10

    expected_metric_keys = {
        "intra_list_diversity",
        "calibration_kl",
        "long_tail_ratio",
        "avg_popularity",
        "alpha_collab",
        "candidate_pool_size",
    }
    assert expected_metric_keys.issubset(set(res["metrics"].keys()))

    expected_taste_keys = {
        "target_genres",
        "recommended_genres",
        "target_languages",
        "recommended_languages",
    }
    assert set(res["taste_distribution"].keys()) == expected_taste_keys

    for rank_expected, item in enumerate(res["recommendations"], start=1):
        assert item["rank"] == rank_expected
        assert item["artist"].strip().lower() != target_artist.strip().lower()
        assert item["song_id"] not in {seed_id, disliked_id, liked_id}
        assert 2 <= len(item["explanations"]) <= 4
        assert set(item["attribution"].keys()) == {
            "mood_match",
            "audio_match",
            "genre_lang_match",
            "collab_boost",
            "long_tail_boost",
            "diversity_gain",
        }
        for key in ("score", "content_score", "collab_score", "alpha_collab"):
            assert isinstance(item[key], float)


def test_search_stats_and_lookup(service: RecommenderService) -> None:
    stats = service.get_catalog_stats()
    assert stats["total_songs"] >= 2400
    assert stats["long_tail_count"] > 0

    results = service.search_songs(language="Bengali", genre="Indie", limit=15)
    assert 0 < len(results) <= 15
    assert all(r["language"] == "Bengali" and r["genre"] == "Indie" for r in results)

    first = service.get_song_by_id(results[0]["song_id"])
    assert first is not None
    assert first["song_id"] == results[0]["song_id"]
    assert service.get_song_by_id("NON_EXISTENT_ID") is None


def test_evaluate_benchmarks_and_chart_generation(service: RecommenderService) -> None:
    chart_path = config.ARTIFACTS_DIR / "benchmark_comparison.png"
    benchmarks = service.get_benchmarks(refresh=True)

    assert benchmarks["num_eval_users"] == 40
    assert benchmarks["catalog_size"] == len(service.songs_df)
    models = benchmarks["models"]
    assert len(models) == 3
    names = [m["name"] for m in models]
    assert names == ["Baseline Cosine", "Cosine + MMR", "Calibrated-MMR (Ours)"]

    by_name = {m["name"]: m for m in models}
    assert by_name["Calibrated-MMR (Ours)"]["calibration_kl"] < by_name["Baseline Cosine"]["calibration_kl"]
    assert by_name["Calibrated-MMR (Ours)"]["intra_list_diversity"] > by_name["Baseline Cosine"]["intra_list_diversity"]
    assert by_name["Calibrated-MMR (Ours)"]["long_tail_ratio"] > by_name["Baseline Cosine"]["long_tail_ratio"]
    assert chart_path.exists() and chart_path.stat().st_size > 1024

    # Verify in-memory cache returns same dictionary on refresh=False
    cached = service.get_benchmarks(refresh=False)
    assert cached is benchmarks
