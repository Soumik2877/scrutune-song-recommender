"""End-to-end Calibrated, Explainable & Mood-Aware Recommender Service for ScruTune."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set

import numpy as np
import pandas as pd

import config
from ml.collaborative import CollaborativeScorer
from ml.dataset_builder import ensure_datasets
from ml.evaluate import run_evaluation
from ml.explainer import compute_mood_match, explain_recommendation
from ml.feature_pipeline import FeaturePipeline
from ml.reranker import compute_ild, compute_kl_divergence, greedy_rerank
from ml.user_profile import build_user_profile


def _row_to_song_dict(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a DataFrame row/dict into a JSON-serializable song dictionary."""
    return {
        "song_id": str(row["song_id"]),
        "title": str(row["title"]),
        "artist": str(row["artist"]),
        "genre": str(row["genre"]),
        "subgenre": str(row["subgenre"]),
        "language": str(row["language"]),
        "mood_label": str(row["mood_label"]),
        "popularity": int(row["popularity"]),
        "is_long_tail": bool(row["is_long_tail"]),
        "year": int(row["year"]),
        "valence": round(float(row["valence"]), 4),
        "energy": round(float(row["energy"]), 4),
        "danceability": round(float(row["danceability"]), 4),
        "tempo": round(float(row["tempo"]), 2),
        "acousticness": round(float(row["acousticness"]), 4),
        "loudness": round(float(row["loudness"]), 2),
        "instrumentalness": round(float(row["instrumentalness"]), 4),
    }


class RecommenderService:
    """Facade orchestrating feature retrieval, collaborative blending, re-ranking, and explanations."""

    def __init__(
        self,
        songs_csv: str | Path = config.SONGS_CSV,
        interactions_csv: str | Path = config.INTERACTIONS_CSV,
    ) -> None:
        self.songs_csv = Path(songs_csv)
        self.interactions_csv = Path(interactions_csv)

        if not self.songs_csv.exists() or not self.interactions_csv.exists():
            ensure_datasets(songs_csv=self.songs_csv, interactions_csv=self.interactions_csv)

        self.songs_df = pd.read_csv(self.songs_csv)
        self.interactions_df = pd.read_csv(self.interactions_csv)

        self._records: List[Dict[str, Any]] = [
            _row_to_song_dict(rec) for rec in self.songs_df.to_dict(orient="records")
        ]

        self.pipeline = FeaturePipeline()
        self.pipeline.fit_transform(self.songs_df)

        self.collab = CollaborativeScorer()
        self.collab.fit(self.interactions_df, self.pipeline.song_id_to_idx)

        self.all_genres: List[str] = sorted(self.songs_df["genre"].dropna().astype(str).unique().tolist())
        self.all_languages: List[str] = sorted(self.songs_df["language"].dropna().astype(str).unique().tolist())
        self.all_moods: List[str] = sorted(self.songs_df["mood_label"].dropna().astype(str).unique().tolist())

        self._genres_arr = self.songs_df["genre"].astype(str).to_numpy()
        self._langs_arr = self.songs_df["language"].astype(str).to_numpy()
        self._artists_lower_arr = self.songs_df["artist"].astype(str).str.strip().str.lower().to_numpy()
        self._pops_arr = self.songs_df["popularity"].to_numpy(dtype=np.float32)
        self._lt_arr = self.songs_df["is_long_tail"].astype(bool).to_numpy()
        self._valence_arr = self.songs_df["valence"].to_numpy(dtype=np.float32)
        self._energy_arr = self.songs_df["energy"].to_numpy(dtype=np.float32)

        self._benchmark_cache: Optional[Dict[str, Any]] = None

    def refresh_collaborative(self, extra_interactions: Optional[List[Mapping[str, Any]]] = None) -> None:
        """Refit collaborative scorer with optional live SQLite interaction records."""
        self.collab.fit(
            self.interactions_df,
            self.pipeline.song_id_to_idx,
            extra_interactions=extra_interactions,
        )

    def get_catalog_stats(self) -> Dict[str, Any]:
        """Return summary statistics about the loaded catalog and interactions."""
        long_tail_count = int(self._lt_arr.sum())
        total = len(self.songs_df)
        return {
            "total_songs": total,
            "total_interactions": int(len(self.interactions_df)),
            "unique_users": int(self.interactions_df["user_id"].nunique()),
            "genres": self.all_genres,
            "languages": self.all_languages,
            "moods": self.all_moods,
            "mood_labels": self.all_moods,
            "genre_counts": {str(k): int(v) for k, v in self.songs_df["genre"].value_counts().items()},
            "language_counts": {str(k): int(v) for k, v in self.songs_df["language"].value_counts().items()},
            "long_tail_count": long_tail_count,
            "long_tail_ratio": round(float(long_tail_count / max(1, total)), 4),
            "avg_popularity": round(float(self._pops_arr.mean()), 2) if total > 0 else 0.0,
            "year_min": int(self.songs_df["year"].min()) if total > 0 else 0,
            "year_max": int(self.songs_df["year"].max()) if total > 0 else 0,
            "vector_backend": self.pipeline.backend,
        }

    def get_song_by_id(self, song_id: str) -> Optional[Dict[str, Any]]:
        """Look up a single song record by song_id."""
        idx = self.pipeline.song_id_to_idx.get(str(song_id))
        if idx is None:
            return None
        return dict(self._records[idx])

    def search_songs(
        self,
        query: str = "",
        language: str = "",
        genre: str = "",
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        """Search catalog tracks by text query, language, and/or genre."""
        mask = np.ones(len(self.songs_df), dtype=bool)
        if language and language.strip():
            lang_norm = language.strip().lower()
            mask &= self.songs_df["language"].astype(str).str.lower().to_numpy() == lang_norm
        if genre and genre.strip():
            genre_norm = genre.strip().lower()
            mask &= self.songs_df["genre"].astype(str).str.lower().to_numpy() == genre_norm

        if query and query.strip():
            q = query.strip().lower()
            q_mask = (
                self.songs_df["title"].astype(str).str.lower().str.contains(q, regex=False)
                | self.songs_df["artist"].astype(str).str.lower().str.contains(q, regex=False)
                | self.songs_df["genre"].astype(str).str.lower().str.contains(q, regex=False)
                | self.songs_df["subgenre"].astype(str).str.lower().str.contains(q, regex=False)
                | self.songs_df["mood_label"].astype(str).str.lower().str.contains(q, regex=False)
            ).to_numpy()
            mask &= q_mask

        matched_indices = np.flatnonzero(mask)
        if len(matched_indices) == 0:
            return []

        # Sort matches by popularity descending so iconic tracks appear cleanly first
        order = np.argsort(-self._pops_arr[matched_indices])
        top_indices = matched_indices[order[: max(1, int(limit))]]
        return [dict(self._records[int(i)]) for i in top_indices]

    def _build_exclude_indices(
        self,
        user_state: Mapping[str, Any],
        profile_liked: List[int],
        profile_disliked: List[int],
        profile_history: List[int],
        seed_song_id: Optional[str],
    ) -> Set[int]:
        """Collect all catalog indices excluded from candidate retrieval."""
        excluded: Set[int] = set(profile_liked) | set(profile_disliked) | set(profile_history)

        if seed_song_id is not None:
            seed_idx = self.pipeline.song_id_to_idx.get(str(seed_song_id))
            if seed_idx is not None:
                excluded.add(seed_idx)

        muted_artists = {
            str(a).strip().lower()
            for a in (user_state.get("muted_artists") or [])
            if str(a).strip()
        }
        if muted_artists:
            muted_mask = np.isin(self._artists_lower_arr, list(muted_artists))
            excluded.update(int(i) for i in np.flatnonzero(muted_mask))

        for sid in user_state.get("exclude_song_ids") or []:
            idx = self.pipeline.song_id_to_idx.get(str(sid))
            if idx is not None:
                excluded.add(idx)

        return excluded

    def recommend(
        self,
        user_state: Mapping[str, Any],
        top_k: int = config.DEFAULT_TOP_K,
        lambda_mmr: float = config.DEFAULT_LAMBDA_MMR,
        calibration_weight: float = config.DEFAULT_CALIBRATION_WEIGHT,
        popularity_penalty: float = config.DEFAULT_POPULARITY_PENALTY,
        target_valence: Optional[float] = None,
        target_energy: Optional[float] = None,
        mood_weight: float = config.DEFAULT_MOOD_WEIGHT,
        seed_song_id: Optional[str] = None,
        enable_calibration: bool = True,
        enable_mmr: bool = True,
    ) -> Dict[str, Any]:
        """Generate calibrated, diversity-aware, explainable recommendations."""
        profile = build_user_profile(
            user_state=user_state,
            songs_df=self.songs_df,
            pipeline=self.pipeline,
            seed_song_id=seed_song_id,
            target_valence=target_valence,
            target_energy=target_energy,
            mood_weight=mood_weight,
        )

        exclude_indices = self._build_exclude_indices(
            user_state=user_state,
            profile_liked=profile.liked_indices,
            profile_disliked=profile.disliked_indices,
            profile_history=profile.history_indices,
            seed_song_id=seed_song_id,
        )

        pool_size = max(config.DEFAULT_CANDIDATE_POOL, int(top_k) * 8)
        cand_indices, content_sims = self.pipeline.query(
            profile.vector,
            top_n=pool_size,
            exclude_indices=exclude_indices,
        )

        if len(cand_indices) == 0:
            return {
                "recommendations": [],
                "metrics": {
                    "intra_list_diversity": 0.0,
                    "calibration_kl": 0.0,
                    "long_tail_ratio": 0.0,
                    "avg_popularity": 0.0,
                    "alpha_collab": 0.0,
                    "candidate_pool_size": 0,
                },
                "taste_distribution": {
                    "target_genres": profile.target_genres,
                    "recommended_genres": {g: 0.0 for g in self.all_genres},
                    "target_languages": profile.target_languages,
                    "recommended_languages": {l: 0.0 for l in self.all_languages},
                },
            }

        # Normalize cosine similarity [-1, 1] -> [0, 1]
        content_scores = np.clip(0.5 * (content_sims + 1.0), 0.0, 1.0).astype(np.float32)

        # Reinforce explicit 2D mood proximity when a mood target is active
        if target_valence is not None or target_energy is not None:
            mw = float(np.clip(mood_weight, 0.0, 1.0))
            mood_prox = np.array(
                [
                    compute_mood_match(
                        self._valence_arr[i],
                        self._energy_arr[i],
                        target_valence,
                        target_energy,
                    )
                    for i in cand_indices
                ],
                dtype=np.float32,
            )
            direct_mood_blend = 0.45 * mw
            content_scores = (1.0 - direct_mood_blend) * content_scores + direct_mood_blend * mood_prox

        user_id = str(user_state["user_id"]) if user_state.get("user_id") else None
        collab_scores = self.collab.score_candidates(
            candidate_indices=cand_indices,
            interaction_weights=profile.interaction_weights,
            disliked_indices=profile.disliked_indices,
            user_id=user_id,
        )
        alpha_collab = self.collab.compute_alpha(profile.num_interactions)
        base_scores = (1.0 - alpha_collab) * content_scores + alpha_collab * collab_scores

        cand_vectors = self.pipeline.get_vectors(cand_indices)
        cand_genres = [self._genres_arr[i] for i in cand_indices]
        cand_langs = [self._langs_arr[i] for i in cand_indices]
        cand_pops = self._pops_arr[cand_indices]
        cand_lt = self._lt_arr[cand_indices]

        reranked = greedy_rerank(
            candidate_indices=cand_indices,
            candidate_vectors=cand_vectors,
            base_scores=base_scores,
            candidate_genres=cand_genres,
            candidate_languages=cand_langs,
            candidate_popularities=cand_pops,
            candidate_is_long_tail=cand_lt,
            target_genres=profile.target_genres,
            target_languages=profile.target_languages,
            top_k=int(top_k),
            lambda_mmr=float(lambda_mmr),
            calibration_weight=float(calibration_weight),
            popularity_penalty=float(popularity_penalty),
            enable_calibration=bool(enable_calibration),
            enable_mmr=bool(enable_mmr),
        )

        # Map catalog_idx -> candidate position to look up content/collab scores
        idx_to_cand_pos = {int(cidx): pos for pos, cidx in enumerate(cand_indices)}
        seed_title = None
        if seed_song_id is not None:
            seed_song = self.get_song_by_id(seed_song_id)
            if seed_song is not None:
                seed_title = seed_song["title"]

        has_liked_history = bool(profile.liked_indices or profile.history_indices)

        recommendations: List[Dict[str, Any]] = []
        selected_indices: List[int] = []
        rec_genre_counts: Dict[str, float] = {g: 0.0 for g in self.all_genres}
        rec_lang_counts: Dict[str, float] = {l: 0.0 for l in self.all_languages}

        for rank, item in enumerate(reranked, start=1):
            c_idx = item.catalog_idx
            c_pos = idx_to_cand_pos[c_idx]
            song_dict = dict(self._records[c_idx])

            c_score = float(content_scores[c_pos])
            cf_score = float(collab_scores[c_pos])

            explanations, attribution = explain_recommendation(
                song_row=song_dict,
                content_score=c_score,
                collab_score=cf_score,
                alpha_collab=alpha_collab,
                pop_adjustment=item.pop_adjustment,
                calibration_gain=item.calibration_gain,
                diversity_gain=item.diversity_gain,
                target_genres=profile.target_genres,
                target_languages=profile.target_languages,
                target_valence=target_valence,
                target_energy=target_energy,
                has_liked_history=has_liked_history,
                seed_song_title=seed_title,
            )

            song_dict.update(
                {
                    "score": round(float(item.final_score), 4),
                    "content_score": round(c_score, 4),
                    "collab_score": round(cf_score, 4),
                    "alpha_collab": round(float(alpha_collab), 4),
                    "rank": rank,
                    "explanations": explanations,
                    "attribution": attribution,
                }
            )
            recommendations.append(song_dict)
            selected_indices.append(c_idx)
            rec_genre_counts[song_dict["genre"]] = rec_genre_counts.get(song_dict["genre"], 0.0) + 1.0
            rec_lang_counts[song_dict["language"]] = rec_lang_counts.get(song_dict["language"], 0.0) + 1.0

        n_rec = max(1, len(selected_indices))
        rec_genres_dist = {k: round(v / n_rec, 4) for k, v in rec_genre_counts.items()}
        rec_langs_dist = {k: round(v / n_rec, 4) for k, v in rec_lang_counts.items()}

        rec_vecs = self.pipeline.get_vectors(selected_indices)
        ild = compute_ild(rec_vecs)
        cal_kl = 0.5 * compute_kl_divergence(profile.target_genres, rec_genres_dist) + 0.5 * compute_kl_divergence(
            profile.target_languages, rec_langs_dist
        )
        long_tail_ratio = float(np.mean([self._lt_arr[i] for i in selected_indices])) if selected_indices else 0.0
        avg_pop = float(np.mean([self._pops_arr[i] for i in selected_indices])) if selected_indices else 0.0

        return {
            "recommendations": recommendations,
            "metrics": {
                "intra_list_diversity": round(float(ild), 4),
                "calibration_kl": round(float(cal_kl), 4),
                "long_tail_ratio": round(float(long_tail_ratio), 4),
                "avg_popularity": round(float(avg_pop), 2),
                "alpha_collab": round(float(alpha_collab), 4),
                "candidate_pool_size": int(len(cand_indices)),
            },
            "taste_distribution": {
                "target_genres": {k: round(float(v), 4) for k, v in profile.target_genres.items()},
                "recommended_genres": rec_genres_dist,
                "target_languages": {k: round(float(v), 4) for k, v in profile.target_languages.items()},
                "recommended_languages": rec_langs_dist,
            },
        }

    def get_benchmarks(self, refresh: bool = False) -> Dict[str, Any]:
        """Run or return cached offline benchmark comparison across 3 pipeline configurations."""
        if self._benchmark_cache is None or refresh:
            self._benchmark_cache = run_evaluation(
                songs_df=self.songs_df,
                interactions_df=self.interactions_df,
                pipeline=self.pipeline,
            )
        return self._benchmark_cache
