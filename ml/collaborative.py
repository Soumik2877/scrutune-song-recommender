"""Sparse TruncatedSVD collaborative filtering scorer with adaptive cold-start blending."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from ml.feature_pipeline import _l2_normalize_rows


class CollaborativeScorer:
    """Sparse matrix-factorization collaborative scorer (no N x N catalog matrix)."""

    def __init__(self, n_components: int = 32, random_state: int = 42) -> None:
        self.n_components = int(n_components)
        self.random_state = int(random_state)

        self.song_id_to_idx: Dict[str, int] = {}
        self.user_id_to_idx: Dict[str, int] = {}
        self.n_items: int = 0
        self.item_factors: Optional[np.ndarray] = None
        self.user_factors: Optional[np.ndarray] = None
        self.item_popularity_prior: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    @staticmethod
    def compute_alpha(num_user_interactions: int) -> float:
        """Compute cold-start adaptive collaborative blend weight alpha in [0.0, 0.45]."""
        return float(min(0.45, max(0, int(num_user_interactions)) / 25.0))

    def fit(
        self,
        interactions_df: pd.DataFrame,
        song_id_to_idx: Mapping[str, int],
        extra_interactions: Optional[Sequence[Mapping[str, object]]] = None,
    ) -> "CollaborativeScorer":
        """Fit TruncatedSVD on sparse user-item interaction matrix."""
        self.song_id_to_idx = dict(song_id_to_idx)
        self.n_items = len(self.song_id_to_idx)

        frames = [interactions_df[["user_id", "song_id", "rating"]].copy()]
        if extra_interactions:
            extra_df = pd.DataFrame(extra_interactions)
            if not extra_df.empty and {"user_id", "song_id"}.issubset(extra_df.columns):
                if "rating" not in extra_df.columns:
                    extra_df["rating"] = 1.0
                frames.append(extra_df[["user_id", "song_id", "rating"]])

        combined = pd.concat(frames, ignore_index=True)
        combined["user_id"] = combined["user_id"].astype(str)
        combined["song_id"] = combined["song_id"].astype(str)
        combined["rating"] = pd.to_numeric(combined["rating"], errors="coerce").fillna(1.0)

        # Keep only interactions for known catalog songs
        combined = combined[combined["song_id"].isin(self.song_id_to_idx)]
        if combined.empty or self.n_items == 0:
            self.item_factors = np.zeros((self.n_items, 1), dtype=np.float32)
            self.item_popularity_prior = np.zeros(self.n_items, dtype=np.float32)
            self.is_fitted = True
            return self

        # Aggregate repeated user-song pairs cleanly
        agg = combined.groupby(["user_id", "song_id"], as_index=False)["rating"].max()
        users = sorted(agg["user_id"].unique().tolist())
        self.user_id_to_idx = {uid: i for i, uid in enumerate(users)}

        row_idx = agg["user_id"].map(self.user_id_to_idx).to_numpy(dtype=np.int32)
        col_idx = agg["song_id"].map(self.song_id_to_idx).to_numpy(dtype=np.int32)
        vals = agg["rating"].to_numpy(dtype=np.float32)

        mat = csr_matrix((vals, (row_idx, col_idx)), shape=(len(users), self.n_items), dtype=np.float32)

        # Normalized interaction counts for fallback/telemetry
        counts = np.asarray(mat.getnnz(axis=0), dtype=np.float32)
        max_c = float(counts.max()) if counts.size > 0 else 1.0
        self.item_popularity_prior = counts / max(1.0, max_c)

        k = min(self.n_components, max(1, min(mat.shape) - 1))
        if k < 1 or mat.nnz == 0:
            self.item_factors = np.zeros((self.n_items, 1), dtype=np.float32)
            self.user_factors = np.zeros((len(users), 1), dtype=np.float32)
            self.is_fitted = True
            return self

        svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        u_raw = svd.fit_transform(mat).astype(np.float32)
        # Weight item components by singular values for better cosine geometry
        v_raw = (svd.components_.T * svd.singular_values_).astype(np.float32)

        self.user_factors = _l2_normalize_rows(u_raw)
        self.item_factors = _l2_normalize_rows(v_raw)
        self.is_fitted = True
        return self

    def score_candidates(
        self,
        candidate_indices: np.ndarray,
        interaction_weights: Mapping[int, float],
        disliked_indices: Iterable[int] = (),
        user_id: Optional[str] = None,
    ) -> np.ndarray:
        """Compute collaborative affinity scores in [0, 1] for candidate indices."""
        n_cand = len(candidate_indices)
        if n_cand == 0 or not self.is_fitted or self.item_factors is None:
            return np.zeros(n_cand, dtype=np.float32)

        if not interaction_weights and (user_id is None or str(user_id) not in self.user_id_to_idx):
            return np.zeros(n_cand, dtype=np.float32)

        dim = self.item_factors.shape[1]
        u_vec = np.zeros(dim, dtype=np.float32)

        if interaction_weights:
            for idx, weight in interaction_weights.items():
                if 0 <= int(idx) < self.n_items:
                    u_vec += self.item_factors[int(idx)] * float(weight)

        if user_id is not None and str(user_id) in self.user_id_to_idx and self.user_factors is not None:
            uidx = self.user_id_to_idx[str(user_id)]
            u_vec += self.user_factors[uidx] * (1.0 if not interaction_weights else 0.5)

        for d_idx in disliked_indices:
            if 0 <= int(d_idx) < self.n_items:
                u_vec -= 0.30 * self.item_factors[int(d_idx)]

        norm = float(np.linalg.norm(u_vec))
        if norm <= 1e-12:
            return np.zeros(n_cand, dtype=np.float32)
        u_unit = (u_vec / norm).astype(np.float32)

        cand_factors = self.item_factors[np.asarray(candidate_indices, dtype=np.int64)]
        cos_scores = cand_factors @ u_unit
        # Map cosine similarity [-1, 1] to [0, 1]
        return np.clip(0.5 * (cos_scores + 1.0), 0.0, 1.0).astype(np.float32)
