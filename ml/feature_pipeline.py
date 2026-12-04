"""Feature engineering and vector index pipeline for ScruTune."""

from __future__ import annotations

from typing import Iterable, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

import config

try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except ImportError:  # pragma: no cover
    faiss = None
    _HAS_FAISS = False


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize 2D array rows safely to float32 unit vectors."""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm > 1e-12 else arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


class FeaturePipeline:
    """Builds weighted Audio + TF-IDF song vectors and an ANN/exact IP search index."""

    def __init__(
        self,
        audio_weight: float = 0.65,
        text_weight: float = 0.35,
        max_text_features: int = 500,
    ) -> None:
        self.audio_weight = float(audio_weight)
        self.text_weight = float(text_weight)
        self.max_text_features = int(max_text_features)

        self.scaler = StandardScaler()
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_text_features,
            ngram_range=(1, 2),
            lowercase=True,
        )

        self.song_vectors: Optional[np.ndarray] = None
        self.audio_dim: int = len(config.AUDIO_FEATURES)
        self.text_dim: int = 0
        self.total_dim: int = 0
        self.n_songs: int = 0

        self.song_ids: list[str] = []
        self.song_id_to_idx: dict[str, int] = {}

        self._faiss_index = None
        self._nn_index: Optional[NearestNeighbors] = None
        self.backend: str = "none"

    @staticmethod
    def _combine_text_fields(songs_df: pd.DataFrame) -> list[str]:
        """Concatenate configured TEXT_FIELDS per song into clean text documents."""
        parts = [songs_df[col].fillna("").astype(str) for col in config.TEXT_FIELDS]
        combined = parts[0]
        for p in parts[1:]:
            combined = combined + " " + p
        return combined.tolist()

    def fit_transform(self, songs_df: pd.DataFrame) -> np.ndarray:
        """Fit scaler/vectorizer on catalog and build FAISS/NearestNeighbors index."""
        if songs_df.empty:
            raise ValueError("Cannot fit FeaturePipeline on an empty catalog.")

        self.song_ids = songs_df["song_id"].astype(str).tolist()
        self.song_id_to_idx = {sid: i for i, sid in enumerate(self.song_ids)}
        self.n_songs = len(self.song_ids)

        audio_raw = songs_df[config.AUDIO_FEATURES].to_numpy(dtype=np.float32)
        audio_scaled = self.scaler.fit_transform(audio_raw).astype(np.float32)
        # Scale by 1/sqrt(d_audio) so audio norm (~1.0) matches unit-norm TF-IDF before weighting.
        audio_block = (audio_scaled / np.sqrt(float(self.audio_dim))) * self.audio_weight

        text_docs = self._combine_text_fields(songs_df)
        text_tfidf = self.vectorizer.fit_transform(text_docs).toarray().astype(np.float32)
        self.text_dim = int(text_tfidf.shape[1])
        text_block = text_tfidf * self.text_weight

        combined = np.hstack([audio_block, text_block]).astype(np.float32)
        self.song_vectors = _l2_normalize_rows(combined)
        self.total_dim = int(self.song_vectors.shape[1])

        self._build_index(self.song_vectors)
        return self.song_vectors

    def _build_index(self, vectors: np.ndarray) -> None:
        """Build faiss.IndexFlatIP with automatic NearestNeighbors fallback."""
        if _HAS_FAISS and faiss is not None:
            try:
                index = faiss.IndexFlatIP(vectors.shape[1])
                index.add(np.ascontiguousarray(vectors, dtype=np.float32))
                self._faiss_index = index
                self._nn_index = None
                self.backend = "faiss"
                return
            except Exception:
                self._faiss_index = None

        nn = NearestNeighbors(metric="cosine", algorithm="brute")
        nn.fit(vectors)
        self._nn_index = nn
        self.backend = "sklearn"

    def transform_audio_features(self, audio_values: np.ndarray) -> np.ndarray:
        """Transform raw audio feature vector(s) into weighted audio sub-space."""
        arr = np.asarray(audio_values, dtype=np.float32)
        is_1d = arr.ndim == 1
        if is_1d:
            arr = arr.reshape(1, -1)
        scaled = self.scaler.transform(arr).astype(np.float32)
        weighted = (scaled / np.sqrt(float(self.audio_dim))) * self.audio_weight
        return weighted[0] if is_1d else weighted

    def transform_text_query(self, text: str) -> np.ndarray:
        """Transform metadata text tokens into weighted TF-IDF sub-space."""
        if not text.strip():
            return np.zeros(self.text_dim, dtype=np.float32)
        vec = self.vectorizer.transform([text]).toarray().astype(np.float32)[0]
        return vec * self.text_weight

    def get_song_vector(self, song_id: str) -> Optional[np.ndarray]:
        """Return the unit-normalized feature vector for a song_id, if indexed."""
        if self.song_vectors is None:
            return None
        idx = self.song_id_to_idx.get(str(song_id))
        if idx is None:
            return None
        return self.song_vectors[idx]

    def get_vectors(self, indices: Iterable[int]) -> np.ndarray:
        """Return feature vectors for a sequence of catalog indices."""
        if self.song_vectors is None:
            raise RuntimeError("FeaturePipeline must be fitted before accessing vectors.")
        idx_arr = np.asarray(list(indices), dtype=np.int64)
        if len(idx_arr) == 0:
            return np.empty((0, self.total_dim), dtype=np.float32)
        return self.song_vectors[idx_arr]

    def query(
        self,
        vector: np.ndarray,
        top_n: int = config.DEFAULT_CANDIDATE_POOL,
        exclude_indices: Optional[Set[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Retrieve top_n nearest catalog indices and cosine similarities without N x N matrices."""
        if self.song_vectors is None or self.n_songs == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        q = _l2_normalize_rows(np.asarray(vector, dtype=np.float32).reshape(1, -1))
        excluded = exclude_indices or set()
        desired = min(int(top_n), max(0, self.n_songs - len(excluded)))
        if desired <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

        fetch_k = min(self.n_songs, desired + len(excluded) + 16)

        if self._faiss_index is not None:
            sims, idxs = self._faiss_index.search(np.ascontiguousarray(q, dtype=np.float32), fetch_k)
            raw_indices = idxs[0]
            raw_sims = sims[0]
        elif self._nn_index is not None:
            dists, idxs = self._nn_index.kneighbors(q, n_neighbors=fetch_k)
            raw_indices = idxs[0]
            raw_sims = 1.0 - dists[0]
        else:  # pragma: no cover
            raise RuntimeError("No search index is initialized.")

        selected_idx: list[int] = []
        selected_sim: list[float] = []
        seen: Set[int] = set()

        for idx_val, sim_val in zip(raw_indices, raw_sims):
            idx_int = int(idx_val)
            if idx_int < 0 or idx_int in excluded or idx_int in seen:
                continue
            seen.add(idx_int)
            selected_idx.append(idx_int)
            selected_sim.append(float(sim_val))
            if len(selected_idx) >= desired:
                break

        # If more exclusions were encountered within fetch_k than anticipated, scan remaining vector subset
        if len(selected_idx) < desired and fetch_k < self.n_songs:
            all_k = self.n_songs
            if self._faiss_index is not None:
                sims, idxs = self._faiss_index.search(np.ascontiguousarray(q, dtype=np.float32), all_k)
                raw_indices, raw_sims = idxs[0], sims[0]
            else:
                dists, idxs = self._nn_index.kneighbors(q, n_neighbors=all_k)
                raw_indices, raw_sims = idxs[0], 1.0 - dists[0]

            for idx_val, sim_val in zip(raw_indices, raw_sims):
                idx_int = int(idx_val)
                if idx_int < 0 or idx_int in excluded or idx_int in seen:
                    continue
                seen.add(idx_int)
                selected_idx.append(idx_int)
                selected_sim.append(float(sim_val))
                if len(selected_idx) >= desired:
                    break

        return np.asarray(selected_idx, dtype=np.int64), np.asarray(selected_sim, dtype=np.float32)
