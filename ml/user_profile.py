"""Dynamic user profile vector and target taste distribution builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import config
from ml.feature_pipeline import FeaturePipeline, _l2_normalize_rows


@dataclass
class UserProfileResult:
    """Container for dynamic user embedding and calibrated taste priors."""

    vector: np.ndarray
    target_genres: Dict[str, float]
    target_languages: Dict[str, float]
    liked_indices: List[int]
    disliked_indices: List[int]
    history_indices: List[int]
    interaction_weights: Dict[int, float]
    num_interactions: int


def _extract_history_entries(history: Sequence[Any]) -> List[Tuple[str, float]]:
    """Normalize history entries (song_id strings or dicts) to (song_id, weight)."""
    entries: List[Tuple[str, float]] = []
    n = len(history)
    for pos, item in enumerate(history):
        recency = 1.0 + 0.35 * (pos / max(1, n - 1)) if n > 1 else 1.0
        if isinstance(item, Mapping):
            sid = item.get("song_id")
            if sid:
                rating = float(item.get("rating", 1.0))
                entries.append((str(sid), max(0.5, rating) * recency))
        elif item is not None:
            entries.append((str(item), 1.0 * recency))
    return entries


def _infer_mood_token(target_valence: Optional[float], target_energy: Optional[float]) -> str:
    """Map 2D (valence, energy) coordinates to the closest Mood label token."""
    v = 0.5 if target_valence is None else float(target_valence)
    e = 0.5 if target_energy is None else float(target_energy)
    anchors = {
        "Happy": (0.80, 0.72),
        "Energetic": (0.68, 0.88),
        "Calm": (0.48, 0.28),
        "Melancholic": (0.22, 0.34),
        "Focus": (0.44, 0.36),
        "Romantic": (0.62, 0.44),
    }
    best_mood = "Calm"
    best_dist = float("inf")
    for mood, (av, ae) in anchors.items():
        d = (v - av) ** 2 + (e - ae) ** 2
        if d < best_dist:
            best_dist = d
            best_mood = mood
    return best_mood


def build_mood_vector(
    pipeline: FeaturePipeline,
    target_valence: Optional[float],
    target_energy: Optional[float],
) -> np.ndarray:
    """Build a unit-normalized feature vector representing a 2D Valence-Energy mood target."""
    if pipeline.song_vectors is None:
        raise RuntimeError("FeaturePipeline must be fitted before building mood vector.")

    # Start from catalog feature means so unspecified audio axes stay neutral (0 after scaling)
    means = pipeline.scaler.mean_.copy()
    raw = means.copy()
    if target_valence is not None:
        raw[config.AUDIO_FEATURES.index("valence")] = float(np.clip(target_valence, 0.0, 1.0))
    if target_energy is not None:
        raw[config.AUDIO_FEATURES.index("energy")] = float(np.clip(target_energy, 0.0, 1.0))

    audio_part = pipeline.transform_audio_features(raw)
    mood_token = _infer_mood_token(target_valence, target_energy)
    text_part = pipeline.transform_text_query(mood_token) * 0.45
    combined = np.concatenate([audio_part, text_part]).astype(np.float32)
    return _l2_normalize_rows(combined)


def compute_target_distributions(
    user_state: Mapping[str, Any],
    songs_df: pd.DataFrame,
    song_id_to_idx: Mapping[str, int],
    seed_song_id: Optional[str] = None,
    smoothing: float = 0.005,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute Laplace-smoothed target genre p(g|u) and language p(l|u) distributions."""
    all_genres = sorted(songs_df["genre"].dropna().astype(str).unique().tolist())
    all_langs = sorted(songs_df["language"].dropna().astype(str).unique().tolist())

    genre_counts: Dict[str, float] = {g: 0.0 for g in all_genres}
    lang_counts: Dict[str, float] = {l: 0.0 for l in all_langs}

    genres_arr = songs_df["genre"].astype(str).to_numpy()
    langs_arr = songs_df["language"].astype(str).to_numpy()

    total_inter_weight = 0.0

    for sid, w in _extract_history_entries(user_state.get("history") or []):
        idx = song_id_to_idx.get(sid)
        if idx is not None:
            genre_counts[genres_arr[idx]] = genre_counts.get(genres_arr[idx], 0.0) + w
            lang_counts[langs_arr[idx]] = lang_counts.get(langs_arr[idx], 0.0) + w
            total_inter_weight += w

    for sid in user_state.get("liked_song_ids") or []:
        idx = song_id_to_idx.get(str(sid))
        if idx is not None:
            genre_counts[genres_arr[idx]] = genre_counts.get(genres_arr[idx], 0.0) + 2.0
            lang_counts[langs_arr[idx]] = lang_counts.get(langs_arr[idx], 0.0) + 2.0
            total_inter_weight += 2.0

    if seed_song_id is not None:
        idx = song_id_to_idx.get(str(seed_song_id))
        if idx is not None:
            genre_counts[genres_arr[idx]] = genre_counts.get(genres_arr[idx], 0.0) + 2.5
            lang_counts[langs_arr[idx]] = lang_counts.get(langs_arr[idx], 0.0) + 2.5
            total_inter_weight += 2.5

    pref_genres = [str(g) for g in (user_state.get("preferred_genres") or []) if str(g) in genre_counts]
    pref_langs = [str(l) for l in (user_state.get("preferred_languages") or []) if str(l) in lang_counts]

    if pref_genres:
        pref_w = max(2.0, 0.35 * total_inter_weight / len(pref_genres)) if total_inter_weight > 0 else 2.0
        for g in pref_genres:
            genre_counts[g] += pref_w

    if pref_langs:
        pref_w = max(2.0, 0.35 * total_inter_weight / len(pref_langs)) if total_inter_weight > 0 else 2.0
        for l in pref_langs:
            lang_counts[l] += pref_w

    def _normalize_smoothed(counts: Dict[str, float]) -> Dict[str, float]:
        k = max(1, len(counts))
        total = sum(counts.values())
        if total <= 1e-12:
            # Uniform prior for completely cold-start users without preferences
            return {key: 1.0 / k for key in counts}
        denom = total + smoothing * k
        return {key: float((val + smoothing) / denom) for key, val in counts.items()}

    return _normalize_smoothed(genre_counts), _normalize_smoothed(lang_counts)


def build_user_profile(
    user_state: Mapping[str, Any],
    songs_df: pd.DataFrame,
    pipeline: FeaturePipeline,
    seed_song_id: Optional[str] = None,
    target_valence: Optional[float] = None,
    target_energy: Optional[float] = None,
    mood_weight: float = config.DEFAULT_MOOD_WEIGHT,
) -> UserProfileResult:
    """Build normalized dynamic user vector and calibrated target distributions."""
    if pipeline.song_vectors is None:
        raise RuntimeError("FeaturePipeline must be fitted before building user profiles.")

    song_vectors = pipeline.song_vectors
    id_to_idx = pipeline.song_id_to_idx
    dim = pipeline.total_dim

    liked_indices: List[int] = []
    disliked_indices: List[int] = []
    history_indices: List[int] = []
    interaction_weights: Dict[int, float] = {}

    inter_vec = np.zeros(dim, dtype=np.float32)
    inter_weight_sum = 0.0

    for sid, w in _extract_history_entries(user_state.get("history") or []):
        idx = id_to_idx.get(sid)
        if idx is not None:
            history_indices.append(idx)
            interaction_weights[idx] = max(interaction_weights.get(idx, 0.0), w)
            inter_vec += song_vectors[idx] * float(w)
            inter_weight_sum += float(w)

    for sid in user_state.get("liked_song_ids") or []:
        idx = id_to_idx.get(str(sid))
        if idx is not None:
            liked_indices.append(idx)
            interaction_weights[idx] = max(interaction_weights.get(idx, 0.0), 2.0)
            inter_vec += song_vectors[idx] * 2.0
            inter_weight_sum += 2.0

    dislike_vec = np.zeros(dim, dtype=np.float32)
    dislike_count = 0
    for sid in user_state.get("disliked_song_ids") or []:
        idx = id_to_idx.get(str(sid))
        if idx is not None:
            disliked_indices.append(idx)
            dislike_vec += song_vectors[idx]
            dislike_count += 1

    if inter_weight_sum > 0:
        inter_vec = inter_vec / inter_weight_sum
    if dislike_count > 0:
        inter_vec = inter_vec - 0.35 * (dislike_vec / float(dislike_count))

    # Build explicit preference vector (genres, languages, artists)
    pref_genres = [str(g) for g in (user_state.get("preferred_genres") or [])]
    pref_langs = [str(l) for l in (user_state.get("preferred_languages") or [])]
    pref_artists = [str(a) for a in (user_state.get("preferred_artists") or [])]
    pref_tokens = " ".join(pref_genres + pref_langs + pref_artists).strip()

    pref_vec = np.zeros(dim, dtype=np.float32)
    has_prefs = bool(pref_tokens)
    if has_prefs:
        mask = np.zeros(len(songs_df), dtype=bool)
        if pref_genres:
            mask |= songs_df["genre"].isin(pref_genres).to_numpy()
        if pref_langs:
            mask |= songs_df["language"].isin(pref_langs).to_numpy()
        if mask.any():
            audio_mean = songs_df.loc[mask, config.AUDIO_FEATURES].mean().to_numpy(dtype=np.float32)
        else:
            audio_mean = pipeline.scaler.mean_.astype(np.float32)
        audio_part = pipeline.transform_audio_features(audio_mean)
        text_part = pipeline.transform_text_query(pref_tokens)
        pref_vec = _l2_normalize_rows(np.concatenate([audio_part, text_part]).astype(np.float32))

    # Combine interaction history and explicit preferences
    if inter_weight_sum > 0 and has_prefs:
        base_vec = 0.72 * _l2_normalize_rows(inter_vec) + 0.28 * pref_vec
    elif inter_weight_sum > 0:
        base_vec = _l2_normalize_rows(inter_vec)
    elif has_prefs:
        base_vec = pref_vec
    else:
        base_vec = _l2_normalize_rows(song_vectors.mean(axis=0))

    # Blend optional seed song
    if seed_song_id is not None:
        seed_idx = id_to_idx.get(str(seed_song_id))
        if seed_idx is not None:
            seed_vec = song_vectors[seed_idx]
            if inter_weight_sum > 0 or has_prefs:
                base_vec = 0.55 * _l2_normalize_rows(base_vec) + 0.45 * seed_vec
            else:
                base_vec = seed_vec

    base_vec = _l2_normalize_rows(base_vec)

    # Blend optional 2D Valence-Energy mood target
    if target_valence is not None or target_energy is not None:
        mw = float(np.clip(mood_weight, 0.0, 1.0))
        mood_vec = build_mood_vector(pipeline, target_valence, target_energy)
        final_vec = _l2_normalize_rows((1.0 - mw) * base_vec + mw * mood_vec)
    else:
        final_vec = base_vec

    target_genres, target_languages = compute_target_distributions(
        user_state=user_state,
        songs_df=songs_df,
        song_id_to_idx=id_to_idx,
        seed_song_id=seed_song_id,
    )

    unique_inter_count = len(set(history_indices) | set(liked_indices))
    return UserProfileResult(
        vector=final_vec,
        target_genres=target_genres,
        target_languages=target_languages,
        liked_indices=liked_indices,
        disliked_indices=disliked_indices,
        history_indices=history_indices,
        interaction_weights=interaction_weights,
        num_interactions=unique_inter_count,
    )
