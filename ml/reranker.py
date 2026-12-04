"""Stage-2 greedy re-ranking: Popularity Debiasing, KL-Calibration (Steck 2018), and MMR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ml.feature_pipeline import _l2_normalize_rows


@dataclass
class RerankedItem:
    """Re-ranked candidate result with Stage-2 attribution components."""

    catalog_idx: int
    final_score: float
    base_score: float
    pop_adjustment: float
    calibration_gain: float
    diversity_gain: float
    max_sim_to_selected: float


def compute_ild(vectors: np.ndarray) -> float:
    """Compute Intra-List Diversity (average pairwise 1 - cosine_sim) for top-K vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    k = arr.shape[0]
    if k < 2:
        return 0.0
    normed = _l2_normalize_rows(arr)
    sim_mat = normed @ normed.T
    triu_i, triu_j = np.triu_indices(k, k=1)
    pair_sims = np.clip(sim_mat[triu_i, triu_j], -1.0, 1.0)
    return float(np.mean(1.0 - pair_sims))


def compute_kl_divergence(
    target_dist: Mapping[str, float],
    rec_dist: Mapping[str, float],
    alpha: float = 0.01,
) -> float:
    """Compute Steck (2018) smoothed KL divergence C_KL(p || q_tilde)."""
    keys = set(target_dist.keys()) | set(rec_dist.keys())
    if not keys:
        return 0.0

    p_sum = sum(max(0.0, float(target_dist.get(k, 0.0))) for k in keys)
    q_sum = sum(max(0.0, float(rec_dist.get(k, 0.0))) for k in keys)

    if p_sum <= 1e-12:
        return 0.0

    kl = 0.0
    for k in keys:
        p = max(0.0, float(target_dist.get(k, 0.0))) / p_sum
        if p <= 1e-12:
            continue
        q = (max(0.0, float(rec_dist.get(k, 0.0))) / q_sum) if q_sum > 1e-12 else 0.0
        q_tilde = (1.0 - alpha) * q + alpha * p
        kl += p * float(np.log(p / max(q_tilde, 1e-12)))
    return float(max(0.0, kl))


def _counts_to_dist(counts: Mapping[str, float], all_keys: Sequence[str]) -> Dict[str, float]:
    """Normalize count dict into a probability distribution over all_keys."""
    total = float(sum(counts.values()))
    if total <= 1e-12:
        n = max(1, len(all_keys))
        return {k: 1.0 / n for k in all_keys}
    return {k: float(counts.get(k, 0.0) / total) for k in all_keys}


def greedy_rerank(
    candidate_indices: np.ndarray,
    candidate_vectors: np.ndarray,
    base_scores: np.ndarray,
    candidate_genres: Sequence[str],
    candidate_languages: Sequence[str],
    candidate_popularities: np.ndarray,
    candidate_is_long_tail: np.ndarray,
    target_genres: Mapping[str, float],
    target_languages: Mapping[str, float],
    top_k: int = 10,
    lambda_mmr: float = 0.65,
    calibration_weight: float = 0.35,
    popularity_penalty: float = 0.25,
    enable_calibration: bool = True,
    enable_mmr: bool = True,
) -> List[RerankedItem]:
    """Greedily select top_k items balancing relevance, debiasing, KL-calibration, and MMR."""
    n_cand = len(candidate_indices)
    if n_cand == 0 or top_k <= 0:
        return []

    k_select = min(int(top_k), n_cand)
    norm_vecs = _l2_normalize_rows(candidate_vectors)
    # Pairwise similarity strictly within the small candidate pool (<= 120 x 120)
    cand_sim_matrix = np.clip(norm_vecs @ norm_vecs.T, -1.0, 1.0)

    pops = np.asarray(candidate_popularities, dtype=np.float32)
    long_tail_mask = np.asarray(candidate_is_long_tail, dtype=np.float32)
    pop_adj = (
        -float(popularity_penalty) * 0.22 * (pops / 100.0)
        + float(popularity_penalty) * 0.08 * long_tail_mask
    )
    debiased_rel = np.asarray(base_scores, dtype=np.float32) + pop_adj

    all_genres = sorted(set(target_genres.keys()) | set(candidate_genres))
    all_langs = sorted(set(target_languages.keys()) | set(candidate_languages))

    sel_genre_counts: Dict[str, float] = {g: 0.0 for g in all_genres}
    sel_lang_counts: Dict[str, float] = {l: 0.0 for l in all_langs}

    lam = float(np.clip(lambda_mmr, 0.0, 1.0))
    cal_w = float(max(0.0, calibration_weight)) if enable_calibration else 0.0

    selected_positions: List[int] = []
    remaining = list(range(n_cand))
    results: List[RerankedItem] = []

    for step in range(k_select):
        q_g_before = _counts_to_dist(sel_genre_counts, all_genres)
        q_l_before = _counts_to_dist(sel_lang_counts, all_langs)
        kl_before = 0.5 * compute_kl_divergence(target_genres, q_g_before) + 0.5 * compute_kl_divergence(
            target_languages, q_l_before
        )

        best_pos = -1
        best_total = -float("inf")
        best_cal_gain = 0.0
        best_max_sim = 0.0
        best_div_gain = 0.0

        for pos in remaining:
            if step == 0:
                max_sim = 0.0
                div_gain = 0.5
            else:
                max_sim = float(np.max(cand_sim_matrix[pos, selected_positions]))
                div_gain = float(np.clip(1.0 - max_sim, 0.0, 1.5))

            if enable_mmr:
                mmr_score = lam * float(debiased_rel[pos]) - (1.0 - lam) * max_sim
            else:
                mmr_score = float(debiased_rel[pos])

            if cal_w > 0.0:
                g = candidate_genres[pos]
                l = candidate_languages[pos]
                denom = float(step + 1)
                q_g_after = {k: (sel_genre_counts[k] + (1.0 if k == g else 0.0)) / denom for k in all_genres}
                q_l_after = {k: (sel_lang_counts[k] + (1.0 if k == l else 0.0)) / denom for k in all_langs}
                kl_after = 0.5 * compute_kl_divergence(target_genres, q_g_after) + 0.5 * compute_kl_divergence(
                    target_languages, q_l_after
                )
                cal_gain = kl_before - kl_after
                total_score = mmr_score + cal_w * cal_gain
            else:
                cal_gain = 0.0
                total_score = mmr_score

            if total_score > best_total:
                best_total = total_score
                best_pos = pos
                best_cal_gain = cal_gain
                best_max_sim = max_sim
                best_div_gain = div_gain

        selected_positions.append(best_pos)
        remaining.remove(best_pos)
        sel_genre_counts[candidate_genres[best_pos]] += 1.0
        sel_lang_counts[candidate_languages[best_pos]] += 1.0

        results.append(
            RerankedItem(
                catalog_idx=int(candidate_indices[best_pos]),
                final_score=float(best_total),
                base_score=float(base_scores[best_pos]),
                pop_adjustment=float(pop_adj[best_pos]),
                calibration_gain=float(best_cal_gain),
                diversity_gain=float(best_div_gain),
                max_sim_to_selected=float(best_max_sim),
            )
        )

    return results
