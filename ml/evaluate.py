"""Offline evaluation and benchmark chart generator for ScruTune."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from ml.collaborative import CollaborativeScorer
from ml.dataset_builder import ensure_datasets
from ml.feature_pipeline import FeaturePipeline
from ml.reranker import compute_ild, compute_kl_divergence, greedy_rerank
from ml.user_profile import build_user_profile


def _precision_and_ndcg_at_k(
    rec_song_ids: List[str],
    relevant_set: set[str],
    relevance_map: Dict[str, float],
    k: int = 10,
) -> Tuple[float, float]:
    """Compute Precision@K and NDCG@K for a ranked list of song IDs."""
    top = rec_song_ids[:k]
    if not top or not relevant_set:
        return 0.0, 0.0

    hits = sum(1 for sid in top if sid in relevant_set)
    precision = float(hits) / float(len(top))

    dcg = 0.0
    for rank_idx, sid in enumerate(top):
        rel = relevance_map.get(sid, 0.0)
        if rel > 0.0:
            dcg += rel / float(np.log2(rank_idx + 2))

    ideal_rels = sorted([relevance_map[s] for s in relevant_set], reverse=True)[:k]
    idcg = sum(rel / float(np.log2(i + 2)) for i, rel in enumerate(ideal_rels))
    ndcg = float(dcg / idcg) if idcg > 1e-12 else 0.0
    return precision, ndcg


def _dist_from_list(values: List[str], universe: List[str]) -> Dict[str, float]:
    """Compute empirical probability distribution over universe."""
    total = len(values)
    if total == 0:
        return {u: 1.0 / max(1, len(universe)) for u in universe}
    counts: Dict[str, float] = {u: 0.0 for u in universe}
    for v in values:
        counts[v] = counts.get(v, 0.0) + 1.0
    return {k: v / float(total) for k, v in counts.items()}


def _save_benchmark_chart(models: List[Dict[str, object]], chart_path: Path) -> None:
    """Render and save a crisp grouped comparison chart for the 3 evaluated models."""
    chart_path.parent.mkdir(parents=True, exist_ok=True)

    names = [str(m["name"]) for m in models]
    colors = ["#64748b", "#38bdf8", "#10b981"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=160)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        ("Ranking Quality (Higher is Better)", [("precision_at_10", "Precision@10"), ("ndcg_at_10", "NDCG@10")]),
        ("Diversity & Long-Tail (Higher is Better)", [("intra_list_diversity", "ILD"), ("long_tail_ratio", "Long-Tail Ratio")]),
        ("Calibration Error (Lower is Better)", [("calibration_kl", "KL Divergence")]),
    ]

    for ax, (title, metric_specs) in zip(axes, panels):
        ax.set_facecolor("#1e293b")
        x = np.arange(len(metric_specs))
        width = 0.25

        for m_idx, m in enumerate(models):
            vals = [float(m[key]) for key, _ in metric_specs]
            offset = (m_idx - 1) * width
            bars = ax.bar(x + offset, vals, width=width * 0.92, label=names[m_idx], color=colors[m_idx], alpha=0.92)
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2.0, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#e2e8f0",
                )

        ax.set_title(title, fontsize=10, fontweight="bold", color="#f8fafc", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metric_specs], fontsize=8.5, color="#cbd5e1")
        ax.tick_params(axis="y", colors="#94a3b8", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.grid(axis="y", linestyle="--", alpha=0.22, color="#94a3b8")
        ymax = max([float(m[key]) for key, _ in metric_specs for m in models] + [0.05])
        ax.set_ylim(0, ymax * 1.22)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=9,
        labelcolor="#f8fafc",
        bbox_to_anchor=(0.5, 0.99),
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(chart_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    songs_df: Optional[pd.DataFrame] = None,
    interactions_df: Optional[pd.DataFrame] = None,
    pipeline: Optional[FeaturePipeline] = None,
    chart_path: Path = config.ARTIFACTS_DIR / "benchmark_comparison.png",
    n_eval_users: int = 40,
    top_k: int = config.DEFAULT_TOP_K,
    candidate_pool: int = config.DEFAULT_CANDIDATE_POOL,
    seed: int = 42,
) -> Dict[str, object]:
    """Evaluate Baseline Cosine, Cosine + MMR, and Calibrated-MMR on held-out user splits."""
    if songs_df is None or interactions_df is None:
        songs_path, inter_path = ensure_datasets()
        if songs_df is None:
            songs_df = pd.read_csv(songs_path)
        if interactions_df is None:
            interactions_df = pd.read_csv(inter_path)

    if pipeline is None:
        pipeline = FeaturePipeline()
        pipeline.fit_transform(songs_df)

    # Identify eligible users with >= 12 interactions
    user_counts = interactions_df.groupby("user_id")["song_id"].count()
    eligible_users = sorted(user_counts[user_counts >= 12].index.astype(str).tolist())
    rng = np.random.default_rng(seed)
    if len(eligible_users) > n_eval_users:
        chosen_idx = rng.choice(len(eligible_users), size=n_eval_users, replace=False)
        eval_users = [eligible_users[int(i)] for i in sorted(chosen_idx)]
    else:
        eval_users = eligible_users

    eval_user_set = set(eval_users)
    train_rows = []
    user_splits: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]] = {}

    for uid, grp in interactions_df.groupby("user_id"):
        uid_str = str(uid)
        grp_sorted = grp.sort_values("timestamp")
        if uid_str in eval_user_set:
            n_test = max(3, int(round(0.30 * len(grp_sorted))))
            train_grp = grp_sorted.iloc[:-n_test]
            test_grp = grp_sorted.iloc[-n_test:]
            user_splits[uid_str] = (train_grp, test_grp)
            train_rows.append(train_grp)
        else:
            train_rows.append(grp_sorted)

    train_df = pd.concat(train_rows, ignore_index=True) if train_rows else interactions_df.copy()

    # Fit collaborative scorer strictly on training interactions (zero test leakage)
    collab = CollaborativeScorer()
    collab.fit(train_df, pipeline.song_id_to_idx)

    genres_arr = songs_df["genre"].astype(str).to_numpy()
    langs_arr = songs_df["language"].astype(str).to_numpy()
    pops_arr = songs_df["popularity"].to_numpy(dtype=np.float32)
    lt_arr = songs_df["is_long_tail"].astype(bool).to_numpy()
    song_ids_arr = songs_df["song_id"].astype(str).to_numpy()

    all_genres = sorted(songs_df["genre"].dropna().astype(str).unique().tolist())
    all_langs = sorted(songs_df["language"].dropna().astype(str).unique().tolist())

    model_configs = [
        {
            "name": "Baseline Cosine",
            "lambda_mmr": 1.0,
            "calibration_weight": 0.0,
            "popularity_penalty": 0.0,
            "enable_calibration": False,
            "enable_mmr": False,
        },
        {
            "name": "Cosine + MMR",
            "lambda_mmr": config.DEFAULT_LAMBDA_MMR,
            "calibration_weight": 0.0,
            "popularity_penalty": 0.0,
            "enable_calibration": False,
            "enable_mmr": True,
        },
        {
            "name": "Calibrated-MMR (Ours)",
            "lambda_mmr": config.DEFAULT_LAMBDA_MMR,
            "calibration_weight": config.DEFAULT_CALIBRATION_WEIGHT,
            "popularity_penalty": config.DEFAULT_POPULARITY_PENALTY,
            "enable_calibration": True,
            "enable_mmr": True,
        },
    ]

    accum: Dict[str, Dict[str, List[float]]] = {
        m["name"]: {
            "precision_at_10": [],
            "ndcg_at_10": [],
            "intra_list_diversity": [],
            "long_tail_ratio": [],
            "calibration_kl": [],
        }
        for m in model_configs
    }

    for uid in eval_users:
        train_grp, test_grp = user_splits[uid]
        liked_ids = train_grp.loc[train_grp["rating"] >= 2, "song_id"].astype(str).tolist()
        history_entries = [
            {"song_id": str(row.song_id), "rating": float(row.rating)}
            for row in train_grp.itertuples(index=False)
        ]

        user_state = {
            "user_id": uid,
            "liked_song_ids": liked_ids,
            "history": history_entries,
            "disliked_song_ids": [],
        }

        profile = build_user_profile(user_state=user_state, songs_df=songs_df, pipeline=pipeline)
        exclude_set = set(profile.history_indices) | set(profile.liked_indices)
        cand_indices, content_sims = pipeline.query(profile.vector, top_n=candidate_pool, exclude_indices=exclude_set)
        if len(cand_indices) == 0:
            continue

        content_norm = np.clip(0.5 * (content_sims + 1.0), 0.0, 1.0)
        collab_scores = collab.score_candidates(
            candidate_indices=cand_indices,
            interaction_weights=profile.interaction_weights,
            user_id=uid,
        )
        alpha = collab.compute_alpha(profile.num_interactions)
        base_scores = (1.0 - alpha) * content_norm + alpha * collab_scores

        cand_vecs = pipeline.get_vectors(cand_indices)
        cand_genres = [genres_arr[i] for i in cand_indices]
        cand_langs = [langs_arr[i] for i in cand_indices]
        cand_pops = pops_arr[cand_indices]
        cand_lt = lt_arr[cand_indices]

        test_rel_map = {str(r.song_id): float(r.rating) for r in test_grp.itertuples(index=False)}
        test_set = set(test_rel_map.keys())

        for cfg in model_configs:
            reranked = greedy_rerank(
                candidate_indices=cand_indices,
                candidate_vectors=cand_vecs,
                base_scores=base_scores,
                candidate_genres=cand_genres,
                candidate_languages=cand_langs,
                candidate_popularities=cand_pops,
                candidate_is_long_tail=cand_lt,
                target_genres=profile.target_genres,
                target_languages=profile.target_languages,
                top_k=top_k,
                lambda_mmr=float(cfg["lambda_mmr"]),
                calibration_weight=float(cfg["calibration_weight"]),
                popularity_penalty=float(cfg["popularity_penalty"]),
                enable_calibration=bool(cfg["enable_calibration"]),
                enable_mmr=bool(cfg["enable_mmr"]),
            )
            sel_indices = [item.catalog_idx for item in reranked]
            rec_sids = [song_ids_arr[i] for i in sel_indices]
            rec_vecs = pipeline.get_vectors(sel_indices)

            p10, ndcg10 = _precision_and_ndcg_at_k(rec_sids, test_set, test_rel_map, k=top_k)
            ild = compute_ild(rec_vecs)
            lt_ratio = float(np.mean([lt_arr[i] for i in sel_indices])) if sel_indices else 0.0

            rec_g_dist = _dist_from_list([genres_arr[i] for i in sel_indices], all_genres)
            rec_l_dist = _dist_from_list([langs_arr[i] for i in sel_indices], all_langs)
            kl = 0.5 * compute_kl_divergence(profile.target_genres, rec_g_dist) + 0.5 * compute_kl_divergence(
                profile.target_languages, rec_l_dist
            )

            bucket = accum[str(cfg["name"])]
            bucket["precision_at_10"].append(p10)
            bucket["ndcg_at_10"].append(ndcg10)
            bucket["intra_list_diversity"].append(ild)
            bucket["long_tail_ratio"].append(lt_ratio)
            bucket["calibration_kl"].append(kl)

    models_summary: List[Dict[str, object]] = []
    for cfg in model_configs:
        name = str(cfg["name"])
        b = accum[name]
        models_summary.append(
            {
                "name": name,
                "precision_at_10": round(float(np.mean(b["precision_at_10"])) if b["precision_at_10"] else 0.0, 4),
                "ndcg_at_10": round(float(np.mean(b["ndcg_at_10"])) if b["ndcg_at_10"] else 0.0, 4),
                "intra_list_diversity": round(float(np.mean(b["intra_list_diversity"])) if b["intra_list_diversity"] else 0.0, 4),
                "long_tail_ratio": round(float(np.mean(b["long_tail_ratio"])) if b["long_tail_ratio"] else 0.0, 4),
                "calibration_kl": round(float(np.mean(b["calibration_kl"])) if b["calibration_kl"] else 0.0, 4),
            }
        )

    _save_benchmark_chart(models_summary, Path(chart_path))

    return {
        "models": models_summary,
        "num_eval_users": len(eval_users),
        "catalog_size": len(songs_df),
    }


if __name__ == "__main__":
    res = run_evaluation()
    print(res)
