"""Human-readable explanations and numeric attribution scoring for ScruTune."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np


def compute_mood_match(
    song_valence: float,
    song_energy: float,
    target_valence: Optional[float],
    target_energy: Optional[float],
) -> float:
    """Compute [0, 1] proximity between track's (valence, energy) and optional mood target."""
    if target_valence is None and target_energy is None:
        return 0.5
    diffs = []
    if target_valence is not None:
        diffs.append(float(song_valence) - float(target_valence))
    if target_energy is not None:
        diffs.append(float(song_energy) - float(target_energy))
    dist = float(np.sqrt(sum(d * d for d in diffs) / max(1, len(diffs))))
    return float(np.clip(1.0 - dist, 0.0, 1.0))


def explain_recommendation(
    song_row: Mapping[str, object],
    content_score: float,
    collab_score: float,
    alpha_collab: float,
    pop_adjustment: float,
    calibration_gain: float,
    diversity_gain: float,
    target_genres: Mapping[str, float],
    target_languages: Mapping[str, float],
    target_valence: Optional[float] = None,
    target_energy: Optional[float] = None,
    has_liked_history: bool = False,
    seed_song_title: Optional[str] = None,
) -> Tuple[List[str], Dict[str, float]]:
    """Generate 2-4 grounded explanation strings and numeric attribution dict."""
    valence = float(song_row.get("valence", 0.5))
    energy = float(song_row.get("energy", 0.5))
    mood_label = str(song_row.get("mood_label", "Calm"))
    genre = str(song_row.get("genre", ""))
    language = str(song_row.get("language", ""))
    popularity = int(song_row.get("popularity", 50))
    is_long_tail = bool(song_row.get("is_long_tail", popularity <= 45))

    mood_match = compute_mood_match(valence, energy, target_valence, target_energy)
    audio_match = float(np.clip(content_score, 0.0, 1.0))
    g_prob = float(target_genres.get(genre, 0.0))
    l_prob = float(target_languages.get(language, 0.0))
    genre_lang_match = float(np.clip(0.5 * (g_prob + l_prob) * 2.5, 0.0, 1.0))
    collab_boost = float(np.clip(alpha_collab * collab_score, 0.0, 1.0))
    long_tail_boost = float(max(0.0, pop_adjustment)) if is_long_tail else 0.0
    div_gain = float(np.clip(diversity_gain, 0.0, 1.0))

    attribution: Dict[str, float] = {
        "mood_match": round(mood_match, 4),
        "audio_match": round(audio_match, 4),
        "genre_lang_match": round(genre_lang_match, 4),
        "collab_boost": round(collab_boost, 4),
        "long_tail_boost": round(long_tail_boost, 4),
        "diversity_gain": round(div_gain, 4),
    }

    candidates: List[Tuple[float, str]] = []

    if target_valence is not None or target_energy is not None:
        candidates.append(
            (
                0.85 + mood_match * 0.4,
                f"Matches {mood_label} mood (Valence {valence:.2f}, Energy {energy:.2f})",
            )
        )
    else:
        candidates.append(
            (
                0.45 + audio_match * 0.25,
                f"Fits {mood_label} vibe (Valence {valence:.2f}, Energy {energy:.2f})",
            )
        )

    if seed_song_title:
        candidates.append(
            (
                0.70 + audio_match * 0.4,
                f"Sonically aligned with seed track '{seed_song_title}'",
            )
        )
    elif has_liked_history and audio_match >= 0.35:
        candidates.append(
            (
                0.65 + audio_match * 0.45,
                f"High acoustic similarity to liked tracks ({audio_match:.0%} match)",
            )
        )
    else:
        candidates.append(
            (
                0.55 + audio_match * 0.35,
                f"Strong audio-feature alignment ({genre} · {mood_label})",
            )
        )

    if calibration_gain > 0.01 or l_prob >= 0.15 or g_prob >= 0.15:
        dominant = language if l_prob >= g_prob else genre
        candidates.append(
            (
                0.60 + max(calibration_gain, 0.0) + genre_lang_match * 0.3,
                f"Preserves your {dominant} taste balance",
            )
        )

    if is_long_tail:
        candidates.append(
            (
                0.68 + long_tail_boost,
                f"Long-tail discovery (Pop. {popularity})",
            )
        )

    if alpha_collab >= 0.10 and collab_score >= 0.55:
        candidates.append(
            (
                0.58 + collab_boost * 1.2,
                f"Collaborative peer match ({collab_score:.0%} listener overlap)",
            )
        )

    if div_gain >= 0.35:
        candidates.append(
            (
                0.42 + div_gain * 0.4,
                "Adds sonic diversity to your queue",
            )
        )

    # Sort by priority descending and keep 2 to 4 crisp, unique explanations
    candidates.sort(key=lambda x: x[0], reverse=True)
    explanations: List[str] = []
    for _, text in candidates:
        if text not in explanations:
            explanations.append(text)
        if len(explanations) >= 4:
            break

    while len(explanations) < 2:
        fallback = f"Balanced {language} {genre} selection (Pop. {popularity})"
        if fallback not in explanations:
            explanations.append(fallback)
        else:
            break

    return explanations, attribution
