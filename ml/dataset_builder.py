"""Deterministic dataset generator and external CSV adapter for ScruTune."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

GENRES: List[str] = [
    "Pop",
    "Indie",
    "Classical",
    "Electronic",
    "Hip-Hop",
    "Rock",
    "Folk",
    "Lo-Fi",
    "Jazz",
    "Sufi",
]

SUBGENRES: Dict[str, List[str]] = {
    "Pop": ["Synth Pop", "Electro Pop", "Dream Pop", "Dance Pop", "Bedroom Pop"],
    "Indie": ["Indie Folk", "Indie Rock", "Indie Pop", "Alt Indie", "Chamber Indie"],
    "Classical": ["Hindustani Classical", "Carnatic", "Neo-Classical", "Orchestral", "Chamber"],
    "Electronic": ["Ambient House", "Melodic Techno", "Downtempo", "Chillwave", "Future Bass"],
    "Hip-Hop": ["Desi Hip-Hop", "Boom Bap", "Melodic Rap", "Trap Soul", "Conscious Rap"],
    "Rock": ["Alternative Rock", "Soft Rock", "Post-Rock", "Indie Garage", "Progressive Rock"],
    "Folk": ["Acoustic Folk", "Contemporary Folk", "Baul Fusion", "Celtic Folk", "Regional Folk"],
    "Lo-Fi": ["Lo-Fi Beats", "Chillhop", "Study Beats", "Tape Lo-Fi", "Jazzhop"],
    "Jazz": ["Smooth Jazz", "Nu-Jazz", "Bossa Nova", "Modal Jazz", "Acoustic Jazz"],
    "Sufi": ["Sufi Rock", "Qawwali Fusion", "Mystic Acoustic", "Contemporary Sufi", "Sufi Soul"],
}

LANGUAGES: List[str] = [
    "English",
    "Hindi",
    "Bengali",
    "Punjabi",
    "Tamil",
    "Telugu",
    "Spanish",
    "Korean",
]

MOODS: List[str] = ["Happy", "Energetic", "Calm", "Melancholic", "Focus", "Romantic"]

# Culturally authentic artist pools per language
ARTIST_POOLS: Dict[str, List[str]] = {
    "English": [
        "Clara Vance", "The Paper Lanterns", "Julian Mercer", "Northbound Echo",
        "Maya Linwood", "Velvet Harbor", "Owen Sterling", "Kestrel & Pine",
        "Nadia Thorne", "Glass Meridian", "Soren Halvorsen", "Tessa Gallagher",
        "Autumn Static", "Caleb Rivers", "Mira Solis", "Holloway Drive",
    ],
    "Hindi": [
        "Aarav Sen", "Kavya Deshmukh", "Rohan Vashisht", "Meera Nizam",
        "Kabir & The Strings", "Ishaan Trivedi", "Zoya Farooqui", "Devansh Kulkarni",
        "Naina Kapoor", "Samarth Joshi", "Ruhaniyat Collective", "Tara Alagh",
        "Vivaan Khurana", "Ananya Bhardwaj", "Faiz Qureshi", "Pranav Mishra",
    ],
    "Bengali": [
        "Anirban Chatterjee", "Sohini Mukherjee", "Ritwik Ganguly", "Baisakhi Roy",
        "Neelanjana Das", "Sayan Chakraborty", "Meghbalika Ensemble", "Arko Bhattacharjee",
        "Titas Bandyopadhyay", "Debolina Bose", "Kushal Sengupta", "Rupkatha Project",
        "Partha Pratim", "Shreya Majumdar",
    ],
    "Punjabi": [
        "Harjot Gill", "Simran Grewal", "Dilpreet Sandhu", "Noor Virk",
        "Fateh Sidhu", "Mehak Aulakh", "Gurbaaz Mann", "Jaskaran Brar",
        "Kiran Bajwa", "Sartaj Sekhon", "Ranveer Randhawa", "Nimrat Cheema",
    ],
    "Tamil": [
        "Karthik Sundaram", "Anitha Krishnan", "Vigneshwaran Raj", "Divya Balasubramanian",
        "Pradeep Natarajan", "Shruthi Raghavan", "Madhavan Iyer", "Nithya Venkat",
        "Arvind Subramanian", "Keerthana Selvam", "Harishankar Mani", "Janani Ram",
    ],
    "Telugu": [
        "Sai Kiran Rao", "Harika Reddy", "Chaitanya Varma", "Pranavi Naidu",
        "Karthikeya Sharma", "Sravani Chowdary", "Nikhil Teja", "Bhavana Murthy",
        "Rohith Goud", "Deepika Raju", "Varun Prasad", "Anjali Devi",
    ],
    "Spanish": [
        "Mateo Valdés", "Lucía Mendoza", "Caminos del Sur", "Sofía Navarro",
        "Diego Morales", "Valeria Castillo", "Luna & Sal", "Andrés Paredes",
        "Camila Herrera", "Emilio Vargas", "Brisa Nocturna", "Tomás Ibarra",
    ],
    "Korean": [
        "Min-jun Park", "Seo-yeon Kim", "Ha-neul Choi", "Ji-woo Kang",
        "Seoul Midnight", "Yoon-ah Jung", "Tae-hyung Lim", "Eun-bi Han",
        "Da-hyun Yoon", "Jae-won Song", "Bora & Echo", "Hyun-woo Cho",
    ],
}

# Combinatorial title components per language for rich, non-repetitive naming
TITLE_COMPONENTS: Dict[str, Tuple[List[str], List[str]]] = {
    "English": (
        [
            "Midnight", "Golden", "Quiet", "Velvet", "Paper", "Silver", "Amber",
            "Distant", "Hollow", "Fading", "Neon", "Warm", "Wild", "Shattered",
            "Drifting", "Coastal", "Electric", "Solitary", "Lucid", "Endless",
        ],
        [
            "Horizon", "Lanterns", "Rain", "Echoes", "Static", "Harbor", "Tides",
            "Letters", "Skyline", "Reflections", "Shadows", "Pulse", "Avenue",
            "Waves", "Footsteps", "Hours", "Reverie", "Canvas", "Spark", "Dawn",
        ],
    ),
    "Hindi": (
        [
            "Khamosh", "Savera", "Shaam", "Baarish", "Adhoora", "Roshni", "Musafir",
            "Chaandni", "Manzar", "Noor", "Subah", "Dhundh", "Khwab", "Pehla",
            "Anjaana", "Sukun", "Banjara", "Sitara", "Rang", "Waqt",
        ],
        [
            "Safar", "Raaste", "Lamhe", "Kinara", "Aasmaan", "Dastaan", "Khayal",
            "Saaz", "Pal", "Galiyan", "Geet", "Nadiya", "Parinda", "Mehfil",
            "Yaadein", "Umeed", "Silsila", "Chhaon", "Jharokha", "Taraana",
        ],
    ),
    "Bengali": (
        [
            "Meghla", "Bikel", "Shishir", "Bristi", "Alo", "Nodir", "Chhaya",
            "Poth", "Roddur", "Kuasha", "Bhalobasha", "Neel", "Shondhya", "Mon",
            "Gaan", "Batash", "Ekla", "Rupali", "Shwapno", "Hawa",
        ],
        [
            "Prantor", "Katha", "Dheu", "Chithi", "Sur", "Janala", "Din", "Raat",
            "Pakhira", "Taan", "Shore", "Bela", "Ghat", "Dhulo", "Chhobi",
            "Abesh", "Bhasha", "Anuraag", "Thikana", "Pata",
        ],
    ),
    "Punjabi": (
        [
            "Sohne", "Amber", "Dil", "Chann", "Raat", "Vekh", "Ishq", "Jind",
            "Sajna", "Pind", "Heer", "Mahi", "Taare", "Dhol", "Safar", "Rang",
        ],
        [
            "Patang", "Khaab", "Gali", "Nazaare", "Wafa", "Mehak", "Geet",
            "Bahaar", "Dastaan", "Mulaqaat", "Yaari", "Savera", "Ranjha",
            "Kinare", "Saah", "Chhan",
        ],
    ),
    "Tamil": (
        [
            "Mazhai", "Nilavu", "Kaatru", "Idhayam", "Vaanam", "Thendral",
            "Oli", "Kanavu", "Punnagai", "Maalai", "Kadal", "Isai", "Uyir", "Pookkal",
        ],
        [
            "Payanam", "Ninaivu", "Oosai", "Alai", "Geetham", "Irava", "Veli",
            "Pozhuthu", "Thuli", "Mozhi", "Kavidhai", "Vaasal", "Chithiram", "Raagam",
        ],
    ),
    "Telugu": (
        [
            "Vennela", "Chinuku", "Gaali", "Manasu", "Aakasam", "Swaram",
            "Kala", "Sandhya", "Alalu", "Mounam", "Prematho", "Udayam", "Deepam", "Chiru",
        ],
        [
            "Payanam", "Geetham", "Raagam", "Vasantham", "Gnapakam", "Navvu",
            "Pravaham", "Madhuram", "Paata", "Kiranam", "Teeram", "Sneham", "Maata", "Laya",
        ],
    ),
    "Spanish": (
        [
            "Luna", "Brisa", "Fuego", "Mar", "Sombra", "Eco", "Noche", "Sol",
            "Viento", "Silencio", "Estrella", "Tiempo", "Alma", "Camino", "Lluvia", "Alba",
        ],
        [
            "Dorada", "Lejana", "Calma", "Eterna", "Clara", "Suave", "Perdida",
            "Abierta", "Nocturna", "Serena", "Viva", "Dulce", "Gris", "Cálida",
            "Lenta", "Nueva",
        ],
    ),
    "Korean": (
        [
            "Bam", "Bora", "Haru", "Byeol", "Bich", "Gyeoul", "Bom", "Baram",
            "Gureum", "Kkum", "Dal", "Sori", "Mul", "Achime", "Gieok", "Saebyeok",
        ],
        [
            "Gil", "Norae", "Sum", "Hyanggi", "Ondo", "Sigan", "Geurimja",
            "Padoreul", "Pyeongon", "Miso", "Jangmyeon", "Yeohaeng", "Gobaek",
            "Jeongwon", "Siseon", "Yaksok",
        ],
    ),
}

# Language-specific realistic genre weights
LANGUAGE_GENRE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "English": {"Pop": 0.18, "Indie": 0.18, "Electronic": 0.15, "Rock": 0.15, "Hip-Hop": 0.12, "Lo-Fi": 0.10, "Jazz": 0.07, "Folk": 0.03, "Classical": 0.02, "Sufi": 0.00},
    "Hindi": {"Pop": 0.16, "Indie": 0.15, "Sufi": 0.18, "Classical": 0.10, "Lo-Fi": 0.12, "Folk": 0.08, "Hip-Hop": 0.10, "Rock": 0.06, "Electronic": 0.03, "Jazz": 0.02},
    "Bengali": {"Indie": 0.25, "Folk": 0.20, "Classical": 0.12, "Rock": 0.12, "Lo-Fi": 0.12, "Pop": 0.10, "Jazz": 0.05, "Acoustic": 0.00, "Sufi": 0.04, "Electronic": 0.00, "Hip-Hop": 0.00},
    "Punjabi": {"Pop": 0.26, "Hip-Hop": 0.24, "Folk": 0.18, "Sufi": 0.16, "Electronic": 0.08, "Lo-Fi": 0.05, "Indie": 0.03, "Rock": 0.00, "Classical": 0.00, "Jazz": 0.00},
    "Tamil": {"Pop": 0.20, "Classical": 0.20, "Folk": 0.16, "Indie": 0.15, "Electronic": 0.10, "Lo-Fi": 0.10, "Hip-Hop": 0.05, "Jazz": 0.04, "Rock": 0.00, "Sufi": 0.00},
    "Telugu": {"Pop": 0.24, "Classical": 0.18, "Folk": 0.18, "Indie": 0.14, "Electronic": 0.10, "Lo-Fi": 0.08, "Hip-Hop": 0.05, "Rock": 0.03, "Jazz": 0.00, "Sufi": 0.00},
    "Spanish": {"Pop": 0.25, "Electronic": 0.16, "Folk": 0.16, "Jazz": 0.13, "Indie": 0.14, "Hip-Hop": 0.10, "Rock": 0.06, "Lo-Fi": 0.00, "Classical": 0.00, "Sufi": 0.00},
    "Korean": {"Pop": 0.30, "Electronic": 0.18, "Hip-Hop": 0.16, "Lo-Fi": 0.16, "Indie": 0.12, "Jazz": 0.05, "Classical": 0.03, "Rock": 0.00, "Folk": 0.00, "Sufi": 0.00},
}

# Language frequencies in the 2,400-track catalog
LANGUAGE_PROBS: Dict[str, float] = {
    "English": 0.22,
    "Hindi": 0.22,
    "Bengali": 0.13,
    "Punjabi": 0.11,
    "Tamil": 0.09,
    "Telugu": 0.08,
    "Spanish": 0.08,
    "Korean": 0.07,
}

# Base audio profiles per mood:
# (valence, energy, danceability, tempo, acousticness, loudness, instrumentalness)
MOOD_PROFILES: Dict[str, Tuple[float, float, float, float, float, float, float]] = {
    "Happy":       (0.80, 0.72, 0.76, 122.0, 0.22, -6.5,  0.06),
    "Energetic":   (0.68, 0.88, 0.78, 138.0, 0.10, -4.5,  0.10),
    "Calm":        (0.48, 0.28, 0.42, 84.0,  0.74, -14.0, 0.38),
    "Melancholic": (0.22, 0.34, 0.38, 88.0,  0.66, -12.5, 0.22),
    "Focus":       (0.44, 0.36, 0.46, 94.0,  0.58, -15.0, 0.74),
    "Romantic":    (0.62, 0.44, 0.56, 98.0,  0.54, -10.0, 0.14),
}

# Genre offsets on (valence, energy, danceability, tempo, acousticness, loudness, instrumentalness)
GENRE_OFFSETS: Dict[str, Tuple[float, float, float, float, float, float, float]] = {
    "Pop":        (+0.06, +0.06, +0.10, +6.0,  -0.14, +1.5, -0.08),
    "Indie":      (-0.02, -0.02, -0.02, -2.0,  +0.12, -0.5, +0.04),
    "Classical":  (-0.04, -0.14, -0.22, -10.0, +0.30, -4.5, +0.42),
    "Electronic": (+0.02, +0.14, +0.14, +14.0, -0.28, +2.0, +0.26),
    "Hip-Hop":    (+0.02, +0.08, +0.16, -4.0,  -0.18, +2.2, -0.10),
    "Rock":       (-0.04, +0.16, -0.04, +12.0, -0.22, +2.5, +0.02),
    "Folk":       (+0.02, -0.08, -0.06, -6.0,  +0.28, -1.8, +0.05),
    "Lo-Fi":      (-0.02, -0.16, +0.04, -12.0, +0.16, -3.5, +0.36),
    "Jazz":       (+0.04, -0.10, +0.02, -4.0,  +0.22, -2.2, +0.28),
    "Sufi":       (+0.00, -0.04, -0.06, -6.0,  +0.24, -1.5, +0.08),
}

GENRE_MOOD_WEIGHTS: Dict[str, Dict[str, float]] = {
    "Pop":        {"Happy": 0.30, "Energetic": 0.25, "Romantic": 0.25, "Calm": 0.10, "Melancholic": 0.07, "Focus": 0.03},
    "Indie":      {"Melancholic": 0.24, "Calm": 0.22, "Romantic": 0.20, "Happy": 0.16, "Focus": 0.10, "Energetic": 0.08},
    "Classical":  {"Focus": 0.34, "Calm": 0.30, "Melancholic": 0.18, "Romantic": 0.10, "Happy": 0.05, "Energetic": 0.03},
    "Electronic": {"Energetic": 0.36, "Happy": 0.22, "Focus": 0.18, "Calm": 0.12, "Romantic": 0.07, "Melancholic": 0.05},
    "Hip-Hop":    {"Energetic": 0.38, "Happy": 0.24, "Focus": 0.14, "Melancholic": 0.12, "Romantic": 0.07, "Calm": 0.05},
    "Rock":       {"Energetic": 0.38, "Melancholic": 0.22, "Happy": 0.18, "Focus": 0.10, "Romantic": 0.07, "Calm": 0.05},
    "Folk":       {"Calm": 0.28, "Melancholic": 0.24, "Romantic": 0.22, "Happy": 0.16, "Focus": 0.06, "Energetic": 0.04},
    "Lo-Fi":      {"Focus": 0.42, "Calm": 0.32, "Melancholic": 0.16, "Romantic": 0.06, "Happy": 0.04, "Energetic": 0.00},
    "Jazz":       {"Calm": 0.28, "Focus": 0.28, "Romantic": 0.22, "Happy": 0.12, "Melancholic": 0.08, "Energetic": 0.02},
    "Sufi":       {"Romantic": 0.32, "Calm": 0.26, "Melancholic": 0.24, "Focus": 0.08, "Happy": 0.06, "Energetic": 0.04},
}


def _sample_audio_features(
    rng: np.random.Generator,
    genre: str,
    mood_label: str,
) -> Dict[str, float]:
    """Sample realistic audio features consistent with genre and mood."""
    base = np.array(MOOD_PROFILES[mood_label], dtype=float)
    offset = np.array(GENRE_OFFSETS[genre], dtype=float)
    noise_std = np.array([0.07, 0.07, 0.08, 9.0, 0.09, 1.6, 0.09])
    vals = base + offset + rng.normal(0.0, noise_std)

    valence = float(np.clip(vals[0], 0.03, 0.98))
    energy = float(np.clip(vals[1], 0.04, 0.98))
    danceability = float(np.clip(vals[2], 0.08, 0.97))
    tempo = float(np.clip(vals[3], 55.0, 185.0))
    acousticness = float(np.clip(vals[4], 0.01, 0.98))
    loudness = float(np.clip(vals[5], -22.0, -2.0))
    instrumentalness = float(np.clip(vals[6], 0.0, 0.97))

    return {
        "valence": round(valence, 4),
        "energy": round(energy, 4),
        "danceability": round(danceability, 4),
        "tempo": round(tempo, 2),
        "acousticness": round(acousticness, 4),
        "loudness": round(loudness, 2),
        "instrumentalness": round(instrumentalness, 4),
    }


def _generate_songs_catalog(
    n_songs: int = 2400,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a culturally diverse catalog of ~2,400 tracks."""
    rng = np.random.default_rng(seed)
    langs = list(LANGUAGE_PROBS.keys())
    lang_p = np.array([LANGUAGE_PROBS[l] for l in langs], dtype=float)
    lang_p /= lang_p.sum()

    used_title_artist = set()
    rows: List[Dict[str, object]] = []

    for idx in range(1, n_songs + 1):
        song_id = f"S{idx:04d}"
        language = str(rng.choice(langs, p=lang_p))

        g_weights = LANGUAGE_GENRE_WEIGHTS[language]
        genre_names = [g for g in GENRES if g_weights.get(g, 0.0) > 0.0]
        genre_p = np.array([g_weights[g] for g in genre_names], dtype=float)
        genre_p /= genre_p.sum()
        genre = str(rng.choice(genre_names, p=genre_p))
        subgenre = str(rng.choice(SUBGENRES[genre]))

        m_weights = GENRE_MOOD_WEIGHTS[genre]
        mood_names = [m for m in MOODS if m_weights.get(m, 0.0) > 0.0]
        mood_p = np.array([m_weights[m] for m in mood_names], dtype=float)
        mood_p /= mood_p.sum()
        mood_label = str(rng.choice(mood_names, p=mood_p))

        artists = ARTIST_POOLS[language]
        prefixes, suffixes = TITLE_COMPONENTS[language]

        # Ensure unique (title, artist) combinations without numeric suffixes
        for attempt in range(40):
            artist = str(rng.choice(artists))
            p1 = str(rng.choice(prefixes))
            p2 = str(rng.choice(suffixes))
            if attempt > 20:
                connector = str(rng.choice(["of", "in", "by", "&", "Under", "Beyond"]))
                if language == "English":
                    title = f"{p1} {connector} {p2}"
                else:
                    title = f"{p1} {p2} ({subgenre.split()[0]})"
            else:
                title = f"{p1} {p2}"
            if (title, artist) not in used_title_artist:
                used_title_artist.add((title, artist))
                break

        # Popularity: ~40% long-tail (5..45) and ~60% mainstream (46..99)
        if rng.random() < 0.42:
            popularity = int(rng.integers(5, config.LONG_TAIL_POPULARITY_THRESHOLD + 1))
        else:
            popularity = int(rng.integers(config.LONG_TAIL_POPULARITY_THRESHOLD + 1, 100))

        is_long_tail = bool(popularity <= config.LONG_TAIL_POPULARITY_THRESHOLD)
        year = int(rng.integers(1990, 2026))
        audio = _sample_audio_features(rng, genre, mood_label)

        rows.append(
            {
                "song_id": song_id,
                "title": title,
                "artist": artist,
                "genre": genre,
                "subgenre": subgenre,
                "language": language,
                "mood_label": mood_label,
                "popularity": popularity,
                "is_long_tail": is_long_tail,
                "year": year,
                **audio,
            }
        )

    return pd.DataFrame(rows)


def _build_listener_archetypes() -> List[Dict[str, object]]:
    """Define diverse, realistic multi-taste listener archetypes."""
    return [
        {
            "name": "hindi_bengali_lofi",
            "lang_weights": {"Hindi": 0.55, "Bengali": 0.30, "English": 0.15},
            "genre_weights": {"Indie": 0.30, "Sufi": 0.25, "Lo-Fi": 0.20, "Folk": 0.15, "Pop": 0.10},
            "mood_weights": {"Calm": 0.30, "Romantic": 0.30, "Melancholic": 0.25, "Focus": 0.15},
        },
        {
            "name": "punjabi_hindi_party",
            "lang_weights": {"Punjabi": 0.55, "Hindi": 0.35, "English": 0.10},
            "genre_weights": {"Hip-Hop": 0.35, "Pop": 0.35, "Folk": 0.15, "Sufi": 0.15},
            "mood_weights": {"Energetic": 0.45, "Happy": 0.35, "Romantic": 0.20},
        },
        {
            "name": "global_chill_focus",
            "lang_weights": {"English": 0.45, "Korean": 0.25, "Hindi": 0.15, "Bengali": 0.15},
            "genre_weights": {"Lo-Fi": 0.35, "Jazz": 0.25, "Classical": 0.20, "Electronic": 0.20},
            "mood_weights": {"Focus": 0.50, "Calm": 0.35, "Melancholic": 0.15},
        },
        {
            "name": "south_indian_melody",
            "lang_weights": {"Tamil": 0.48, "Telugu": 0.37, "Hindi": 0.15},
            "genre_weights": {"Classical": 0.30, "Pop": 0.30, "Folk": 0.20, "Indie": 0.20},
            "mood_weights": {"Romantic": 0.35, "Calm": 0.25, "Happy": 0.25, "Melancholic": 0.15},
        },
        {
            "name": "latin_kpop_dance",
            "lang_weights": {"Spanish": 0.45, "Korean": 0.35, "English": 0.20},
            "genre_weights": {"Pop": 0.40, "Electronic": 0.30, "Hip-Hop": 0.15, "Jazz": 0.15},
            "mood_weights": {"Happy": 0.40, "Energetic": 0.40, "Romantic": 0.20},
        },
        {
            "name": "bengali_indie_folk",
            "lang_weights": {"Bengali": 0.60, "Hindi": 0.25, "English": 0.15},
            "genre_weights": {"Indie": 0.35, "Folk": 0.30, "Rock": 0.20, "Classical": 0.15},
            "mood_weights": {"Melancholic": 0.35, "Calm": 0.30, "Romantic": 0.20, "Happy": 0.15},
        },
        {
            "name": "indie_rock_explorer",
            "lang_weights": {"English": 0.50, "Spanish": 0.25, "Bengali": 0.25},
            "genre_weights": {"Rock": 0.35, "Indie": 0.35, "Electronic": 0.15, "Jazz": 0.15},
            "mood_weights": {"Energetic": 0.30, "Melancholic": 0.30, "Happy": 0.20, "Focus": 0.20},
        },
    ]


def generate_seed_interactions(
    songs_df: pd.DataFrame,
    n_users: int = 150,
    min_interactions: int = 36,
    max_interactions: int = 56,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate ~150 synthetic listener profiles across ~6,500+ interactions."""
    rng = np.random.default_rng(seed + 101)
    archetypes = _build_listener_archetypes()
    base_time = datetime(2026, 9, 1, 8, 0, 0, tzinfo=timezone.utc)

    song_ids = songs_df["song_id"].to_numpy()
    langs = songs_df["language"].to_numpy()
    genres = songs_df["genre"].to_numpy()
    moods = songs_df["mood_label"].to_numpy()
    pops = songs_df["popularity"].to_numpy(dtype=float)

    rows: List[Dict[str, object]] = []
    n_songs = len(songs_df)

    for u_idx in range(1, n_users + 1):
        user_id = f"U{u_idx:03d}"
        arch = archetypes[(u_idx - 1) % len(archetypes)]

        # Individual user jitter around archetype weights
        lang_w = arch["lang_weights"]
        genre_w = arch["genre_weights"]
        mood_w = arch["mood_weights"]
        pop_affinity = float(rng.uniform(0.2, 0.8))  # some users like long-tail more

        weights = np.full(n_songs, 0.02, dtype=float)
        for i in range(n_songs):
            lw = lang_w.get(langs[i], 0.03)
            gw = genre_w.get(genres[i], 0.04)
            mw = mood_w.get(moods[i], 0.05)
            pop_factor = 0.5 + pop_affinity * (pops[i] / 100.0)
            weights[i] = (lw * 0.45 + gw * 0.35 + mw * 0.20) * (0.2 + 0.8 * (lw > 0.05 and gw > 0.05)) * pop_factor

        probs = weights / weights.sum()
        k = int(rng.integers(min_interactions, max_interactions + 1))
        chosen_indices = rng.choice(n_songs, size=min(k, n_songs), replace=False, p=probs)

        for step, s_idx in enumerate(chosen_indices):
            # Stronger affinity tracks are more likely to be explicitly liked (rating=2)
            match_score = lang_w.get(langs[s_idx], 0.0) + genre_w.get(genres[s_idx], 0.0) + mood_w.get(moods[s_idx], 0.0)
            like_prob = float(np.clip(0.25 + 0.45 * match_score, 0.2, 0.85))
            rating = 2 if rng.random() < like_prob else 1
            ts = base_time + timedelta(hours=int(u_idx * 3 + step * 5), minutes=int(rng.integers(0, 60)))
            rows.append(
                {
                    "user_id": user_id,
                    "song_id": str(song_ids[s_idx]),
                    "rating": rating,
                    "timestamp": ts.isoformat(),
                }
            )

    interactions_df = pd.DataFrame(rows)
    return interactions_df


def _infer_mood_from_audio(valence: float, energy: float, instrumentalness: float) -> str:
    """Infer mood_label from audio features when adapting external CSVs."""
    if instrumentalness >= 0.5 and energy <= 0.55:
        return "Focus"
    if valence >= 0.65 and energy >= 0.60:
        return "Happy" if valence >= energy else "Energetic"
    if energy >= 0.70:
        return "Energetic"
    if valence < 0.35 and energy < 0.55:
        return "Melancholic"
    if energy < 0.40:
        return "Calm"
    return "Romantic"


def build_from_csv(
    path: str | Path,
    output_songs_csv: Path = config.SONGS_CSV,
    output_interactions_csv: Path = config.INTERACTIONS_CSV,
    max_rows: Optional[int] = 5000,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load an external Spotify-style CSV, normalize to ScruTune schema, and save datasets."""
    src_path = Path(path)
    if not src_path.exists():
        raise FileNotFoundError(f"External CSV not found: {src_path}")

    df = pd.read_csv(src_path)
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    col_map = {c.lower().strip(): c for c in df.columns}

    def _pick(candidates: List[str], default_val: object) -> pd.Series:
        for cand in candidates:
            if cand in col_map:
                return df[col_map[cand]]
        return pd.Series([default_val] * len(df))

    rng = np.random.default_rng(seed)
    n = len(df)
    out = pd.DataFrame()

    raw_ids = _pick(["song_id", "track_id", "id"], None)
    if raw_ids.isna().all():
        out["song_id"] = [f"S{i:04d}" for i in range(1, n + 1)]
    else:
        out["song_id"] = raw_ids.astype(str).str.strip()

    out["title"] = _pick(["title", "track_name", "name", "song_name"], "Untitled Track").fillna("Untitled Track").astype(str)
    out["artist"] = _pick(["artist", "artists", "artist_name"], "Unknown Artist").fillna("Unknown Artist").astype(str)
    out["genre"] = _pick(["genre", "track_genre", "playlist_genre"], "Pop").fillna("Pop").astype(str).str.title()
    out["subgenre"] = _pick(["subgenre", "playlist_subgenre"], "").replace("", np.nan)
    out["subgenre"] = out["subgenre"].fillna(out["genre"] + " Mix").astype(str)
    out["language"] = _pick(["language", "lang"], "English").fillna("English").astype(str).str.title()

    pop_series = pd.to_numeric(_pick(["popularity", "pop"], 50), errors="coerce").fillna(50)
    out["popularity"] = pop_series.clip(1, 99).astype(int)
    out["is_long_tail"] = out["popularity"] <= config.LONG_TAIL_POPULARITY_THRESHOLD

    year_series = pd.to_numeric(_pick(["year", "release_year"], 2020), errors="coerce").fillna(2020)
    out["year"] = year_series.clip(1950, 2026).astype(int)

    feature_bounds = {
        "valence": (0.0, 1.0, 0.5),
        "energy": (0.0, 1.0, 0.5),
        "danceability": (0.0, 1.0, 0.55),
        "tempo": (55.0, 185.0, 115.0),
        "acousticness": (0.0, 1.0, 0.35),
        "loudness": (-22.0, -2.0, -9.0),
        "instrumentalness": (0.0, 1.0, 0.1),
    }
    for feat, (lo, hi, default_f) in feature_bounds.items():
        series = pd.to_numeric(_pick([feat], default_f), errors="coerce").fillna(default_f)
        out[feat] = series.clip(lo, hi).astype(float)

    if "mood_label" in col_map:
        out["mood_label"] = df[col_map["mood_label"]].fillna("Calm").astype(str)
    else:
        out["mood_label"] = [
            _infer_mood_from_audio(v, e, ins)
            for v, e, ins in zip(out["valence"], out["energy"], out["instrumentalness"])
        ]

    # Ensure no duplicate song_ids
    if out["song_id"].duplicated().any():
        out["song_id"] = [f"S{i:04d}" for i in range(1, n + 1)]

    ordered_cols = [
        "song_id", "title", "artist", "genre", "subgenre", "language",
        "mood_label", "popularity", "is_long_tail", "year", *config.AUDIO_FEATURES,
    ]
    out = out[ordered_cols]

    output_songs_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_songs_csv, index=False)

    interactions_df = generate_seed_interactions(out, n_users=min(150, max(30, len(out) // 10)), seed=int(rng.integers(1, 10000)))
    output_interactions_csv.parent.mkdir(parents=True, exist_ok=True)
    interactions_df.to_csv(output_interactions_csv, index=False)
    return out, interactions_df


def generate_datasets(
    songs_csv: Path = config.SONGS_CSV,
    interactions_csv: Path = config.INTERACTIONS_CSV,
    n_songs: int = 2400,
    n_users: int = 150,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and persist songs_catalog.csv and seed_interactions.csv."""
    songs_csv = Path(songs_csv)
    interactions_csv = Path(interactions_csv)
    songs_csv.parent.mkdir(parents=True, exist_ok=True)
    interactions_csv.parent.mkdir(parents=True, exist_ok=True)

    songs_df = _generate_songs_catalog(n_songs=n_songs, seed=seed)
    interactions_df = generate_seed_interactions(songs_df, n_users=n_users, seed=seed)

    songs_df.to_csv(songs_csv, index=False)
    interactions_df.to_csv(interactions_csv, index=False)
    return songs_df, interactions_df


def ensure_datasets(
    songs_csv: Path = config.SONGS_CSV,
    interactions_csv: Path = config.INTERACTIONS_CSV,
) -> Tuple[Path, Path]:
    """Create catalog and seed interaction CSVs if either is missing."""
    songs_path = Path(songs_csv)
    inter_path = Path(interactions_csv)
    if not songs_path.exists() or not inter_path.exists():
        generate_datasets(songs_csv=songs_path, interactions_csv=inter_path)
    return songs_path, inter_path


if __name__ == "__main__":
    s_df, i_df = generate_datasets()
    print(f"Generated {len(s_df)} songs and {len(i_df)} interactions.")
