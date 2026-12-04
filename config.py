"""Application and ML pipeline configuration for ScruTune."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SONGS_CSV = DATA_DIR / "songs_catalog.csv"
INTERACTIONS_CSV = DATA_DIR / "seed_interactions.csv"
DB_PATH = BASE_DIR / "instance" / "scrutune.db"
ARTIFACTS_DIR = BASE_DIR / "frontend" / "static" / "img"

# Feature columns
AUDIO_FEATURES = [
    "valence",
    "energy",
    "danceability",
    "tempo",
    "acousticness",
    "loudness",
    "instrumentalness",
]
TEXT_FIELDS = ["genre", "subgenre", "language", "artist", "mood_label"]

# Stage-1 & Stage-2 default hyperparameters
DEFAULT_CANDIDATE_POOL = 120
DEFAULT_TOP_K = 10
DEFAULT_LAMBDA_MMR = 0.65          # 1.0 = pure relevance, 0.0 = pure diversity
DEFAULT_CALIBRATION_WEIGHT = 0.35  # Strength of KL-divergence genre/language calibration
DEFAULT_POPULARITY_PENALTY = 0.25  # Popularity debiasing strength
DEFAULT_MOOD_WEIGHT = 0.30         # Influence of 2D Valence-Energy mood target
LONG_TAIL_POPULARITY_THRESHOLD = 45  # Tracks with popularity <= 45 are treated as long-tail
