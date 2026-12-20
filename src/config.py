"""Общие пути и параметры эксперимента."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
METADATA_DIR = DATA_DIR / "fma_metadata"
AUDIO_DIR = DATA_DIR / "fma_large"
MEL_DIR = DATA_DIR / "spectrograms"
OUTDIR = ROOT_DIR / "outputs"

TRACKS_CSV = METADATA_DIR / "tracks.csv"
FEATURES_CSV = METADATA_DIR / "features.csv"
GENRES_CSV = METADATA_DIR / "genres.csv"
SPLIT_JSON = OUTDIR / "artist_split.json"

RANDOM_SEED = 31

TARGET_GENRE_NAMES = [
    "Jazz",
    "Classical",
    "Hip-Hop",
    "Metal",
    "Country",
    "Dubstep",
]

TEST_PER_GENRE = 200
VALID_PER_GENRE = 100

CANDIDATE_STATISTICS = {
    "mean",
    "median",
    "std",
    "max",
}
