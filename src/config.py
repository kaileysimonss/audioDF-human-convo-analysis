"""Shared paths and study constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLIPS_DIR = ROOT / "data" / "clips"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

CLIPS_CSV = PROCESSED_DIR / "clips.csv"
FEATURES_CSV = PROCESSED_DIR / "features.csv"
SCORES_CSV = PROCESSED_DIR / "scores.csv"

RANDOM_SEED = 2027
SAMPLE_RATE = 16000
CLIP_SAMPLES = 64600  # AASIST's input length, so clips need no padding
CLIP_SECONDS = CLIP_SAMPLES / SAMPLE_RATE  # 4.0375
MAX_CLIPS_PER_SPEAKER = 20
MIN_PAUSE_SECONDS = 0.2
CONFIDENCE_LEVEL = 0.95

# Statistics (src/stats.py)
N_RESAMPLES = 10000
SEED = 0  # bootstrap and sign-flip resampling
ALPHA = 0.05
MIN_CLIPS = 5
MIN_PER_FILLER_GROUP = 3
