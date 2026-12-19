"""Shared settings for the emotion detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "outputs"

BASE_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
SPLITS = ("train", "dev", "test")

CLASSES = ["happy", "sad", "angry", "neutral"]
RANDOM_SEED = 42

# Mapping from the 27 GoEmotions labels (+ neutral) to the four project classes.
# Labels that are not listed (confusion, curiosity, desire, embarrassment, fear,
# nervousness, realization, surprise, approval, caring) are treated as "unmapped".
LABEL_MAP = {
    "joy": "happy", "amusement": "happy", "gratitude": "happy", "love": "happy",
    "admiration": "happy", "excitement": "happy", "optimism": "happy",
    "pride": "happy", "relief": "happy",
    "sadness": "sad", "grief": "sad", "disappointment": "sad", "remorse": "sad",
    "anger": "angry", "annoyance": "angry", "disapproval": "angry", "disgust": "angry",
    "neutral": "neutral",
}

CUSTOM_TEST_FILE = DATA_DIR / "custom_test_set.csv"
BEST_MODEL_FILE = MODEL_DIR / "best_model.joblib"
RESULTS_FILE = MODEL_DIR / "results.json"
