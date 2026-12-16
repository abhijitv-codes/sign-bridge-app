"""Project configuration for the ASL Sign Language & Gesture Translator."""

import os
import json
import shutil
import sys
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
IS_FROZEN = bool(getattr(sys, "frozen", False))
# Increment when a packaged training-data change must replace stale app-data models.
MODEL_DATA_VERSION = 3  # Adds left/right support and removes Stop, Yes, and Please.

if IS_FROZEN:
    if os.name == "nt":
        user_data_root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        user_data_root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    USER_DATA_DIR = user_data_root / "SignBridgeAI"
    MODEL_DIR = USER_DATA_DIR / "trained_model"
    DATASET_DIR = USER_DATA_DIR / "dataset"
else:
    USER_DATA_DIR = BASE_DIR
    MODEL_DIR = BASE_DIR / "trained_model"
    DATASET_DIR = BASE_DIR / "dataset"

if IS_FROZEN:
    # Keep mutable files outside the installed app directory. Refresh the
    # bundled model/data when its data version is newer than the cached
    # version, while leaving user-collected webcam samples untouched.
    def _model_data_version(metrics_path: Path):
        try:
            with metrics_path.open("r", encoding="utf-8") as metrics_file:
                version = json.load(metrics_file).get("model_data_version", 0)
            return int(version)
        except (OSError, ValueError, TypeError):
            return 0

    bundled_model_version = _model_data_version(BASE_DIR / "trained_model" / "metrics.json")
    cached_model_version = _model_data_version(MODEL_DIR / "metrics.json")
    bundled_model_is_newer = bundled_model_version > cached_model_version

    for source_dir, target_dir, filenames in (
        (BASE_DIR / "trained_model", MODEL_DIR, (
            "gesture_cnn_model.keras",
            "gesture_cnn_model.h5",
            "hand_landmarker.task",
            "classes.json",
            "labels.pickle",
            "metrics.json",
        )),
        (BASE_DIR / "dataset", DATASET_DIR, (
            "data.pickle",
            "asl_hg_landmarks.pickle",
        )),
    ):
        target_dir.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            source_path = source_dir / filename
            target_path = target_dir / filename
            if source_path.is_file() and (not target_path.exists() or bundled_model_is_newer):
                shutil.copy2(source_path, target_path)

DATA_PICKLE_PATH = DATASET_DIR / "data.pickle"
ASL_HG_DIR = DATASET_DIR / "asl_hg"
ASL_HG_LANDMARKS_PATH = DATASET_DIR / "asl_hg_landmarks.pickle"
KAGGLE_DATASET_DIR = DATASET_DIR / "kaggle"
KAGGLE_LANDMARKS_PATH = DATASET_DIR / "kaggle_landmarks.pickle"
WEBCAM_DATA_PICKLE_PATH = DATASET_DIR / "webcam_data.pickle"

# Model File Paths
KERAS_MODEL_PATH = MODEL_DIR / "gesture_cnn_model.keras"
H5_MODEL_PATH = MODEL_DIR / "gesture_cnn_model.h5"
LABELS_PATH = MODEL_DIR / "labels.pickle"
CLASSES_PATH = MODEL_DIR / "classes.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
HAND_LANDMARKER_PATH = MODEL_DIR / "hand_landmarker.task"

# MediaPipe Configuration
MEDIAPIPE_MAX_HANDS = 1
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.70
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.50

# Input Dimensions
NUM_LANDMARKS = 21
COORDINATES_PER_LANDMARK = 3  # (x, y, z)
TOTAL_FEATURES = NUM_LANDMARKS * COORDINATES_PER_LANDMARK  # 63 features
IMAGE_PREPROCESS_SIZE = (224, 224)

# Real-time Prediction Settings
CONFIDENCE_THRESHOLD = 0.70      # Threshold for stable prediction
PREDICTION_BUFFER_SIZE = 6       # Rolling window for majority voting smoothing
COOLDOWN_SECONDS = 0.9           # Seconds before accepting repeated gesture

# Complete 26 ASL Alphabets (A-Z)
ASL_ALPHABETS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z"
]

# Complete 10 ASL Counting Numbers (0-9)
ASL_NUMBERS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

# Supported conversational gestures and phrases.
ASL_PHRASES = [
    "Thank You", "Bye", "Wow", "Hello", "No", "I Love You", "Help"
]

# Common aliases / alternate spellings
GESTURE_ALIASES = {
    "thanku": "Thank You",
    "thank_you": "Thank You",
    "thanks": "Thank You",
    "goodbye": "Bye",
    "bye_bye": "Bye",
    "ily": "I Love You",
    "hi": "Hello",
}

# Full Default Class List (43 classes)
DEFAULT_GESTURE_CLASSES = sorted(list(set(ASL_ALPHABETS + ASL_NUMBERS + ASL_PHRASES)))

# Helper to categorize a gesture
def get_gesture_category(gesture_name: str) -> str:
    canonical = GESTURE_ALIASES.get(gesture_name.lower().strip(), gesture_name)
    if canonical in ASL_ALPHABETS:
        return "Alphabet"
    elif canonical in ASL_NUMBERS:
        return "Number"
    elif canonical in ASL_PHRASES:
        return "Phrase"
    return "Other"

# Flask App Configuration
FLASK_HOST = "127.0.0.1"
FLASK_PORT = 5000
FLASK_DEBUG = False
SECRET_KEY = os.environ.get("SECRET_KEY", os.urandom(32).hex())
