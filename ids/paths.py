"""
Filesystem layout, resolved once so every module agrees on it.

Paths are derived from the package location rather than the working
directory, so the entry points behave the same wherever they are run from.
"""

import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(PACKAGE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
STATIC_DIR = os.path.join(BASE_DIR, "static")

TRAIN_FILE = os.path.join(DATA_DIR, "KDDTrain+.txt")
TEST_FILE = os.path.join(DATA_DIR, "KDDTest+.txt")
MODEL_FILE = os.path.join(MODEL_DIR, "ids_model.pth")
SCALER_FILE = os.path.join(MODEL_DIR, "scaler.pkl")
LABEL_ENCODER_FILE = os.path.join(MODEL_DIR, "label_encoder.pkl")
FEATURE_COLUMNS_FILE = os.path.join(MODEL_DIR, "feature_columns.pkl")


def ensure_dir(path):
    """Create a directory if it does not exist, and return it."""
    os.makedirs(path, exist_ok=True)
    return path
