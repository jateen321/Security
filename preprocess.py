"""
Data preprocessing pipeline for the NSL-KDD dataset.

Handles:
  - Loading raw CSVs with proper column headers
  - Mapping 23 fine-grained attack labels to 5 classes
  - Selecting a 28-field live or 41-field offline feature profile
  - One-hot encoding categorical features
  - Standard scaling numerical features
  - Label encoding and one-hot encoding targets
  - Persisting preprocessing artifacts (scaler, encoders) for inference
"""

import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from feature_schema import (
    DEFAULT_FEATURE_PROFILE,
    FEATURE_PROFILES,
    get_profile_features,
)

# ── Column names for the NSL-KDD dataset (41 features + label + difficulty) ──
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty",
]

# ── Mapping of individual attack types to their category ──
ATTACK_MAP = {
    "normal": "Normal",
    # DoS attacks
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "mailbomb": "DoS", "worm": "DoS",
    # Probe attacks
    "satan": "Probe", "ipsweep": "Probe", "nmap": "Probe",
    "portsweep": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L attacks
    "guess_passwd": "R2L", "ftp_write": "R2L", "imap": "R2L",
    "phf": "R2L", "multihop": "R2L", "warezmaster": "R2L",
    "warezclient": "R2L", "spy": "R2L", "xlock": "R2L", "xsnoop": "R2L",
    "snmpguess": "R2L", "snmpgetattack": "R2L", "httptunnel": "R2L",
    "sendmail": "R2L", "named": "R2L",
    # U2R attacks
    "buffer_overflow": "U2R", "loadmodule": "U2R", "rootkit": "U2R",
    "perl": "U2R", "sqlattack": "U2R", "xterm": "U2R", "ps": "U2R",
    "httptunnel": "R2L",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "saved_model")

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def _load_raw(filepath):
    """Load a raw NSL-KDD text file into a DataFrame."""
    df = pd.read_csv(filepath, header=None, names=COLUMN_NAMES)
    return df


def _map_labels(df):
    """Map fine-grained attack labels to 5 high-level classes."""
    df["label"] = df["label"].str.strip().str.lower()
    df["label"] = df["label"].map(ATTACK_MAP).fillna("Unknown")
    # Drop any rows with unknown labels
    df = df[df["label"] != "Unknown"].copy()
    return df


def load_and_preprocess(feature_profile=DEFAULT_FEATURE_PROFILE, persist_artifacts=True):
    """
    Full preprocessing pipeline using the requested feature profile.

    Returns
    -------
    X_train : np.ndarray  — scaled feature matrix for training
    X_test  : np.ndarray  — scaled feature matrix for testing
    y_train : np.ndarray  — one-hot encoded labels for training
    y_test  : np.ndarray  — one-hot encoded labels for testing
    """
    selected_features = get_profile_features(feature_profile)

    # ── 1. Load raw data ─────────────────────────────────────────────
    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path = os.path.join(DATA_DIR, "KDDTest+.txt")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            "Dataset not found. Run `python download_dataset.py` first."
        )

    df_train = _load_raw(train_path)
    df_test = _load_raw(test_path)

    # ── 2. Map labels ────────────────────────────────────────────────
    df_train = _map_labels(df_train)
    df_test = _map_labels(df_test)

    # Drop the difficulty column (not a network feature)
    df_train.drop("difficulty", axis=1, inplace=True)
    df_test.drop("difficulty", axis=1, inplace=True)

    # ── 3. Separate features and target ──────────────────────────────
    y_train_raw = df_train["label"]
    y_test_raw = df_test["label"]
    df_train.drop("label", axis=1, inplace=True)
    df_test.drop("label", axis=1, inplace=True)

    # Live sensors cannot reliably observe NSL-KDD session/content fields.
    # Select the raw feature profile before one-hot encoding so training and
    # production inference have the same information contract.
    df_train = df_train[list(selected_features)]
    df_test = df_test[list(selected_features)]

    # ── 4. One-hot encode categorical features ───────────────────────
    df_train = pd.get_dummies(df_train, columns=CATEGORICAL_COLS)
    df_test = pd.get_dummies(df_test, columns=CATEGORICAL_COLS)

    # Align columns between train and test (some categories may differ)
    df_train, df_test = df_train.align(df_test, join="left", axis=1, fill_value=0)

    # ── 5. Scale numerical features ──────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train.values.astype(np.float32))
    X_test = scaler.transform(df_test.values.astype(np.float32))

    # ── 6. Encode labels ─────────────────────────────────────────────
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train_raw)
    y_test_enc = label_encoder.transform(y_test_raw)

    num_classes = len(label_encoder.classes_)

    # One-hot encode labels
    y_train = np.eye(num_classes)[y_train_enc]
    y_test = np.eye(num_classes)[y_test_enc]

    # ── 7. Persist artifacts for inference ───────────────────────────
    if persist_artifacts:
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        with open(os.path.join(ARTIFACTS_DIR, "scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)
        with open(os.path.join(ARTIFACTS_DIR, "label_encoder.pkl"), "wb") as f:
            pickle.dump(label_encoder, f)
        with open(os.path.join(ARTIFACTS_DIR, "feature_columns.pkl"), "wb") as f:
            pickle.dump(list(df_train.columns), f)
        with open(os.path.join(ARTIFACTS_DIR, "feature_profile.json"), "w") as f:
            json.dump({
                "profile": feature_profile,
                "raw_features": list(selected_features),
                "transformed_feature_count": len(df_train.columns),
            }, f, indent=2)

    print(f"Preprocessing complete.")
    print(f"  Training samples : {X_train.shape[0]}")
    print(f"  Test samples     : {X_test.shape[0]}")
    print(f"  Feature profile  : {feature_profile}")
    print(f"  Raw features     : {len(selected_features)}")
    print(f"  Feature dimension: {X_train.shape[1]}")
    print(f"  Classes          : {list(label_encoder.classes_)}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess the NSL-KDD dataset.")
    parser.add_argument(
        "--feature-profile",
        choices=sorted(FEATURE_PROFILES),
        default=DEFAULT_FEATURE_PROFILE,
        help="live excludes content fields unavailable to runtime sensors",
    )
    args = parser.parse_args()
    X_train, X_test, y_train, y_test = load_and_preprocess(args.feature_profile)
    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_test  shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test  shape: {y_test.shape}")
