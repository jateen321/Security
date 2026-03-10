"""
Prediction utility for the Intrusion Detection System.

Loads the trained PyTorch model and preprocessing artifacts, then classifies
a sample network connection record.

Usage:
    python predict.py
"""

import os
import pickle

import numpy as np
import pandas as pd
import torch

from model import build_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

DEVICE = torch.device("cpu")

# ── NSL-KDD feature names (41 features, excluding label and difficulty) ──
FEATURE_NAMES = [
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
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# ── Example sample: a normal TCP HTTP connection ──
EXAMPLE_SAMPLE = {
    "duration": 0, "protocol_type": "tcp", "service": "http", "flag": "SF",
    "src_bytes": 181, "dst_bytes": 5450, "land": 0, "wrong_fragment": 0,
    "urgent": 0, "hot": 0, "num_failed_logins": 0, "logged_in": 1,
    "num_compromised": 0, "root_shell": 0, "su_attempted": 0, "num_root": 0,
    "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
    "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
    "count": 8, "srv_count": 8, "serror_rate": 0.0, "srv_serror_rate": 0.0,
    "rerror_rate": 0.0, "srv_rerror_rate": 0.0, "same_srv_rate": 1.0,
    "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0, "dst_host_count": 9,
    "dst_host_srv_count": 9, "dst_host_same_srv_rate": 1.0,
    "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.11,
    "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
    "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
    "dst_host_srv_rerror_rate": 0.0,
}


def load_artifacts():
    """Load the trained model and preprocessing artifacts."""
    checkpoint = torch.load(
        os.path.join(MODEL_DIR, "ids_model.pth"),
        map_location=DEVICE,
        weights_only=False,
    )
    model = build_model(checkpoint["input_dim"], checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
        label_encoder = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "rb") as f:
        feature_columns = pickle.load(f)

    return model, scaler, label_encoder, feature_columns


def predict_sample(sample_dict):
    """
    Predict the class of a single network connection sample.

    Parameters
    ----------
    sample_dict : dict — 41 feature values keyed by feature name

    Returns
    -------
    predicted_class : str — class label (Normal, DoS, Probe, R2L, U2R)
    confidence      : float — softmax probability of the predicted class
    all_proba       : dict — probabilities for all classes
    """
    model, scaler, label_encoder, feature_columns = load_artifacts()

    # Build a DataFrame from the sample
    df = pd.DataFrame([sample_dict])

    # One-hot encode categorical columns
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS)

    # Align with training feature columns
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    # Scale
    X = scaler.transform(df.values.astype(np.float32))

    # Predict
    X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        logits = model(X_tensor)
        proba = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(proba))
    predicted_class = label_encoder.inverse_transform([pred_idx])[0]
    confidence = float(proba[pred_idx])

    all_proba = {
        label_encoder.inverse_transform([i])[0]: float(proba[i])
        for i in range(len(proba))
    }

    return predicted_class, confidence, all_proba


def main():
    print("=" * 60)
    print("  Intrusion Detection System — Prediction (PyTorch)")
    print("=" * 60)
    print("\nSample input (normal TCP/HTTP connection):")
    for key, val in EXAMPLE_SAMPLE.items():
        print(f"  {key:>35s} : {val}")

    predicted_class, confidence, all_proba = predict_sample(EXAMPLE_SAMPLE)

    print(f"\n{'=' * 40}")
    print(f"  Predicted Class : {predicted_class}")
    print(f"  Confidence      : {confidence:.4f}  ({confidence * 100:.2f}%)")
    print(f"{'=' * 40}")
    print("\n  Class Probabilities:")
    for cls, prob in sorted(all_proba.items(), key=lambda x: -x[1]):
        bar = "#" * int(prob * 40)
        print(f"    {cls:>8s} : {prob:.4f}  {bar}")


if __name__ == "__main__":
    main()
