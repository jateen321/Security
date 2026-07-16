"""
Evaluate the trained Intrusion Detection System model on the NSL-KDD test set.

Produces detailed metrics including:
  - Per-class precision, recall, F1 table
  - Confusion matrix heatmap
  - Per-class precision/recall bar chart
  - ROC curves (one-vs-rest) per class
  - Precision-Recall curves per class

Usage:
    python evaluate.py

Outputs:
    - Classification report   → console
    - Confusion matrix         → results/confusion_matrix.png
    - Precision/Recall chart   → results/precision_recall.png
    - ROC curves               → results/roc_curves.png
    - PR curves                → results/pr_curves.png
"""

import os
import pickle

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

from preprocess import load_and_preprocess
from model import build_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
BATCH_SIZE = 256

DEVICE = torch.device("cpu")

# Colors for per-class curves
CLASS_COLORS = ["#E53935", "#1E88E5", "#43A047", "#FB8C00", "#8E24AA"]


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix         → {save_path}")


def plot_precision_recall_bars(y_true, y_pred, class_names, save_path):
    """Generate and save a grouped bar chart of per-class precision, recall, and F1."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0,
    )

    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    bars_p = ax.bar(x - width, precision, width, label="Precision", color="#2196F3")
    bars_r = ax.bar(x, recall, width, label="Recall", color="#FF9800")
    bars_f = ax.bar(x + width, f1, width, label="F1-Score", color="#4CAF50")

    for bars in [bars_p, bars_r, bars_f]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=9,
            )

    ax.set_xlabel("Attack Class", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Precision, Recall & F1-Score", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    for i, s in enumerate(support):
        ax.text(i, -0.07, f"n={s}", ha="center", va="top", fontsize=9, color="gray",
                transform=ax.get_xaxis_transform())

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Precision/recall chart   → {save_path}")


def plot_roc_curves(y_true, y_proba, class_names, save_path):
    """Plot one-vs-rest ROC curves for each class."""
    num_classes = len(class_names)
    y_true_bin = np.eye(num_classes)[y_true]

    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=CLASS_COLORS[i % len(CLASS_COLORS)],
                linewidth=2, label=f"{class_names[i]} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves (One-vs-Rest)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ROC curves               → {save_path}")


def plot_pr_curves(y_true, y_proba, class_names, save_path):
    """Plot Precision-Recall curves for each class."""
    num_classes = len(class_names)
    y_true_bin = np.eye(num_classes)[y_true]

    fig, ax = plt.subplots(figsize=(8, 6))

    for i in range(num_classes):
        prec, rec, _ = precision_recall_curve(y_true_bin[:, i], y_proba[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_proba[:, i])
        ax.plot(rec, prec, color=CLASS_COLORS[i % len(CLASS_COLORS)],
                linewidth=2, label=f"{class_names[i]} (AP = {ap:.3f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  PR curves                → {save_path}")


def main():
    print("=" * 60)
    print("  Intrusion Detection System — Evaluation (PyTorch)")
    print("=" * 60)

    # ── 1. Load model metadata ───────────────────────────────────────
    model_path = os.path.join(MODEL_DIR, "ids_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Trained model not found. Run `python train.py` first."
        )

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    # Checkpoints created before feature profiles used all 41 fields.
    feature_profile = checkpoint.get("feature_profile", "full")

    # ── 2. Load data using the model's training-time feature contract ─
    _, X_test, _, y_test = load_and_preprocess(
        feature_profile, persist_artifacts=False
    )
    y_true = np.argmax(y_test, axis=1)

    model = build_model(checkpoint["input_dim"], checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    # Load label encoder for class names
    le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
    with open(le_path, "rb") as f:
        label_encoder = pickle.load(f)
    class_names = list(label_encoder.classes_)

    # ── 3. Predict ───────────────────────────────────────────────────
    X_te = torch.tensor(X_test, dtype=torch.float32)
    y_te = torch.tensor(y_true, dtype=torch.long)
    test_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=BATCH_SIZE)

    all_preds = []
    all_proba = []
    with torch.no_grad():
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch)
            proba = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_proba.append(proba)

    y_pred = np.concatenate(all_preds)
    y_proba = np.concatenate(all_proba)

    # ── 4. Metrics ───────────────────────────────────────────────────
    accuracy = accuracy_score(y_true, y_pred)
    print(f"\nOverall Test Accuracy: {accuracy:.4f}  ({accuracy * 100:.2f}%)\n")
    print(f"Feature Profile: {feature_profile}\n")

    # Per-class precision, recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0,
    )

    print("Per-Class Metrics:")
    print("-" * 65)
    print(f"  {'Class':>8s}  {'Precision':>10s}  {'Recall':>10s}  {'F1-Score':>10s}  {'Support':>8s}")
    print("-" * 65)
    for i, cls in enumerate(class_names):
        print(f"  {cls:>8s}  {precision[i]:>10.4f}  {recall[i]:>10.4f}  {f1[i]:>10.4f}  {support[i]:>8d}")
    print("-" * 65)

    w_prec = np.average(precision, weights=support)
    w_rec = np.average(recall, weights=support)
    w_f1 = np.average(f1, weights=support)
    print(f"  {'W-Avg':>8s}  {w_prec:>10.4f}  {w_rec:>10.4f}  {w_f1:>10.4f}  {sum(support):>8d}")
    print()

    print("Full Classification Report:")
    print("-" * 60)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # ── 5. Visualizations ────────────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Saving visualizations:")

    plot_confusion_matrix(y_true, y_pred, class_names,
                          os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plot_precision_recall_bars(y_true, y_pred, class_names,
                               os.path.join(RESULTS_DIR, "precision_recall.png"))
    plot_roc_curves(y_true, y_proba, class_names,
                    os.path.join(RESULTS_DIR, "roc_curves.png"))
    plot_pr_curves(y_true, y_proba, class_names,
                   os.path.join(RESULTS_DIR, "pr_curves.png"))


if __name__ == "__main__":
    main()
