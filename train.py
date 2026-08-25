"""
Train the Intrusion Detection System neural network on the NSL-KDD dataset.

Improvements over baseline:
  - Live profile excludes 13 unobservable NSL-KDD content/session fields
  - SMOTE oversampling for minority classes (R2L, U2R). --class-balance
    selects the strategy; SMOTE is the default because it measured the lowest
    false-positive rate on real benign traffic, not by convention. The loss-
    weighting alternatives are kept selectable so findings.md §9 stays
    reproducible.
  - Cosine Annealing LR scheduler
  - Early stopping on unweighted validation loss, so runs using different
    balance strategies stop on a comparable criterion

Usage:
    python train.py --feature-profile live
    python train.py --feature-profile live --class-balance sqrt

Outputs:
    - Saved model  → saved_model/ids_model.pth
    - Training plot → results/training_history.png
"""

import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocess import load_and_preprocess
from model import build_model
from feature_schema import DEFAULT_FEATURE_PROFILE, FEATURE_PROFILES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ── Hyperparameters ──────────────────────────────────────────────────
EPOCHS = 80
BATCH_SIZE = 128
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 0.001
EARLY_STOP_PATIENCE = 12
SEED = 42

# Use GPU if available, otherwise MPS (Apple Silicon), otherwise CPU
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


def set_seed(seed):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(class_counts, scheme):
    """
    Per-class loss weights, normalised so the mean weight is 1.0 (which keeps
    the loss on the same scale as an unweighted run, so the learning rate stays
    comparable between schemes).

    scheme:
      "smote"   — no weighting; SMOTE has already equalised the classes.
      "none"    — no weighting; the majority classes dominate the gradient.
      "sqrt"    — 1/sqrt(n). Same ordering as inverse frequency but compressed:
                  a 1315:1 count ratio becomes sqrt(1315) ~ 36:1.
      "inverse" — 1/n. Equalises total gradient mass per class, the same
                  balance target SMOTE resampling reaches.
    """
    if scheme in ("none", "smote"):
        return None
    counts = np.maximum(class_counts, 1.0)
    weights = 1.0 / (np.sqrt(counts) if scheme == "sqrt" else counts)
    return weights / weights.sum() * len(counts)


def plot_history(history, save_path):
    """Save training / validation accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history["train_loss"]) + 1)

    # Accuracy
    axes[0].plot(epochs_range, history["train_acc"], label="Train Accuracy", linewidth=2)
    axes[0].plot(epochs_range, history["val_acc"], label="Val Accuracy", linewidth=2)
    axes[0].set_title("Model Accuracy", fontsize=14, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(epochs_range, history["train_loss"], label="Train Loss", linewidth=2)
    axes[1].plot(epochs_range, history["val_loss"], label="Val Loss", linewidth=2)
    axes[1].set_title("Model Loss", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Mark early stop point if applicable
    if len(history["train_loss"]) < EPOCHS:
        stop_epoch = len(history["train_loss"])
        for ax in axes:
            ax.axvline(x=stop_epoch, color="red", linestyle="--", alpha=0.5,
                       label=f"Early stop (epoch {stop_epoch})")
            ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history plot saved to {save_path}")


def train_one_epoch(model, loader, criterion, optimizer):
    """Run one training epoch. Returns average loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

    return total_loss / total, correct / total


def validate(model, loader, criterion):
    """Run validation. Returns average loss and accuracy."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            total_loss += loss.item() * X_batch.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

    return total_loss / total, correct / total


def main(feature_profile=DEFAULT_FEATURE_PROFILE, class_balance="smote"):
    set_seed(SEED)

    # ── 1. Preprocess ────────────────────────────────────────────────
    print("=" * 60)
    print("  Intrusion Detection System — Training (PyTorch)")
    print("=" * 60)
    print(f"  Device: {DEVICE}")
    X_train, X_test, y_train, y_test = load_and_preprocess(feature_profile)

    # y_train / y_test are one-hot → convert to class indices for CrossEntropyLoss
    y_train_idx = np.argmax(y_train, axis=1)
    y_test_idx = np.argmax(y_test, axis=1)

    # ── 2. Create train / validation split ───────────────────────────
    n_total = len(X_train)
    n_val = int(n_total * VALIDATION_SPLIT)
    indices = np.random.permutation(n_total)

    val_idx = indices[:n_val]
    train_idx = indices[n_val:]

    X_tr_np = X_train[train_idx]
    y_tr_np = y_train_idx[train_idx]
    X_val_np = X_train[val_idx]
    y_val_np = y_train_idx[val_idx]

    # ── 3. Correct the class imbalance ───────────────────────────────
    # Exactly one strategy applies, never two. The original code ran SMOTE and
    # inverse-frequency weighting together; because the weights were computed
    # after SMOTE had already equalised the classes, every weight came out 1.0
    # and the weighting silently did nothing for the whole life of the project.
    # One flag, mutually exclusive values, so that cannot recur.
    print(f"\nClass balance strategy: {class_balance}")
    print("  Before:", {c: int(np.sum(y_tr_np == c)) for c in range(y_train.shape[1])})

    if class_balance == "smote":
        # Chosen as the default on measured grounds, not by convention: it has
        # the lowest false-positive rate on real benign traffic at every noise
        # level tested, at no macro-F1 cost. See findings.md section 9.
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=SEED, k_neighbors=3)
        X_tr_np, y_tr_np = smote.fit_resample(X_tr_np, y_tr_np)
        print("  After: ", {c: int(np.sum(y_tr_np == c)) for c in range(y_train.shape[1])})

    # Convert to tensors
    X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
    y_tr = torch.tensor(y_tr_np, dtype=torch.long)
    X_val = torch.tensor(X_val_np, dtype=torch.float32)
    y_val = torch.tensor(y_val_np, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE)

    # ── 4. Build model ───────────────────────────────────────────────
    input_dim = X_train.shape[1]
    num_classes = y_train.shape[1]

    model = build_model(input_dim, num_classes).to(DEVICE)
    print(f"\n{model}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")

    # ── Loss criterion ───────────────────────────────────────────────
    # Weighting applies only to the weighting strategies. Under "smote" the
    # classes are already equal, so weights would all be 1.0 — that is the
    # no-op the original code shipped, and it stays impossible here.
    class_counts = np.bincount(y_tr_np, minlength=num_classes).astype(np.float32)
    class_weights = compute_class_weights(class_counts, class_balance)

    if class_weights is None:
        criterion = nn.CrossEntropyLoss()
    else:
        w_t = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
        ratio = class_weights.max() / class_weights.min()
        print(f"Class weights ({class_balance}, mean-normalised, "
              f"max:min {ratio:.0f}:1):")
        for i, (w, n) in enumerate(zip(class_weights, class_counts)):
            print(f"  Class {i}: {int(n):6d} samples -> weight {w:8.4f}")
        print()
        criterion = nn.CrossEntropyLoss(weight=w_t)

    # Validation always uses an UNWEIGHTED criterion, whatever the training
    # scheme. Early stopping must measure the same quantity in every run, or
    # runs stop at different epochs for reasons unrelated to what is being
    # compared — which is exactly what confounded the first weighted run
    # (stopped at epoch 24 vs 45 for SMOTE). See findings.md section 9.
    val_criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    # ── 5. Train with early stopping ─────────────────────────────────
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    print(f"Training for up to {EPOCHS} epochs (early stop patience: {EARLY_STOP_PATIENCE}) ...")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = validate(model, val_loader, val_criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch:3d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # Early stopping check
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # deepcopy, not .copy(): state_dict() returns the model's LIVE
            # tensors, and optimizer.step() mutates them in place. A shallow
            # dict copy therefore tracks the model instead of snapshotting it,
            # and the "restore" below silently becomes a no-op. Measured: the
            # published checkpoint holds epoch-45 weights, 12 epochs past the
            # best-val-loss epoch it claims to have restored. See findings 11.
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {EARLY_STOP_PATIENCE} epochs)")
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
        print("  Restored best model weights.")

    # ── 6. Save model ────────────────────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "ids_model.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": input_dim,
        "num_classes": num_classes,
        "feature_profile": feature_profile,
        "class_balance": class_balance,
    }, model_path)
    print(f"\nModel saved to {model_path}")

    # ── 7. Plot training history ─────────────────────────────────────
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plot_path = os.path.join(RESULTS_DIR, "training_history.png")
    plot_history(history, plot_path)

    # ── 8. Quick test-set evaluation ─────────────────────────────────
    X_te = torch.tensor(X_test, dtype=torch.float32)
    y_te = torch.tensor(y_test_idx, dtype=torch.long)
    test_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=BATCH_SIZE)

    test_loss, test_acc = validate(model, test_loader, val_criterion)
    print(f"\nTest Loss    : {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the NSL-KDD IDS model.")
    parser.add_argument(
        "--feature-profile",
        choices=sorted(FEATURE_PROFILES),
        default=DEFAULT_FEATURE_PROFILE,
        help="live excludes content fields unavailable to runtime sensors",
    )
    parser.add_argument(
        "--class-balance",
        choices=["smote", "inverse", "sqrt", "none"],
        default="smote",
        help="how to correct class imbalance. smote resamples (default, "
             "lowest false-positive rate); inverse/sqrt weight the loss "
             "instead; none leaves it uncorrected. See findings.md section 9",
    )
    args = parser.parse_args()
    main(args.feature_profile, args.class_balance)
