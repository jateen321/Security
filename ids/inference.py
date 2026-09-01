"""
Model loading and single-record classification.

This is the one place that knows how to turn a raw 41-feature connection
record into a prediction. `predict`, `simulate`, and the live dashboard all
route through it, so the demo, the scripted scenarios, and the evaluation
numbers cannot drift apart from one another.
"""

import os
import pickle

import numpy as np
import pandas as pd
import torch

from ids import paths
from ids.model import build_model

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

DEVICE = torch.device("cpu")


class Classifier:
    """A trained model plus the preprocessing artifacts it was fitted with."""

    def __init__(self, model, scaler, label_encoder, feature_columns):
        self.model = model
        self.scaler = scaler
        self.label_encoder = label_encoder
        self.feature_columns = feature_columns

    @property
    def class_names(self):
        """Class labels, in the encoder's own order."""
        return list(self.label_encoder.classes_)

    @classmethod
    def load(cls, model_dir=None):
        """
        Load the trained model and preprocessing artifacts from disk.

        Raises
        ------
        FileNotFoundError : with an actionable message when the artifacts
                            have not been produced yet
        """
        model_dir = model_dir or paths.MODEL_DIR

        try:
            checkpoint = torch.load(
                os.path.join(model_dir, "ids_model.pth"),
                map_location=DEVICE,
                weights_only=False,
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Trained model not found in {model_dir}/. "
                "Run `python -m ids.train` first."
            ) from exc

        model = build_model(checkpoint["input_dim"], checkpoint["num_classes"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()

        def _load_pickle(path):
            with open(path, "rb") as f:
                return pickle.load(f)

        return cls(
            model=model,
            scaler=_load_pickle(os.path.join(model_dir, "scaler.pkl")),
            label_encoder=_load_pickle(os.path.join(model_dir, "label_encoder.pkl")),
            feature_columns=_load_pickle(
                os.path.join(model_dir, "feature_columns.pkl")
            ),
        )

    def transform(self, features):
        """
        Turn one raw feature dict into the scaled model input.

        Categorical values unseen during training simply produce no matching
        one-hot column, which leaves that group all-zero — the same handling
        the training pipeline applies to unseen categories in the test set.
        """
        df = pd.get_dummies(pd.DataFrame([features]), columns=CATEGORICAL_COLS)

        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_columns]

        return self.scaler.transform(df.values.astype(np.float32))

    def predict(self, features):
        """
        Classify a single connection record.

        Parameters
        ----------
        features : dict — the 41 NSL-KDD features keyed by name

        Returns
        -------
        predicted_class : str
        confidence      : float — softmax probability of the winning class
        probabilities   : dict  — probability per class
        """
        X = torch.tensor(self.transform(features), dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            proba = torch.softmax(self.model(X), dim=1).cpu().numpy()[0]

        pred_idx = int(np.argmax(proba))
        names = self.class_names

        return (
            names[pred_idx],
            float(proba[pred_idx]),
            {names[i]: round(float(proba[i]), 4) for i in range(len(proba))},
        )
