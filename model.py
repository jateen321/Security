"""
Neural network model definition for the Intrusion Detection System.

Improved architecture with Batch Normalization for better training stability
and deeper capacity to learn complex attack patterns.

Architecture:
    Input → Linear(256) + BatchNorm + ReLU + Dropout(0.3)
          → Linear(128) + BatchNorm + ReLU + Dropout(0.3)
          → Linear(64)  + BatchNorm + ReLU + Dropout(0.2)
          → Linear(32)  + ReLU
          → Linear(num_classes)
"""

import torch
import torch.nn as nn


class IntrusionDetector(nn.Module):
    """Fully-connected neural network for multi-class intrusion detection."""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def build_model(input_dim, num_classes):
    """
    Build the intrusion detection network.

    Parameters
    ----------
    input_dim   : int — number of input features
    num_classes : int — number of output classes

    Returns
    -------
    model : IntrusionDetector
    """
    return IntrusionDetector(input_dim, num_classes)


if __name__ == "__main__":
    # Quick sanity check
    # 109 = the live profile's transformed width (28 raw fields, with
    # protocol_type/service/flag one-hot expanded). See feature_schema.py.
    m = build_model(input_dim=109, num_classes=5)
    print(m)
    total_params = sum(p.numel() for p in m.parameters())
    print(f"\nTotal parameters: {total_params:,}")
