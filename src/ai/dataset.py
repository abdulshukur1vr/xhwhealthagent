"""
ai/dataset.py

PyTorch dataset for telemetry sequences.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset


class TelemetryDataset(Dataset):
    """
    Dataset for sequence-based telemetry.

    X shape:
        (samples, sequence_length, features)

    y shape:
        (samples,)
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ):

        self.X = torch.tensor(
            X,
            dtype=torch.float32,
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32,
        )

    # ---------------------------------------------

    def __len__(self):

        return len(self.X)

    # ---------------------------------------------

    def __getitem__(self, idx):

        return (
            self.X[idx],
            self.y[idx],
        )
