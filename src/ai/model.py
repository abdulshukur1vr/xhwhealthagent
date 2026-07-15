"""
ai/model.py

Abstract base class for all AI models.

Every model in xhwhealthagent must inherit from AIModel.

Examples:

CNN-LSTM

Isolation Forest

Autoencoder

Random Forest

Transformer

This guarantees a common API for training, prediction,
saving, and loading.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

import numpy as np


class AIModel(ABC):
    """
    Abstract interface for machine learning models.
    """

    def __init__(self, name: str):

        self.name = name

        self.is_trained = False

    # -----------------------------------------------------

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Train the model.

        Returns:

            Training statistics
        """
        ...

    # -----------------------------------------------------

    @abstractmethod
    def predict(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Predict health score or class.
        """
        ...

    # -----------------------------------------------------

    @abstractmethod
    def predict_proba(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Predict probabilities.

        Optional for some models.
        """
        ...

    # -----------------------------------------------------

    @abstractmethod
    def save(
        self,
        path: str | Path,
    ):
        """
        Save trained model.
        """
        ...

    # -----------------------------------------------------

    @classmethod
    @abstractmethod
    def load(
        cls,
        path: str | Path,
    ):
        """
        Load trained model.
        """
        ...

    # -----------------------------------------------------

    @property
    def trained(self):

        return self.is_trained

    # -----------------------------------------------------

    def __repr__(self):

        return (
            f"{self.__class__.__name__}"
            f"(trained={self.is_trained})"
        )
