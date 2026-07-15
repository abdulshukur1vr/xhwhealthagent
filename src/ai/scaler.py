"""
ai/scaler.py

Feature normalization for xhwhealthagent AI models.

Provides:

- Fit scaler on training data
- Transform features
- Inverse transform
- Save/load scaler

Uses sklearn StandardScaler internally.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler


class FeatureScaler:
    """
    Wrapper around StandardScaler.

    Keeps scaling logic independent from
    feature engineering and AI models.
    """

    def __init__(self):

        self.scaler = StandardScaler()

        self.fitted = False


    # -------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
    ):
        """
        Learn feature statistics.

        X:

        (
            samples,
            features
        )
        """

        self.scaler.fit(X)

        self.fitted = True

        return self


    # -------------------------------------------------

    def transform(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Normalize features.
        """

        if not self.fitted:

            raise RuntimeError(
                "Scaler has not been fitted."
            )


        return self.scaler.transform(X)


    # -------------------------------------------------

    def fit_transform(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Fit and transform.
        """

        self.fit(X)

        return self.transform(X)


    # -------------------------------------------------

    def inverse_transform(
        self,
        X: np.ndarray,
    ) -> np.ndarray:
        """
        Convert normalized values
        back to original scale.
        """

        if not self.fitted:

            raise RuntimeError(
                "Scaler has not been fitted."
            )


        return self.scaler.inverse_transform(X)


    # -------------------------------------------------

    def save(
        self,
        path: str,
    ):
        """
        Save scaler for inference.
        """

        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )


        joblib.dump(
            self.scaler,
            path,
        )


    # -------------------------------------------------

    def load(
        self,
        path: str,
    ):
        """
        Load existing scaler.
        """

        self.scaler = joblib.load(
            path
        )

        self.fitted = True


    # -------------------------------------------------

    def feature_statistics(self):
        """
        Return learned statistics.

        Useful for debugging.
        """

        if not self.fitted:

            return {}

        return {

            "mean":
                self.scaler.mean_.tolist(),

            "variance":
                self.scaler.var_.tolist(),

            "features":
                len(
                    self.scaler.mean_
                ),
        }
