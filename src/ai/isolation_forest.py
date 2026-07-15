"""
ai/isolation_forest.py

Isolation Forest anomaly detection model.

Used for detecting unusual hardware telemetry patterns.

Pipeline:

Feature vectors
      |
      v
StandardScaler
      |
      v
IsolationForest
      |
      v
Anomaly prediction
"""


from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class IsolationForestModel:
    """
    Hardware telemetry anomaly detector.
    """


    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        """
        Parameters:

        contamination:
            Expected percentage of anomalies.

        n_estimators:
            Number of trees.

        random_state:
            Reproducible training.
        """

        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
        )

        self.scaler = StandardScaler()

        self.trained = False


    # --------------------------------------------------


    def train(
        self,
        feature_matrix: np.ndarray,
    ):
        """
        Train the anomaly model.

        Input:

            shape:
                (samples, features)

        Example:

            (1000, 15)
        """

        if len(feature_matrix) < 10:
            raise ValueError(
                "Need at least 10 samples for training"
            )


        scaled = self.scaler.fit_transform(
            feature_matrix
        )


        self.model.fit(
            scaled
        )


        self.trained = True



    # --------------------------------------------------


    def predict(
        self,
        feature_vector: np.ndarray,
    ) -> Dict:
        """
        Predict health state.

        Returns:

        {
            prediction:
                normal/anomaly,

            anomaly_score:
                float,

            health_score:
                0-100,

            risk:
                LOW/MEDIUM/HIGH
        }
        """

        if not self.trained:
            raise RuntimeError(
                "Model has not been trained"
            )


        scaled = self.scaler.transform(
            [
                feature_vector
            ]
        )


        prediction = self.model.predict(
            scaled
        )[0]


        anomaly_score = self.model.decision_function(
            scaled
        )[0]


        health_score = self._health_score(
            anomaly_score
        )


        if health_score >= 80:

            risk = "LOW"

        elif health_score >= 50:

            risk = "MEDIUM"

        else:

            risk = "HIGH"


        return {

            "prediction":
                (
                    "normal"
                    if prediction == 1
                    else "anomaly"
                ),

            "anomaly_score":
                float(anomaly_score),

            "health_score":
                health_score,

            "risk":
                risk,
        }



    # --------------------------------------------------

    @staticmethod
    def _health_score(
        anomaly_score: float,
    ) -> int:
        """
        Convert IsolationForest decision score
        into a 0-100 health score.

        IsolationForest:
            positive = normal
            negative = anomaly
        """

        if anomaly_score >= 0.15:
            return 95

        if anomaly_score >= 0:
            return 85

        if anomaly_score >= -0.1:
            return 65

        if anomaly_score >= -0.25:
            return 40

        return 20


    # --------------------------------------------------


    def save(
        self,
        path: str = "data/models/isolation_forest.pkl",
    ):
        """
        Save trained model.
        """

        if not self.trained:
            raise RuntimeError(
                "Cannot save untrained model"
            )


        target = Path(path)

        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )


        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
            },
            target,
        )



    # --------------------------------------------------


    def load(
        self,
        path: str = "data/models/isolation_forest.pkl",
    ):
        """
        Load trained model.
        """

        target = Path(path)


        if not target.exists():

            raise FileNotFoundError(
                f"Model not found: {target}"
            )


        data = joblib.load(
            target
        )


        self.model = data["model"]

        self.scaler = data["scaler"]

        self.trained = True
