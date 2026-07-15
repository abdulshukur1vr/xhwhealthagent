"""
ai/predictor.py

Hardware health prediction engine.

Responsibilities:

- Load trained AI models
- Run inference
- Convert model output into health scores
- Classify risk
- Generate recommendations
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


# ---------------------------------------------------------
# Prediction Result
# ---------------------------------------------------------

@dataclass
class HealthPrediction:
    """
    Standard AI output object.

    Consumed by:

        Alerts
        Dashboard
        API
    """

    health_score: float

    risk: str

    failure_probability: float

    prediction: str

    recommendation: str

    metadata: Dict[str, Any]


# ---------------------------------------------------------
# Predictor
# ---------------------------------------------------------

class Predictor:
    """
    Runs hardware health predictions.
    """

    def __init__(
        self,
        model,
        threshold_medium: float = 0.40,
        threshold_high: float = 0.70,
        threshold_critical: float = 0.90,
    ):

        self.model = model

        self.threshold_medium = threshold_medium

        self.threshold_high = threshold_high

        self.threshold_critical = threshold_critical


    # -----------------------------------------------------

    def load(
        self,
        path: str,
    ):
        """
        Load model weights.
        """

        checkpoint = torch.load(
            Path(path),
            map_location="cpu",
        )

        self.model.load_state_dict(
            checkpoint["model"]
        )

        self.model.eval()


    # -----------------------------------------------------

    def predict(
        self,
        features: np.ndarray,
    ) -> HealthPrediction:
        """
        Generate hardware health prediction.

        Input:

            numpy array

            Shape:
            (sequence_length, features)

        """

        self.model.eval()

        tensor = torch.tensor(
            features,
            dtype=torch.float32,
        )


        # Add batch dimension

        if len(tensor.shape) == 2:

            tensor = tensor.unsqueeze(0)


        with torch.no_grad():

            output = self.model(
                tensor
            )


        probability = float(
            output.item()
        )


        return self._build_result(
            probability
        )


    # -----------------------------------------------------

    def _build_result(
        self,
        probability: float,
    ) -> HealthPrediction:
        """
        Convert model output into
        human-readable health information.
        """


        # Model output represents
        # probability of hardware failure

        failure_probability = probability


        health_score = (
            100 *
            (1 - failure_probability)
        )


        risk = self._risk_level(
            failure_probability
        )


        prediction = self._prediction_text(
            risk
        )


        recommendation = (
            self._recommendation(
                risk
            )
        )


        return HealthPrediction(

            health_score=round(
                health_score,
                2,
            ),

            risk=risk,

            failure_probability=round(
                failure_probability,
                4,
            ),

            prediction=prediction,

            recommendation=recommendation,

            metadata={
                "model":
                    self.model.__class__.__name__
            },
        )


    # -----------------------------------------------------

    def _risk_level(
        self,
        probability: float,
    ) -> str:


        if probability >= self.threshold_critical:

            return "critical"


        if probability >= self.threshold_high:

            return "high"


        if probability >= self.threshold_medium:

            return "medium"


        return "low"


    # -----------------------------------------------------

    def _prediction_text(
        self,
        risk: str,
    ) -> str:


        messages = {

            "low":
                "Hardware operating normally.",

            "medium":
                "Early hardware degradation indicators detected.",

            "high":
                "Hardware failure probability increasing.",

            "critical":
                "Hardware failure imminent.",
        }


        return messages[risk]


    # -----------------------------------------------------

    def _recommendation(
        self,
        risk: str,
    ) -> str:


        actions = {

            "low":
                "Continue normal monitoring.",

            "medium":
                "Increase monitoring frequency and collect diagnostics.",

            "high":
                "Schedule hardware inspection and prepare replacement.",

            "critical":
                "Backup data immediately and replace affected hardware.",
        }


        return actions[risk]
