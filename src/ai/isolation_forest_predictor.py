"""
ai/isolation_forest_predictor.py

Adapter between IsolationForestModel
and the common health prediction format.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class HealthPrediction:

    health_score: float

    risk: str

    failure_probability: float

    prediction: str

    recommendation: str

    metadata: Dict[str, Any]



class IsolationForestPredictor:
    """
    Predictor wrapper for Isolation Forest.

    Converts anomaly detection output
    into hardware health format.
    """


    def __init__(
        self,
        model,
    ):

        self.model = model



    def predict(
        self,
        features,
    ) -> HealthPrediction:


        result = self.model.predict(
            features
        )


        health_score = (
            result["health_score"]
        )


        risk = (
            result["risk"]
        )


        failure_probability = (
            self._failure_probability(
                health_score
            )
        )


        return HealthPrediction(

            health_score=health_score,

            risk=risk,

            failure_probability=
                round(
                    failure_probability,
                    4
                ),

            prediction=
                result["prediction"],

            recommendation=
                self._recommendation(
                    risk
                ),

            metadata={

                "model":
                    "IsolationForest",

                "anomaly_score":
                    result["anomaly_score"],
            },
        )



    def _failure_probability(
        self,
        health_score,
    ):

        return (
            1 -
            (health_score / 100)
        )



    def _recommendation(
        self,
        risk,
    ):

        actions = {

            "LOW":
                "Continue normal monitoring.",

            "MEDIUM":
                "Increase monitoring frequency.",

            "HIGH":
                "Schedule hardware inspection.",

            "CRITICAL":
                "Backup data and replace hardware.",
        }


        return actions.get(
            risk,
            "Continue monitoring.",
        )
