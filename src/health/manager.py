"""
ai/health_manager.py

Combines health predictions from multiple AI models.

Models:
    CNN-LSTM
    Isolation Forest
    Future models

Output:
    Unified hardware health status
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from health.health import HealthPrediction



@dataclass
class SystemHealth:
    """
    Final hardware health result.
    """

    health_score: float

    risk: str

    status: str

    prediction: str

    recommendation: str

    models: Dict[str, HealthPrediction]



class HealthManager:
    """
    Aggregates multiple AI health predictions.
    """

    def __init__(self):

        self.predictions = {}



    # --------------------------------------------------

    def add_prediction(
        self,
        name: str,
        prediction: HealthPrediction,
    ):
        """
        Add model result.

        Example:

            manager.add_prediction(
                "cnn_lstm",
                result
            )
        """

        self.predictions[name] = prediction



    # --------------------------------------------------

    def evaluate(self) -> SystemHealth:
        """
        Produce final health decision.
        """


        if not self.predictions:

            raise RuntimeError(
                "No health predictions available"
            )



        #
        # Average model scores
        #

        scores = [

            result.health_score

            for result in self.predictions.values()

        ]


        final_score = sum(scores) / len(scores)



        #
        # Worst risk wins
        #

        risks = [

            result.risk

            for result in self.predictions.values()

        ]


        if "high" in risks:

            risk = "high"


        elif "medium" in risks:

            risk = "medium"


        else:

            risk = "low"



        #
        # Status
        #

        if final_score >= 0.8:

            status = "HEALTHY"


        elif final_score >= 0.5:

            status = "WARNING"


        else:

            status = "CRITICAL"



        #
        # Combine messages
        #

        predictions = []

        recommendations = []


        for result in self.predictions.values():

            predictions.append(
                result.prediction
            )

            recommendations.append(
                result.recommendation
            )


        return SystemHealth(

            health_score=round(
                final_score,
                3
            ),

            risk=risk,

            status=status,

            prediction="; ".join(
                predictions
            ),

            recommendation="; ".join(
                recommendations
            ),

            models=self.predictions,

        )
