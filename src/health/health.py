"""
ai/health.py

Common health prediction result model.

All AI models should return this structure:

CNN-LSTM
Isolation Forest
Future models

        |
        v

HealthPrediction
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict



@dataclass
class HealthPrediction:
    """
    Standard hardware health prediction result.
    """

    health_score: float

    risk: str

    failure_probability: float

    prediction: str

    recommendation: str

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )


    # -------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert result to JSON-friendly format.
        """

        return {

            "health_score":
                self.health_score,

            "risk":
                self.risk,

            "failure_probability":
                self.failure_probability,

            "prediction":
                self.prediction,

            "recommendation":
                self.recommendation,

            "metadata":
                self.metadata,
        }
