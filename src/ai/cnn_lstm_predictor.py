"""
ai/cnn_lstm_predictor.py

Adapter between CNN-LSTM model and
the common HealthPrediction interface.
"""

from __future__ import annotations

import numpy as np

from health.health import HealthPrediction



class CNNLSTMPredictor:
    """
    Converts CNN-LSTM output into a
    hardware health prediction.
    """


    def __init__(
        self,
        model,
    ):

        self.model = model



    # -------------------------------------------------

    def predict(
        self,
        features,
    ) -> HealthPrediction:
        """
        Run CNN-LSTM inference.

        Input:

            numpy array

            Shape:

            (window, features)

            or

            (batch, window, features)

        Output:

            HealthPrediction
        """


        prediction = self.model.predict(
            features
        )


        #
        # CNN-LSTM returns:
        #
        # [[0.98]]
        #

        health_score = float(
            np.asarray(
                prediction
            ).flatten()[0]
        )


        #
        # Clamp safety
        #

        health_score = max(
            0.0,
            min(
                health_score,
                1.0,
            ),
        )


        failure_probability = (
            1.0 - health_score
        )


        risk, message, recommendation = (
            self._interpret(
                health_score
            )
        )


        return HealthPrediction(

            health_score=health_score,

            risk=risk,

            failure_probability=
                failure_probability,

            prediction=message,

            recommendation=
                recommendation,

            metadata={
                "model": "cnn_lstm",
            },
        )



    # -------------------------------------------------

    @staticmethod
    def _interpret(
        health_score,
    ):
        """
        Convert numeric health score
        into operational meaning.
        """

        if health_score >= 0.80:

            return (

                "low",

                "Hardware operating normally",

                "Continue normal monitoring",

            )


        elif health_score >= 0.50:

            return (

                "medium",

                "Possible hardware degradation detected",

                "Increase monitoring frequency",

            )


        else:

            return (

                "high",

                "Hardware failure risk increasing",

                "Inspect hardware components",

            )
