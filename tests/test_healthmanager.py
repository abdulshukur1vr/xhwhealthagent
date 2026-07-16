"""
tests/test_healthmanager.py

Tests HealthManager aggregation layer.
"""

from health.health import HealthPrediction
from health.manager import HealthManager



def main():

    manager = HealthManager()


    #
    # Simulate CNN-LSTM result
    #

    cnn_result = HealthPrediction(

        health_score=0.92,

        risk="low",

        failure_probability=0.08,

        prediction=
            "Hardware operating normally",

        recommendation=
            "Continue normal monitoring",

        metadata={
            "model": "cnn_lstm"
        },
    )


    #
    # Simulate Isolation Forest result
    #

    isolation_result = HealthPrediction(

        health_score=0.75,

        risk="medium",

        failure_probability=0.25,

        prediction=
            "Minor anomaly detected",

        recommendation=
            "Monitor disk and temperature",

        metadata={
            "model": "isolation_forest"
        },
    )


    #
    # Add model results
    #

    manager.add_prediction(
        "cnn_lstm",
        cnn_result,
    )


    manager.add_prediction(
        "isolation_forest",
        isolation_result,
    )


    #
    # Final health decision
    #

    health = manager.evaluate()



    print()

    print(
        "System Health"
    )

    print(
        "-------------"
    )


    print(
        "Score:",
        health.health_score,
    )


    print(
        "Status:",
        health.status,
    )


    print(
        "Risk:",
        health.risk,
    )


    print(
        "Prediction:",
        health.prediction,
    )


    print(
        "Recommendation:",
        health.recommendation,
    )


    print()

    print(
        "Models:"
    )


    for name, prediction in health.models.items():

        print(
            name,
            "->",
            prediction.health_score
        )



if __name__ == "__main__":

    main()
