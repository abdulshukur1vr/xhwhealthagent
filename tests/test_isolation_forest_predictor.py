"""
tests/test_isolation_forest_predictor.py

Integration test:

SQLite
  |
  v
FeatureEngineer
  |
  v
IsolationForestModel
  |
  v
IsolationForestPredictor
  |
  v
HealthPrediction
"""

from __future__ import annotations


from storage.sqlite_reader import SQLiteReader

from preprocessing.feature_engineering import FeatureEngineer

from ai.isolation_forest import IsolationForestModel

from ai.isolation_forest_predictor import (
    IsolationForestPredictor,
)



def build_training_data(
    records,
    window_size=10,
):

    samples = []


    for index in range(
        len(records) - window_size + 1
    ):

        engineer = FeatureEngineer(
            window_size=window_size
        )


        window = records[
            index:
            index + window_size
        ]


        for record in window:

            engineer.add(
                record
            )


        samples.append(
            engineer.feature_vector()
        )


    return samples



def main():

    reader = SQLiteReader()


    records = reader.load_history(
        hours=24
    )


    print(
        f"Loaded {len(records)} telemetry records"
    )


    if len(records) < 10:

        print(
            "Need more telemetry records"
        )

        return



    #
    # SQLite returns newest first
    #

    records = list(
        reversed(records)
    )


    #
    # Build ML training samples
    #

    training_data = build_training_data(
        records
    )


    print()

    print(
        "Training samples:",
        len(training_data)
    )


    #
    # Train Isolation Forest
    #

    model = IsolationForestModel()


    model.train(
        training_data
    )


    #
    # Wrap with predictor adapter
    #

    predictor = IsolationForestPredictor(
        model
    )


    #
    # Latest window
    #

    engineer = FeatureEngineer(
        window_size=10
    )


    for record in records[-10:]:

        engineer.add(
            record
        )


    features = engineer.feature_vector()



    #
    # Final health prediction
    #

    result = predictor.predict(
        features
    )


    print()

    print(
        "Health Prediction"
    )

    print(
        "-----------------"
    )


    print(
        "health_score:",
        result.health_score
    )

    print(
        "risk:",
        result.risk
    )

    print(
        "failure_probability:",
        result.failure_probability
    )

    print(
        "prediction:",
        result.prediction
    )

    print(
        "recommendation:",
        result.recommendation
    )

    print(
        "metadata:",
        result.metadata
    )



if __name__ == "__main__":

    main()
