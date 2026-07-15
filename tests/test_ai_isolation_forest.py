"""
tests/test_ai_isolation_forest.py

Integration test for Isolation Forest AI pipeline.

Pipeline:

SQLite
   |
   v
SQLiteReader
   |
   v
FeatureEngineer
   |
   v
IsolationForestModel
   |
   v
Health Prediction
"""

from __future__ import annotations

import numpy as np

from storage.sqlite_reader import SQLiteReader
from preprocessing.feature_engineering import FeatureEngineer

from ai.isolation_forest import IsolationForestModel


def build_training_matrix(records):
    """
    Build multiple feature vectors from telemetry history.

    Each window becomes one ML sample.
    """

    samples = []

    window_size = 10


    if len(records) < window_size:
        raise RuntimeError(
            "Need more telemetry records"
        )


    #
    # Create sliding windows
    #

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


    return np.array(
        samples,
        dtype=np.float32,
    )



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
            "Need at least 10 records"
        )

        return



    #
    # Build training data
    #

    feature_matrix = build_training_matrix(
        list(reversed(records))
    )


    print()

    print(
        "Training matrix:"
    )

    print(
        feature_matrix.shape
    )



    #
    # Train AI model
    #

    ai_model = IsolationForestModel()


    ai_model.train(
        feature_matrix
    )


    print()

    print(
        "Model trained"
    )


    #
    # Predict latest telemetry
    #

    latest_engineer = FeatureEngineer(
        window_size=10
    )


    for record in list(
        reversed(records)
    )[-10:]:

        latest_engineer.add(
            record
        )


    latest_features = (
        latest_engineer.feature_vector()
    )


    result = ai_model.predict(
        latest_features
    )


    print()

    print(
        "AI Result"
    )

    print(
        "---------"
    )


    for key, value in result.items():

        print(
            f"{key}: {value}"
        )



    #
    # Save model
    #

    ai_model.save()


    print()

    print(
        "Model saved:"
    )

    print(
        "data/models/isolation_forest.pkl"
    )



if __name__ == "__main__":

    main()
