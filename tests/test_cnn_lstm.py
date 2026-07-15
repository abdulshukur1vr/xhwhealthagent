"""
tests/test_cnn_lstm.py

CNN-LSTM forward pass integration test.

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
Sliding window tensor
  |
  v
CNN-LSTM
  |
  v
Failure probability
"""

from __future__ import annotations


import torch


from storage.sqlite_reader import SQLiteReader

from preprocessing.feature_engineering import FeatureEngineer

from ai.cnn_lstm import CNNLSTM



def main():

    window_size = 10


    #
    # Load telemetry
    #

    reader = SQLiteReader()


    records = reader.latest(
        window_size
    )


    print(
        f"Loaded telemetry records: {len(records)}"
    )


    if len(records) < window_size:

        raise RuntimeError(
            "Not enough telemetry records"
        )


    #
    # SQLite returns newest first
    #

    records = list(
        reversed(records)
    )


    #
    # Generate CNN-LSTM input
    #

    engineer = FeatureEngineer(
        window_size=window_size
    )


    for record in records:

        engineer.add(
            record
        )


    X = engineer.sliding_window()


    print()

    print(
        "Feature window:"
    )

    print(
        X.shape
    )


    #
    # Add batch dimension
    #

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
    )


    X_tensor = X_tensor.unsqueeze(0)


    print()

    print(
        "CNN-LSTM input:"
    )

    print(
        X_tensor.shape
    )


    #
    # Create model
    #

    model = CNNLSTM(
        input_features=5,
        hidden_size=64,
        lstm_layers=2,
        cnn_channels=32,
    )


    model.eval()


    #
    # Run inference
    #

    with torch.no_grad():

        output = model(
            X_tensor
        )


    probability = (
        float(
            output.item()
        )
    )


    print()

    print(
        "CNN-LSTM output:"
    )

    print(
        probability
    )


    print()

    print(
        "Failure probability:"
    )

    print(
        f"{probability * 100:.2f}%"
    )


    if probability < 0.5:

        print(
            "Status: NORMAL"
        )

    else:

        print(
            "Status: FAILURE RISK"
        )


if __name__ == "__main__":

    main()
