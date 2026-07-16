"""
tests/test_train_cnn_lstm_pytorch.py

Integration test:

SQLite
  |
  v
TelemetryRecord
  |
  v
FeatureEngineer sliding windows
  |
  v
CNN-LSTM
  |
  v
Health Prediction
"""


from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset,
)

from storage.sqlite_reader import SQLiteReader

from preprocessing.feature_engineering import (
    FeatureEngineer,
)

from ai.cnn_lstm import CNNLSTM

from ai.device import get_device

from ai.cnn_lstm_predictor import CNNLSTMPredictor

device = get_device()

print(
    "Using device:",
    device
)



# ---------------------------------------------------------
# Create labels from telemetry
# ---------------------------------------------------------

def calculate_health(record):

    score = 1.0


    cpu = record.cpu.get(
        "usage_percent",
        0
    )

    memory = record.memory.get(
        "percent",
        0
    )

    disk_errors = (
        record.disk.get(
            "read_errors",
            0
        )
        +
        record.disk.get(
            "write_errors",
            0
        )
    )


    network_errors = (
        record.network.get(
            "rx_errors",
            0
        )
        +
        record.network.get(
            "tx_errors",
            0
        )
    )


    temperature = record.hardware.get(
        "temperature_c",
        0
    )


    if cpu > 90:
        score -= 0.15


    if memory > 90:
        score -= 0.20


    if disk_errors > 0:
        score -= 0.35


    if network_errors > 0:
        score -= 0.10


    if temperature > 85:
        score -= 0.20


    return max(
        score,
        0.0
    )



# ---------------------------------------------------------
# Build CNN-LSTM dataset
# ---------------------------------------------------------

def build_dataset(
    records,
    window_size=60,
):

    X = []

    y = []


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


        X.append(
            engineer.sliding_window()
        )


        y.append(
            calculate_health(
                window[-1]
            )
        )


    return (

        np.asarray(
            X,
            dtype=np.float32,
        ),

        np.asarray(
            y,
            dtype=np.float32,
        ),

    )



# ---------------------------------------------------------
# Train
# ---------------------------------------------------------

def train_model(
    X_train,
    y_train,
    X_val,
    y_val,
):

    train_dataset = TensorDataset(
        torch.tensor(X_train),
        torch.tensor(y_train).unsqueeze(1),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
    )


    model = CNNLSTM(
        input_features=X_train.shape[2],
    ).to(device)


    criterion = nn.MSELoss()


    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )


    for epoch in range(10):

        model.train()

        train_loss = 0


        for batch_x, batch_y in train_loader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)


            optimizer.zero_grad()


            prediction = model(
                batch_x
            )


            loss = criterion(
                prediction,
                batch_y,
            )


            loss.backward()

            optimizer.step()


            train_loss += loss.item()



        #
        # Validation
        #

        model.eval()

        with torch.no_grad():

            val_x = torch.tensor(
                X_val
            ).to(device)

            val_y = torch.tensor(
                y_val
            ).unsqueeze(1).to(device)


            val_prediction = model(
                val_x
            )


            val_loss = criterion(
                val_prediction,
                val_y,
            )


        print(
            f"Epoch {epoch+1}: "
            f"train={train_loss:.4f} "
            f"validation={val_loss.item():.4f}"
        )


    return model

# ---------------------------------------------------------
# Train traditional
# ---------------------------------------------------------

def train_model_traditional(
    X,
    y,
):


    dataset = TensorDataset(

        torch.tensor(X),

        torch.tensor(y)
        .unsqueeze(1),

    )


    loader = DataLoader(

        dataset,

        batch_size=64,

        shuffle=True,

    )


    model = CNNLSTM(

        input_features=X.shape[2],

    ).to(device)



    criterion = nn.MSELoss()


    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=0.001,

    )


    model.train()


    for epoch in range(5):

        loss_total = 0


        for batch_x, batch_y in loader:


            batch_x = batch_x.to(device)

            batch_y = batch_y.to(device)


            optimizer.zero_grad()


            output = model(
                batch_x
            )


            loss = criterion(
                output,
                batch_y,
            )


            loss.backward()


            optimizer.step()


            loss_total += loss.item()



        print(

            f"Epoch {epoch+1}"

            f" loss={loss_total:.4f}"

        )


    return model



# ---------------------------------------------------------
# Main test
# ---------------------------------------------------------

def main():


    reader = SQLiteReader()


    """
    records = reader.load_history(
        hours=24
    )
    """

    records = reader.load_all()


    print()

    print(
        "Loaded telemetry records:",
        len(records),
    )


    if len(records) < 100:

        print(
            "Not enough telemetry data."
        )

        return



    #
    # SQLite already returns ASC
    #

    X, y = build_dataset(
        records,
        window_size=60,
    )


    print()

    print(
        "Training samples:",
        len(X),
    )


    print(
        "Input shape:",
        X.shape,
    )

    """
    # traditional train
    model = train_model(
        X,
        y,
    )
    """

    split = int(len(X) * 0.8)


    X_train = X[:split]
    y_train = y[:split]


    X_val = X[split:]
    y_val = y[split:]


    print()

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Validation samples:",
        len(X_val)
    )


    model = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
    )


    #
    # Save model
    #

    model_path = Path(
        "data/cnn_lstm_health.pt"
    )


    model.save(
        model_path
    )


    print()

    print(
        "Saved:",
        model_path,
    )



    #
    # Reload
    #

    loaded = CNNLSTM.load(
        model_path
    ).to(device)



    #
    # Latest telemetry prediction
    #

    latest_window = torch.tensor(
        X[-1:]
    ).to(device)


    """
    loaded.eval()


    with torch.no_grad():

        prediction = loaded(
            latest_window
        )



    health_score = float(
        prediction.item()
    )
    


    print()

    print(
        "Hardware Health Prediction"
    )

    print(
        "---------------------------"
    )


    print(
        "Health Score:",
        round(
            health_score,
            3
        )
    )


    if health_score >= 0.7:

        print(
            "Status: HEALTHY"
        )

    elif health_score >= 0.4:

        print(
            "Status: WARNING"
        )

    else:

        print(
            "Status: UNHEALTHY"
        )
    """

    predictor = CNNLSTMPredictor(
        loaded
    )


    result = predictor.predict(
        X[-1]
    )


    print()

    print(
        "Hardware Health Prediction"
    )

    print(
        "---------------------------"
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
