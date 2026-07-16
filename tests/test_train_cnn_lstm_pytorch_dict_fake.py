"""
tests/test_train_cnn_lstm_pytorch.py

Integration test for CNN-LSTM training.
"""

from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ai.cnn_lstm import CNNLSTM
from ai.device import get_device
from collector.models import TelemetryRecord
from preprocessing.feature_engineering import FeatureEngineer


device = get_device()

print(f"Using device: {device}")


# ----------------------------------------------------------------------
# Fake telemetry
# ----------------------------------------------------------------------

def generate_fake_dataset(samples=500):

    records = []

    cpu = 25.0
    memory = 40.0
    disk_errors = 0

    rng = np.random.default_rng(42)

    start = datetime.now()

    for i in range(samples):

        cpu = np.clip(cpu + rng.normal(0, 2), 0, 100)
        memory = np.clip(memory + rng.normal(0, 1), 0, 100)

        if i > 350:
            disk_errors += rng.integers(0, 2)

        health = 1.0

        if disk_errors > 20:
            health = 0.3

        record = TelemetryRecord(
            timestamp=start + timedelta(minutes=i),
            hostname="localhost",
            operating_system="macOS",
            cpu={
                "usage_percent": float(cpu),
            },
            memory={
                "percent": float(memory),
            },
            disk={
                "read_errors": int(disk_errors),
                "write_errors": 0,
            },
            network={
                "rx_errors": 0,
                "tx_errors": 0,
            },
            hardware={
                "temperature_c": 40 + cpu * 0.2,
            },
            ai={
                "health": health,
            },
        )

        records.append(record)

    return records


# ----------------------------------------------------------------------
# Test
# ----------------------------------------------------------------------

def test_train_cnn_lstm(tmp_path: Path):

    print("Generating telemetry...")

    telemetry = generate_fake_dataset()

    fe = FeatureEngineer(window_size=20)

    X = []
    y = []

    print("Building training windows...")

    for record in telemetry:

        fe.add(record)

        if not fe.ready():
            continue

        X.append(fe.sliding_window())
        y.append(record.ai["health"])

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)

    print(f"Training samples: {len(X)}")

    assert len(X) > 0
    assert len(y) > 0

    dataset = TensorDataset(
        torch.tensor(X),
        torch.tensor(y).unsqueeze(1),
    )

    loader = DataLoader(
        dataset,
        batch_size=32,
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

    print("Training...")

    model.train()

    losses = []

    for epoch in range(2):

        epoch_loss = 0.0

        for batch_x, batch_y in loader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            prediction = model(batch_x)

            loss = criterion(
                prediction,
                batch_y,
            )

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()

        losses.append(epoch_loss)

        print(
            f"Epoch {epoch+1}: "
            f"loss={epoch_loss:.4f}"
        )

    assert len(losses) == 2

    print("Running inference...")

    model.eval()

    with torch.no_grad():

        sample = torch.tensor(
            X[:10],
        ).to(device)

        predictions = model(sample)

    assert predictions.shape == (10, 1)

    print("Saving model...")

    save_path = tmp_path / "cnn_lstm.pt"

    model.save(save_path)

    assert save_path.exists()

    print("Reloading model...")

    loaded = CNNLSTM.load(save_path).to(device)

    loaded.eval()

    with torch.no_grad():

        preds = loaded(
            torch.tensor(X[:5]).to(device)
        )

    assert preds.shape == (5, 1)

    print("Integration test passed.")


if __name__ == "__main__":

    print("Running CNN-LSTM integration test...")

    with TemporaryDirectory() as tmp:

        test_train_cnn_lstm(Path(tmp))

    print("Done.")
