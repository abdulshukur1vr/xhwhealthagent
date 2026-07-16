"""
tests/test_train_cnn_lstm.py

Integration test for CNN-LSTM training using PyTorch.

Validates:

1. Historical telemetry can be loaded.
2. Feature engineering produces ML features.
3. Sequences are generated correctly.
4. CNN-LSTM model trains.
5. Model predicts hardware health.
6. Model can be saved and reloaded.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from preprocessing.feature_engineering import FeatureEngineer
from ai.cnn_lstm import CNNLSTM
from ai.device import get_device


# ----------------------------------------------------------------------
# Fake historical telemetry
# ----------------------------------------------------------------------

def generate_fake_dataset(samples=500):

    dataset = []

    cpu = 25.0
    memory = 40.0
    disk_errors = 0

    rng = np.random.default_rng(42)

    for i in range(samples):

        cpu += rng.normal(0, 2)
        memory += rng.normal(0, 1)

        if i > 350:
            disk_errors += rng.integers(0, 2)

        health = 1.0

        if disk_errors > 20:
            health = 0.3

        dataset.append(
            {
                "cpu": max(cpu, 0),
                "memory": max(memory, 0),
                "disk_errors": disk_errors,
                "health": health,
            }
        )

    return dataset


# ----------------------------------------------------------------------
# Sequence builder
# ----------------------------------------------------------------------

def build_sequences(features, labels, window=20):

    X = []
    y = []

    for i in range(len(features) - window):

        X.append(features[i:i + window])
        y.append(labels[i + window])

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


# ----------------------------------------------------------------------
# Test
# ----------------------------------------------------------------------

def test_train_cnn_lstm(tmp_path):

    telemetry = generate_fake_dataset()

    fe = FeatureEngineer()

    features, labels = fe.fit_transform(telemetry)

    X, y = build_sequences(features, labels)

    assert X.shape[0] > 0
    assert y.shape[0] > 0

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
        feature_count=X.shape[2],
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    model.train()

    losses = []

    for epoch in range(2):

        epoch_loss = 0.0

        for batch_x, batch_y in loader:

            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            prediction = model(batch_x)

            loss = criterion(prediction, batch_y)

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()

        losses.append(epoch_loss)

    assert len(losses) == 2

    model.eval()

    with torch.no_grad():

        sample = torch.tensor(X[:10]).to(device)

        predictions = model(sample)

    assert predictions.shape[0] == 10

    save_path = tmp_path / "cnn_lstm.pt"

    torch.save(
        model.state_dict(),
        save_path,
    )

    assert save_path.exists()

    loaded = CNNLSTM(
        feature_count=X.shape[2],
    ).to(device)

    loaded.load_state_dict(
        torch.load(
            save_path,
            map_location=device,
        )
    )

    loaded.eval()

    with torch.no_grad():

        preds = loaded(torch.tensor(X[:5]).to(device))

    assert preds.shape[0] == 5


# standalone entry point
if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    print("Running CNN-LSTM integration test...")

    with TemporaryDirectory() as tmp:
        test_train_cnn_lstm(Path(tmp))

    print("✓ Test completed successfully.")
