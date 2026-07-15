"""
tests/test_train_cnn_lstm.py

Integration test for CNN-LSTM training.

This test validates:

1. Historical telemetry can be loaded.
2. Feature engineering produces ML features.
3. Sequences are generated correctly.
4. CNN-LSTM model trains.
5. Model predicts hardware health.
6. Model can be saved and reloaded.
"""

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.processing.feature_engineering import FeatureEngineering
from src.ai.cnn_lstm import CNNLSTMModel

from src.ai.device import get_device

device = get_device()
print(device)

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

        dataset.append({
            "cpu": max(cpu, 0),
            "memory": max(memory, 0),
            "disk_errors": disk_errors,
            "health": health
        })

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

    return np.asarray(X), np.asarray(y)


# ----------------------------------------------------------------------
# Test
# ----------------------------------------------------------------------

def test_train_cnn_lstm(tmp_path):

    telemetry = generate_fake_dataset()

    fe = FeatureEngineering()

    features, labels = fe.fit_transform(telemetry)

    X, y = build_sequences(features, labels)

    assert len(X) > 0
    assert len(y) > 0

    model = CNNLSTMModel(
        sequence_length=X.shape[1],
        feature_count=X.shape[2],
    )

    history = model.fit(
        X,
        y,
        epochs=2,
        batch_size=32,
        verbose=0,
    )

    assert "loss" in history.history

    predictions = model.predict(X[:10])

    assert predictions.shape[0] == 10

    save_path = tmp_path / "cnn_lstm.keras"

    model.save(save_path)

    assert save_path.exists()

    loaded = tf.keras.models.load_model(save_path)

    preds = loaded.predict(X[:5], verbose=0)

    assert preds.shape[0] == 5
