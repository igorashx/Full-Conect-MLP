from __future__ import annotations

import numpy as np
import pytest

from full_connect_mlp.layers import Dense, Dropout
from full_connect_mlp.models import ClassicMLP, ExtendedMLP


def _make_multiclass_dataset(seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(240, 4)).astype(np.float32)
    logits = np.stack(
        [
            X[:, 0] + 0.3 * X[:, 1],
            X[:, 2] - 0.2 * X[:, 0],
            -X[:, 1] - X[:, 2] + 0.2 * X[:, 3],
        ],
        axis=1,
    )
    y = np.argmax(logits, axis=1).astype(np.int32)
    return X, y


def _make_regression_dataset(seed: int = 17) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(256, 5)).astype(np.float32)
    y = (1.7 * X[:, 0] - 0.8 * X[:, 1] + 0.25 * X[:, 2]).astype(np.float32)
    return X, y


@pytest.mark.parametrize("model_cls", [ClassicMLP, ExtendedMLP])
def test_multiclass_training_path(model_cls) -> None:
    X, y = _make_multiclass_dataset()
    layers = [
        Dense(24, activation="relu", input_dim=4),
        Dropout(0.1),
        Dense(12, activation="relu"),
        Dense(3, activation="softmax"),
    ]
    model = model_cls(layers, seed=42)
    model.compile(task="multiclass_classification", learning_rate=0.01, metrics=["accuracy", "f1"])

    history = model.fit(X, y, epochs=10, batch_size=32, validation_split=0.2, verbose=0, seed=42)
    metrics = model.evaluate(X, y, batch_size=64, verbose=0)

    assert history["loss"][-1] < history["loss"][0]
    assert metrics["accuracy"] >= 0.75


@pytest.mark.parametrize("model_cls", [ClassicMLP, ExtendedMLP])
def test_regression_training_path(model_cls) -> None:
    X, y = _make_regression_dataset()
    layers = [
        Dense(24, activation="relu", input_dim=5),
        Dropout(0.1),
        Dense(12, activation="relu"),
        Dense(1, activation="linear"),
    ]
    model = model_cls(layers, seed=42)
    model.compile(task="regression", learning_rate=0.01, metrics=["mae", "rmse", "r2"])

    history = model.fit(X, y, epochs=12, batch_size=32, validation_split=0.2, verbose=0, seed=42)
    metrics = model.evaluate(X, y, batch_size=64, verbose=0)

    assert history["loss"][-1] < history["loss"][0]
    assert metrics["r2"] >= 0.85
