from __future__ import annotations

import numpy as np

from full_connect_mlp.layers import Dense, Dropout
from full_connect_mlp.models import ClassicMLP, ExtendedMLP


def _make_dataset(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(256, 2)).astype(np.float32)
    logits = (1.4 * X[:, 0]) - (0.9 * X[:, 1]) + 0.15
    y = (logits > 0.0).astype(np.float32).reshape(-1, 1)
    return X, y


def _layers() -> list[object]:
    return [
        Dense(16, activation="relu", input_dim=2),
        Dropout(0.1),
        Dense(8, activation="relu"),
        Dense(1, activation="sigmoid"),
    ]


def test_classic_training_reduces_loss() -> None:
    X, y = _make_dataset()
    model = ClassicMLP(_layers(), seed=42)
    model.compile(metrics=["accuracy"], learning_rate=0.01)

    history = model.fit(X, y, epochs=20, batch_size=32, validation_split=0.2, verbose=0, seed=42)
    metrics = model.evaluate(X, y, batch_size=64, verbose=0)

    assert history["loss"][-1] < history["loss"][0]
    assert metrics["accuracy"] >= 0.9


def test_extended_training_reduces_loss() -> None:
    X, y = _make_dataset()
    model = ExtendedMLP(_layers(), seed=42)
    model.compile(metrics=["accuracy"], learning_rate=0.01)

    history = model.fit(X, y, epochs=20, batch_size=32, validation_split=0.2, verbose=0, seed=42)
    metrics = model.evaluate(X, y, batch_size=64, verbose=0)

    assert history["loss"][-1] < history["loss"][0]
    assert metrics["accuracy"] >= 0.9


def test_training_is_deterministic_with_same_seed() -> None:
    X, y = _make_dataset(seed=11)
    left = ClassicMLP(_layers(), seed=123)
    right = ClassicMLP(_layers(), seed=123)
    left.compile(metrics=["accuracy"], learning_rate=0.01)
    right.compile(metrics=["accuracy"], learning_rate=0.01)

    left_history = left.fit(X, y, epochs=10, batch_size=16, validation_split=0.2, verbose=0, seed=123)
    right_history = right.fit(X, y, epochs=10, batch_size=16, validation_split=0.2, verbose=0, seed=123)

    np.testing.assert_allclose(left_history["loss"], right_history["loss"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(left_history["val_loss"], right_history["val_loss"], rtol=1e-6, atol=1e-6)


def test_predict_returns_column_vector() -> None:
    X, y = _make_dataset()
    model = ClassicMLP(_layers())
    model.compile(metrics=["accuracy"], learning_rate=0.01)
    model.fit(X, y, epochs=5, batch_size=32, verbose=0, seed=42)

    predictions = model.predict(X[:10], batch_size=5)

    assert predictions.shape == (10, 1)
    assert np.all(predictions >= 0.0)
    assert np.all(predictions <= 1.0)
