from __future__ import annotations

import numpy as np

from full_connect_mlp.core.tasks import resolve_task


def test_resolve_task_defaults_to_binary_classification() -> None:
    task = resolve_task()

    assert task.task_type == "binary_classification"
    assert task.output_activation == "sigmoid"


def test_multiclass_prepare_targets_accepts_one_hot_labels() -> None:
    task = resolve_task("multiclass_classification")
    one_hot = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)

    prepared = task.prepare_targets(one_hot)

    np.testing.assert_array_equal(prepared, np.array([0, 1, 2], dtype=np.int32))


def test_regression_prepare_targets_returns_column_vector() -> None:
    task = resolve_task("regression")
    values = np.array([1.5, 2.0, 3.25], dtype=np.float32)

    prepared = task.prepare_targets(values)

    assert prepared.shape == (3, 1)
    np.testing.assert_allclose(prepared.reshape(-1), values)
