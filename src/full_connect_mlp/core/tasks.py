from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_type: str
    output_activation: str
    default_loss: str
    default_metrics: tuple[str, ...]
    family: str

    @property
    def is_classification(self) -> bool:
        return self.family == "classification"

    @property
    def is_regression(self) -> bool:
        return self.family == "regression"

    def prepare_targets(self, values: np.ndarray | list[float] | list[int]) -> np.ndarray:
        array = np.asarray(values)
        if self.task_type == "binary_classification":
            if array.ndim == 1:
                array = array.reshape(-1, 1)
            if array.ndim != 2 or array.shape[1] != 1:
                raise ValueError("Binary classification targets must be a 1D array or a 2D column vector.")
            return array.astype(np.float32)
        if self.task_type == "multiclass_classification":
            if array.ndim == 2:
                if array.shape[1] == 1:
                    array = array.reshape(-1)
                else:
                    array = np.argmax(array, axis=1)
            if array.ndim != 1:
                raise ValueError("Multiclass targets must be integer labels or one-hot rows.")
            return array.astype(np.int32)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2 or array.shape[1] != 1:
            raise ValueError("Regression targets must be a 1D array or a 2D column vector.")
        return array.astype(np.float32)


_TASKS: dict[str, TaskSpec] = {
    "binary_classification": TaskSpec(
        task_type="binary_classification",
        output_activation="sigmoid",
        default_loss="binary_crossentropy",
        default_metrics=("accuracy", "precision", "recall", "f1", "auc"),
        family="classification",
    ),
    "multiclass_classification": TaskSpec(
        task_type="multiclass_classification",
        output_activation="softmax",
        default_loss="sparse_categorical_crossentropy",
        default_metrics=("accuracy", "precision", "recall", "f1", "auc"),
        family="classification",
    ),
    "regression": TaskSpec(
        task_type="regression",
        output_activation="linear",
        default_loss="mse",
        default_metrics=("mae", "mse", "rmse", "r2"),
        family="regression",
    ),
}

_ALIASES = {
    "binary": "binary_classification",
    "classification": "binary_classification",
    "multiclass": "multiclass_classification",
    "multi_class": "multiclass_classification",
    "regression": "regression",
}


def resolve_task(task: str | TaskSpec | None = None) -> TaskSpec:
    if isinstance(task, TaskSpec):
        return task
    key = (task or "binary_classification").lower()
    key = _ALIASES.get(key, key)
    if key not in _TASKS:
        raise ValueError(f"Unsupported task type: {task}")
    return _TASKS[key]


def list_tasks() -> list[str]:
    return sorted(_TASKS)
