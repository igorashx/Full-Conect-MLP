from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from full_connect_mlp.core.tasks import TaskSpec, resolve_task


SUPPORTED_METRICS = {"accuracy", "auc", "f1", "mae", "mse", "precision", "r2", "recall", "rmse"}


def normalize_metric_names(metrics: Iterable[str] | None) -> list[str]:
    if metrics is None:
        return ["accuracy"]
    normalized: list[str] = []
    for metric in metrics:
        key = metric.lower()
        if key == "loss":
            continue
        if key not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported metric: {metric}")
        if key not in normalized:
            normalized.append(key)
    return normalized or ["accuracy"]


def _to_1d_targets(values: np.ndarray | list[float] | list[int]) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        return array.reshape(-1)
    if array.ndim == 2 and array.shape[1] == 2:
        return array[:, 1]
    return array.reshape(-1)


def _to_2d_probabilities(values: np.ndarray | list[float]) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    return array


def compute_metrics(
    y_true: np.ndarray | list[float] | list[int],
    y_pred: np.ndarray | list[float],
    metrics: Iterable[str] | None,
    task: str | TaskSpec | None = None,
) -> dict[str, float]:
    metric_names = normalize_metric_names(metrics)
    task_spec = resolve_task(task)
    results: dict[str, float] = {}
    if task_spec.task_type == "regression":
        true = _to_1d_targets(y_true).astype(float)
        predictions = _to_1d_targets(y_pred).astype(float)
        for metric in metric_names:
            if metric == "mae":
                results[metric] = float(mean_absolute_error(true, predictions))
            elif metric == "mse":
                results[metric] = float(mean_squared_error(true, predictions))
            elif metric == "rmse":
                results[metric] = float(np.sqrt(mean_squared_error(true, predictions)))
            elif metric == "r2":
                results[metric] = float(r2_score(true, predictions))
        return results

    if task_spec.task_type == "multiclass_classification":
        true = np.asarray(task_spec.prepare_targets(y_true)).reshape(-1).astype(int)
        probabilities = _to_2d_probabilities(y_pred).astype(float)
        labels = np.argmax(probabilities, axis=1)
        for metric in metric_names:
            if metric == "accuracy":
                results[metric] = float(accuracy_score(true, labels))
            elif metric == "precision":
                results[metric] = float(precision_score(true, labels, average="macro", zero_division=0))
            elif metric == "recall":
                results[metric] = float(recall_score(true, labels, average="macro", zero_division=0))
            elif metric == "f1":
                results[metric] = float(f1_score(true, labels, average="macro", zero_division=0))
            elif metric == "auc":
                if len(np.unique(true)) < 2 or probabilities.shape[1] < 2:
                    results[metric] = 0.5
                else:
                    results[metric] = float(roc_auc_score(true, probabilities, multi_class="ovr", average="macro"))
        return results

    true = np.asarray(task_spec.prepare_targets(y_true)).reshape(-1).astype(int)
    probabilities_2d = _to_2d_probabilities(y_pred).astype(float)
    if probabilities_2d.shape[1] == 1:
        probabilities = probabilities_2d.reshape(-1)
        labels = (probabilities >= 0.5).astype(int)
    else:
        labels = np.argmax(probabilities_2d, axis=1)
        probabilities = probabilities_2d[:, -1]
    for metric in metric_names:
        if metric == "accuracy":
            results[metric] = float(accuracy_score(true, labels))
        elif metric == "precision":
            results[metric] = float(precision_score(true, labels, zero_division=0))
        elif metric == "recall":
            results[metric] = float(recall_score(true, labels, zero_division=0))
        elif metric == "f1":
            results[metric] = float(f1_score(true, labels, zero_division=0))
        elif metric == "auc":
            if len(np.unique(true)) < 2:
                results[metric] = 0.5
            else:
                results[metric] = float(roc_auc_score(true, probabilities))
    return results
