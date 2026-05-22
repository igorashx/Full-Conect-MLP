from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from full_connect_mlp.core.metrics import compute_metrics
from full_connect_mlp.training.history import History
from full_connect_mlp.utils.seeding import set_global_seed

if TYPE_CHECKING:
    from full_connect_mlp.models.base import BaseMLP


def _prepare_features(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("Features must be a 2D array.")
    return array


def _prepare_targets(values: np.ndarray) -> np.ndarray:
    return np.asarray(values)


def _format_metrics(metrics: dict[str, float]) -> str:
    return " - ".join(f"{key}: {value:.4f}" for key, value in metrics.items())


@dataclass(slots=True)
class Trainer:
    def fit(
        self,
        model: BaseMLP,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int,
        batch_size: int,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        validation_split: float = 0.0,
        shuffle: bool = True,
        patience: int | None = None,
        verbose: int = 1,
        seed: int | None = None,
    ) -> History:
        X_array = _prepare_features(X)
        y_array = model.task.prepare_targets(_prepare_targets(y))
        training_seed = model.seed if seed is None else seed
        if validation_data is None and validation_split > 0.0:
            flat_targets = np.asarray(y_array).reshape(-1)
            stratify = None
            if model.task.is_classification and len(np.unique(flat_targets)) > 1:
                stratify = flat_targets
            X_array, X_val, y_array, y_val = train_test_split(
                X_array,
                y_array,
                test_size=validation_split,
                random_state=training_seed,
                stratify=stratify,
            )
            validation_data = (X_val, y_val)
        set_global_seed(training_seed)
        model.build(X_array.shape[1])
        rng = np.random.default_rng(training_seed)
        history = History()
        best_val_loss = float("inf")
        best_weights: list[np.ndarray] | None = None
        wait = 0
        fit_start = perf_counter()
        for epoch_index in range(epochs):
            if shuffle:
                order = rng.permutation(len(X_array))
                X_epoch = X_array[order]
                y_epoch = y_array[order]
            else:
                X_epoch = X_array
                y_epoch = y_array
            batch_losses: list[float] = []
            predictions: list[np.ndarray] = []
            targets: list[np.ndarray] = []
            for start in range(0, len(X_epoch), batch_size):
                batch_X = tf.convert_to_tensor(X_epoch[start : start + batch_size], dtype=tf.float32)
                batch_y_values = y_epoch[start : start + batch_size]
                batch_y = tf.convert_to_tensor(batch_y_values)
                with tf.GradientTape() as tape:
                    batch_predictions = model.forward(batch_X, training=True)
                    loss = model.loss_fn(batch_y, batch_predictions)
                variables = model.trainable_variables
                gradients = tape.gradient(loss, variables)
                grads_and_vars = [(gradient, variable) for gradient, variable in zip(gradients, variables) if gradient is not None]
                model.optimizer.apply_gradients(grads_and_vars)
                batch_losses.append(float(loss.numpy()))
                predictions.append(batch_predictions.numpy())
                targets.append(np.asarray(batch_y_values))
            epoch_targets = np.concatenate(targets, axis=0)
            epoch_predictions = np.concatenate(predictions, axis=0)
            epoch_metrics = compute_metrics(epoch_targets, epoch_predictions, model.metric_names, task=model.task)
            epoch_metrics["loss"] = float(np.mean(batch_losses))
            if validation_data is not None:
                validation_metrics = self.evaluate(
                    model,
                    validation_data[0],
                    validation_data[1],
                    batch_size=batch_size,
                    verbose=0,
                )
                for key, value in validation_metrics.items():
                    epoch_metrics[f"val_{key}"] = value
                if patience is not None:
                    val_loss = validation_metrics["loss"]
                    if val_loss + 1e-8 < best_val_loss:
                        best_val_loss = val_loss
                        best_weights = model.get_weights_snapshot()
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            if best_weights is not None:
                                model.set_weights_snapshot(best_weights)
                            history.append(epoch_metrics)
                            if verbose:
                                print(f"Epoch {epoch_index + 1}/{epochs} - {_format_metrics(epoch_metrics)}")
                                print(f"Early stopping triggered after {epoch_index + 1} epochs.")
                            model.last_fit_duration = perf_counter() - fit_start
                            return history
            history.append(epoch_metrics)
            if verbose:
                print(f"Epoch {epoch_index + 1}/{epochs} - {_format_metrics(epoch_metrics)}")
        if patience is not None and best_weights is not None:
            model.set_weights_snapshot(best_weights)
        model.last_fit_duration = perf_counter() - fit_start
        return history

    def evaluate(
        self,
        model: BaseMLP,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = 32,
        verbose: int = 1,
    ) -> dict[str, float]:
        X_array = _prepare_features(X)
        y_array = model.task.prepare_targets(_prepare_targets(y))
        predictions = model.predict(X_array, batch_size=batch_size)
        loss = float(model.loss_fn(tf.convert_to_tensor(y_array), tf.convert_to_tensor(predictions)).numpy())
        metrics = compute_metrics(y_array, predictions, model.metric_names, task=model.task)
        metrics["loss"] = loss
        if verbose:
            print(_format_metrics(metrics))
        return metrics
