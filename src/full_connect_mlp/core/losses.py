from __future__ import annotations

from collections.abc import Callable

import tensorflow as tf

LossFn = Callable[[tf.Tensor, tf.Tensor], tf.Tensor]


def binary_crossentropy(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true = tf.cast(tf.reshape(y_true, (-1, 1)), tf.float32)
    y_pred = tf.cast(tf.reshape(y_pred, (-1, 1)), tf.float32)
    epsilon = tf.constant(1e-7, dtype=tf.float32)
    y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
    loss = -(y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
    return tf.reduce_mean(loss)


def mse(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    return tf.reduce_mean(tf.square(y_true - y_pred))


def mae(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    return tf.reduce_mean(tf.abs(y_true - y_pred))


def sparse_categorical_crossentropy(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    y_true = tf.cast(tf.reshape(y_true, (-1,)), tf.int32)
    y_pred = tf.cast(y_pred, tf.float32)
    loss = tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    return tf.reduce_mean(loss)


_LOSSES: dict[str, LossFn] = {
    "binary_crossentropy": binary_crossentropy,
    "mae": mae,
    "mse": mse,
    "sparse_categorical_crossentropy": sparse_categorical_crossentropy,
}


def resolve_loss(loss: str | LossFn) -> LossFn:
    if callable(loss):
        return loss
    key = loss.lower()
    if key not in _LOSSES:
        raise ValueError(f"Unsupported loss function: {loss}")
    return _LOSSES[key]


def list_losses() -> list[str]:
    return sorted(_LOSSES)
