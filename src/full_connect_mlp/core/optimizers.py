from __future__ import annotations

from typing import Any

import tensorflow as tf


def resolve_optimizer(
    optimizer: str | tf.optimizers.Optimizer,
    learning_rate: float = 1e-3,
    **kwargs: Any,
) -> tf.optimizers.Optimizer:
    if isinstance(optimizer, tf.optimizers.Optimizer):
        return optimizer
    key = optimizer.lower()
    if key == "adam":
        return tf.optimizers.Adam(learning_rate=learning_rate, **kwargs)
    if key == "sgd":
        return tf.optimizers.SGD(learning_rate=learning_rate, **kwargs)
    if key == "rmsprop":
        return tf.optimizers.RMSprop(learning_rate=learning_rate, **kwargs)
    raise ValueError(f"Unsupported optimizer: {optimizer}")
