from __future__ import annotations

from collections.abc import Callable

import tensorflow as tf

ActivationFn = Callable[[tf.Tensor], tf.Tensor]


def _linear(inputs: tf.Tensor) -> tf.Tensor:
    return tf.identity(inputs)


_ACTIVATIONS: dict[str, ActivationFn] = {
    "linear": _linear,
    "relu": tf.nn.relu,
    "sigmoid": tf.nn.sigmoid,
    "softmax": lambda inputs: tf.nn.softmax(inputs, axis=-1),
    "tanh": tf.nn.tanh,
}


def resolve_activation(activation: str | ActivationFn) -> ActivationFn:
    if callable(activation):
        return activation
    key = activation.lower()
    if key not in _ACTIVATIONS:
        raise ValueError(f"Unsupported activation: {activation}")
    return _ACTIVATIONS[key]


def list_activations() -> list[str]:
    return sorted(_ACTIVATIONS)
