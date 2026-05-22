from __future__ import annotations

import numpy as np
import tensorflow as tf

from full_connect_mlp.layers import Dense, Dropout


def test_dense_forward_shape() -> None:
    layer = Dense(6, activation="relu")
    layer.build(4)

    outputs = layer.forward(tf.ones((5, 4), dtype=tf.float32))

    assert outputs.shape == (5, 6)
    assert layer.parameter_count == (4 * 6) + 6


def test_dropout_respects_training_flag() -> None:
    layer = Dropout(0.5)
    layer.build(4)
    inputs = tf.ones((32, 4), dtype=tf.float32)

    training_outputs = layer.forward(inputs, training=True).numpy()
    inference_outputs = layer.forward(inputs, training=False).numpy()

    assert np.any(training_outputs == 0.0)
    np.testing.assert_allclose(inference_outputs, np.ones((32, 4), dtype=np.float32))


def test_dense_clone_preserves_declared_config() -> None:
    layer = Dense(8, activation="tanh", use_bias=False, input_dim=3, name="hidden")

    clone = layer.clone()

    assert isinstance(clone, Dense)
    assert clone.units == 8
    assert clone.activation_name == "tanh"
    assert clone.use_bias is False
    assert clone.declared_input_dim == 3
    assert clone.name == "hidden"
