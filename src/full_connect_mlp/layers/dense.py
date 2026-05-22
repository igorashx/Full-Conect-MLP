from __future__ import annotations

import math
from typing import Any

import tensorflow as tf

from full_connect_mlp.core.activations import resolve_activation
from full_connect_mlp.layers.base import BaseLayer


class Dense(BaseLayer):
    def __init__(
        self,
        units: int,
        activation: str = "linear",
        use_bias: bool = True,
        input_dim: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"dense_{units}")
        if units <= 0:
            raise ValueError("Dense units must be positive.")
        self.units = int(units)
        self.activation_name = activation
        self.activation = resolve_activation(activation)
        self.use_bias = use_bias
        self.declared_input_dim = input_dim
        self.kernel: tf.Variable | None = None
        self.bias: tf.Variable | None = None

    def build(self, input_dim: int) -> Dense:
        input_dim = int(input_dim)
        if self.built:
            if self.input_dim != input_dim:
                raise ValueError(
                    f"Layer {self.name} is already built for input_dim={self.input_dim}, received {input_dim}."
                )
            return self
        self.input_dim = input_dim
        limit = self._compute_initializer_limit(input_dim)
        kernel_value = tf.random.uniform(
            shape=(input_dim, self.units),
            minval=-limit,
            maxval=limit,
            dtype=tf.float32,
        )
        self.kernel = tf.Variable(kernel_value, trainable=True, name=f"{self.name}_kernel")
        if self.use_bias:
            self.bias = tf.Variable(tf.zeros((self.units,), dtype=tf.float32), trainable=True, name=f"{self.name}_bias")
        self.output_dim = self.units
        self.built = True
        return self

    def _compute_initializer_limit(self, input_dim: int) -> float:
        if self.activation_name.lower() == "relu":
            std = math.sqrt(2.0 / max(1, input_dim))
            return math.sqrt(3.0) * std
        return math.sqrt(6.0 / max(1, input_dim + self.units))

    def forward(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        del training
        if not self.built or self.kernel is None:
            raise RuntimeError(f"Layer {self.name} must be built before calling forward.")
        outputs = tf.linalg.matmul(inputs, self.kernel)
        if self.use_bias and self.bias is not None:
            outputs = outputs + self.bias
        return self.activation(outputs)

    @property
    def trainable_variables(self) -> list[tf.Variable]:
        variables: list[tf.Variable] = []
        if self.kernel is not None:
            variables.append(self.kernel)
        if self.use_bias and self.bias is not None:
            variables.append(self.bias)
        return variables

    def get_config(self) -> dict[str, Any]:
        return {
            "units": self.units,
            "activation": self.activation_name,
            "use_bias": self.use_bias,
            "input_dim": self.declared_input_dim,
            "name": self.name,
        }
