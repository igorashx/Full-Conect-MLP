from __future__ import annotations

from typing import Any

import tensorflow as tf

from full_connect_mlp.layers.base import BaseLayer


class Dropout(BaseLayer):
    def __init__(self, rate: float, name: str | None = None) -> None:
        super().__init__(name=name or f"dropout_{str(rate).replace('.', '_')}")
        if not 0.0 <= rate < 1.0:
            raise ValueError("Dropout rate must be in the [0.0, 1.0) interval.")
        self.rate = float(rate)

    def build(self, input_dim: int) -> Dropout:
        input_dim = int(input_dim)
        if self.built:
            if self.input_dim != input_dim:
                raise ValueError(
                    f"Layer {self.name} is already built for input_dim={self.input_dim}, received {input_dim}."
                )
            return self
        self.input_dim = input_dim
        self.output_dim = input_dim
        self.built = True
        return self

    def forward(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        if not self.built:
            raise RuntimeError(f"Layer {self.name} must be built before calling forward.")
        if training and self.rate > 0.0:
            return tf.nn.dropout(inputs, rate=self.rate)
        return tf.identity(inputs)

    def get_config(self) -> dict[str, Any]:
        return {"rate": self.rate, "name": self.name}
