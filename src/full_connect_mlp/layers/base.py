from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import tensorflow as tf


class BaseLayer(ABC):
    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__.lower()
        self.built = False
        self.input_dim: int | None = None
        self.output_dim: int | None = None

    @abstractmethod
    def build(self, input_dim: int) -> BaseLayer:
        raise NotImplementedError

    @abstractmethod
    def forward(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        raise NotImplementedError

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        raise NotImplementedError

    @property
    def trainable_variables(self) -> list[tf.Variable]:
        return []

    @property
    def parameter_count(self) -> int:
        total = 0
        for variable in self.trainable_variables:
            elements = variable.shape.num_elements()
            total += 0 if elements is None else int(elements)
        return total

    def clone(self) -> BaseLayer:
        return self.__class__(**self.get_config())

    def __call__(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.forward(inputs, training=training)
