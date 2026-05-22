from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from full_connect_mlp.core.tasks import TaskSpec, resolve_task


LoaderFn = Callable[..., "DatasetBundle"]


@dataclass(slots=True)
class DatasetBundle:
    name: str
    group: str
    task_type: str
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str] = field(default_factory=list)
    target_names: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def task(self) -> TaskSpec:
        return resolve_task(self.task_type)

    @property
    def input_dim(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def output_dim(self) -> int:
        if self.task_type == "multiclass_classification":
            if "output_dim" in self.metadata:
                return int(self.metadata["output_dim"])
            flat_targets = np.asarray(self.y_train).reshape(-1)
            return int(len(np.unique(flat_targets)))
        return 1

    @property
    def split_sizes(self) -> dict[str, int]:
        return {
            "train": int(len(self.X_train)),
            "validation": int(len(self.X_val)),
            "test": int(len(self.X_test)),
        }


@dataclass(frozen=True, slots=True)
class DatasetDescriptor:
    name: str
    group: str
    task_type: str
    source: str
    loader_key: str
    description: str
    default_hidden_layers: tuple[int, ...]
    recommended_epochs: int
    recommended_batch_size: int
    optional: bool = False
    loader_options: dict[str, Any] = field(default_factory=dict)


class DatasetLoader(ABC):
    @abstractmethod
    def load(
        self,
        descriptor: DatasetDescriptor,
        *,
        validation_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42,
        max_examples: int | None = None,
        **kwargs: Any,
    ) -> DatasetBundle:
        raise NotImplementedError
