from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

from full_connect_mlp.data.base import DatasetBundle, DatasetDescriptor, DatasetLoader


_IMAGE_DATASET_FUNCS: dict[str, Any] = {
    "mnist": tf.keras.datasets.mnist.load_data,
    "fashion_mnist": tf.keras.datasets.fashion_mnist.load_data,
    "cifar10": tf.keras.datasets.cifar10.load_data,
}

_TARGET_NAMES: dict[str, list[str]] = {
    "mnist": [str(index) for index in range(10)],
    "fashion_mnist": [
        "t-shirt/top",
        "trouser",
        "pullover",
        "dress",
        "coat",
        "sandal",
        "shirt",
        "sneaker",
        "bag",
        "ankle boot",
    ],
    "cifar10": [
        "airplane",
        "automobile",
        "bird",
        "cat",
        "deer",
        "dog",
        "frog",
        "horse",
        "ship",
        "truck",
    ],
}


def _sample_array(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_examples: int | None,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_examples is None or len(X) <= max_examples:
        return X, y
    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=max_examples,
        random_state=random_state,
        stratify=y,
    )
    return X_sample, y_sample


@dataclass(slots=True)
class KerasImageDatasetLoader(DatasetLoader):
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
        del test_size
        dataset_key = str(kwargs.get("dataset_key", descriptor.name))
        if dataset_key not in _IMAGE_DATASET_FUNCS:
            raise ValueError(f"Unsupported image dataset key: {dataset_key}")
        (X_train_full, y_train_full), (X_test, y_test) = _IMAGE_DATASET_FUNCS[dataset_key]()
        y_train_full = np.asarray(y_train_full).reshape(-1)
        y_test = np.asarray(y_test).reshape(-1)
        max_train_examples = max_examples if max_examples is not None else kwargs.get("max_train_examples", kwargs.get("max_examples", None))
        max_test_examples = kwargs.get("max_test_examples")
        if max_test_examples is None:
            if max_examples is not None:
                max_test_examples = max_examples
            else:
                max_test_examples = kwargs.get("max_test_examples_default", None)
        X_train_full, y_train_full = _sample_array(
            np.asarray(X_train_full),
            y_train_full,
            max_examples=max_train_examples,
            random_state=random_state,
        )
        X_test, y_test = _sample_array(
            np.asarray(X_test),
            y_test,
            max_examples=max_test_examples,
            random_state=random_state,
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=validation_size,
            random_state=random_state,
            stratify=y_train_full,
        )
        original_shape = tuple(int(value) for value in X_train.shape[1:])
        X_train_flat = self._prepare_images(X_train)
        X_val_flat = self._prepare_images(X_val)
        X_test_flat = self._prepare_images(X_test)
        feature_names = [f"pixel_{index:04d}" for index in range(X_train_flat.shape[1])]
        target_names = _TARGET_NAMES.get(dataset_key, [str(index) for index in sorted(np.unique(y_train_full))])
        metadata = {
            "source": descriptor.source,
            "original_shape": original_shape,
            "output_dim": int(len(np.unique(y_train_full))),
        }
        return DatasetBundle(
            name=descriptor.name,
            group=descriptor.group,
            task_type=descriptor.task_type,
            X_train=X_train_flat,
            X_val=X_val_flat,
            X_test=X_test_flat,
            y_train=y_train.astype(np.int32),
            y_val=y_val.astype(np.int32),
            y_test=y_test.astype(np.int32),
            feature_names=feature_names,
            target_names=[str(item) for item in target_names],
            metadata=metadata,
        )

    def _prepare_images(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32) / 255.0
        return array.reshape((len(array), -1)).astype(np.float32)
