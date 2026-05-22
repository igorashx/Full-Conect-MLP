from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from full_connect_mlp.data.base import DatasetBundle, DatasetDescriptor, DatasetLoader

try:
    from sklearn.datasets import fetch_california_housing
except ImportError:  # pragma: no cover
    fetch_california_housing = None


def _sample_frame(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    max_examples: int | None,
    random_state: int,
    stratify: pd.Series | None,
) -> tuple[pd.DataFrame, pd.Series]:
    if max_examples is None or len(X) <= max_examples:
        return X, y
    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=max_examples,
        random_state=random_state,
        stratify=stratify,
    )
    return X_sample.reset_index(drop=True), y_sample.reset_index(drop=True)


@dataclass(slots=True)
class SklearnDatasetLoader(DatasetLoader):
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
        dataset_key = str(kwargs.get("dataset_key", descriptor.name))
        data = self._load_raw_dataset(dataset_key)
        X = data.data if isinstance(data.data, pd.DataFrame) else pd.DataFrame(data.data, columns=list(data.feature_names))
        y = data.target if isinstance(data.target, pd.Series) else pd.Series(data.target, name="target")
        stratify = y if descriptor.task_type != "regression" and y.nunique() > 1 else None
        X, y = _sample_frame(X, y, max_examples=max_examples, random_state=random_state, stratify=stratify)
        stratify = y if descriptor.task_type != "regression" and y.nunique() > 1 else None
        temp_size = validation_size + test_size
        if temp_size >= 1.0:
            raise ValueError("validation_size + test_size must be smaller than 1.0")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=temp_size,
            random_state=random_state,
            stratify=stratify,
        )
        relative_test = test_size / temp_size if temp_size else 0.0
        stratify_temp = y_temp if descriptor.task_type != "regression" and y_temp.nunique() > 1 else None
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=relative_test,
            random_state=random_state,
            stratify=stratify_temp,
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        target_names = []
        raw_target_names = getattr(data, "target_names", None)
        if raw_target_names is not None:
            target_names = [str(item) for item in raw_target_names]
        metadata = {
            "source": descriptor.source,
            "scaler": scaler,
            "output_dim": int(y.nunique()) if descriptor.task_type == "multiclass_classification" else 1,
        }
        return DatasetBundle(
            name=descriptor.name,
            group=descriptor.group,
            task_type=descriptor.task_type,
            X_train=np.asarray(X_train_scaled, dtype=np.float32),
            X_val=np.asarray(X_val_scaled, dtype=np.float32),
            X_test=np.asarray(X_test_scaled, dtype=np.float32),
            y_train=self._prepare_targets(y_train, descriptor.task_type),
            y_val=self._prepare_targets(y_val, descriptor.task_type),
            y_test=self._prepare_targets(y_test, descriptor.task_type),
            feature_names=[str(column) for column in X.columns],
            target_names=target_names,
            metadata=metadata,
        )

    def _load_raw_dataset(self, dataset_key: str) -> Any:
        if dataset_key == "breast_cancer":
            return load_breast_cancer(as_frame=True)
        if dataset_key == "wine":
            return load_wine(as_frame=True)
        if dataset_key == "diabetes":
            return load_diabetes(as_frame=True)
        if dataset_key == "california_housing":
            if fetch_california_housing is None:
                raise RuntimeError("fetch_california_housing is not available in the installed scikit-learn version.")
            return fetch_california_housing(as_frame=True)
        raise ValueError(f"Unsupported sklearn dataset key: {dataset_key}")

    def _prepare_targets(self, values: pd.Series, task_type: str) -> np.ndarray:
        array = values.to_numpy()
        if task_type == "regression":
            return array.astype(np.float32).reshape(-1, 1)
        if task_type == "binary_classification":
            return array.astype(np.float32).reshape(-1, 1)
        return array.astype(np.int32)
