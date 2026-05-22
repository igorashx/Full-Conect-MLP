from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import tensorflow_datasets as tfds
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_TITANIC_DROP_COLUMNS = ["boat", "body", "cabin", "home.dest", "name", "ticket"]


def _decode_scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.size == 1:
            value = value.item()
        else:
            value = value.tolist()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in {"", "?", "na", "nan", "none", "unknown"}:
            return np.nan
        return stripped
    return value


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


@dataclass(slots=True)
class TitanicDatasetConfig:
    data_dir: str | None = None
    split: str = "train"
    validation_size: float = 0.15
    test_size: float = 0.15
    random_state: int = 42
    max_examples: int | None = None
    verify_ssl: bool = False
    categorical_numeric_threshold: int = 12
    high_cardinality_threshold: int = 20
    drop_missing_ratio: float = 0.6
    drop_columns: list[str] = field(default_factory=lambda: list(DEFAULT_TITANIC_DROP_COLUMNS))


@dataclass(slots=True)
class TitanicDataBundle:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    preprocessor: TitanicPreprocessor
    train_frame: pd.DataFrame
    val_frame: pd.DataFrame
    test_frame: pd.DataFrame


class TitanicPreprocessor:
    def __init__(
        self,
        *,
        categorical_numeric_threshold: int = 12,
        high_cardinality_threshold: int = 20,
        drop_missing_ratio: float = 0.6,
        drop_columns: list[str] | None = None,
    ) -> None:
        self.categorical_numeric_threshold = categorical_numeric_threshold
        self.high_cardinality_threshold = high_cardinality_threshold
        self.drop_missing_ratio = drop_missing_ratio
        self.drop_columns = set(drop_columns or [])
        self.selected_columns: list[str] = []
        self.numeric_columns: list[str] = []
        self.categorical_columns: list[str] = []
        self.transformer: ColumnTransformer | None = None
        self.feature_names: list[str] = []
        self.dropped_columns: list[str] = []

    def fit(self, frame: pd.DataFrame) -> TitanicPreprocessor:
        cleaned = self._clean_frame(frame)
        selected_columns = self._select_columns(cleaned)
        if not selected_columns:
            raise ValueError("No usable Titanic features remained after preprocessing selection.")
        selected = cleaned[selected_columns].copy()
        self.selected_columns = selected_columns
        self.numeric_columns = []
        self.categorical_columns = []
        for column in selected_columns:
            series = selected[column]
            unique_values = int(series.nunique(dropna=True))
            if pd.api.types.is_integer_dtype(series) and unique_values <= self.categorical_numeric_threshold:
                self.categorical_columns.append(column)
            elif pd.api.types.is_numeric_dtype(series):
                self.numeric_columns.append(column)
            else:
                self.categorical_columns.append(column)
        transformers: list[tuple[str, Pipeline, list[str]]] = []
        if self.numeric_columns:
            numeric_pipeline = Pipeline(
                steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
            )
            transformers.append(("numeric", numeric_pipeline, self.numeric_columns))
        if self.categorical_columns:
            categorical_pipeline = Pipeline(
                steps=[("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", _make_one_hot_encoder())]
            )
            transformers.append(("categorical", categorical_pipeline, self.categorical_columns))
        self.transformer = ColumnTransformer(transformers=transformers, remainder="drop")
        self.transformer.fit(selected)
        self.feature_names = list(self.transformer.get_feature_names_out())
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.transformer is None:
            raise RuntimeError("Preprocessor must be fitted before calling transform.")
        cleaned = self._clean_frame(frame)
        transformed = self.transformer.transform(cleaned[self.selected_columns])
        return np.asarray(transformed, dtype=np.float32)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.fit(frame).transform(frame)

    def _clean_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        cleaned = frame.copy()
        for column in cleaned.columns:
            cleaned[column] = cleaned[column].map(_decode_scalar)
        return cleaned

    def _select_columns(self, frame: pd.DataFrame) -> list[str]:
        selected: list[str] = []
        dropped: list[str] = []
        for column in frame.columns:
            if column in self.drop_columns:
                dropped.append(column)
                continue
            missing_ratio = float(frame[column].isna().mean())
            if missing_ratio >= self.drop_missing_ratio:
                dropped.append(column)
                continue
            if not pd.api.types.is_numeric_dtype(frame[column]):
                cardinality = int(frame[column].nunique(dropna=True))
                if cardinality > self.high_cardinality_threshold:
                    dropped.append(column)
                    continue
            selected.append(column)
        self.dropped_columns = dropped
        return selected


def load_titanic_dataframe(
    split: str = "train",
    *,
    data_dir: str | None = None,
    max_examples: int | None = None,
    verify_ssl: bool = False,
    label_name: str = "survived",
) -> tuple[pd.DataFrame, pd.Series]:
    download_config = tfds.download.DownloadConfig(verify_ssl=verify_ssl)
    dataset = tfds.load(
        "titanic",
        split=split,
        as_supervised=False,
        data_dir=data_dir,
        shuffle_files=False,
        download_and_prepare_kwargs={"download_config": download_config},
    )
    rows: list[dict[str, Any]] = []
    labels: list[int] = []
    for index, example in enumerate(tfds.as_numpy(dataset)):
        if max_examples is not None and index >= max_examples:
            break
        row: dict[str, Any] = {}
        label_value: int | None = None
        for key, value in example.items():
            normalized = _decode_scalar(value)
            if key == label_name:
                label_value = int(normalized)
            else:
                row[key] = normalized
        if label_value is None:
            raise KeyError(f"Label column '{label_name}' was not found in the Titanic record.")
        rows.append(row)
        labels.append(label_value)
    frame = pd.DataFrame(rows)
    target = pd.Series(labels, name=label_name, dtype="int64")
    return frame, target


def prepare_titanic_data(config: TitanicDatasetConfig | None = None) -> TitanicDataBundle:
    dataset_config = config or TitanicDatasetConfig()
    if dataset_config.validation_size + dataset_config.test_size >= 1.0:
        raise ValueError("validation_size + test_size must be smaller than 1.0")
    frame, target = load_titanic_dataframe(
        split=dataset_config.split,
        data_dir=dataset_config.data_dir,
        max_examples=dataset_config.max_examples,
        verify_ssl=dataset_config.verify_ssl,
    )
    temp_size = dataset_config.validation_size + dataset_config.test_size
    stratify = target if target.nunique() > 1 else None
    train_frame, temp_frame, train_target, temp_target = train_test_split(
        frame,
        target,
        test_size=temp_size,
        random_state=dataset_config.random_state,
        stratify=stratify,
    )
    relative_test_size = dataset_config.test_size / temp_size if temp_size > 0 else 0.0
    stratify_temp = temp_target if temp_target.nunique() > 1 else None
    val_frame, test_frame, val_target, test_target = train_test_split(
        temp_frame,
        temp_target,
        test_size=relative_test_size,
        random_state=dataset_config.random_state,
        stratify=stratify_temp,
    )
    preprocessor = TitanicPreprocessor(
        categorical_numeric_threshold=dataset_config.categorical_numeric_threshold,
        high_cardinality_threshold=dataset_config.high_cardinality_threshold,
        drop_missing_ratio=dataset_config.drop_missing_ratio,
        drop_columns=dataset_config.drop_columns,
    )
    X_train = preprocessor.fit_transform(train_frame)
    X_val = preprocessor.transform(val_frame)
    X_test = preprocessor.transform(test_frame)
    return TitanicDataBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=train_target.to_numpy(dtype=np.float32).reshape(-1, 1),
        y_val=val_target.to_numpy(dtype=np.float32).reshape(-1, 1),
        y_test=test_target.to_numpy(dtype=np.float32).reshape(-1, 1),
        feature_names=list(preprocessor.feature_names),
        preprocessor=preprocessor,
        train_frame=train_frame.reset_index(drop=True),
        val_frame=val_frame.reset_index(drop=True),
        test_frame=test_frame.reset_index(drop=True),
    )
