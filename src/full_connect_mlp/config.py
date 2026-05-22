from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_TITANIC_DROP_COLUMNS = ["boat", "body", "cabin", "home.dest", "name", "ticket"]
DEFAULT_BENCHMARK_DATASETS = [
    "titanic",
    "breast_cancer",
    "wine",
    "diabetes",
    "mnist",
    "fashion_mnist",
    "cifar10",
]


@dataclass(slots=True)
class DatasetConfig:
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
class ModelConfig:
    hidden_layers: list[int] = field(default_factory=lambda: [64, 32])
    hidden_activation: str = "relu"
    output_activation: str = "sigmoid"
    dropout_rate: float = 0.2


@dataclass(slots=True)
class TrainingConfig:
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    loss: str = "binary_crossentropy"
    metrics: list[str] = field(default_factory=lambda: ["accuracy", "precision", "recall", "f1", "auc"])
    epochs: int = 60
    batch_size: int = 32
    patience: int | None = 10
    verbose: int = 1
    seed: int = 42


@dataclass(slots=True)
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output_dir: str = "outputs/titanic"


@dataclass(slots=True)
class BenchmarkArchitectureConfig:
    hidden_layers: list[int] = field(default_factory=list)
    hidden_activation: str = "relu"
    dropout_rate: float = 0.2
    optimizer: str = "adam"
    learning_rate: float = 1e-3
    loss: str | None = None
    metrics: list[str] | None = None
    epochs: int | None = None
    batch_size: int | None = None
    patience: int | None = 8
    verbose: int = 0


@dataclass(slots=True)
class BenchmarkExportConfig:
    csv: bool = True
    html: bool = True


@dataclass(slots=True)
class BenchmarkSuiteConfig:
    dataset_names: list[str] = field(default_factory=lambda: list(DEFAULT_BENCHMARK_DATASETS))
    seeds: list[int] = field(default_factory=lambda: [42])
    validation_size: float = 0.15
    test_size: float = 0.15
    include_optional: bool = False
    continue_on_error: bool = True
    output_dir: str = "outputs/benchmark"
    max_examples_overrides: dict[str, int] = field(default_factory=dict)
    architecture_presets: dict[str, BenchmarkArchitectureConfig] = field(
        default_factory=lambda: {
            "tabular_classification": BenchmarkArchitectureConfig(hidden_layers=[64, 32], dropout_rate=0.2, epochs=35, batch_size=32),
            "regression": BenchmarkArchitectureConfig(hidden_layers=[64, 32], dropout_rate=0.1, epochs=40, batch_size=32),
            "image_classification": BenchmarkArchitectureConfig(hidden_layers=[256, 128], dropout_rate=0.3, epochs=16, batch_size=128),
        }
    )
    export: BenchmarkExportConfig = field(default_factory=BenchmarkExportConfig)


def _merge_mapping(raw: dict[str, Any], cls: type[Any]) -> Any:
    valid_fields = {field.name for field in cls.__dataclass_fields__.values()}
    filtered = {key: value for key, value in raw.items() if key in valid_fields}
    return cls(**filtered)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    dataset = _merge_mapping(raw.get("dataset", {}), DatasetConfig)
    model = _merge_mapping(raw.get("model", {}), ModelConfig)
    training = _merge_mapping(raw.get("training", {}), TrainingConfig)
    output_dir = raw.get("output_dir", "outputs/titanic")
    return ExperimentConfig(dataset=dataset, model=model, training=training, output_dir=output_dir)


def load_benchmark_config(path: str | Path) -> BenchmarkSuiteConfig:
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    export = _merge_mapping(raw.get("export", {}), BenchmarkExportConfig)
    architecture_presets_raw = raw.get("architecture_presets", {})
    architecture_presets = {
        key: _merge_mapping(value or {}, BenchmarkArchitectureConfig)
        for key, value in architecture_presets_raw.items()
    }
    dataset_names = raw.get("dataset_names", list(DEFAULT_BENCHMARK_DATASETS))
    seeds = raw.get("seeds", [42])
    validation_size = raw.get("validation_size", 0.15)
    test_size = raw.get("test_size", 0.15)
    include_optional = raw.get("include_optional", False)
    continue_on_error = raw.get("continue_on_error", True)
    output_dir = raw.get("output_dir", "outputs/benchmark")
    max_examples_overrides = raw.get("max_examples_overrides", {})
    return BenchmarkSuiteConfig(
        dataset_names=list(dataset_names),
        seeds=list(seeds),
        validation_size=validation_size,
        test_size=test_size,
        include_optional=include_optional,
        continue_on_error=continue_on_error,
        output_dir=output_dir,
        max_examples_overrides=dict(max_examples_overrides),
        architecture_presets=architecture_presets or BenchmarkSuiteConfig().architecture_presets,
        export=export,
    )
