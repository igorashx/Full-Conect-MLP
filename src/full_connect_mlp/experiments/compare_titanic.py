from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib.pyplot as plt

from full_connect_mlp.config import ExperimentConfig, load_experiment_config
from full_connect_mlp.data.titanic import TitanicDatasetConfig, prepare_titanic_data
from full_connect_mlp.layers import Dense, Dropout
from full_connect_mlp.models import ClassicMLP, ExtendedMLP
from full_connect_mlp.training.history import History
from full_connect_mlp.utils.seeding import set_global_seed


def build_layer_stack(config: ExperimentConfig) -> list[Any]:
    layers: list[Any] = []
    for units in config.model.hidden_layers:
        layers.append(Dense(units, activation=config.model.hidden_activation))
        if config.model.dropout_rate > 0.0:
            layers.append(Dropout(config.model.dropout_rate))
    layers.append(Dense(1, activation=config.model.output_activation))
    return layers


def _measure_inference_time(model: Any, X: Any, repeats: int = 20) -> float:
    model.predict(X[: min(len(X), 64)], batch_size=min(64, len(X)))
    start = perf_counter()
    for _ in range(repeats):
        model.predict(X[: min(len(X), 64)], batch_size=min(64, len(X)))
    duration = perf_counter() - start
    return duration * 1000.0 / repeats


def _save_history_plot(output_dir: Path, histories: dict[str, History]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for label, history in histories.items():
        epochs = range(1, history.epochs + 1)
        axes[0].plot(epochs, history.history.get("loss", []), label=f"{label} train")
        if "val_loss" in history.history:
            axes[0].plot(epochs, history.history["val_loss"], linestyle="--", label=f"{label} val")
        axes[1].plot(epochs, history.history.get("accuracy", []), label=f"{label} train")
        if "val_accuracy" in history.history:
            axes[1].plot(epochs, history.history["val_accuracy"], linestyle="--", label=f"{label} val")
    axes[0].set_title("Loss")
    axes[1].set_title("Accuracy")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(figure)


def _train_model(model: Any, config: ExperimentConfig, bundle: Any) -> tuple[History, dict[str, float], float]:
    model.compile(
        optimizer=config.training.optimizer,
        loss=config.training.loss,
        metrics=config.training.metrics,
        learning_rate=config.training.learning_rate,
    )
    train_start = perf_counter()
    history = model.fit(
        bundle.X_train,
        bundle.y_train,
        epochs=config.training.epochs,
        batch_size=config.training.batch_size,
        validation_data=(bundle.X_val, bundle.y_val),
        patience=config.training.patience,
        verbose=config.training.verbose,
        seed=config.training.seed,
    )
    train_time = perf_counter() - train_start
    metrics = model.evaluate(bundle.X_test, bundle.y_test, batch_size=config.training.batch_size, verbose=0)
    metrics["parameter_count"] = float(model.parameter_count)
    metrics["train_time_seconds"] = train_time
    metrics["inference_time_ms"] = _measure_inference_time(model, bundle.X_test)
    return history, metrics, train_time


def run_comparison(config: ExperimentConfig) -> dict[str, Any]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(config.training.seed)
    dataset_config = TitanicDatasetConfig(
        data_dir=config.dataset.data_dir,
        split=config.dataset.split,
        validation_size=config.dataset.validation_size,
        test_size=config.dataset.test_size,
        random_state=config.dataset.random_state,
        max_examples=config.dataset.max_examples,
        verify_ssl=config.dataset.verify_ssl,
        categorical_numeric_threshold=config.dataset.categorical_numeric_threshold,
        high_cardinality_threshold=config.dataset.high_cardinality_threshold,
        drop_missing_ratio=config.dataset.drop_missing_ratio,
        drop_columns=config.dataset.drop_columns,
    )
    bundle = prepare_titanic_data(dataset_config)
    layer_stack = build_layer_stack(config)
    classic_model = ClassicMLP(layer_stack, input_dim=bundle.X_train.shape[1], seed=config.training.seed)
    extended_model = ExtendedMLP(layer_stack, input_dim=bundle.X_train.shape[1], seed=config.training.seed)
    classic_history, classic_metrics, _ = _train_model(classic_model, config, bundle)
    extended_history, extended_metrics, _ = _train_model(extended_model, config, bundle)
    comparison = {
        "feature_count": bundle.X_train.shape[1],
        "feature_names": bundle.feature_names,
        "classic": classic_metrics,
        "extended": extended_metrics,
        "classic_summary": classic_model.summary(print_fn=None),
        "extended_summary": extended_model.summary(print_fn=None),
        "histories": {
            "classic": classic_history.as_dict(),
            "extended": extended_history.as_dict(),
        },
    }
    (output_dir / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    _save_history_plot(output_dir, {"classic": classic_history, "extended": extended_history})
    return comparison


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare classic and extended MLPs on the Titanic dataset.")
    parser.add_argument(
        "--config",
        default="configs/titanic.yaml",
        help="Path to the YAML experiment config.",
    )
    return parser


def main() -> None:
    parser = _build_argument_parser()
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    results = run_comparison(config)
    print(json.dumps({"classic": results["classic"], "extended": results["extended"]}, indent=2))


if __name__ == "__main__":
    main()
