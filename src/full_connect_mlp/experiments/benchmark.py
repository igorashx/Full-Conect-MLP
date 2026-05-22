from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import pandas as pd

from full_connect_mlp.config import BenchmarkArchitectureConfig, BenchmarkSuiteConfig, load_benchmark_config
from full_connect_mlp.data import DatasetBundle, DatasetDescriptor, get_dataset_descriptor, list_registered_datasets, load_registered_dataset
from full_connect_mlp.layers import Dense, Dropout
from full_connect_mlp.models import ClassicMLP, ExtendedMLP
from full_connect_mlp.training.history import History
from full_connect_mlp.utils import set_global_seed


ARCHITECTURE_CLASSES = {
    "classic": ClassicMLP,
    "extended": ExtendedMLP,
}


@dataclass(slots=True)
class DatasetBenchmarkResult:
    dataset_name: str
    group: str
    task_type: str
    input_dim: int
    output_dim: int
    run_records: list[dict[str, Any]] = field(default_factory=list)
    histories: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    summaries: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def runs_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.run_records)

    def summary_frame(self) -> pd.DataFrame:
        frame = self.runs_frame()
        if frame.empty:
            return pd.DataFrame()
        id_cols = ["dataset_name", "group", "task_type", "architecture", "input_dim", "output_dim", "train_size", "validation_size", "test_size"]
        metric_cols = [column for column in frame.columns if column not in {*id_cols, "seed"}]
        summary_rows: list[dict[str, Any]] = []
        for (dataset_name, group, task_type, architecture), subset in frame.groupby(
            ["dataset_name", "group", "task_type", "architecture"], dropna=False
        ):
            row = {
                "dataset_name": dataset_name,
                "group": group,
                "task_type": task_type,
                "architecture": architecture,
                "input_dim": int(subset["input_dim"].iloc[0]),
                "output_dim": int(subset["output_dim"].iloc[0]),
                "train_size": int(subset["train_size"].iloc[0]),
                "validation_size": int(subset["validation_size"].iloc[0]),
                "test_size": int(subset["test_size"].iloc[0]),
                "runs": int(len(subset)),
            }
            for column in metric_cols:
                row[f"{column}_mean"] = float(subset[column].mean())
                row[f"{column}_std"] = float(subset[column].std(ddof=0)) if len(subset) > 1 else 0.0
            summary_rows.append(row)
        return pd.DataFrame(summary_rows)


@dataclass(slots=True)
class BenchmarkSuiteResult:
    dataset_results: list[DatasetBenchmarkResult] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    output_dir: str | None = None

    def run_frame(self) -> pd.DataFrame:
        frames = [result.runs_frame() for result in self.dataset_results if not result.runs_frame().empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def summary_frame(self) -> pd.DataFrame:
        frames = [result.summary_frame() for result in self.dataset_results if not result.summary_frame().empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def task_tables(self) -> dict[str, pd.DataFrame]:
        summary = self.summary_frame()
        if summary.empty:
            return {}
        metric_names = sorted({column[:-5] for column in summary.columns if column.endswith("_mean")})
        tables: dict[str, pd.DataFrame] = {}
        for group, group_frame in summary.groupby("group", dropna=False):
            base = group_frame[["dataset_name", "task_type"]].drop_duplicates().sort_values("dataset_name").reset_index(drop=True)
            table = base.copy()
            for architecture in sorted(group_frame["architecture"].unique()):
                subset = group_frame[group_frame["architecture"] == architecture].set_index("dataset_name")
                for metric in metric_names:
                    mean_column = f"{metric}_mean"
                    std_column = f"{metric}_std"
                    if mean_column in subset.columns:
                        table[f"{architecture}_{mean_column}"] = table["dataset_name"].map(subset[mean_column])
                    if std_column in subset.columns:
                        table[f"{architecture}_{std_column}"] = table["dataset_name"].map(subset[std_column])
            tables[str(group)] = table
        return tables

    def export(self, output_dir: str | Path, *, export_csv: bool = True, export_html: bool = True) -> dict[str, str]:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        run_frame = self.run_frame()
        summary_frame = self.summary_frame()
        task_tables = self.task_tables()
        written: dict[str, str] = {}
        if export_csv:
            run_path = output_path / "benchmark_runs.csv"
            summary_path = output_path / "benchmark_summary.csv"
            run_frame.to_csv(run_path, index=False)
            summary_frame.to_csv(summary_path, index=False)
            written["benchmark_runs_csv"] = str(run_path)
            written["benchmark_summary_csv"] = str(summary_path)
            for group, table in task_tables.items():
                group_path = output_path / f"task_{group}.csv"
                table.to_csv(group_path, index=False)
                written[f"task_{group}_csv"] = str(group_path)
        raw_payload = {
            "dataset_results": [
                {
                    "dataset_name": result.dataset_name,
                    "group": result.group,
                    "task_type": result.task_type,
                    "input_dim": result.input_dim,
                    "output_dim": result.output_dim,
                    "run_records": result.run_records,
                    "histories": result.histories,
                    "summaries": result.summaries,
                    "metadata": {key: str(value) for key, value in result.metadata.items() if key not in {"scaler", "preprocessor", "train_frame", "val_frame", "test_frame"}},
                    "errors": result.errors,
                }
                for result in self.dataset_results
            ],
            "errors": self.errors,
        }
        json_path = output_path / "benchmark_results.json"
        json_path.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")
        written["benchmark_results_json"] = str(json_path)
        if export_html:
            html_path = output_path / "benchmark_report.html"
            html_path.write_text(_build_html_report(summary_frame, task_tables, self.errors), encoding="utf-8")
            written["benchmark_report_html"] = str(html_path)
        self.output_dir = str(output_path)
        return written


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _build_html_report(summary_frame: pd.DataFrame, task_tables: dict[str, pd.DataFrame], errors: list[dict[str, Any]]) -> str:
    parts = [
        "<html><head><meta charset='utf-8'><title>Full Connect MLP Benchmark Report</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;margin:24px;}table{border-collapse:collapse;width:100%;margin:16px 0;}th,td{border:1px solid #d0d7de;padding:8px;text-align:left;}th{background:#f6f8fa;}h1,h2{margin-top:24px;}</style>",
        "</head><body>",
        "<h1>Classic vs Extended MLP Benchmark</h1>",
        "<p>This report aggregates benchmark runs across numeric classification, regression, and image classification datasets.</p>",
    ]
    if not summary_frame.empty:
        parts.append("<h2>Summary</h2>")
        parts.append(summary_frame.to_html(index=False, border=0, float_format=lambda value: _format_value(value)))
    for group, table in task_tables.items():
        parts.append(f"<h2>{group.replace('_', ' ').title()}</h2>")
        parts.append(table.to_html(index=False, border=0, float_format=lambda value: _format_value(value)))
    if errors:
        parts.append("<h2>Errors</h2><ul>")
        for error in errors:
            dataset = error.get("dataset_name", "unknown")
            message = error.get("error", "unknown error")
            parts.append(f"<li><strong>{dataset}</strong>: {message}</li>")
        parts.append("</ul>")
    parts.append("</body></html>")
    return "".join(parts)


def build_layers(
    *,
    input_dim: int,
    output_dim: int,
    task_type: str,
    config: BenchmarkArchitectureConfig,
) -> list[Any]:
    from full_connect_mlp.core.tasks import resolve_task

    task = resolve_task(task_type)
    layers: list[Any] = []
    first_dense = True
    for units in config.hidden_layers:
        dense_kwargs: dict[str, Any] = {"units": int(units), "activation": config.hidden_activation}
        if first_dense:
            dense_kwargs["input_dim"] = input_dim
        layers.append(Dense(**dense_kwargs))
        first_dense = False
        if config.dropout_rate > 0.0:
            layers.append(Dropout(config.dropout_rate))
    output_kwargs: dict[str, Any] = {"units": int(output_dim), "activation": task.output_activation}
    if first_dense:
        output_kwargs["input_dim"] = input_dim
    layers.append(Dense(**output_kwargs))
    return layers


def resolve_architecture_config(
    descriptor: DatasetDescriptor,
    config: BenchmarkArchitectureConfig | None = None,
) -> BenchmarkArchitectureConfig:
    base = BenchmarkArchitectureConfig(
        hidden_layers=list(descriptor.default_hidden_layers),
        epochs=descriptor.recommended_epochs,
        batch_size=descriptor.recommended_batch_size,
    )
    if config is None:
        return base
    return BenchmarkArchitectureConfig(
        hidden_layers=list(config.hidden_layers or base.hidden_layers),
        hidden_activation=config.hidden_activation,
        dropout_rate=config.dropout_rate,
        optimizer=config.optimizer,
        learning_rate=config.learning_rate,
        loss=config.loss,
        metrics=config.metrics,
        epochs=config.epochs if config.epochs is not None else base.epochs,
        batch_size=config.batch_size if config.batch_size is not None else base.batch_size,
        patience=config.patience,
        verbose=config.verbose,
    )


def _measure_inference_time(model: Any, X: Any, repeats: int = 20) -> float:
    limit = min(len(X), 64)
    model.predict(X[:limit], batch_size=limit)
    start = perf_counter()
    for _ in range(repeats):
        model.predict(X[:limit], batch_size=limit)
    duration = perf_counter() - start
    return duration * 1000.0 / repeats


def _train_architecture(
    architecture_name: str,
    model_class: type[Any],
    *,
    bundle: DatasetBundle,
    config: BenchmarkArchitectureConfig,
    seed: int,
) -> tuple[dict[str, Any], dict[str, list[float]], str]:
    set_global_seed(seed)
    layers = build_layers(input_dim=bundle.input_dim, output_dim=bundle.output_dim, task_type=bundle.task_type, config=config)
    model = model_class(layers, input_dim=bundle.input_dim, seed=seed, name=f"{architecture_name}_{bundle.name}")
    model.compile(
        optimizer=config.optimizer,
        loss=config.loss,
        metrics=config.metrics,
        learning_rate=config.learning_rate,
        task=bundle.task_type,
    )
    train_start = perf_counter()
    history = model.fit(
        bundle.X_train,
        bundle.y_train,
        epochs=int(config.epochs or 20),
        batch_size=int(config.batch_size or 32),
        validation_data=(bundle.X_val, bundle.y_val),
        patience=config.patience,
        verbose=config.verbose,
        seed=seed,
    )
    train_time = perf_counter() - train_start
    metrics = model.evaluate(bundle.X_test, bundle.y_test, batch_size=int(config.batch_size or 32), verbose=0)
    metrics["parameter_count"] = float(model.parameter_count)
    metrics["train_time_seconds"] = train_time
    metrics["inference_time_ms"] = _measure_inference_time(model, bundle.X_test)
    record = {
        "dataset_name": bundle.name,
        "group": bundle.group,
        "task_type": bundle.task_type,
        "architecture": architecture_name,
        "seed": int(seed),
        "input_dim": int(bundle.input_dim),
        "output_dim": int(bundle.output_dim),
        "train_size": int(bundle.split_sizes["train"]),
        "validation_size": int(bundle.split_sizes["validation"]),
        "test_size": int(bundle.split_sizes["test"]),
        **{key: float(value) for key, value in metrics.items()},
    }
    history_dict = history.as_dict()
    summary_text = model.summary(print_fn=None)
    return record, history_dict, summary_text


def run_dataset_benchmark(
    dataset_name: str,
    *,
    architecture_config: BenchmarkArchitectureConfig | None = None,
    seeds: Iterable[int] | None = None,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    max_examples: int | None = None,
    continue_on_error: bool = False,
    **loader_kwargs: Any,
) -> DatasetBenchmarkResult:
    descriptor = get_dataset_descriptor(dataset_name)
    resolved_config = resolve_architecture_config(descriptor, architecture_config)
    bundle = load_registered_dataset(
        dataset_name,
        validation_size=validation_size,
        test_size=test_size,
        random_state=int(next(iter(seeds or [42]))),
        max_examples=max_examples,
        **loader_kwargs,
    )
    result = DatasetBenchmarkResult(
        dataset_name=bundle.name,
        group=bundle.group,
        task_type=bundle.task_type,
        input_dim=bundle.input_dim,
        output_dim=bundle.output_dim,
        metadata={
            "descriptor": descriptor.description,
            "source": descriptor.source,
            "resolved_config": asdict(resolved_config),
            **{key: value for key, value in bundle.metadata.items() if key not in {"scaler", "preprocessor", "train_frame", "val_frame", "test_frame"}},
        },
    )
    effective_seeds = list(seeds or [42])
    for seed in effective_seeds:
        for architecture_name, model_class in ARCHITECTURE_CLASSES.items():
            try:
                record, history_dict, summary_text = _train_architecture(
                    architecture_name,
                    model_class,
                    bundle=bundle,
                    config=resolved_config,
                    seed=seed,
                )
                result.run_records.append(record)
                result.histories[f"{architecture_name}_seed_{seed}"] = history_dict
                result.summaries[f"{architecture_name}_seed_{seed}"] = summary_text
            except Exception as exc:
                message = f"{architecture_name} seed {seed}: {exc}"
                result.errors.append(message)
                if not continue_on_error:
                    raise
    return result


def run_benchmark_suite(
    config: BenchmarkSuiteConfig | None = None,
    *,
    dataset_names: list[str] | None = None,
    groups: list[str] | None = None,
    architecture_presets: dict[str, BenchmarkArchitectureConfig] | None = None,
    seeds: list[int] | None = None,
    output_dir: str | None = None,
    include_optional: bool | None = None,
    continue_on_error: bool | None = None,
    export_csv: bool | None = None,
    export_html: bool | None = None,
    max_examples_overrides: dict[str, int] | None = None,
) -> BenchmarkSuiteResult:
    suite_config = config or BenchmarkSuiteConfig()
    selected_names = dataset_names or list(suite_config.dataset_names)
    if groups:
        allowed = {descriptor.name for descriptor in list_registered_datasets(include_optional=True) if descriptor.group in groups}
        selected_names = [name for name in selected_names if name in allowed]
    if include_optional is False:
        optional_names = {descriptor.name for descriptor in list_registered_datasets(include_optional=True) if descriptor.optional}
        selected_names = [name for name in selected_names if name not in optional_names]
    suite = BenchmarkSuiteResult(output_dir=output_dir or suite_config.output_dir)
    effective_presets = architecture_presets or suite_config.architecture_presets
    effective_seeds = seeds or list(suite_config.seeds)
    effective_continue = suite_config.continue_on_error if continue_on_error is None else continue_on_error
    effective_overrides = dict(suite_config.max_examples_overrides)
    if max_examples_overrides:
        effective_overrides.update(max_examples_overrides)
    for dataset_name in selected_names:
        try:
            descriptor = get_dataset_descriptor(dataset_name)
            preset = effective_presets.get(dataset_name) or effective_presets.get(descriptor.group)
            dataset_result = run_dataset_benchmark(
                dataset_name,
                architecture_config=preset,
                seeds=effective_seeds,
                validation_size=suite_config.validation_size,
                test_size=suite_config.test_size,
                max_examples=effective_overrides.get(dataset_name),
                continue_on_error=effective_continue,
            )
            suite.dataset_results.append(dataset_result)
        except Exception as exc:
            error = {"dataset_name": dataset_name, "error": str(exc)}
            suite.errors.append(error)
            if not effective_continue:
                raise
    if suite.output_dir and (export_csv is not False or export_html is not False):
        suite.export(
            suite.output_dir,
            export_csv=suite_config.export.csv if export_csv is None else export_csv,
            export_html=suite_config.export.html if export_html is None else export_html,
        )
    return suite


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the multi-dataset Classic vs Extended MLP benchmark.")
    parser.add_argument("--config", default="configs/benchmark.yaml", help="Path to the benchmark YAML config.")
    return parser


def main() -> None:
    parser = _build_argument_parser()
    args = parser.parse_args()
    config = load_benchmark_config(args.config)
    result = run_benchmark_suite(config)
    print(result.summary_frame().to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
