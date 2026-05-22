from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from full_connect_mlp.config import BenchmarkArchitectureConfig, BenchmarkSuiteConfig
from full_connect_mlp.data import list_registered_datasets
from full_connect_mlp.experiments.benchmark import BenchmarkSuiteResult, run_benchmark_suite


def default_architecture_presets() -> dict[str, BenchmarkArchitectureConfig]:
    return BenchmarkSuiteConfig().architecture_presets


def available_datasets(include_optional: bool = True) -> pd.DataFrame:
    rows = []
    for descriptor in list_registered_datasets(include_optional=include_optional):
        rows.append(
            {
                "dataset_name": descriptor.name,
                "group": descriptor.group,
                "task_type": descriptor.task_type,
                "source": descriptor.source,
                "optional": descriptor.optional,
                "default_hidden_layers": list(descriptor.default_hidden_layers),
                "description": descriptor.description,
            }
        )
    return pd.DataFrame(rows)


class BenchmarkNotebookSession:
    def __init__(self, output_dir: str = "outputs/benchmark_notebook") -> None:
        self.output_dir = output_dir
        self.last_result: BenchmarkSuiteResult | None = None

    def run_selected(
        self,
        *,
        dataset_names: list[str] | None = None,
        groups: list[str] | None = None,
        architecture_presets: dict[str, BenchmarkArchitectureConfig] | None = None,
        seeds: list[int] | None = None,
        include_optional: bool = False,
        continue_on_error: bool = True,
        export_csv: bool = True,
        export_html: bool = True,
        max_examples_overrides: dict[str, int] | None = None,
    ) -> BenchmarkSuiteResult:
        result = run_benchmark_suite(
            dataset_names=dataset_names,
            groups=groups,
            architecture_presets=architecture_presets,
            seeds=seeds,
            output_dir=self.output_dir,
            include_optional=include_optional,
            continue_on_error=continue_on_error,
            export_csv=export_csv,
            export_html=export_html,
            max_examples_overrides=max_examples_overrides,
        )
        self.last_result = result
        return result

    def run_full(
        self,
        *,
        architecture_presets: dict[str, BenchmarkArchitectureConfig] | None = None,
        seeds: list[int] | None = None,
        include_optional: bool = False,
        continue_on_error: bool = True,
        export_csv: bool = True,
        export_html: bool = True,
        max_examples_overrides: dict[str, int] | None = None,
    ) -> BenchmarkSuiteResult:
        config = BenchmarkSuiteConfig(
            include_optional=include_optional,
            continue_on_error=continue_on_error,
            output_dir=self.output_dir,
            architecture_presets=architecture_presets or default_architecture_presets(),
            seeds=seeds or [42],
        )
        result = run_benchmark_suite(
            config,
            export_csv=export_csv,
            export_html=export_html,
            max_examples_overrides=max_examples_overrides,
        )
        self.last_result = result
        return result

    def summary_frame(self, result: BenchmarkSuiteResult | None = None) -> pd.DataFrame:
        active = result or self.last_result
        if active is None:
            return pd.DataFrame()
        return active.summary_frame()

    def task_tables(self, result: BenchmarkSuiteResult | None = None) -> dict[str, pd.DataFrame]:
        active = result or self.last_result
        if active is None:
            return {}
        return active.task_tables()

    def export_report(
        self,
        result: BenchmarkSuiteResult | None = None,
        *,
        output_dir: str | None = None,
        export_csv: bool = True,
        export_html: bool = True,
    ) -> dict[str, str]:
        active = result or self.last_result
        if active is None:
            raise RuntimeError("No benchmark result is available to export.")
        return active.export(output_dir or self.output_dir, export_csv=export_csv, export_html=export_html)

    def plot_metric(
        self,
        metric: str,
        *,
        result: BenchmarkSuiteResult | None = None,
        group: str | None = None,
        figsize: tuple[int, int] = (12, 5),
    ) -> Any:
        active = result or self.last_result
        if active is None:
            raise RuntimeError("No benchmark result is available to plot.")
        summary = active.summary_frame()
        if summary.empty:
            raise RuntimeError("The benchmark result does not contain aggregated rows.")
        metric_column = metric if metric.endswith("_mean") else f"{metric}_mean"
        if metric_column not in summary.columns:
            raise KeyError(f"Metric column '{metric_column}' is not available in the summary table.")
        plot_frame = summary if group is None else summary[summary["group"] == group]
        pivot = plot_frame.pivot(index="dataset_name", columns="architecture", values=metric_column)
        axes = pivot.plot(kind="bar", figsize=figsize, title=metric_column.replace("_", " ").title())
        axes.set_ylabel(metric_column)
        axes.set_xlabel("dataset")
        plt.tight_layout()
        return axes


__all__ = ["BenchmarkNotebookSession", "available_datasets", "default_architecture_presets"]
