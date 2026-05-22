from __future__ import annotations

from full_connect_mlp.config import BenchmarkArchitectureConfig
from full_connect_mlp.experiments.benchmark import BenchmarkSuiteResult, run_dataset_benchmark
from full_connect_mlp.notebook_api import BenchmarkNotebookSession, available_datasets


def test_run_dataset_benchmark_on_sklearn_classification(tmp_path) -> None:
    result = run_dataset_benchmark(
        "breast_cancer",
        architecture_config=BenchmarkArchitectureConfig(hidden_layers=[16, 8], dropout_rate=0.1, epochs=2, batch_size=32, verbose=0),
        seeds=[42],
        max_examples=300,
        continue_on_error=False,
    )

    summary = result.summary_frame()
    suite = BenchmarkSuiteResult(dataset_results=[result])
    written = suite.export(tmp_path, export_csv=True, export_html=True)

    assert set(summary["architecture"]) == {"classic", "extended"}
    assert all(summary["parameter_count_mean"] > 0)
    assert (tmp_path / "benchmark_summary.csv").exists()
    assert (tmp_path / "benchmark_report.html").exists()
    assert "benchmark_summary_csv" in written


def test_notebook_session_selected_run_on_regression(tmp_path) -> None:
    session = BenchmarkNotebookSession(output_dir=str(tmp_path))
    result = session.run_selected(
        dataset_names=["diabetes"],
        architecture_presets={
            "regression": BenchmarkArchitectureConfig(hidden_layers=[16, 8], dropout_rate=0.1, epochs=2, batch_size=32, verbose=0)
        },
        seeds=[42],
        export_csv=False,
        export_html=False,
        max_examples_overrides={"diabetes": 300},
    )

    summary = session.summary_frame(result)
    tables = session.task_tables(result)
    dataset_table = available_datasets(include_optional=False)

    assert not summary.empty
    assert "regression" in tables
    assert "diabetes" in set(summary["dataset_name"])
    assert "diabetes" in set(dataset_table["dataset_name"])
