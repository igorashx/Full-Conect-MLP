from __future__ import annotations

import os

import pytest

from full_connect_mlp.config import (
    BenchmarkArchitectureConfig,
    BenchmarkExportConfig,
    BenchmarkSuiteConfig,
    DatasetConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
)
from full_connect_mlp.experiments.benchmark import run_benchmark_suite
from full_connect_mlp.experiments.compare_titanic import run_comparison


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("RUN_TITANIC_INTEGRATION") != "1", reason="Titanic integration test is opt-in.")
def test_run_comparison_smoke(tmp_path) -> None:
    config = ExperimentConfig(
        dataset=DatasetConfig(max_examples=256, verify_ssl=False),
        model=ModelConfig(hidden_layers=[16, 8], dropout_rate=0.1),
        training=TrainingConfig(epochs=3, batch_size=32, patience=None, verbose=0, seed=42),
        output_dir=str(tmp_path),
    )

    results = run_comparison(config)

    assert results["classic"]["parameter_count"] > 0
    assert results["extended"]["parameter_count"] > results["classic"]["parameter_count"]
    assert results["classic"]["accuracy"] >= 0.0
    assert results["extended"]["accuracy"] >= 0.0
    assert (tmp_path / "comparison.json").exists()
    assert (tmp_path / "training_curves.png").exists()


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("RUN_BENCHMARK_INTEGRATION") != "1", reason="Multi-dataset benchmark integration test is opt-in.")
def test_run_benchmark_suite_smoke(tmp_path) -> None:
    config = BenchmarkSuiteConfig(
        dataset_names=["titanic", "diabetes", "mnist"],
        seeds=[42],
        output_dir=str(tmp_path),
        architecture_presets={
            "tabular_classification": BenchmarkArchitectureConfig(hidden_layers=[16, 8], dropout_rate=0.1, epochs=2, batch_size=32, verbose=0),
            "regression": BenchmarkArchitectureConfig(hidden_layers=[16, 8], dropout_rate=0.1, epochs=2, batch_size=32, verbose=0),
            "image_classification": BenchmarkArchitectureConfig(hidden_layers=[64, 32], dropout_rate=0.2, epochs=1, batch_size=128, verbose=0),
        },
        max_examples_overrides={"titanic": 256, "diabetes": 300},
        export=BenchmarkExportConfig(csv=True, html=True),
    )

    result = run_benchmark_suite(config)
    summary = result.summary_frame()

    assert set(summary["dataset_name"]) == {"titanic", "diabetes", "mnist"}
    assert set(summary["architecture"]) == {"classic", "extended"}
    assert (tmp_path / "benchmark_summary.csv").exists()
    assert (tmp_path / "benchmark_report.html").exists()
