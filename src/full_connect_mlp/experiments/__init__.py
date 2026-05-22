from __future__ import annotations

from typing import Any


def run_comparison(*args: Any, **kwargs: Any) -> Any:
	from full_connect_mlp.experiments.compare_titanic import run_comparison as _run_comparison

	return _run_comparison(*args, **kwargs)


def run_benchmark_suite(*args: Any, **kwargs: Any) -> Any:
	from full_connect_mlp.experiments.benchmark import run_benchmark_suite as _run_benchmark_suite

	return _run_benchmark_suite(*args, **kwargs)


def main(*args: Any, **kwargs: Any) -> Any:
	from full_connect_mlp.experiments.compare_titanic import main as _main

	return _main(*args, **kwargs)


def benchmark_main(*args: Any, **kwargs: Any) -> Any:
	from full_connect_mlp.experiments.benchmark import main as _main

	return _main(*args, **kwargs)


__all__ = ["benchmark_main", "main", "run_benchmark_suite", "run_comparison"]
