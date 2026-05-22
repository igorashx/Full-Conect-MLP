"""Public package interface for the extended MLP project."""

from full_connect_mlp.layers import Dense, Dropout
from full_connect_mlp.models import ClassicMLP, ExtendedMLP

__all__ = [
	"available_datasets",
	"BenchmarkNotebookSession",
	"ClassicMLP",
	"default_architecture_presets",
	"Dense",
	"Dropout",
	"ExtendedMLP",
]


def __getattr__(name: str):
	if name in {"BenchmarkNotebookSession", "available_datasets", "default_architecture_presets"}:
		from full_connect_mlp import notebook_api as _notebook_api

		return getattr(_notebook_api, name)
	raise AttributeError(f"module 'full_connect_mlp' has no attribute {name!r}")
