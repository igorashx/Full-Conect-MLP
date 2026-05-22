from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class InputSlice:
    source_index: int
    source_name: str
    start: int
    stop: int
    width: int


@dataclass(frozen=True, slots=True)
class StageConnectivity:
    stage_index: int
    dense_name: str
    source_indices: tuple[int, ...]
    source_names: tuple[str, ...]
    input_slices: tuple[InputSlice, ...]
    effective_input_dim: int
    output_dim: int

    def describe_sources(self) -> str:
        return ", ".join(self.source_names)


@dataclass(frozen=True, slots=True)
class ConnectivityPlan:
    architecture: str
    input_dim: int
    stages: tuple[StageConnectivity, ...]

    def describe(self) -> list[str]:
        return [
            f"stage_{stage.stage_index}: {stage.describe_sources()} -> {stage.dense_name} ({stage.effective_input_dim} -> {stage.output_dim})"
            for stage in self.stages
        ]


def _source_name(source_index: int) -> str:
    return "input" if source_index == 0 else f"stage_{source_index - 1}"


def build_connectivity(architecture: str, input_dim: int, dense_layers: Sequence[object]) -> ConnectivityPlan:
    if architecture not in {"classic", "extended"}:
        raise ValueError(f"Unsupported architecture: {architecture}")
    stages: list[StageConnectivity] = []
    source_widths: dict[int, int] = {0: int(input_dim)}
    for stage_index, dense_layer in enumerate(dense_layers):
        if architecture == "classic":
            source_indices = (0,) if stage_index == 0 else (stage_index,)
        else:
            source_indices = tuple(range(stage_index + 1))
        start = 0
        slices: list[InputSlice] = []
        for source_index in source_indices:
            width = source_widths[source_index]
            slices.append(
                InputSlice(
                    source_index=source_index,
                    source_name=_source_name(source_index),
                    start=start,
                    stop=start + width,
                    width=width,
                )
            )
            start += width
        output_dim = int(getattr(dense_layer, "units"))
        stage = StageConnectivity(
            stage_index=stage_index,
            dense_name=str(getattr(dense_layer, "name", f"dense_{stage_index}")),
            source_indices=source_indices,
            source_names=tuple(item.source_name for item in slices),
            input_slices=tuple(slices),
            effective_input_dim=start,
            output_dim=output_dim,
        )
        stages.append(stage)
        source_widths[stage_index + 1] = output_dim
    return ConnectivityPlan(architecture=architecture, input_dim=int(input_dim), stages=tuple(stages))
