from __future__ import annotations

from full_connect_mlp.layers import Dense, Dropout
from full_connect_mlp.models import ClassicMLP, ExtendedMLP


def _layer_stack() -> list[object]:
    return [
        Dense(8, activation="relu", input_dim=4),
        Dropout(0.1),
        Dense(4, activation="relu"),
        Dense(1, activation="sigmoid"),
    ]


def test_classic_connectivity_uses_previous_stage_only() -> None:
    model = ClassicMLP(_layer_stack())
    model.build()

    sources = [stage.source_names for stage in model.connectivity_plan.stages]

    assert sources == [("input",), ("stage_0",), ("stage_1",)]


def test_extended_connectivity_uses_all_previous_sources() -> None:
    model = ExtendedMLP(_layer_stack())
    model.build()

    sources = [stage.source_names for stage in model.connectivity_plan.stages]

    assert sources == [
        ("input",),
        ("input", "stage_0"),
        ("input", "stage_0", "stage_1"),
    ]


def test_extended_parameter_count_exceeds_classic() -> None:
    classic = ClassicMLP(_layer_stack())
    extended = ExtendedMLP(_layer_stack())
    classic.build()
    extended.build()

    assert classic.parameter_count == 81
    assert extended.parameter_count == 109
    assert extended.parameter_count > classic.parameter_count
