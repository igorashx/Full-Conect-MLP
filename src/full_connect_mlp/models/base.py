from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import tensorflow as tf

from full_connect_mlp.core.losses import LossFn, resolve_loss
from full_connect_mlp.core.metrics import normalize_metric_names
from full_connect_mlp.core.optimizers import resolve_optimizer
from full_connect_mlp.core.tasks import TaskSpec, resolve_task
from full_connect_mlp.layers.base import BaseLayer
from full_connect_mlp.layers.dense import Dense
from full_connect_mlp.models.connectivity import ConnectivityPlan, build_connectivity

if TYPE_CHECKING:
    from full_connect_mlp.training.history import History


@dataclass(slots=True)
class LayerStage:
    dense: Dense
    post_layers: list[BaseLayer]

    @property
    def output_dim(self) -> int:
        return self.dense.units


class BaseMLP:
    architecture = "base"

    def __init__(
        self,
        layers: list[BaseLayer],
        input_dim: int | None = None,
        name: str | None = None,
        seed: int = 42,
    ) -> None:
        if not layers:
            raise ValueError("At least one layer must be provided.")
        self.name = name or self.__class__.__name__
        self.seed = seed
        self.input_dim = input_dim or self._infer_input_dim(layers)
        self.layers = [layer.clone() for layer in layers]
        self.stages = self._group_layers(self.layers)
        self.connectivity_plan: ConnectivityPlan | None = None
        self.task: TaskSpec = resolve_task()
        self.loss_fn: LossFn | None = None
        self.loss_name: str | None = None
        self.metric_names: list[str] = list(self.task.default_metrics)
        self.optimizer: tf.optimizers.Optimizer | None = None
        self.optimizer_name: str | None = None
        self.learning_rate: float | None = None
        self.compiled = False
        self.built = False
        self.history_: History | None = None
        self.last_fit_duration: float | None = None

    def _infer_input_dim(self, layers: list[BaseLayer]) -> int | None:
        for layer in layers:
            if isinstance(layer, Dense) and layer.declared_input_dim is not None:
                return int(layer.declared_input_dim)
        return None

    def _group_layers(self, layers: list[BaseLayer]) -> list[LayerStage]:
        stages: list[LayerStage] = []
        current_dense: Dense | None = None
        current_post_layers: list[BaseLayer] = []
        for layer in layers:
            if isinstance(layer, Dense):
                if current_dense is not None:
                    stages.append(LayerStage(dense=current_dense, post_layers=current_post_layers))
                current_dense = layer
                current_post_layers = []
                continue
            if current_dense is None:
                raise ValueError("The first declarative layer must be a Dense layer.")
            current_post_layers.append(layer)
        if current_dense is None:
            raise ValueError("At least one Dense layer must be present.")
        stages.append(LayerStage(dense=current_dense, post_layers=current_post_layers))
        return stages

    def build(self, input_dim: int | None = None) -> BaseMLP:
        effective_input_dim = input_dim or self.input_dim
        if effective_input_dim is None:
            raise ValueError("input_dim must be provided either on the model or the first Dense layer.")
        effective_input_dim = int(effective_input_dim)
        if self.built:
            if self.input_dim != effective_input_dim:
                raise ValueError(
                    f"Model {self.name} is already built for input_dim={self.input_dim}, received {effective_input_dim}."
                )
            return self
        self.input_dim = effective_input_dim
        dense_layers = [stage.dense for stage in self.stages]
        self.connectivity_plan = build_connectivity(self.architecture, effective_input_dim, dense_layers)
        for stage, stage_plan in zip(self.stages, self.connectivity_plan.stages):
            stage.dense.build(stage_plan.effective_input_dim)
            current_dim = stage.dense.output_dim or stage.output_dim
            for layer in stage.post_layers:
                layer.build(int(current_dim))
                current_dim = layer.output_dim or current_dim
        self.built = True
        return self

    def compile(
        self,
        optimizer: str | tf.optimizers.Optimizer = "adam",
        loss: str | LossFn | None = None,
        metrics: list[str] | None = None,
        learning_rate: float = 1e-3,
        task: str | TaskSpec | None = None,
        **optimizer_kwargs: Any,
    ) -> BaseMLP:
        self.task = resolve_task(task or self.task)
        output_units = self.stages[-1].dense.units
        if self.task.task_type == "multiclass_classification" and output_units < 2:
            raise ValueError("Multiclass classification requires the output Dense layer to have at least 2 units.")
        if self.task.task_type in {"binary_classification", "regression"} and output_units != 1:
            raise ValueError(f"Task '{self.task.task_type}' requires the output Dense layer to have exactly 1 unit.")
        self.optimizer = resolve_optimizer(optimizer, learning_rate=learning_rate, **optimizer_kwargs)
        self.optimizer_name = optimizer if isinstance(optimizer, str) else optimizer.__class__.__name__
        resolved_loss = loss or self.task.default_loss
        self.loss_fn = resolve_loss(resolved_loss)
        self.loss_name = resolved_loss if isinstance(resolved_loss, str) else getattr(resolved_loss, "__name__", "custom_loss")
        self.metric_names = normalize_metric_names(metrics or self.task.default_metrics)
        self.learning_rate = learning_rate
        self.compiled = True
        return self

    def _ensure_compiled(self) -> None:
        if not self.compiled or self.optimizer is None or self.loss_fn is None:
            raise RuntimeError("Model must be compiled before training or evaluation.")

    def _ensure_built_from_inputs(self, inputs: np.ndarray | tf.Tensor) -> None:
        if self.built:
            return
        shape = tuple(inputs.shape)
        if len(shape) < 2 or shape[-1] is None:
            raise ValueError("Could not infer input dimensionality from inputs.")
        self.build(int(shape[-1]))

    def forward(self, inputs: np.ndarray | tf.Tensor, training: bool = False, return_intermediates: bool = False) -> Any:
        self._ensure_built_from_inputs(inputs)
        if self.connectivity_plan is None:
            raise RuntimeError("Connectivity plan is not available. Did the model finish building?")
        tensor = tf.cast(tf.convert_to_tensor(inputs), tf.float32)
        sources: list[tf.Tensor] = [tensor]
        intermediates: list[dict[str, Any]] = []
        current = tensor
        for stage, stage_plan in zip(self.stages, self.connectivity_plan.stages):
            stage_inputs = [sources[source_index] for source_index in stage_plan.source_indices]
            stage_input = stage_inputs[0] if len(stage_inputs) == 1 else tf.concat(stage_inputs, axis=-1)
            dense_output = stage.dense.forward(stage_input, training=training)
            current = dense_output
            for layer in stage.post_layers:
                current = layer.forward(current, training=training)
            sources.append(current)
            intermediates.append(
                {
                    "stage_index": stage_plan.stage_index,
                    "source_names": stage_plan.source_names,
                    "stage_input": stage_input,
                    "dense_output": dense_output,
                    "output": current,
                }
            )
        if return_intermediates:
            return current, intermediates
        return current

    def __call__(self, inputs: np.ndarray | tf.Tensor, training: bool = False) -> tf.Tensor:
        return self.forward(inputs, training=training)

    @property
    def trainable_variables(self) -> list[tf.Variable]:
        variables: list[tf.Variable] = []
        for stage in self.stages:
            variables.extend(stage.dense.trainable_variables)
            for layer in stage.post_layers:
                variables.extend(layer.trainable_variables)
        return variables

    @property
    def parameter_count(self) -> int:
        return sum(layer.parameter_count for layer in self.layers)

    def get_weights_snapshot(self) -> list[np.ndarray]:
        return [variable.numpy().copy() for variable in self.trainable_variables]

    def set_weights_snapshot(self, weights: list[np.ndarray]) -> None:
        for variable, value in zip(self.trainable_variables, weights):
            variable.assign(value)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 1,
        batch_size: int = 32,
        validation_data: tuple[np.ndarray, np.ndarray] | None = None,
        validation_split: float = 0.0,
        shuffle: bool = True,
        patience: int | None = None,
        verbose: int = 1,
        seed: int | None = None,
    ) -> History:
        self._ensure_compiled()
        from full_connect_mlp.training.trainer import Trainer

        trainer = Trainer()
        history = trainer.fit(
            self,
            X,
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            validation_split=validation_split,
            shuffle=shuffle,
            patience=patience,
            verbose=verbose,
            seed=seed,
        )
        self.history_ = history
        return history

    def evaluate(self, X: np.ndarray, y: np.ndarray, batch_size: int = 32, verbose: int = 1) -> dict[str, float]:
        self._ensure_compiled()
        from full_connect_mlp.training.trainer import Trainer

        return Trainer().evaluate(self, X, y, batch_size=batch_size, verbose=verbose)

    def predict(self, X: np.ndarray, batch_size: int = 32) -> np.ndarray:
        self._ensure_built_from_inputs(X)
        X_array = np.asarray(X, dtype=np.float32)
        outputs: list[np.ndarray] = []
        for start in range(0, len(X_array), batch_size):
            batch = X_array[start : start + batch_size]
            predictions = self.forward(batch, training=False)
            outputs.append(predictions.numpy())
        return np.concatenate(outputs, axis=0)

    def summary(self, print_fn: Any = print) -> str:
        if not self.built:
            self.build(self.input_dim)
        if self.connectivity_plan is None:
            raise RuntimeError("Connectivity plan is not available.")
        lines = [
            f"Model: {self.name}",
            f"Architecture: {self.architecture}",
            f"Task: {self.task.task_type}",
            f"Input dim: {self.input_dim}",
        ]
        total_params = 0
        for stage, stage_plan in zip(self.stages, self.connectivity_plan.stages):
            dense_params = stage.dense.parameter_count
            total_params += dense_params
            lines.append(
                " | ".join(
                    [
                        f"stage_{stage_plan.stage_index}",
                        f"sources={stage_plan.describe_sources()}",
                        f"shape={stage_plan.effective_input_dim}->{stage_plan.output_dim}",
                        f"params={dense_params}",
                    ]
                )
            )
            for post_layer in stage.post_layers:
                lines.append(f"  post={post_layer.name} ({post_layer.__class__.__name__})")
        lines.append(f"Total params: {total_params}")
        summary_text = "\n".join(lines)
        if print_fn is not None:
            print_fn(summary_text)
        return summary_text
