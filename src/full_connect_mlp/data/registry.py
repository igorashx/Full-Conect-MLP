from __future__ import annotations

from dataclasses import replace
from typing import Any

from full_connect_mlp.data.base import DatasetBundle, DatasetDescriptor, DatasetLoader
from full_connect_mlp.data.image_loaders import KerasImageDatasetLoader
from full_connect_mlp.data.sklearn_loaders import SklearnDatasetLoader
from full_connect_mlp.data.titanic import TitanicDatasetConfig, prepare_titanic_data


class TitanicDatasetLoader(DatasetLoader):
    def load(
        self,
        descriptor: DatasetDescriptor,
        *,
        validation_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42,
        max_examples: int | None = None,
        **kwargs: Any,
    ) -> DatasetBundle:
        config = TitanicDatasetConfig(
            validation_size=validation_size,
            test_size=test_size,
            random_state=random_state,
            max_examples=max_examples,
            verify_ssl=bool(kwargs.get("verify_ssl", descriptor.loader_options.get("verify_ssl", False))),
            categorical_numeric_threshold=int(
                kwargs.get(
                    "categorical_numeric_threshold",
                    descriptor.loader_options.get("categorical_numeric_threshold", 12),
                )
            ),
            high_cardinality_threshold=int(
                kwargs.get("high_cardinality_threshold", descriptor.loader_options.get("high_cardinality_threshold", 20))
            ),
            drop_missing_ratio=float(
                kwargs.get("drop_missing_ratio", descriptor.loader_options.get("drop_missing_ratio", 0.6))
            ),
            drop_columns=list(kwargs.get("drop_columns", descriptor.loader_options.get("drop_columns", []))),
        )
        bundle = prepare_titanic_data(config)
        return DatasetBundle(
            name=descriptor.name,
            group=descriptor.group,
            task_type=descriptor.task_type,
            X_train=bundle.X_train,
            X_val=bundle.X_val,
            X_test=bundle.X_test,
            y_train=bundle.y_train,
            y_val=bundle.y_val,
            y_test=bundle.y_test,
            feature_names=bundle.feature_names,
            target_names=["did_not_survive", "survived"],
            metadata={
                "source": descriptor.source,
                "preprocessor": bundle.preprocessor,
                "train_frame": bundle.train_frame,
                "val_frame": bundle.val_frame,
                "test_frame": bundle.test_frame,
                "output_dim": 1,
            },
        )


_LOADERS: dict[str, DatasetLoader] = {
    "titanic": TitanicDatasetLoader(),
    "sklearn": SklearnDatasetLoader(),
    "keras_image": KerasImageDatasetLoader(),
}

_CATALOG: dict[str, DatasetDescriptor] = {
    "titanic": DatasetDescriptor(
        name="titanic",
        group="tabular_classification",
        task_type="binary_classification",
        source="tfds",
        loader_key="titanic",
        description="Open Titanic survival classification benchmark with mixed categorical and numeric features.",
        default_hidden_layers=(64, 32),
        recommended_epochs=40,
        recommended_batch_size=32,
        loader_options={"verify_ssl": False},
    ),
    "breast_cancer": DatasetDescriptor(
        name="breast_cancer",
        group="tabular_classification",
        task_type="binary_classification",
        source="sklearn",
        loader_key="sklearn",
        description="Breast cancer diagnosis dataset with numeric tabular features.",
        default_hidden_layers=(64, 32),
        recommended_epochs=35,
        recommended_batch_size=32,
        loader_options={"dataset_key": "breast_cancer"},
    ),
    "wine": DatasetDescriptor(
        name="wine",
        group="tabular_classification",
        task_type="multiclass_classification",
        source="sklearn",
        loader_key="sklearn",
        description="Wine recognition dataset for multiclass numeric classification.",
        default_hidden_layers=(64, 32),
        recommended_epochs=45,
        recommended_batch_size=16,
        loader_options={"dataset_key": "wine"},
    ),
    "diabetes": DatasetDescriptor(
        name="diabetes",
        group="regression",
        task_type="regression",
        source="sklearn",
        loader_key="sklearn",
        description="Diabetes progression regression dataset with numeric features.",
        default_hidden_layers=(64, 32),
        recommended_epochs=50,
        recommended_batch_size=32,
        loader_options={"dataset_key": "diabetes"},
    ),
    "california_housing": DatasetDescriptor(
        name="california_housing",
        group="regression",
        task_type="regression",
        source="sklearn",
        loader_key="sklearn",
        description="California housing regression dataset fetched through scikit-learn.",
        default_hidden_layers=(128, 64),
        recommended_epochs=40,
        recommended_batch_size=64,
        optional=True,
        loader_options={"dataset_key": "california_housing"},
    ),
    "mnist": DatasetDescriptor(
        name="mnist",
        group="image_classification",
        task_type="multiclass_classification",
        source="keras",
        loader_key="keras_image",
        description="MNIST handwritten digit classification benchmark flattened for MLP input.",
        default_hidden_layers=(256, 128),
        recommended_epochs=18,
        recommended_batch_size=128,
        loader_options={"dataset_key": "mnist", "max_train_examples": 12000, "max_test_examples_default": 2000},
    ),
    "fashion_mnist": DatasetDescriptor(
        name="fashion_mnist",
        group="image_classification",
        task_type="multiclass_classification",
        source="keras",
        loader_key="keras_image",
        description="Fashion-MNIST classification benchmark flattened for MLP input.",
        default_hidden_layers=(256, 128),
        recommended_epochs=18,
        recommended_batch_size=128,
        loader_options={
            "dataset_key": "fashion_mnist",
            "max_train_examples": 12000,
            "max_test_examples_default": 2000,
        },
    ),
    "cifar10": DatasetDescriptor(
        name="cifar10",
        group="image_classification",
        task_type="multiclass_classification",
        source="keras",
        loader_key="keras_image",
        description="CIFAR-10 image classification benchmark flattened for MLP input.",
        default_hidden_layers=(256, 128),
        recommended_epochs=16,
        recommended_batch_size=128,
        loader_options={"dataset_key": "cifar10", "max_train_examples": 10000, "max_test_examples_default": 2000},
    ),
}


def get_dataset_catalog(include_optional: bool = True) -> dict[str, DatasetDescriptor]:
    if include_optional:
        return dict(_CATALOG)
    return {name: descriptor for name, descriptor in _CATALOG.items() if not descriptor.optional}


def list_registered_datasets(group: str | None = None, include_optional: bool = True) -> list[DatasetDescriptor]:
    descriptors = list(get_dataset_catalog(include_optional=include_optional).values())
    if group is None:
        return descriptors
    return [descriptor for descriptor in descriptors if descriptor.group == group]


def get_dataset_descriptor(name: str) -> DatasetDescriptor:
    if name not in _CATALOG:
        raise KeyError(f"Unknown dataset: {name}")
    return _CATALOG[name]


def load_registered_dataset(
    name: str,
    *,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    max_examples: int | None = None,
    **kwargs: Any,
) -> DatasetBundle:
    descriptor = get_dataset_descriptor(name)
    loader = _LOADERS[descriptor.loader_key]
    merged_kwargs = dict(descriptor.loader_options)
    merged_kwargs.update(kwargs)
    return loader.load(
        descriptor,
        validation_size=validation_size,
        test_size=test_size,
        random_state=random_state,
        max_examples=max_examples,
        **merged_kwargs,
    )


def clone_descriptor(name: str, **updates: Any) -> DatasetDescriptor:
    return replace(get_dataset_descriptor(name), **updates)
