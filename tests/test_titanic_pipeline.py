from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from full_connect_mlp.data.titanic import TitanicDatasetConfig, TitanicPreprocessor, prepare_titanic_data


def test_preprocessor_drops_leakage_columns_and_encodes_categories() -> None:
    frame = pd.DataFrame(
        {
            "age": [22.0, 38.0, np.nan, 35.0],
            "fare": [7.25, 71.28, 7.92, 53.10],
            "sex": [0, 1, 1, 0],
            "pclass": [2, 0, 2, 1],
            "boat": ["1", "Unknown", "Unknown", "3"],
            "ticket": ["A/5 21171", "PC 17599", "STON/O2. 3101282", "113803"],
        }
    )
    preprocessor = TitanicPreprocessor(drop_columns=["boat", "ticket"])

    transformed = preprocessor.fit_transform(frame)

    assert transformed.shape[0] == 4
    assert "boat" in preprocessor.dropped_columns
    assert "ticket" in preprocessor.dropped_columns
    assert "sex" in preprocessor.categorical_columns
    assert "pclass" in preprocessor.categorical_columns
    assert "age" in preprocessor.numeric_columns
    assert "fare" in preprocessor.numeric_columns


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("RUN_TITANIC_INTEGRATION") != "1", reason="Titanic integration test is opt-in.")
def test_prepare_titanic_data_smoke() -> None:
    bundle = prepare_titanic_data(TitanicDatasetConfig(max_examples=256, verify_ssl=False))

    assert bundle.X_train.shape[0] > 0
    assert bundle.X_val.shape[0] > 0
    assert bundle.X_test.shape[0] > 0
    assert bundle.X_train.shape[1] == bundle.X_val.shape[1] == bundle.X_test.shape[1]
    assert len(bundle.feature_names) == bundle.X_train.shape[1]
    assert set(bundle.preprocessor.dropped_columns) >= {"boat", "body", "cabin", "home.dest", "name", "ticket"}
