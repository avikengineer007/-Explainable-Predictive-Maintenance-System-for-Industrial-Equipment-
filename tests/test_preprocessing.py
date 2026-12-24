"""Tests for preprocessing pipelines."""

import numpy as np
import pandas as pd

from src.config import AI4I_FAILURE_TYPE_COLS, AI4I_TARGET_COL
from src.data_loader import load_ai4i_data, load_cmapss_data
from src.preprocessing import preprocess_ai4i, preprocess_cmapss


def test_ai4i_no_leakage_and_scaling():
    df = load_ai4i_data()
    proc = preprocess_ai4i(df)

    for leaky in AI4I_FAILURE_TYPE_COLS + [AI4I_TARGET_COL, "UDI", "Product_ID"]:
        assert leaky not in proc.feature_cols

    assert len(proc.X_train) > 0
    assert len(proc.X_test) > 0
    # Training features should be approximately zero-mean, unit-std
    assert np.allclose(proc.X_train.mean().values, 0.0, atol=1e-5)


def test_cmapss_unit_split_and_features():
    train_df, test_df, rul_series = load_cmapss_data(subset="FD001")
    proc = preprocess_cmapss(train_df, test_df, rul_series)

    train_units = set(proc.units_train.unique())
    val_units = set(proc.units_val.unique())
    assert train_units.isdisjoint(val_units), "Engine units leaked between train and val!"
    assert len(proc.dropped_constant_cols) > 0
    assert any("_rmean_" in c for c in proc.feature_cols)
    assert any("_lag_1" in c for c in proc.feature_cols)
