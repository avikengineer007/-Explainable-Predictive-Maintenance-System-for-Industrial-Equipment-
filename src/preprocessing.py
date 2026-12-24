"""Preprocessing and feature engineering for C-MAPSS and AI4I 2020."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    AI4I_CAT_COLS,
    AI4I_DROP_COLS,
    AI4I_FAILURE_TYPE_COLS,
    AI4I_NUMERIC_COLS,
    AI4I_TARGET_COL,
    CMAPSS_MAX_RUL,
    CMAPSS_SENSOR_COLS,
    CMAPSS_SETTING_COLS,
    RANDOM_STATE,
)


@dataclass
class CmapssProcessed:
    X_train: pd.DataFrame
    y_train: pd.Series
    units_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    units_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    units_test: pd.Series
    scaler: StandardScaler
    feature_cols: List[str]
    dropped_constant_cols: List[str]


@dataclass
class Ai4iProcessed:
    X_train: pd.DataFrame
    y_train: pd.Series
    y_type_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    y_type_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    y_type_test: pd.Series
    scaler: StandardScaler
    feature_cols: List[str]


def _add_cmapss_rul_train(df: pd.DataFrame, max_rul: int = CMAPSS_MAX_RUL) -> pd.DataFrame:
    df = df.copy()
    max_cycles = df.groupby("unit_id")["cycle"].transform("max")
    df["RUL"] = (max_cycles - df["cycle"]).clip(upper=max_rul)
    return df


def _add_cmapss_rul_test(
    df: pd.DataFrame, rul_series: pd.Series, max_rul: int = CMAPSS_MAX_RUL
) -> pd.DataFrame:
    df = df.copy()
    max_cycles = df.groupby("unit_id")["cycle"].transform("max")
    unit_end_rul = df["unit_id"].map(lambda uid: float(rul_series.iloc[int(uid) - 1]))
    df["RUL"] = (unit_end_rul + (max_cycles - df["cycle"])).clip(upper=max_rul)
    return df


def _engineer_cmapss_features(
    df: pd.DataFrame, sensor_cols: List[str], window: int = 5
) -> pd.DataFrame:
    """Create rolling mean, rolling std, trend (diff), and lag features per unit_id."""
    df = df.sort_values(["unit_id", "cycle"]).copy()
    # Handle missing values within each unit
    df[sensor_cols] = df.groupby("unit_id")[sensor_cols].ffill().bfill()

    new_cols = {}
    grouped = df.groupby("unit_id", group_keys=False)
    for col in sensor_cols:
        roll = grouped[col].rolling(window=window, min_periods=1)
        new_cols[f"{col}_rmean_{window}"] = roll.mean().reset_index(level=0, drop=True)
        new_cols[f"{col}_rstd_{window}"] = roll.std().fillna(0.0).reset_index(level=0, drop=True)
        new_cols[f"{col}_trend_{window}"] = grouped[col].diff(periods=1).fillna(0.0)
        new_cols[f"{col}_lag_1"] = grouped[col].shift(1).bfill()

    feat_df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return feat_df


def preprocess_cmapss(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_series: pd.Series,
    val_size: float = 0.2,
    window: int = 5,
) -> CmapssProcessed:
    """Preprocess C-MAPSS data: unit-level split, constant sensor removal, feature engineering, scaling."""
    train_df = _add_cmapss_rul_train(train_df)
    test_df = _add_cmapss_rul_test(test_df, rul_series)

    # Identify constant / near-constant sensors on training data only
    candidate_cols = CMAPSS_SETTING_COLS + CMAPSS_SENSOR_COLS
    stds = train_df[candidate_cols].std()
    dropped_constant_cols = stds[stds < 1e-6].index.tolist()
    active_sensors = [c for c in CMAPSS_SENSOR_COLS if c not in dropped_constant_cols]
    active_settings = [c for c in CMAPSS_SETTING_COLS if c not in dropped_constant_cols]

    train_feat = _engineer_cmapss_features(train_df, active_sensors, window=window)
    test_feat = _engineer_cmapss_features(test_df, active_sensors, window=window)

    exclude_cols = {"unit_id", "cycle", "RUL"} | set(dropped_constant_cols)
    feature_cols = [c for c in train_feat.columns if c not in exclude_cols]

    # Split training data by unit_id to prevent data leakage
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=RANDOM_STATE)
    train_idx, val_idx = next(gss.split(train_feat, train_feat["RUL"], groups=train_feat["unit_id"]))

    tr = train_feat.iloc[train_idx].copy()
    va = train_feat.iloc[val_idx].copy()

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(tr[feature_cols]), columns=feature_cols, index=tr.index
    )
    X_val = pd.DataFrame(
        scaler.transform(va[feature_cols]), columns=feature_cols, index=va.index
    )
    X_test = pd.DataFrame(
        scaler.transform(test_feat[feature_cols]), columns=feature_cols, index=test_feat.index
    )

    return CmapssProcessed(
        X_train=X_train,
        y_train=tr["RUL"].reset_index(drop=True),
        units_train=tr["unit_id"].reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=va["RUL"].reset_index(drop=True),
        units_val=va["unit_id"].reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=test_feat["RUL"].reset_index(drop=True),
        units_test=test_feat["unit_id"].reset_index(drop=True),
        scaler=scaler,
        feature_cols=feature_cols,
        dropped_constant_cols=dropped_constant_cols,
    )


def _extract_ai4i_failure_type(df: pd.DataFrame) -> pd.Series:
    """Map binary failure type indicators to a single multiclass label."""
    def _row_type(row: pd.Series) -> str:
        for col in AI4I_FAILURE_TYPE_COLS:
            if row[col] == 1:
                return col
        return "No Failure"

    return df[AI4I_FAILURE_TYPE_COLS].apply(_row_type, axis=1)


def _engineer_ai4i_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific and rolling features for AI4I without leaking failure labels."""
    df = df.copy()
    # Handle missing values
    for col in AI4I_NUMERIC_COLS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Domain features
    df["temp_diff_K"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["power_W"] = df["Torque [Nm]"] * (df["Rotational speed [rpm]"] * 2 * np.pi / 60.0)
    df["wear_torque_product"] = df["Tool wear [min]"] * df["Torque [Nm]"]

    # Ordinal encode Type: L=0, M=1, H=2
    type_map = {"L": 0, "M": 1, "H": 2}
    df["Type_encoded"] = df["Type"].map(type_map).fillna(0).astype(float)

    # Sanitize column names for XGBoost compatibility (no [, ], <)
    df.columns = [
        c.replace("[", "").replace("]", "").replace("<", "").replace(" ", "_")
        for c in df.columns
    ]
    return df


def preprocess_ai4i(
    df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2
) -> Ai4iProcessed:
    """Preprocess AI4I 2020: drop leaky columns, engineer features, stratified split, scale."""
    y_binary = df[AI4I_TARGET_COL].astype(int)
    y_type = _extract_ai4i_failure_type(df)

    # Drop IDs, target, and leaky failure-type indicator columns
    raw_drop = set(AI4I_DROP_COLS + [AI4I_TARGET_COL] + AI4I_FAILURE_TYPE_COLS + AI4I_CAT_COLS)
    drop_cols = {
        c.replace("[", "").replace("]", "").replace("<", "").replace(" ", "_")
        for c in raw_drop
    }
    feat_df = _engineer_ai4i_features(df)
    feature_cols = [c for c in feat_df.columns if c not in drop_cols]

    X = feat_df[feature_cols]

    X_temp, X_test, y_temp, y_test, yt_temp, yt_test = train_test_split(
        X, y_binary, y_type, test_size=test_size, stratify=y_binary, random_state=RANDOM_STATE
    )
    val_rel = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val, yt_train, yt_val = train_test_split(
        X_temp, y_temp, yt_temp, test_size=val_rel, stratify=y_temp, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_val_s = pd.DataFrame(scaler.transform(X_val), columns=feature_cols)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

    return Ai4iProcessed(
        X_train=X_train_s,
        y_train=y_train.reset_index(drop=True),
        y_type_train=yt_train.reset_index(drop=True),
        X_val=X_val_s,
        y_val=y_val.reset_index(drop=True),
        y_type_val=yt_val.reset_index(drop=True),
        X_test=X_test_s,
        y_test=y_test.reset_index(drop=True),
        y_type_test=yt_test.reset_index(drop=True),
        scaler=scaler,
        feature_cols=feature_cols,
    )
