"""Input validation and data drift detection."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def compute_reference_stats(X_train: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute per-feature mean and std from training data for drift monitoring."""
    stats: Dict[str, Dict[str, float]] = {}
    for col in X_train.columns:
        stats[col] = {
            "mean": float(X_train[col].mean()),
            "std": max(float(X_train[col].std()), 1e-6),
        }
    return stats


def detect_drift(
    X_new: pd.DataFrame,
    ref_stats: Dict[str, Dict[str, float]],
    z_threshold: float = 3.0,
    max_drifted_frac: float = 0.25,
) -> Tuple[bool, List[str]]:
    """Warn when new data differs greatly from training data (mean |z| > z_threshold)."""
    drifted_features: List[str] = []
    for col, ref in ref_stats.items():
        if col not in X_new.columns:
            continue
        z = np.abs((X_new[col].mean() - ref["mean"]) / ref["std"])
        if z > z_threshold:
            drifted_features.append(col)

    is_drifted = (len(drifted_features) / max(len(ref_stats), 1)) > max_drifted_frac or len(
        drifted_features
    ) >= 3
    return is_drifted, drifted_features


def validate_input_dataframe(
    df: pd.DataFrame, required_cols: List[str], non_negative_cols: List[str] | None = None
) -> None:
    """Validate incoming DataFrame columns, emptiness, NaNs, and physical bounds."""
    if df.empty:
        raise ValueError("Input data is empty.")
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[required_cols].isna().all(axis=None):
        raise ValueError("All values in required columns are NaN.")
    if non_negative_cols:
        for col in non_negative_cols:
            if col in df.columns and (df[col] < 0).any():
                raise ValueError(f"Impossible negative values detected in column '{col}'.")
