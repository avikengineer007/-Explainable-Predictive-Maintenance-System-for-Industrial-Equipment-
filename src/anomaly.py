"""Anomaly detection using Isolation Forest."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.config import RANDOM_STATE


def train_isolation_forest(
    X_normal: pd.DataFrame, contamination: float = 0.03
) -> IsolationForest:
    """Train an Isolation Forest on normal/healthy training samples."""
    iso = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso.fit(X_normal)
    return iso


def score_anomalies(model: IsolationForest, X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return binary anomaly flags (1=anomaly, 0=normal) and anomaly scores."""
    preds = model.predict(X)  # -1 for anomaly, 1 for normal
    is_anomaly = (preds == -1).astype(int)
    # decision_function: higher = more normal; negate so higher = more anomalous
    anomaly_score = -model.decision_function(X)
    return {"is_anomaly": is_anomaly, "anomaly_score": anomaly_score}
