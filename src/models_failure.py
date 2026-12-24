"""Failure prediction and failure-type classification models for AI4I 2020."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.config import RANDOM_STATE


@dataclass
class ClassificationMetrics:
    precision: float
    recall: float
    f1: float
    pr_auc: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "pr_auc": round(self.pr_auc, 4),
        }


def evaluate_binary_classifier(
    model: Any, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5
) -> ClassificationMetrics:
    """Compute precision, recall, F1, and PR-AUC."""
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    return ClassificationMetrics(
        precision=float(precision_score(y, preds, zero_division=0)),
        recall=float(recall_score(y, preds, zero_division=0)),
        f1=float(f1_score(y, preds, zero_division=0)),
        pr_auc=float(average_precision_score(y, probs)),
    )


def train_failure_models(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series
) -> Dict[str, Dict[str, Any]]:
    """Train Logistic Regression, Random Forest, and XGBoost for binary failure prediction."""
    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        val_metrics = evaluate_binary_classifier(model, X_val, y_val)
        results[name] = {
            "model": model,
            "val_metrics": val_metrics.to_dict(),
        }
    return results


def train_failure_type_model(
    X_train: pd.DataFrame, y_type_train: pd.Series
) -> Tuple[XGBClassifier, LabelEncoder]:
    """Train a multiclass XGBoost classifier for failure-type prediction."""
    le = LabelEncoder()
    y_enc = le.fit_transform(y_type_train)
    clf = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_enc)
    return clf, le
