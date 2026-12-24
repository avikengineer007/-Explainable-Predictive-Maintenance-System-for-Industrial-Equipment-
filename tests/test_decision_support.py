"""Tests for decision support and drift/validation."""

import pandas as pd
import pytest

from src.decision_support import (
    classify_risk_level,
    compute_cost_optimal_threshold,
    compute_health_score_from_failure_prob,
    compute_health_score_from_rul,
    compute_rul_uncertainty,
    recommend_maintenance,
)
from src.drift import detect_drift, validate_input_dataframe


def test_health_score_and_risk_levels():
    assert compute_health_score_from_failure_prob(0.0) == 100.0
    assert compute_health_score_from_failure_prob(1.0) == 0.0
    assert compute_health_score_from_failure_prob(0.1, is_anomaly=True) == 80.0

    assert compute_health_score_from_rul(125.0) == 100.0
    assert compute_health_score_from_rul(0.0) == 0.0

    assert classify_risk_level(85) == "low"
    assert classify_risk_level(60) == "medium"
    assert classify_risk_level(35) == "high"
    assert classify_risk_level(10) == "critical"


def test_rul_uncertainty_and_cost_threshold():
    low, high = compute_rul_uncertainty(10.0, residual_std=8.0)
    assert low == 0.0
    assert high > 10.0

    thresh = compute_cost_optimal_threshold(cost_missed_failure=5000.0, cost_false_alarm=200.0)
    assert 0.01 < thresh < 0.1


def test_recommendations_and_validation():
    recs = recommend_maintenance("critical", failure_type="HDF", rul=10.0, is_anomaly=True)
    assert len(recs) >= 3

    df = pd.DataFrame({"a": [1.0], "b": [-5.0]})
    with pytest.raises(ValueError):
        validate_input_dataframe(df, required_cols=["a", "b"], non_negative_cols=["b"])

    ref = {"a": {"mean": 0.0, "std": 1.0}, "b": {"mean": 0.0, "std": 1.0}, "c": {"mean": 0.0, "std": 1.0}}
    drifted, cols = detect_drift(pd.DataFrame({"a": [10.0], "b": [10.0], "c": [10.0]}), ref)
    assert drifted is True
    assert len(cols) == 3
