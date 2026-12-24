"""Decision support: health score, risk level, RUL uncertainty, cost-optimal thresholds, and recommendations."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from src.config import CMAPSS_MAX_RUL, DEFAULT_COST_FALSE_ALARM, DEFAULT_COST_MISSED_FAILURE


def compute_health_score_from_failure_prob(
    failure_prob: float, is_anomaly: bool = False
) -> float:
    """Health score (0-100) from failure probability: 100 * (1 - p), with a 10-pt anomaly penalty."""
    score = 100.0 * (1.0 - float(np.clip(failure_prob, 0.0, 1.0)))
    if is_anomaly:
        score -= 10.0
    return round(float(np.clip(score, 0.0, 100.0)), 2)


def compute_health_score_from_rul(
    rul: float, max_rul: float = CMAPSS_MAX_RUL, is_anomaly: bool = False
) -> float:
    """Health score (0-100) from RUL: 100 * min(rul / max_rul, 1.0), with a 10-pt anomaly penalty."""
    score = 100.0 * min(max(float(rul), 0.0) / max_rul, 1.0)
    if is_anomaly:
        score -= 10.0
    return round(float(np.clip(score, 0.0, 100.0)), 2)


def classify_risk_level(health_score: float) -> str:
    """Map health score (0-100) to risk level: low, medium, high, critical."""
    if health_score >= 75.0:
        return "low"
    if health_score >= 50.0:
        return "medium"
    if health_score >= 25.0:
        return "high"
    return "critical"


def compute_rul_uncertainty(
    rul_pred: float, residual_std: float, z: float = 1.96
) -> Tuple[float, float]:
    """Compute 95% prediction interval [lower, upper] for RUL."""
    lower = max(0.0, float(rul_pred) - z * float(residual_std))
    upper = float(rul_pred) + z * float(residual_std)
    return round(lower, 2), round(upper, 2)


def compute_cost_optimal_threshold(
    cost_missed_failure: float = DEFAULT_COST_MISSED_FAILURE,
    cost_false_alarm: float = DEFAULT_COST_FALSE_ALARM,
) -> float:
    """Bayes-optimal probability threshold: C_FP / (C_FP + C_FN)."""
    total = cost_false_alarm + cost_missed_failure
    if total <= 0:
        return 0.5
    return round(float(np.clip(cost_false_alarm / total, 0.01, 0.99)), 4)


def recommend_maintenance(
    risk_level: str,
    failure_type: str | None = None,
    rul: float | None = None,
    is_anomaly: bool = False,
) -> List[str]:
    """Rule-based maintenance recommendations."""
    recs: List[str] = []

    if risk_level == "critical":
        recs.append("URGENT: Schedule immediate equipment shutdown and inspection.")
    elif risk_level == "high":
        recs.append("Schedule priority maintenance within the next operating shift.")
    elif risk_level == "medium":
        recs.append("Plan preventive maintenance during the next scheduled downtime.")
    else:
        recs.append("Continue normal operation and routine monitoring.")

    if rul is not None:
        if rul <= 15:
            recs.append(f"Estimated RUL is critical ({rul:.1f} cycles): prepare replacement unit.")
        elif rul <= 40:
            recs.append(f"Estimated RUL is low ({rul:.1f} cycles): order spare parts.")

    if failure_type and failure_type != "No Failure":
        type_actions = {
            "TWF": "Tool Wear Failure risk: inspect and replace cutting/wearing tool.",
            "HDF": "Heat Dissipation Failure risk: check cooling system and ambient ventilation.",
            "PWF": "Power Failure risk: inspect power supply, torque load, and drive motor.",
            "OSF": "Overstrain Failure risk: reduce mechanical load and check torque limits.",
            "RNF": "Random Failure risk: perform general diagnostic check.",
        }
        if failure_type in type_actions:
            recs.append(type_actions[failure_type])

    if is_anomaly:
        recs.append("Anomaly detected: sensor pattern deviates from normal operating baseline.")

    return recs
