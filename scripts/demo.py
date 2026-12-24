"""Demo script showcasing both pipelines, SHAP explanations, and decision support."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.anomaly import score_anomalies
from src.config import AI4I_MODELS_DIR, CMAPSS_MODELS_DIR
from src.data_loader import load_ai4i_data, load_cmapss_data
from src.decision_support import (
    classify_risk_level,
    compute_health_score_from_failure_prob,
    compute_health_score_from_rul,
    compute_rul_uncertainty,
    recommend_maintenance,
)
from src.explainability import explain_single_prediction
from src.preprocessing import _engineer_ai4i_features, _engineer_cmapss_features


def main() -> None:
    print("=== Explainable Predictive Maintenance Demo ===\n")

    # 1. AI4I Demo
    ai4i_df = load_ai4i_data()
    sample = ai4i_df[ai4i_df["Machine failure"] == 1].iloc[[0]]
    xgb_f = joblib.load(AI4I_MODELS_DIR / "xgb_failure.joblib")
    scaler_f = joblib.load(AI4I_MODELS_DIR / "scaler.joblib")
    iso_f = joblib.load(AI4I_MODELS_DIR / "isolation_forest.joblib")
    meta_f = json.loads((AI4I_MODELS_DIR / "metadata.json").read_text())

    feat_f = _engineer_ai4i_features(sample)
    X_f_raw = feat_f[meta_f["feature_cols"]]
    X_f_scaled = pd.DataFrame(scaler_f.transform(X_f_raw), columns=meta_f["feature_cols"])
    prob = float(xgb_f.predict_proba(X_f_scaled)[0, 1])
    is_anom = bool(score_anomalies(iso_f, X_f_scaled)["is_anomaly"][0])
    health = compute_health_score_from_failure_prob(prob, is_anomaly=is_anom)
    risk = classify_risk_level(health)
    exp = explain_single_prediction(xgb_f, X_f_scaled, x_row_raw=X_f_raw.iloc[0], target_type="failure")
    recs = recommend_maintenance(risk, is_anomaly=is_anom)

    print(f"[AI4I Failure Sample] Prob={prob:.3f} | Health={health}/100 | Risk={risk.upper()}")
    print(f"  Explanation: {exp['plain_english']}")
    print(f"  Recommendations: {recs}\n")

    # 2. C-MAPSS Demo
    _, test_df, _ = load_cmapss_data(subset="FD001")
    unit_df = test_df[test_df["unit_id"] == 1].sort_values("cycle")
    xgb_r = joblib.load(CMAPSS_MODELS_DIR / "xgb_rul.joblib")
    scaler_r = joblib.load(CMAPSS_MODELS_DIR / "scaler.joblib")
    iso_r = joblib.load(CMAPSS_MODELS_DIR / "isolation_forest.joblib")
    meta_r = json.loads((CMAPSS_MODELS_DIR / "metadata.json").read_text())

    active_sensors = [c for c in [f"s_{i}" for i in range(1, 22)] if c not in meta_r["dropped_constant_cols"]]
    feat_r = _engineer_cmapss_features(unit_df, active_sensors, window=5)
    X_r_raw = feat_r[meta_r["feature_cols"]].iloc[[-1]]
    X_r_scaled = pd.DataFrame(scaler_r.transform(X_r_raw), columns=meta_r["feature_cols"])
    rul = float(np.clip(xgb_r.predict(X_r_scaled)[0], 0.0, None))
    ci_low, ci_high = compute_rul_uncertainty(rul, meta_r["residual_std"])
    is_anom_r = bool(score_anomalies(iso_r, X_r_scaled)["is_anomaly"][0])
    health_r = compute_health_score_from_rul(rul, is_anomaly=is_anom_r)
    risk_r = classify_risk_level(health_r)
    exp_r = explain_single_prediction(xgb_r, X_r_scaled, x_row_raw=X_r_raw.iloc[0], target_type="rul")
    recs_r = recommend_maintenance(risk_r, rul=rul, is_anomaly=is_anom_r)

    print(f"[C-MAPSS Engine 1] RUL={rul:.1f} cycles (95% CI: [{ci_low}, {ci_high}]) | Health={health_r}/100 | Risk={risk_r.upper()}")
    print(f"  Explanation: {exp_r['plain_english']}")
    print(f"  Recommendations: {recs_r}")


if __name__ == "__main__":
    main()
