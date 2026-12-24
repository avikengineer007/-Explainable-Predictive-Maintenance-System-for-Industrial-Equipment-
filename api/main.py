"""FastAPI backend for Explainable Predictive Maintenance System."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.anomaly import score_anomalies
from src.config import AI4I_MODELS_DIR, CMAPSS_MODELS_DIR, DEFAULT_COST_FALSE_ALARM, DEFAULT_COST_MISSED_FAILURE
from src.database import add_maintenance_record, get_maintenance_history, get_recent_predictions, log_prediction
from src.decision_support import (
    classify_risk_level,
    compute_cost_optimal_threshold,
    compute_health_score_from_failure_prob,
    compute_health_score_from_rul,
    compute_rul_uncertainty,
    recommend_maintenance,
)
from src.drift import detect_drift, validate_input_dataframe
from src.explainability import explain_single_prediction
from src.preprocessing import _engineer_ai4i_features

app = FastAPI(
    title="Explainable Predictive Maintenance API",
    version="1.0.0",
    description="Failure prediction, RUL estimation, SHAP explanations, and maintenance recommendations.",
)


class Ai4iInput(BaseModel):
    equipment_id: str = Field(default="M-1001")
    Type: str = Field(..., pattern="^[LMH]$")
    air_temperature_K: float = Field(..., gt=0)
    process_temperature_K: float = Field(..., gt=0)
    rotational_speed_rpm: float = Field(..., ge=0)
    torque_Nm: float = Field(..., ge=0)
    tool_wear_min: float = Field(..., ge=0)
    cost_missed_failure: float = Field(default=DEFAULT_COST_MISSED_FAILURE, gt=0)
    cost_false_alarm: float = Field(default=DEFAULT_COST_FALSE_ALARM, gt=0)


class CmapssInput(BaseModel):
    equipment_id: str = Field(default="ENG-001")
    features: Dict[str, float]


class MaintenanceInput(BaseModel):
    equipment_id: str
    action: str
    notes: str = ""


@lru_cache(maxsize=1)
def _load_ai4i_artifacts() -> Dict[str, Any]:
    if not (AI4I_MODELS_DIR / "metadata.json").exists():
        raise RuntimeError("AI4I models not found. Run scripts/run_pipeline.py first.")
    return {
        "xgb": joblib.load(AI4I_MODELS_DIR / "xgb_failure.joblib"),
        "type_clf": joblib.load(AI4I_MODELS_DIR / "xgb_failure_type.joblib"),
        "type_le": joblib.load(AI4I_MODELS_DIR / "failure_type_encoder.joblib"),
        "iso": joblib.load(AI4I_MODELS_DIR / "isolation_forest.joblib"),
        "scaler": joblib.load(AI4I_MODELS_DIR / "scaler.joblib"),
        "meta": json.loads((AI4I_MODELS_DIR / "metadata.json").read_text()),
    }


@lru_cache(maxsize=1)
def _load_cmapss_artifacts() -> Dict[str, Any]:
    if not (CMAPSS_MODELS_DIR / "metadata.json").exists():
        raise RuntimeError("C-MAPSS models not found. Run scripts/run_pipeline.py first.")
    return {
        "xgb": joblib.load(CMAPSS_MODELS_DIR / "xgb_rul.joblib"),
        "iso": joblib.load(CMAPSS_MODELS_DIR / "isolation_forest.joblib"),
        "scaler": joblib.load(CMAPSS_MODELS_DIR / "scaler.joblib"),
        "meta": json.loads((CMAPSS_MODELS_DIR / "metadata.json").read_text()),
    }


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics() -> Dict[str, Any]:
    ai4i_meta = _load_ai4i_artifacts()["meta"]
    cmapss_meta = _load_cmapss_artifacts()["meta"]
    return {
        "ai4i": {
            "version": ai4i_meta["model_version"],
            "test_metrics": ai4i_meta["test_metrics"],
        },
        "cmapss": {
            "version": cmapss_meta["model_version"],
            "test_metrics": cmapss_meta["test_metrics"],
        },
    }


@app.post("/predict/failure")
def predict_failure(payload: Ai4iInput) -> Dict[str, Any]:
    art = _load_ai4i_artifacts()
    meta = art["meta"]
    raw_df = pd.DataFrame(
        [
            {
                "Type": payload.Type,
                "Air temperature [K]": payload.air_temperature_K,
                "Process temperature [K]": payload.process_temperature_K,
                "Rotational speed [rpm]": payload.rotational_speed_rpm,
                "Torque [Nm]": payload.torque_Nm,
                "Tool wear [min]": payload.tool_wear_min,
            }
        ]
    )
    feat_df = _engineer_ai4i_features(raw_df)
    feature_cols = meta["feature_cols"]
    X_raw = feat_df[feature_cols]
    X_scaled = pd.DataFrame(art["scaler"].transform(X_raw), columns=feature_cols)

    prob = float(art["xgb"].predict_proba(X_scaled)[0, 1])
    threshold = compute_cost_optimal_threshold(
        payload.cost_missed_failure, payload.cost_false_alarm
    )
    alert = prob >= threshold

    type_idx = int(art["type_clf"].predict(X_scaled)[0])
    failure_type = str(art["type_le"].inverse_transform([type_idx])[0])

    anom = score_anomalies(art["iso"], X_scaled)
    is_anomaly = bool(anom["is_anomaly"][0])

    drift_warning, drifted_cols = detect_drift(X_scaled, meta["reference_stats"])
    health_score = compute_health_score_from_failure_prob(prob, is_anomaly=is_anomaly)
    risk_level = classify_risk_level(health_score)
    recs = recommend_maintenance(risk_level, failure_type=failure_type, is_anomaly=is_anomaly)

    shap_exp = explain_single_prediction(
        art["xgb"], X_scaled, x_row_raw=X_raw.iloc[0], target_type="failure"
    )

    log_prediction(
        pipeline="ai4i",
        equipment_id=payload.equipment_id,
        model_version=meta["model_version"],
        prediction_value=prob,
        health_score=health_score,
        risk_level=risk_level,
        is_anomaly=is_anomaly,
        drift_warning=drift_warning,
        explanation=shap_exp["plain_english"],
        recommendations=recs,
    )

    return {
        "equipment_id": payload.equipment_id,
        "model_version": meta["model_version"],
        "failure_probability": round(prob, 4),
        "cost_optimal_threshold": threshold,
        "alert": alert,
        "predicted_failure_type": failure_type,
        "is_anomaly": is_anomaly,
        "drift_warning": drift_warning,
        "drifted_features": drifted_cols,
        "health_score": health_score,
        "risk_level": risk_level,
        "explanation": shap_exp,
        "recommendations": recs,
    }


@app.post("/predict/rul")
def predict_rul(payload: CmapssInput) -> Dict[str, Any]:
    art = _load_cmapss_artifacts()
    meta = art["meta"]
    feature_cols: List[str] = meta["feature_cols"]

    df = pd.DataFrame([payload.features])
    try:
        validate_input_dataframe(df, required_cols=feature_cols)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    X_raw = df[feature_cols]
    X_scaled = pd.DataFrame(art["scaler"].transform(X_raw), columns=feature_cols)

    rul_pred = float(np.clip(art["xgb"].predict(X_scaled)[0], 0.0, None))
    ci_low, ci_high = compute_rul_uncertainty(rul_pred, meta["residual_std"])

    anom = score_anomalies(art["iso"], X_scaled)
    is_anomaly = bool(anom["is_anomaly"][0])

    drift_warning, drifted_cols = detect_drift(X_scaled, meta["reference_stats"])
    health_score = compute_health_score_from_rul(rul_pred, is_anomaly=is_anomaly)
    risk_level = classify_risk_level(health_score)
    recs = recommend_maintenance(risk_level, rul=rul_pred, is_anomaly=is_anomaly)

    shap_exp = explain_single_prediction(
        art["xgb"], X_scaled, x_row_raw=X_raw.iloc[0], target_type="rul"
    )

    log_prediction(
        pipeline="cmapss",
        equipment_id=payload.equipment_id,
        model_version=meta["model_version"],
        prediction_value=rul_pred,
        health_score=health_score,
        risk_level=risk_level,
        is_anomaly=is_anomaly,
        drift_warning=drift_warning,
        explanation=shap_exp["plain_english"],
        recommendations=recs,
    )

    return {
        "equipment_id": payload.equipment_id,
        "model_version": meta["model_version"],
        "estimated_rul_cycles": round(rul_pred, 2),
        "uncertainty_interval_95": [ci_low, ci_high],
        "is_anomaly": is_anomaly,
        "drift_warning": drift_warning,
        "drifted_features": drifted_cols,
        "health_score": health_score,
        "risk_level": risk_level,
        "explanation": shap_exp,
        "recommendations": recs,
    }


@app.get("/logs/predictions")
def list_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    return get_recent_predictions(limit=limit)


@app.post("/maintenance")
def create_maintenance(payload: MaintenanceInput) -> Dict[str, str]:
    add_maintenance_record(payload.equipment_id, payload.action, payload.notes)
    return {"status": "recorded"}


@app.get("/maintenance")
def list_maintenance(limit: int = 50) -> List[Dict[str, Any]]:
    return get_maintenance_history(limit=limit)
