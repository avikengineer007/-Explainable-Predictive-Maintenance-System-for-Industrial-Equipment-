"""Streamlit dashboard for Explainable Predictive Maintenance System."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.anomaly import score_anomalies
from src.config import AI4I_MODELS_DIR, CMAPSS_MODELS_DIR, DEFAULT_COST_FALSE_ALARM, DEFAULT_COST_MISSED_FAILURE
from src.data_loader import load_ai4i_data, load_cmapss_data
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
from src.explainability import SHAP_DISCLAIMER, compute_global_shap_importance, explain_single_prediction
from src.pdf_report import generate_pdf_report
from src.preprocessing import _engineer_ai4i_features, _engineer_cmapss_features

st.set_page_config(page_title="Explainable Predictive Maintenance", layout="wide")
st.title("Explainable Predictive Maintenance System")
st.caption("Early failure prediction, RUL estimation, SHAP explainability, and maintenance decision support.")


@st.cache_resource
def load_artifacts():
    ai4i = {
        "xgb": joblib.load(AI4I_MODELS_DIR / "xgb_failure.joblib"),
        "type_clf": joblib.load(AI4I_MODELS_DIR / "xgb_failure_type.joblib"),
        "type_le": joblib.load(AI4I_MODELS_DIR / "failure_type_encoder.joblib"),
        "iso": joblib.load(AI4I_MODELS_DIR / "isolation_forest.joblib"),
        "scaler": joblib.load(AI4I_MODELS_DIR / "scaler.joblib"),
        "meta": json.loads((AI4I_MODELS_DIR / "metadata.json").read_text()),
    }
    cmapss = {
        "xgb": joblib.load(CMAPSS_MODELS_DIR / "xgb_rul.joblib"),
        "iso": joblib.load(CMAPSS_MODELS_DIR / "isolation_forest.joblib"),
        "scaler": joblib.load(CMAPSS_MODELS_DIR / "scaler.joblib"),
        "meta": json.loads((CMAPSS_MODELS_DIR / "metadata.json").read_text()),
    }
    return ai4i, cmapss


ai4i_art, cmapss_art = load_artifacts()

# Sidebar: Cost & Pipeline Controls
st.sidebar.header("Configuration")
pipeline = st.sidebar.radio("Equipment Pipeline", ["Turbofan RUL (C-MAPSS)", "Industrial Milling (AI4I 2020)"])
cost_fn = st.sidebar.number_input("Cost of Missed Failure ($)", min_value=100.0, value=DEFAULT_COST_MISSED_FAILURE, step=100.0)
cost_fp = st.sidebar.number_input("Cost of False Alarm ($)", min_value=10.0, value=DEFAULT_COST_FALSE_ALARM, step=10.0)
opt_threshold = compute_cost_optimal_threshold(cost_fn, cost_fp)
st.sidebar.metric("Cost-Optimal Alert Threshold", f"{opt_threshold:.3f}")

tab_overview, tab_replay, tab_upload, tab_history = st.tabs(
    ["Equipment Overview & Alerts", "Live Sensor Replay & RUL", "CSV Batch Upload", "Maintenance History & Logs"]
)

# 1. Equipment Overview & Alerts
with tab_overview:
    st.subheader("Model Performance & System Status")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**AI4I 2020 Failure Prediction (Test Set)**")
        st.dataframe(pd.DataFrame(ai4i_art["meta"]["test_metrics"]).T, use_container_width=True)
    with col2:
        st.markdown("**NASA C-MAPSS FD001 RUL (Test Set)**")
        st.dataframe(pd.DataFrame(cmapss_art["meta"]["test_metrics"]).T, use_container_width=True)

    st.subheader("Recent Alerts & Prediction Logs")
    logs = get_recent_predictions(limit=20)
    if logs:
        logs_df = pd.DataFrame(logs)
        alerts_df = logs_df[logs_df["risk_level"].isin(["high", "critical"])]
        if not alerts_df.empty:
            st.error(f"{len(alerts_df)} High/Critical Risk Alerts in Recent Logs")
        st.dataframe(logs_df[["timestamp", "pipeline", "equipment_id", "health_score", "risk_level", "is_anomaly", "drift_warning"]], use_container_width=True)
    else:
        st.info("No predictions logged yet. Use Live Sensor Replay or CSV Upload to generate predictions.")

# 2. Live Sensor Replay & RUL + Explanation Panel
with tab_replay:
    if pipeline == "Turbofan RUL (C-MAPSS)":
        _, test_df, _ = load_cmapss_data(subset="FD001")
        unit_ids = sorted(test_df["unit_id"].unique().tolist())
        selected_unit = st.selectbox("Select Engine Unit", unit_ids)
        unit_df = test_df[test_df["unit_id"] == selected_unit].sort_values("cycle").reset_index(drop=True)

        max_cycle = len(unit_df)
        replay_idx = st.slider("Replay Cycle", min_value=5, max_value=max_cycle, value=max_cycle)
        sub_df = unit_df.iloc[:replay_idx].copy()

        active_sensors = [c for c in [f"s_{i}" for i in range(1, 22)] if c not in cmapss_art["meta"]["dropped_constant_cols"]]
        feat_df = _engineer_cmapss_features(sub_df, active_sensors, window=5)
        fcols = cmapss_art["meta"]["feature_cols"]
        X_raw = feat_df[fcols]
        X_scaled = pd.DataFrame(cmapss_art["scaler"].transform(X_raw), columns=fcols)

        rul_preds = np.clip(cmapss_art["xgb"].predict(X_scaled), 0.0, None)
        curr_rul = float(rul_preds[-1])
        ci_low, ci_high = compute_rul_uncertainty(curr_rul, cmapss_art["meta"]["residual_std"])
        anom = score_anomalies(cmapss_art["iso"], X_scaled.iloc[[-1]])
        is_anom = bool(anom["is_anomaly"][0])
        drift_warn, drifted = detect_drift(X_scaled, cmapss_art["meta"]["reference_stats"])
        health = compute_health_score_from_rul(curr_rul, is_anomaly=is_anom)
        risk = classify_risk_level(health)
        recs = recommend_maintenance(risk, rul=curr_rul, is_anomaly=is_anom)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Health Score", f"{health:.1f} / 100")
        m2.metric("Risk Level", risk.upper())
        m3.metric("Estimated RUL", f"{curr_rul:.1f} cycles")
        m4.metric("95% Uncertainty", f"[{ci_low:.1f}, {ci_high:.1f}]")

        if drift_warn:
            st.warning(f"Data Drift Warning: {len(drifted)} features differ from training baseline.")

        # RUL Chart
        st.subheader("RUL Trajectory")
        rul_chart_df = pd.DataFrame({"Cycle": sub_df["cycle"], "Predicted RUL": rul_preds}).set_index("Cycle")
        st.line_chart(rul_chart_df)

        # Explanation Panel + Sensor Trends beside it
        st.subheader("Explanation Panel & Sensor Trends")
        exp = explain_single_prediction(cmapss_art["xgb"], X_scaled.iloc[[-1]], x_row_raw=X_raw.iloc[-1], target_type="rul")
        c_exp, c_trend = st.columns(2)
        with c_exp:
            st.markdown("**Plain-English SHAP Explanation**")
            st.write(exp["plain_english"])
            st.info(SHAP_DISCLAIMER)
            st.markdown("**Maintenance Recommendations**")
            for r in recs:
                st.write(f"- {r}")
        with c_trend:
            top_sensors = [f["feature"].split("_rmean")[0].split("_rstd")[0].split("_trend")[0].split("_lag")[0] for f in exp["top_factors"]]
            valid_top = [s for s in dict.fromkeys(top_sensors) if s in sub_df.columns][:3]
            if valid_top:
                st.markdown("**Top Contributing Sensor Trends**")
                st.line_chart(sub_df.set_index("cycle")[valid_top])

        # PDF Report Download
        pdf_bytes = generate_pdf_report(
            equipment_id=f"ENG-{selected_unit:03d}",
            pipeline="C-MAPSS",
            health_score=health,
            risk_level=risk,
            prediction_summary=f"Estimated RUL: {curr_rul:.1f} cycles (95% CI: [{ci_low:.1f}, {ci_high:.1f}])",
            explanation=exp["plain_english"],
            recommendations=recs,
            drift_warning=drift_warn,
        )
        st.download_button("Download PDF Report", data=pdf_bytes, file_name=f"ENG-{selected_unit:03d}_report.pdf", mime="application/pdf")

    else:
        ai4i_df = load_ai4i_data()
        idx = st.slider("Select Sample Row", min_value=0, max_value=len(ai4i_df) - 1, value=0)
        row_df = ai4i_df.iloc[[idx]].copy()
        feat_df = _engineer_ai4i_features(row_df)
        fcols = ai4i_art["meta"]["feature_cols"]
        X_raw = feat_df[fcols]
        X_scaled = pd.DataFrame(ai4i_art["scaler"].transform(X_raw), columns=fcols)

        prob = float(ai4i_art["xgb"].predict_proba(X_scaled)[0, 1])
        type_idx = int(ai4i_art["type_clf"].predict(X_scaled)[0])
        ftype = str(ai4i_art["type_le"].inverse_transform([type_idx])[0])
        is_anom = bool(score_anomalies(ai4i_art["iso"], X_scaled)["is_anomaly"][0])
        health = compute_health_score_from_failure_prob(prob, is_anomaly=is_anom)
        risk = classify_risk_level(health)
        recs = recommend_maintenance(risk, failure_type=ftype, is_anomaly=is_anom)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Health Score", f"{health:.1f} / 100")
        m2.metric("Risk Level", risk.upper())
        m3.metric("Failure Probability", f"{prob:.3f}")
        m4.metric("Predicted Type", ftype)

        exp = explain_single_prediction(ai4i_art["xgb"], X_scaled, x_row_raw=X_raw.iloc[0], target_type="failure")
        st.markdown("**Plain-English SHAP Explanation**")
        st.write(exp["plain_english"])
        st.info(SHAP_DISCLAIMER)
        st.markdown("**Maintenance Recommendations**")
        for r in recs:
            st.write(f"- {r}")

# 3. CSV Batch Upload
with tab_upload:
    st.subheader("Batch CSV Upload & Validation")
    uploaded = st.file_uploader("Upload AI4I-formatted CSV", type=["csv"])
    if uploaded is not None:
        up_df = pd.read_csv(uploaded)
        try:
            req = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
            validate_input_dataframe(up_df, required_cols=req, non_negative_cols=["Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"])
            feat_df = _engineer_ai4i_features(up_df)
            fcols = ai4i_art["meta"]["feature_cols"]
            X_scaled = pd.DataFrame(ai4i_art["scaler"].transform(feat_df[fcols]), columns=fcols)
            probs = ai4i_art["xgb"].predict_proba(X_scaled)[:, 1]
            drift_warn, drifted = detect_drift(X_scaled, ai4i_art["meta"]["reference_stats"])
            if drift_warn:
                st.warning(f"Drift detected in uploaded batch: {drifted}")
            out = up_df.copy()
            out["failure_probability"] = np.round(probs, 4)
            out["alert"] = probs >= opt_threshold
            st.dataframe(out, use_container_width=True)
        except Exception as exc:
            st.error(f"Validation Error: {exc}")

# 4. Maintenance History
with tab_history:
    st.subheader("Log Maintenance Action")
    with st.form("maint_form"):
        eq_id = st.text_input("Equipment ID", value="ENG-001")
        action = st.text_input("Action Taken", value="Replaced bearing / inspected cooling")
        notes = st.text_area("Notes", value="")
        if st.form_submit_button("Record Maintenance"):
            add_maintenance_record(eq_id, action, notes)
            st.success("Maintenance record saved.")

    hist = get_maintenance_history()
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True)
