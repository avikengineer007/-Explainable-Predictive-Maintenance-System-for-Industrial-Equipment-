"""End-to-end training, evaluation, and model artifact saving for both pipelines."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import torch

from src.anomaly import train_isolation_forest
from src.config import AI4I_MODELS_DIR, CMAPSS_MODELS_DIR
from src.data_loader import load_ai4i_data, load_cmapss_data
from src.drift import compute_reference_stats
from src.models_failure import (
    evaluate_binary_classifier,
    train_failure_models,
    train_failure_type_model,
)
from src.models_rul import build_sequences, evaluate_rul, train_rul_models
from src.preprocessing import preprocess_ai4i, preprocess_cmapss

MODEL_VERSION = "v1.0.0"


def run_ai4i_pipeline() -> dict:
    print("=== Running AI4I 2020 Failure Prediction Pipeline ===")
    df = load_ai4i_data()
    proc = preprocess_ai4i(df)

    results = train_failure_models(proc.X_train, proc.y_train, proc.X_val, proc.y_val)
    test_metrics = {}
    for name, res in results.items():
        tm = evaluate_binary_classifier(res["model"], proc.X_test, proc.y_test).to_dict()
        test_metrics[name] = tm
        print(f"  [AI4I] {name:20s} | val={res['val_metrics']} | test={tm}")

    type_clf, type_le = train_failure_type_model(proc.X_train, proc.y_type_train)
    normal_mask = proc.y_train == 0
    iso_forest = train_isolation_forest(proc.X_train[normal_mask])

    AI4I_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(results["xgboost"]["model"], AI4I_MODELS_DIR / "xgb_failure.joblib")
    joblib.dump(results["random_forest"]["model"], AI4I_MODELS_DIR / "rf_failure.joblib")
    joblib.dump(results["logistic_regression"]["model"], AI4I_MODELS_DIR / "lr_failure.joblib")
    joblib.dump(type_clf, AI4I_MODELS_DIR / "xgb_failure_type.joblib")
    joblib.dump(type_le, AI4I_MODELS_DIR / "failure_type_encoder.joblib")
    joblib.dump(iso_forest, AI4I_MODELS_DIR / "isolation_forest.joblib")
    joblib.dump(proc.scaler, AI4I_MODELS_DIR / "scaler.joblib")

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_cols": proc.feature_cols,
        "reference_stats": compute_reference_stats(proc.X_train),
        "val_metrics": {k: v["val_metrics"] for k, v in results.items()},
        "test_metrics": test_metrics,
    }
    (AI4I_MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def run_cmapss_pipeline() -> dict:
    print("\n=== Running NASA C-MAPSS FD001 RUL Pipeline ===")
    train_df, test_df, rul_series = load_cmapss_data(subset="FD001")
    proc = preprocess_cmapss(train_df, test_df, rul_series)

    results = train_rul_models(
        proc.X_train, proc.y_train, proc.units_train,
        proc.X_val, proc.y_val, proc.units_val,
    )

    test_metrics = {}
    for name in ["ridge", "xgboost"]:
        model = results[name]["model"]
        preds = np.clip(model.predict(proc.X_test), 0, None)
        tm = evaluate_rul(proc.y_test.to_numpy(), preds).to_dict()
        test_metrics[name] = tm
        print(f"  [C-MAPSS] {name:10s} | val={results[name]['val_metrics']} | test={tm}")

    # Evaluate LSTM on test sequences
    lstm_model = results["lstm"]["model"]
    seq_len = results["lstm"]["seq_len"]
    X_te_seq, y_te_seq = build_sequences(proc.X_test, proc.y_test, proc.units_test, seq_len=seq_len)
    device = next(lstm_model.parameters()).device
    lstm_model.eval()
    with torch.no_grad():
        lstm_preds = np.clip(
            lstm_model(torch.from_numpy(X_te_seq).to(device)).cpu().numpy(), 0, None
        )
    lstm_tm = evaluate_rul(y_te_seq, lstm_preds).to_dict()
    test_metrics["lstm"] = lstm_tm
    print(f"  [C-MAPSS] {'lstm':10s} | val={results['lstm']['val_metrics']} | test={lstm_tm}")

    # Healthy samples for Isolation Forest (e.g. RUL > 50)
    healthy_mask = (proc.y_train > 50).to_numpy()
    iso_forest = train_isolation_forest(proc.X_train[healthy_mask])

    CMAPSS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(results["xgboost"]["model"], CMAPSS_MODELS_DIR / "xgb_rul.joblib")
    joblib.dump(results["ridge"]["model"], CMAPSS_MODELS_DIR / "ridge_rul.joblib")
    torch.save(lstm_model.state_dict(), CMAPSS_MODELS_DIR / "lstm_rul.pt")
    joblib.dump(iso_forest, CMAPSS_MODELS_DIR / "isolation_forest.joblib")
    joblib.dump(proc.scaler, CMAPSS_MODELS_DIR / "scaler.joblib")

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_cols": proc.feature_cols,
        "dropped_constant_cols": proc.dropped_constant_cols,
        "residual_std": results["xgboost"]["residual_std"],
        "lstm_seq_len": seq_len,
        "reference_stats": compute_reference_stats(proc.X_train),
        "val_metrics": {k: v["val_metrics"] for k, v in results.items()},
        "test_metrics": test_metrics,
    }
    (CMAPSS_MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    run_ai4i_pipeline()
    run_cmapss_pipeline()
