"""SHAP explainability and plain-English explanation generator."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap

SHAP_DISCLAIMER = (
    "Note: SHAP explains the model's behaviour, not the proven physical cause."
)


def compute_global_shap_importance(
    model: Any, X_sample: pd.DataFrame, max_samples: int = 200
) -> pd.DataFrame:
    """Compute global mean |SHAP| feature importance."""
    sample = X_sample.iloc[:max_samples]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    return (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def explain_single_prediction(
    model: Any,
    x_row_scaled: pd.DataFrame,
    x_row_raw: pd.Series | Dict[str, float] | None = None,
    target_type: str = "failure",
    top_k: int = 3,
) -> Dict[str, Any]:
    """Generate per-prediction SHAP values and a plain-English explanation."""
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(x_row_scaled)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    vals = np.asarray(shap_vals).reshape(-1)

    features = list(x_row_scaled.columns)
    order = np.argsort(np.abs(vals))[::-1][:top_k]

    top_factors: List[Dict[str, Any]] = []
    sentences: List[str] = []

    for idx in order:
        feat = features[idx]
        s_val = float(vals[idx])
        raw_val = (
            float(x_row_raw[feat])
            if x_row_raw is not None and feat in x_row_raw
            else float(x_row_scaled.iloc[0, idx])
        )
        if target_type == "failure":
            direction = "increases failure risk" if s_val > 0 else "decreases failure risk"
        else:
            direction = "increases estimated RUL" if s_val > 0 else "decreases estimated RUL"

        top_factors.append(
            {
                "feature": feat,
                "shap_value": round(s_val, 4),
                "current_value": round(raw_val, 4),
                "direction": direction,
            }
        )
        sentences.append(f"{feat} (current={raw_val:.2f}) {direction} (SHAP={s_val:+.3f})")

    plain_english = (
        f"Top factors driving this prediction: {'; '.join(sentences)}. {SHAP_DISCLAIMER}"
    )

    return {
        "top_factors": top_factors,
        "plain_english": plain_english,
        "disclaimer": SHAP_DISCLAIMER,
    }
