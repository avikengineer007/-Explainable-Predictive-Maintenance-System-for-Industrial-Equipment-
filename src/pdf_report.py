"""PDF report generator for equipment health and explainability."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from fpdf import FPDF


def generate_pdf_report(
    equipment_id: str,
    pipeline: str,
    health_score: float,
    risk_level: str,
    prediction_summary: str,
    explanation: str,
    recommendations: List[str],
    drift_warning: bool = False,
) -> bytes:
    """Generate a PDF maintenance report and return it as bytes."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Explainable Predictive Maintenance Report", ln=True)

    pdf.set_font("Helvetica", "", 10)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    pdf.cell(0, 7, f"Generated: {ts} | Equipment: {equipment_id} | Pipeline: {pipeline}", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, f"Health Score: {health_score:.1f} / 100  |  Risk Level: {risk_level.upper()}", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 7, f"Prediction: {prediction_summary}")
    if drift_warning:
        pdf.set_text_color(200, 0, 0)
        pdf.cell(0, 7, "WARNING: Input data shows significant drift from training distribution.", ln=True)
        pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "SHAP Explanation", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, explanation)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Recommended Maintenance Actions", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for rec in recommendations:
        pdf.multi_cell(0, 6, f"- {rec}")

    return bytes(pdf.output())
