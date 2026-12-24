# Explainable Predictive Maintenance System for Industrial Equipment

A local, end-to-end predictive maintenance system that predicts equipment failure early, estimates Remaining Useful Life (RUL), explains predictions in plain English using SHAP, and recommends maintenance actions with configurable cost-based alert thresholds.

## Architecture

```mermaid
flowchart LR
    A["Raw Data<br/>(NASA C-MAPSS & UCI AI4I 2020)"] --> B["Preprocessing & Feature Eng.<br/>(Rolling, Trend, Lag, Scaling)"]
    B --> C["Models<br/>(LogReg/RF/XGBoost | Ridge/XGBoost/LSTM | Isolation Forest)"]
    C --> D["Explainability & Decision Support<br/>(SHAP, Health Score 0-100, Risk, Cost Thresholds)"]
    D --> E["FastAPI Backend<br/>(REST API + SQLite Logging + Drift Detection)"]
    E --> F["Streamlit Dashboard<br/>(Overview, Replay, Alerts, RUL, SHAP, CSV, PDF)"]
```

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the training pipeline** (downloads datasets if missing, trains all models, saves versioned artifacts):
   ```bash
   python -m scripts.run_pipeline
   ```

3. **Run the demo script**:
   ```bash
   python -m scripts.demo
   ```

4. **Run the test suite**:
   ```bash
   pytest -v
   ```

5. **Start the FastAPI backend**:
   ```bash
   uvicorn api.main:app --reload
   ```

6. **Start the Streamlit dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```
