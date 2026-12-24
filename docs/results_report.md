# Results Report — Explainable Predictive Maintenance System

## 1. Datasets
- **UCI AI4I 2020**: 10,000 rows, 14 columns, 3.39% failure rate. Leaky failure-type indicator columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) and IDs (`UDI`, `Product ID`) were removed from the binary failure prediction features.
- **NASA C-MAPSS FD001**: 20,631 training rows (100 engine units), 13,096 test rows (100 engine units). Split by `unit_id` to prevent data leakage. Constant sensors were dropped, and rolling mean, rolling std, trend, and lag features were engineered.

## 2. Model Performance (Test Set)

### AI4I 2020 Failure Prediction
| Model | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression (baseline) | 0.1725 | 0.8676 | 0.2878 | 0.4506 |
| Random Forest | 0.7534 | 0.8088 | 0.7801 | 0.8575 |
| **XGBoost** | **0.8235** | **0.8235** | **0.8235** | **0.8751** |

### NASA C-MAPSS FD001 RUL Prediction
| Model | MAE | RMSE | NASA Score |
|---|---:|---:|---:|
| Ridge Regression (baseline) | 16.1738 | 20.2697 | 100546.85 |
| **XGBoost** | **11.7057** | **16.7499** | **82743.89** |
| PyTorch LSTM | 28.6521 | 31.3824 | 140130.09 |

## 3. Health Score & Decision Support Formula
- **AI4I Health Score**: $\text{Health} = \text{clip}(100 \times (1 - p_{\text{failure}}) - 10 \times \mathbb{I}_{\text{anomaly}}, 0, 100)$
- **C-MAPSS Health Score**: $\text{Health} = \text{clip}(100 \times \min(\text{RUL} / 125, 1.0) - 10 \times \mathbb{I}_{\text{anomaly}}, 0, 100)$
- **Risk Levels**: `low` ($\ge 75$), `medium` ($50\text{--}74.9$), `high` ($25\text{--}49.9$), `critical` ($< 25$).
- **Cost-Optimal Alert Threshold**: $p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$.

## 4. Limitations
- **SHAP Interpretation**: SHAP values explain the model's behaviour, not the proven physical root cause.
- **LSTM Tuning**: The PyTorch LSTM was trained for 15 epochs with default hyperparameters and underperformed XGBoost on FD001; further sequence-length and hyperparameter tuning would improve it.
- **Single C-MAPSS Subset**: Only `FD001` (single operating condition, single fault mode) was trained; multi-condition subsets (`FD002`–`FD004`) require condition-aware normalization.
- **RUL Uncertainty**: Prediction intervals use homoscedastic validation residual standard deviation rather than heteroscedastic quantile regression.
