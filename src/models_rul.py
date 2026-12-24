"""RUL prediction models (Ridge baseline, XGBoost, PyTorch LSTM) and NASA score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from src.config import RANDOM_STATE


def nasa_rul_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the asymmetric NASA C-MAPSS RUL score (lower is better)."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    # Clip exponent to avoid overflow on extreme outliers
    neg = np.exp(-np.clip(d[d < 0], -50, 0) / 13.0) - 1.0
    pos = np.exp(np.clip(d[d >= 0], 0, 50) / 10.0) - 1.0
    return float(np.sum(neg) + np.sum(pos))


@dataclass
class RulMetrics:
    mae: float
    rmse: float
    nasa_score: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "mae": round(self.mae, 4),
            "rmse": round(self.rmse, 4),
            "nasa_score": round(self.nasa_score, 2),
        }


def evaluate_rul(y_true: np.ndarray, y_pred: np.ndarray) -> RulMetrics:
    """Evaluate RUL predictions with MAE, RMSE, and NASA score."""
    return RulMetrics(
        mae=float(mean_absolute_error(y_true, y_pred)),
        rmse=float(root_mean_squared_error(y_true, y_pred)),
        nasa_score=nasa_rul_score(y_true, y_pred),
    )


class LSTMRegressor(nn.Module):
    """PyTorch LSTM for sequence-based RUL prediction with dropout for uncertainty."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = self.dropout(out[:, -1, :])
        return self.fc(last_hidden).squeeze(-1)


def build_sequences(
    X: pd.DataFrame, y: pd.Series, units: pd.Series, seq_len: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences per unit_id for LSTM training/evaluation."""
    X_arr = X.to_numpy(dtype=np.float32)
    y_arr = y.to_numpy(dtype=np.float32)
    u_arr = units.to_numpy()

    seqs, targets = [], []
    for uid in np.unique(u_arr):
        mask = u_arr == uid
        x_u = X_arr[mask]
        y_u = y_arr[mask]
        if len(x_u) < seq_len:
            pad = np.repeat(x_u[:1], seq_len - len(x_u), axis=0)
            x_u = np.vstack([pad, x_u])
            seqs.append(x_u)
            targets.append(y_u[-1])
        else:
            for i in range(len(x_u) - seq_len + 1):
                seqs.append(x_u[i : i + seq_len])
                targets.append(y_u[i + seq_len - 1])
    return np.array(seqs, dtype=np.float32), np.array(targets, dtype=np.float32)


def train_lstm_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    units_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    units_val: pd.Series,
    seq_len: int = 20,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> Dict[str, Any]:
    """Train PyTorch LSTM regressor and evaluate on validation sequences."""
    torch.manual_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr_seq, y_tr_seq = build_sequences(X_train, y_train, units_train, seq_len=seq_len)
    X_va_seq, y_va_seq = build_sequences(X_val, y_val, units_val, seq_len=seq_len)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = LSTMRegressor(input_dim=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_preds = model(torch.from_numpy(X_va_seq).to(device)).cpu().numpy()

    val_metrics = evaluate_rul(y_va_seq, val_preds)
    return {
        "model": model,
        "seq_len": seq_len,
        "val_metrics": val_metrics.to_dict(),
    }


def train_rul_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    units_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    units_val: pd.Series,
) -> Dict[str, Dict[str, Any]]:
    """Train Ridge baseline, XGBoost, and LSTM for RUL prediction."""
    ridge = Ridge(alpha=1.0, random_state=RANDOM_STATE)
    ridge.fit(X_train, y_train)
    ridge_preds = np.clip(ridge.predict(X_val), 0, None)
    ridge_metrics = evaluate_rul(y_val.to_numpy(), ridge_preds)

    xgb = XGBRegressor(
        n_estimators=250,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_preds = np.clip(xgb.predict(X_val), 0, None)
    xgb_metrics = evaluate_rul(y_val.to_numpy(), xgb_preds)
    # Estimate residual std on validation set for uncertainty intervals
    xgb_residual_std = float(np.std(y_val.to_numpy() - xgb_preds))

    lstm_res = train_lstm_model(
        X_train, y_train, units_train, X_val, y_val, units_val, epochs=15
    )

    return {
        "ridge": {"model": ridge, "val_metrics": ridge_metrics.to_dict()},
        "xgboost": {
            "model": xgb,
            "val_metrics": xgb_metrics.to_dict(),
            "residual_std": xgb_residual_std,
        },
        "lstm": lstm_res,
    }
