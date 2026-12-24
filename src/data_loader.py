"""Data downloading, loading, and schema validation for C-MAPSS and AI4I 2020."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import (
    AI4I_CAT_COLS,
    AI4I_FAILURE_TYPE_COLS,
    AI4I_NUMERIC_COLS,
    AI4I_RAW_DIR,
    AI4I_TARGET_COL,
    CMAPSS_ALL_COLS,
    CMAPSS_RAW_DIR,
)

AI4I_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
CMAPSS_BASE_URLS = [
    "https://raw.githubusercontent.com/LahiruJayasinghe/RUL-Net/master/CMAPSSData/",
    "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation-Data/master/CMAPSSData/",
]
CMAPSS_FD001_FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]


def _download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    """Download a file from url to dest. Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content = resp.read()
        if not content:
            return False
        dest.write_bytes(content)
        return True
    except Exception:
        return False


def ensure_ai4i_data(raw_dir: Path = AI4I_RAW_DIR) -> Path:
    """Ensure ai4i2020.csv exists locally, downloading if necessary."""
    target = raw_dir / "ai4i2020.csv"
    if target.exists() and target.stat().st_size > 0:
        return target

    if _download_file(AI4I_URL, target):
        return target

    raise FileNotFoundError(
        f"Failed to download AI4I 2020 dataset from {AI4I_URL}.\n"
        f"Please download 'ai4i2020.csv' manually from UCI ML Repository "
        f"(https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) "
        f"and place it at: {target}"
    )


def ensure_cmapss_data(raw_dir: Path = CMAPSS_RAW_DIR, subset: str = "FD001") -> dict[str, Path]:
    """Ensure C-MAPSS train, test, and RUL files exist locally."""
    files = {
        "train": raw_dir / f"train_{subset}.txt",
        "test": raw_dir / f"test_{subset}.txt",
        "rul": raw_dir / f"RUL_{subset}.txt",
    }
    if all(p.exists() and p.stat().st_size > 0 for p in files.values()):
        return files

    for key, path in files.items():
        if path.exists() and path.stat().st_size > 0:
            continue
        downloaded = False
        for base_url in CMAPSS_BASE_URLS:
            if _download_file(base_url + path.name, path):
                downloaded = True
                break
        if not downloaded:
            raise FileNotFoundError(
                f"Failed to download C-MAPSS file '{path.name}'.\n"
                f"Please download the NASA C-MAPSS dataset and place "
                f"train_{subset}.txt, test_{subset}.txt, and RUL_{subset}.txt in: {raw_dir}"
            )
    return files


def load_ai4i_data(raw_dir: Path = AI4I_RAW_DIR) -> pd.DataFrame:
    """Load and validate the AI4I 2020 dataset."""
    path = ensure_ai4i_data(raw_dir)
    df = pd.read_csv(path)
    required = set(AI4I_NUMERIC_COLS + AI4I_CAT_COLS + [AI4I_TARGET_COL] + AI4I_FAILURE_TYPE_COLS)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"AI4I dataset missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("AI4I dataset is empty.")
    return df


def load_cmapss_data(
    raw_dir: Path = CMAPSS_RAW_DIR, subset: str = "FD001"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load and validate NASA C-MAPSS train, test, and RUL datasets."""
    files = ensure_cmapss_data(raw_dir, subset=subset)
    train_df = pd.read_csv(files["train"], sep=r"\s+", header=None, names=CMAPSS_ALL_COLS)
    test_df = pd.read_csv(files["test"], sep=r"\s+", header=None, names=CMAPSS_ALL_COLS)
    rul_series = pd.read_csv(files["rul"], sep=r"\s+", header=None, names=["RUL"])["RUL"]

    for name, df in [("train", train_df), ("test", test_df)]:
        if df.empty:
            raise ValueError(f"C-MAPSS {name} dataset is empty.")
        if df.shape[1] != len(CMAPSS_ALL_COLS):
            raise ValueError(
                f"C-MAPSS {name} expected {len(CMAPSS_ALL_COLS)} columns, got {df.shape[1]}"
            )

    if len(rul_series) != test_df["unit_id"].nunique():
        raise ValueError(
            f"RUL count ({len(rul_series)}) does not match test unit count ({test_df['unit_id'].nunique()})."
        )
    return train_df, test_df, rul_series


if __name__ == "__main__":
    ai4i = load_ai4i_data()
    print(f"AI4I loaded: {ai4i.shape}, failure rate: {ai4i[AI4I_TARGET_COL].mean():.4f}")
    train_c, test_c, rul_c = load_cmapss_data()
    print(
        f"C-MAPSS FD001 loaded: train={train_c.shape} ({train_c['unit_id'].nunique()} units), "
        f"test={test_c.shape} ({test_c['unit_id'].nunique()} units), RUL={rul_c.shape}"
    )
