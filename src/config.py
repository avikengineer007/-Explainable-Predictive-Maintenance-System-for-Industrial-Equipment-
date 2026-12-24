"""Central configuration for the Explainable Predictive Maintenance System."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CMAPSS_RAW_DIR = RAW_DATA_DIR / "cmapss"
AI4I_RAW_DIR = RAW_DATA_DIR / "ai4i"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT_DIR / "models"
CMAPSS_MODELS_DIR = MODELS_DIR / "cmapss"
AI4I_MODELS_DIR = MODELS_DIR / "ai4i"

DB_PATH = DATA_DIR / "maintenance.db"

# C-MAPSS column definitions
CMAPSS_INDEX_COLS = ["unit_id", "cycle"]
CMAPSS_SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
CMAPSS_SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
CMAPSS_ALL_COLS = CMAPSS_INDEX_COLS + CMAPSS_SETTING_COLS + CMAPSS_SENSOR_COLS

# RUL cap (piecewise linear RUL target common in C-MAPSS)
CMAPSS_MAX_RUL = 125

# AI4I 2020 column definitions
AI4I_NUMERIC_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
AI4I_CAT_COLS = ["Type"]
AI4I_TARGET_COL = "Machine failure"
AI4I_FAILURE_TYPE_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
AI4I_DROP_COLS = ["UDI", "Product ID"]

# Decision support defaults
DEFAULT_COST_MISSED_FAILURE = 5000.0
DEFAULT_COST_FALSE_ALARM = 200.0

RANDOM_STATE = 42
