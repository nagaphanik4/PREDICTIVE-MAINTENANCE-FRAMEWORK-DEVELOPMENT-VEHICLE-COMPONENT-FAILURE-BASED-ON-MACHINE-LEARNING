"""
=============================================================================
Global Settings & Hyperparameters
=============================================================================
Central configuration file for the entire Predictive Maintenance system.
All paths, column names, hyperparameters, and thresholds are defined here
so that every module reads from a single source of truth.
=============================================================================
"""

from pathlib import Path

# ── Project Root ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent.resolve()

# ── Directory Paths ───────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PREDICTIONS_DIR = DATA_DIR / "predictions"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_REGISTRY_DIR = MODELS_DIR / "registry"
PLOTS_DIR = PROJECT_ROOT / "plots"

# Create directories if they don't exist
for _dir in [
    PROCESSED_DATA_DIR, PREDICTIONS_DIR,
    MODELS_DIR, MODEL_REGISTRY_DIR, PLOTS_DIR
]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── Dataset Configuration ─────────────────────────────────────
# We primarily use FD001 (simplest: 1 operating condition, 1 fault mode)
DATASET_ID = "FD001"
TRAIN_FILE = RAW_DATA_DIR / f"train_{DATASET_ID}.txt"
TEST_FILE = RAW_DATA_DIR / f"test_{DATASET_ID}.txt"
RUL_FILE = RAW_DATA_DIR / f"RUL_{DATASET_ID}.txt"

# ── Column Schema ─────────────────────────────────────────────
# The raw CMAPSS data has 26 space-separated columns with no headers.
# We define the mapping to meaningful names here.

ID_COL = "engine_id"
CYCLE_COL = "cycle"
RUL_COL = "rul"

OPERATIONAL_SETTINGS = [
    "op_setting_1",  # Altitude
    "op_setting_2",  # Mach number
    "op_setting_3",  # Throttle Resolver Angle (TRA)
]

SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]  # sensor_1 to sensor_21

ALL_RAW_COLUMNS = [ID_COL, CYCLE_COL] + OPERATIONAL_SETTINGS + SENSOR_COLUMNS

# Total expected columns in raw data
EXPECTED_NUM_COLUMNS = 26

# ── Data Validation Thresholds ────────────────────────────────
# Sensors with standard deviation below this threshold are considered
# constant/non-informative and will be dropped.
CONSTANT_SENSOR_STD_THRESHOLD = 0.001

# Known constant sensors in FD001 (for verification)
KNOWN_CONSTANT_SENSORS_FD001 = [
    "sensor_1", "sensor_5", "sensor_6",
    "sensor_10", "sensor_16", "sensor_18", "sensor_19"
]

# Valid data ranges for sanity checks
VALID_ENGINE_ID_RANGE = (1, 500)       # Engine IDs should be within 1-500
VALID_CYCLE_RANGE = (1, 1000)          # Cycles should be within 1-1000
MIN_CYCLES_PER_ENGINE = 10             # Minimum cycles for a valid trajectory

# ── Feature Engineering ───────────────────────────────────────
# Rolling window sizes for temporal features
ROLLING_WINDOWS = [5, 10]

# Lag feature steps
LAG_STEPS = [1, 2, 3]

# ── Train / Validation / Test Split ──────────────────────────
VALIDATION_SPLIT_RATIO = 0.2   # 20% of training engines for validation
RANDOM_SEED = 42

# ── Model Hyperparameters ────────────────────────────────────

# Random Forest
RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 15,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# Gradient Boosting Machine
GBM_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "subsample": 0.8,
    "random_state": RANDOM_SEED,
}

# XGBoost
XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,    # L1 regularization
    "reg_lambda": 1.0,   # L2 regularization
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# ── Model Evaluation ─────────────────────────────────────────
# RMSE threshold — a model must beat this to be registered
RMSE_THRESHOLD = 35.0

# Critical RUL threshold for classification metrics (Precision/Recall/F1)
# If true RUL < this value, the engine is considered "critical"
CRITICAL_RUL_THRESHOLD = 30

# ── RUL Capping ──────────────────────────────────────────────
# Optionally cap the maximum RUL to reduce noise from very early cycles.
# Set to None to disable capping.
RUL_CAP = 125

# ── API Configuration ────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
API_TITLE = "Predictive Maintenance — RUL Prediction API"
API_VERSION = "1.0.0"

# ── Logging ───────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_FILE = PROJECT_ROOT / "logs" / "pdm_system.log"
