"""
=============================================================================
Data Preprocessing Module
=============================================================================
Cleans, normalizes, and splits the ingested CMAPSS data to prepare it
for feature engineering and model training.

Pipeline Steps:
  1. Drop constant (zero-variance) sensors
  2. Drop operational settings with near-zero variance (FD001 only)
  3. MinMax normalization of sensor readings to [0, 1]
  4. Train / Validation split by engine_id (group-aware)
  5. Save preprocessed artifacts

Design Decisions:
  - We split by ENGINE, not by row, to prevent data leakage.
    All cycles from one engine stay in the same split.
  - Normalization is fitted on training data ONLY, then applied
    to validation and test sets (preventing information leakage).
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
from sklearn.preprocessing import MinMaxScaler  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    PROCESSED_DATA_DIR,
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    SENSOR_COLUMNS,
    OPERATIONAL_SETTINGS,
    CONSTANT_SENSOR_STD_THRESHOLD,
    KNOWN_CONSTANT_SENSORS_FD001,
    VALIDATION_SPLIT_RATIO,
    RANDOM_SEED,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Drop Constant / Low-Variance Sensors
# ═══════════════════════════════════════════════════════════════

def drop_constant_columns(
    df: pd.DataFrame,
    threshold: float = CONSTANT_SENSOR_STD_THRESHOLD,
    extra_drop: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Remove sensor columns with variance below the threshold.

    In CMAPSS FD001, sensors 1, 5, 6, 10, 16, 18, 19 are constant
    across all engines — they carry zero predictive information.

    Args:
        df:         DataFrame to clean.
        threshold:  Std deviation threshold for "constant" detection.
        extra_drop: Additional columns to drop (e.g., low-variance op_settings).

    Returns:
        Tuple of (cleaned DataFrame, list of dropped column names).
    """
    df = df.copy()
    dropped = []

    # Identify constant sensor columns
    sensor_cols = [c for c in SENSOR_COLUMNS if c in df.columns]
    sensor_stds = df[sensor_cols].std()
    constant_sensors = sensor_stds[sensor_stds < threshold].index.tolist()

    if constant_sensors:
        df.drop(columns=constant_sensors, inplace=True)
        dropped.extend(constant_sensors)
        logger.info(
            f"  ✓ Dropped {len(constant_sensors)} constant sensors: "
            f"{', '.join(constant_sensors)}"
        )

    # Drop operational settings with near-zero variance (common in FD001)
    op_cols = [c for c in OPERATIONAL_SETTINGS if c in df.columns]
    op_stds = df[op_cols].std()
    constant_ops = op_stds[op_stds < threshold].index.tolist()

    if constant_ops:
        df.drop(columns=constant_ops, inplace=True)
        dropped.extend(constant_ops)
        logger.info(
            f"  ✓ Dropped {len(constant_ops)} constant op_settings: "
            f"{', '.join(constant_ops)}"
        )

    # Drop any extra specified columns
    if extra_drop:
        existing = [c for c in extra_drop if c in df.columns]
        if existing:
            df.drop(columns=existing, inplace=True)
            dropped.extend(existing)
            logger.info(f"  ✓ Dropped {len(existing)} extra columns: {', '.join(existing)}")

    remaining_sensors = [c for c in SENSOR_COLUMNS if c in df.columns]
    logger.info(f"  ✓ Remaining feature columns: {len(remaining_sensors)} sensors")

    return df, dropped


# ═══════════════════════════════════════════════════════════════
#  2. Get Feature Columns (after dropping constants)
# ═══════════════════════════════════════════════════════════════

def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Get the list of feature columns (sensors + op_settings) currently in the DataFrame.
    Excludes engine_id, cycle, and rul columns.
    """
    exclude = {ID_COL, CYCLE_COL, RUL_COL}
    return [str(c) for c in df.columns if c not in exclude]


# ═══════════════════════════════════════════════════════════════
#  3. MinMax Normalization
# ═══════════════════════════════════════════════════════════════

def normalize_features(
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame], MinMaxScaler]:
    """
    Apply MinMax normalization to sensor/feature columns.

    IMPORTANT: The scaler is fitted ONLY on training data to prevent
    information leakage into validation/test sets.

    Args:
        train_df: Training DataFrame.
        val_df:   Validation DataFrame (optional).
        test_df:  Test DataFrame (optional).

    Returns:
        Tuple of (normalized_train, normalized_val, normalized_test, fitted_scaler).
    """
    feature_cols = get_feature_columns(train_df)
    logger.info(f"  Normalizing {len(feature_cols)} feature columns (MinMax → [0, 1])...")

    scaler = MinMaxScaler(feature_range=(0, 1))

    # Fit ONLY on training data
    train_df = train_df.copy()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    logger.info(f"  ✓ Scaler fitted on training data ({len(train_df):,} rows)")

    # Transform validation data
    if val_df is not None:
        val_df = val_df.copy()
        val_df[feature_cols] = scaler.transform(val_df[feature_cols])
        logger.info(f"  ✓ Validation data transformed ({len(val_df):,} rows)")

    # Transform test data
    if test_df is not None:
        test_df = test_df.copy()

        # Ensure test has same feature columns
        missing_in_test = [c for c in feature_cols if c not in test_df.columns]
        if missing_in_test:
            logger.warning(
                f"  ⚠ Test data missing columns: {missing_in_test}. "
                f"Adding with value 0."
            )
            for col in missing_in_test:
                test_df[col] = 0.0

        test_feature_cols = [c for c in feature_cols if c in test_df.columns]
        test_df[test_feature_cols] = scaler.transform(test_df[test_feature_cols])
        logger.info(f"  ✓ Test data transformed ({len(test_df):,} rows)")

    return train_df, val_df, test_df, scaler


# ═══════════════════════════════════════════════════════════════
#  4. Train / Validation Split (Engine-Aware)
# ═══════════════════════════════════════════════════════════════

def split_train_validation(
    df: pd.DataFrame,
    val_ratio: float = VALIDATION_SPLIT_RATIO,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split training data into train and validation sets BY ENGINE.

    We split at the engine level (not row level) to prevent data leakage.
    All cycles from one engine stay in the same partition.

    Args:
        df:           Training DataFrame with engine_id column.
        val_ratio:    Fraction of engines for validation (default: 0.2).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_split, validation_split).
    """
    logger.info(f"  Splitting data: {1 - val_ratio:.0%} train / {val_ratio:.0%} validation...")

    # Get unique engine IDs
    engine_ids = df[ID_COL].unique()
    n_engines = len(engine_ids)
    n_val = int(n_engines * val_ratio)
    n_train = n_engines - n_val

    # Random shuffle and split
    rng = np.random.RandomState(random_state)
    shuffled_ids = rng.permutation(engine_ids)
    val_engine_ids = set(shuffled_ids[:n_val])
    train_engine_ids = set(shuffled_ids[n_val:])

    # Split DataFrames
    train_split = df[df[ID_COL].isin(train_engine_ids)].reset_index(drop=True)
    val_split = df[df[ID_COL].isin(val_engine_ids)].reset_index(drop=True)

    logger.info(
        f"  ✓ Train: {n_train} engines, {len(train_split):,} rows"
    )
    logger.info(
        f"  ✓ Val  : {n_val} engines, {len(val_split):,} rows"
    )

    return train_split, val_split


# ═══════════════════════════════════════════════════════════════
#  5. Complete Preprocessing Pipeline
# ═══════════════════════════════════════════════════════════════

def preprocess_data(
    data: dict,
    save_processed: bool = True,
) -> dict:
    """
    Execute the full preprocessing pipeline:
      1. Drop constant sensors/settings from all DataFrames
      2. Split training data into train/val
      3. Normalize features (fit on train only)
      4. Save processed artifacts

    Args:
        data: Dictionary from ingest_data() with keys:
              "train_df", "test_df", "rul_true"
        save_processed: Whether to save preprocessed CSVs.

    Returns:
        Dictionary with:
          "train_df":       Preprocessed training data
          "val_df":         Preprocessed validation data
          "test_df":        Preprocessed test data
          "rul_true":       Ground-truth RUL (unchanged)
          "scaler":         Fitted MinMaxScaler
          "dropped_cols":   List of dropped column names
          "feature_cols":   List of active feature columns
    """
    logger.info("\n" + "=" * 70)
    logger.info("  DATA PREPROCESSING PIPELINE")
    logger.info("=" * 70)

    train_df = data["train_df"].copy()
    test_df = data["test_df"].copy()
    rul_true = data["rul_true"]

    # ── Step 1: Drop constant columns ─────────────────────────
    logger.info("\n[Step 1/3] Dropping constant columns...")
    train_df, dropped_cols = drop_constant_columns(train_df)

    # Apply same drops to test data
    cols_to_drop_in_test = [c for c in dropped_cols if c in test_df.columns]
    if cols_to_drop_in_test:
        test_df.drop(columns=cols_to_drop_in_test, inplace=True)
        logger.info(f"  ✓ Same {len(cols_to_drop_in_test)} columns dropped from test data")

    # ── Step 2: Train/Validation split ────────────────────────
    logger.info("\n[Step 2/3] Splitting train/validation...")
    train_df, val_df = split_train_validation(train_df)

    # ── Step 3: Normalize features ────────────────────────────
    logger.info("\n[Step 3/3] Normalizing features...")
    train_df, val_df, test_df, scaler = normalize_features(
        train_df, val_df, test_df
    )

    feature_cols = get_feature_columns(train_df)

    # ── Save processed data ───────────────────────────────────
    if save_processed:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        train_df.to_csv(PROCESSED_DATA_DIR / "train_preprocessed.csv", index=False)
        if val_df is not None:
            val_df.to_csv(PROCESSED_DATA_DIR / "val_preprocessed.csv", index=False)
        if test_df is not None:
            test_df.to_csv(PROCESSED_DATA_DIR / "test_preprocessed.csv", index=False)

        logger.info(f"\n  💾 Saved preprocessed data to {PROCESSED_DATA_DIR.name}/")

    # ── Summary ───────────────────────────────────────────────
    logger.info(f"\n{'=' * 70}")
    logger.info("  PREPROCESSING COMPLETE — Summary")
    logger.info(f"{'=' * 70}")
    logger.info(f"  Dropped columns : {len(dropped_cols)} ({', '.join(list(dropped_cols)[:5])}...)")  # type: ignore[index]
    logger.info(f"  Feature columns : {len(feature_cols)}")
    logger.info(f"  Train set       : {train_df.shape[0]:,} rows × {train_df.shape[1]} cols")
    logger.info(f"  Validation set  : {val_df.shape[0]:,} rows × {val_df.shape[1]} cols" if val_df is not None else "  Validation set  : None")
    logger.info(f"  Test set        : {test_df.shape[0]:,} rows × {test_df.shape[1]} cols" if test_df is not None else "  Test set        : None")
    logger.info(f"{'=' * 70}\n")

    return {
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "rul_true": rul_true,
        "scaler": scaler,
        "dropped_cols": dropped_cols,
        "feature_cols": feature_cols,
    }


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run preprocessing standalone:
        python -m src.data_preprocessing
    """
    from src.data_ingestion import ingest_data  # type: ignore[import-not-found]

    data = ingest_data(save_processed=False)
    result = preprocess_data(data)

    print(f"\n✅ Train shape:      {result['train_df'].shape}")
    print(f"✅ Validation shape: {result['val_df'].shape}")
    print(f"✅ Test shape:       {result['test_df'].shape}")
    print(f"✅ Feature columns:  {len(result['feature_cols'])}")
    print(f"✅ Dropped columns:  {result['dropped_cols']}")
