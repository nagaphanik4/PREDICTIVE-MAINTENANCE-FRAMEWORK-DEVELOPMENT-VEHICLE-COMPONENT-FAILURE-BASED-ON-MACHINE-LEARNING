"""
=============================================================================
Feature Engineering Module
=============================================================================
Creates temporal and statistical features from preprocessed sensor data
to capture degradation patterns over time.

Features Created:
  1. Rolling Mean      — Moving average (windows: 5, 10 cycles)
  2. Rolling Std       — Moving standard deviation (volatility)
  3. Lag Features      — Previous cycle values (t-1, t-2, t-3)
  4. Health Index      — Composite degradation score (0 = healthy, 1 = failing)
  5. Cycle Normalized  — Current cycle as fraction of typical lifespan
  6. Rate of Change    — First-order differences of sensor readings

Design Rationale:
  - Rolling statistics capture short-term trends in degradation
  - Lag features provide the model with temporal context
  - Health index synthesizes multiple sensors into one score
  - All features are computed PER ENGINE (respecting group boundaries)
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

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
    ROLLING_WINDOWS,
    LAG_STEPS,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  Helper: Get active sensor columns in a DataFrame
# ═══════════════════════════════════════════════════════════════

def _get_sensor_cols(df: pd.DataFrame) -> list[str]:
    """Return sensor columns currently present in the DataFrame."""
    return [c for c in SENSOR_COLUMNS if c in df.columns]


# ═══════════════════════════════════════════════════════════════
#  1. Rolling Window Statistics
# ═══════════════════════════════════════════════════════════════

def add_rolling_features(
    df: pd.DataFrame,
    windows: Optional[list[int]] = None,
) -> pd.DataFrame:
    """
    Compute rolling mean and rolling std for each sensor, per engine.

    Rolling statistics smooth out noise and capture short-term trends.
    For each window size W: rolling_mean_W, rolling_std_W.

    Args:
        df:      DataFrame with sensor columns and engine_id.
        windows: List of window sizes (default from settings: [5, 10]).

    Returns:
        DataFrame with rolling feature columns added.
    """
    if windows is None:
        windows = ROLLING_WINDOWS

    df = df.copy()
    sensor_cols = _get_sensor_cols(df)
    n_new: int = 0

    for w in windows:
        logger.info(f"    Computing rolling features (window={w})...")
        for col in sensor_cols:
            # Rolling mean
            mean_col = f"{col}_rmean_{w}"
            df[mean_col] = df.groupby(ID_COL)[col].transform(
                lambda x: x.rolling(window=w, min_periods=1).mean()
            )
            n_new = n_new + 1  # type: ignore[operator]

            # Rolling std
            std_col = f"{col}_rstd_{w}"
            df[std_col] = df.groupby(ID_COL)[col].transform(
                lambda x: x.rolling(window=w, min_periods=1).std()
            )
            n_new = n_new + 1  # type: ignore[operator]

    # Fill NaN from rolling std (first window has NaN std)
    df.fillna(0, inplace=True)

    logger.info(f"  ✓ Added {n_new} rolling features (windows: {windows})")
    return df


# ═══════════════════════════════════════════════════════════════
#  2. Lag Features
# ═══════════════════════════════════════════════════════════════

def add_lag_features(
    df: pd.DataFrame,
    lag_steps: Optional[list[int]] = None,
) -> pd.DataFrame:
    """
    Create lagged versions of sensor readings (t-1, t-2, t-3).

    Lag features give the model access to previous values, enabling
    it to detect trends and accelerating degradation.

    Args:
        df:        DataFrame with sensor columns and engine_id.
        lag_steps: List of lag offsets (default: [1, 2, 3]).

    Returns:
        DataFrame with lag feature columns added.
    """
    if lag_steps is None:
        lag_steps = LAG_STEPS

    df = df.copy()
    sensor_cols = _get_sensor_cols(df)
    n_new: int = 0

    for lag in lag_steps:
        logger.info(f"    Computing lag features (lag={lag})...")
        for col in sensor_cols:
            lag_col = f"{col}_lag_{lag}"
            df[lag_col] = df.groupby(ID_COL)[col].shift(lag)
            n_new = n_new + 1  # type: ignore[operator]

    # Fill NaN from lags (first cycles don't have previous values)
    df.fillna(0, inplace=True)

    logger.info(f"  ✓ Added {n_new} lag features (steps: {lag_steps})")
    return df


# ═══════════════════════════════════════════════════════════════
#  3. Health Index (Composite Degradation Score)
# ═══════════════════════════════════════════════════════════════

def add_health_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a composite Health Index (HI) from sensor readings.

    The Health Index aggregates all sensor values into a single
    degradation score:
        HI = mean(all_normalized_sensor_values)

    Since sensors are already normalized [0, 1], HI naturally
    ranges from 0 to 1, where:
        - Values near 0 = healthy state
        - Values near 1 = degraded state

    Args:
        df: DataFrame with normalized sensor columns.

    Returns:
        DataFrame with 'health_index' column added.
    """
    df = df.copy()
    sensor_cols = _get_sensor_cols(df)

    if sensor_cols:
        df["health_index"] = df[sensor_cols].mean(axis=1)
        logger.info(
            f"  ✓ Health Index: "
            f"mean={df['health_index'].mean():.4f}, "
            f"range=[{df['health_index'].min():.4f}, {df['health_index'].max():.4f}]"
        )
    else:
        logger.warning("  ⚠ No sensor columns found — skipping health index.")

    return df


# ═══════════════════════════════════════════════════════════════
#  4. Cycle Normalization
# ═══════════════════════════════════════════════════════════════

def add_cycle_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cycle-based features:
      - cycle_norm: Current cycle normalized by engine's max cycle
      - cycle_squared: Squared cycle (captures nonlinear degradation)

    Args:
        df: DataFrame with cycle column and engine_id.

    Returns:
        DataFrame with cycle features added.
    """
    df = df.copy()

    # Normalize cycle within each engine
    max_cycles = df.groupby(ID_COL)[CYCLE_COL].transform("max")
    df["cycle_norm"] = df[CYCLE_COL] / max_cycles

    # Squared cycle for nonlinear patterns
    df["cycle_squared"] = df["cycle_norm"] ** 2

    logger.info(
        f"  ✓ Added cycle features: cycle_norm, cycle_squared"
    )

    return df


# ═══════════════════════════════════════════════════════════════
#  5. Rate of Change (First-Order Differences)
# ═══════════════════════════════════════════════════════════════

def add_rate_of_change(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute first-order differences (rate of change) for sensors.

    This captures whether sensor values are accelerating or decelerating,
    which is critical for early degradation detection.

    Args:
        df: DataFrame with sensor columns and engine_id.

    Returns:
        DataFrame with rate-of-change columns added.
    """
    df = df.copy()
    sensor_cols = _get_sensor_cols(df)
    n_new = 0

    for col in sensor_cols:
        diff_col = f"{col}_diff"
        df[diff_col] = df.groupby(ID_COL)[col].diff()
        n_new += 1

    df.fillna(0, inplace=True)

    logger.info(f"  ✓ Added {n_new} rate-of-change features")
    return df


# ═══════════════════════════════════════════════════════════════
#  6. Complete Feature Engineering Pipeline
# ═══════════════════════════════════════════════════════════════

def engineer_features(
    data: dict,
    save_processed: bool = True,
) -> dict:
    """
    Execute the full feature engineering pipeline on all splits.

    Pipeline:
      1. Rolling mean & std (windows: 5, 10)
      2. Lag features (t-1, t-2, t-3)
      3. Health index (composite score)
      4. Cycle features (normalized, squared)
      5. Rate of change (first differences)

    Args:
        data: Dictionary with "train_df", "val_df", "test_df", etc.
        save_processed: Whether to save feature-engineered CSVs.

    Returns:
        Updated dictionary with engineered feature DataFrames.
    """
    logger.info("\n" + "=" * 70)
    logger.info("  FEATURE ENGINEERING PIPELINE")
    logger.info("=" * 70)

    result = {}

    for split_name in ["train_df", "val_df", "test_df"]:
        if split_name not in data or data[split_name] is None:
            continue

        df = data[split_name].copy()
        logger.info(f"\n  Processing {split_name} ({len(df):,} rows)...")

        # Apply feature engineering steps
        logger.info(f"\n  [1/5] Rolling features...")
        df = add_rolling_features(df)

        logger.info(f"\n  [2/5] Lag features...")
        df = add_lag_features(df)

        logger.info(f"\n  [3/5] Health index...")
        df = add_health_index(df)

        logger.info(f"\n  [4/5] Cycle features...")
        df = add_cycle_features(df)

        logger.info(f"\n  [5/5] Rate of change...")
        df = add_rate_of_change(df)

        result[split_name] = df
        logger.info(f"  ✓ {split_name}: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # Copy through non-DataFrame items
    for key in data:
        if key not in result:
            result[key] = data[key]

    # Update feature columns list
    exclude = {ID_COL, CYCLE_COL, RUL_COL}
    result["feature_cols"] = [
        c for c in result["train_df"].columns if c not in exclude
    ]

    # ── Save engineered data ──────────────────────────────────
    if save_processed:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        for split_name in ["train_df", "val_df", "test_df"]:
            if split_name in result and result[split_name] is not None:
                fname = split_name.replace("_df", "_engineered.csv")
                result[split_name].to_csv(PROCESSED_DATA_DIR / fname, index=False)
                logger.info(f"  💾 Saved {fname}")

    # ── Summary ───────────────────────────────────────────────
    logger.info(f"\n{'=' * 70}")
    logger.info("  FEATURE ENGINEERING COMPLETE — Summary")
    logger.info(f"{'=' * 70}")
    logger.info(f"  Total features  : {len(result['feature_cols'])}")
    logger.info(f"  Train shape     : {result['train_df'].shape}")
    logger.info(f"  Val shape       : {result['val_df'].shape}")
    logger.info(f"  Test shape      : {result['test_df'].shape}")
    logger.info(f"{'=' * 70}\n")

    return result


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run feature engineering standalone:
        python -m src.feature_engineering
    """
    from src.data_ingestion import ingest_data  # type: ignore[import-not-found]
    from src.data_preprocessing import preprocess_data  # type: ignore[import-not-found]

    data = ingest_data(save_processed=False)
    data = preprocess_data(data, save_processed=False)
    result = engineer_features(data, save_processed=True)

    print(f"\n✅ Train shape: {result['train_df'].shape}")
    print(f"✅ Val shape:   {result['val_df'].shape}")
    print(f"✅ Test shape:  {result['test_df'].shape}")
    print(f"✅ Features:    {len(result['feature_cols'])}")
