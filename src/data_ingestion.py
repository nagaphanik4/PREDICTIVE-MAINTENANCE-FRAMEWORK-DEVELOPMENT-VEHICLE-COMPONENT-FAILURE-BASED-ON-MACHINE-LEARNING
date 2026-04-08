"""
=============================================================================
Data Ingestion Module
=============================================================================
Loads the NASA CMAPSS Turbofan Engine Degradation dataset from raw text files
into structured Pandas DataFrames ready for downstream processing.

Responsibilities:
  1. Load train_FD00X.txt  → Training DataFrame (run-to-failure trajectories)
  2. Load test_FD00X.txt   → Test DataFrame (truncated trajectories)
  3. Load RUL_FD00X.txt    → Ground-truth RUL values for test engines
  4. Assign proper column names (engine_id, cycle, op_settings, sensors)
  5. Calculate RUL labels for training data: RUL = max_cycle - current_cycle
  6. Optionally cap RUL to reduce high-RUL noise from early cycles

Reference:
  A. Saxena, K. Goebel, D. Simon, and N. Eklund,
  "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation",
  Proceedings of PHM08, Denver CO, 2008.
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path for config imports ─────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    ALL_RAW_COLUMNS,
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    SENSOR_COLUMNS,
    OPERATIONAL_SETTINGS,
    EXPECTED_NUM_COLUMNS,
    DATASET_ID,
    TRAIN_FILE,
    TEST_FILE,
    RUL_FILE,
    RUL_CAP,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Load Raw Text File → DataFrame
# ═══════════════════════════════════════════════════════════════

def load_raw_file(file_path: Path, columns: Optional[list[str]] = None) -> pd.DataFrame:
    """
    Load a space-separated CMAPSS text file into a DataFrame.

    The raw NASA files have:
      - No header row
      - Space-separated values
      - 26 columns (engine_id, cycle, 3 op_settings, 21 sensors)
      - A trailing space on each line (creates an extra NaN column)

    Args:
        file_path: Path to the .txt file.
        columns:   Column names to assign. Defaults to ALL_RAW_COLUMNS.

    Returns:
        pd.DataFrame with named columns and correct dtypes.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        ValueError: If column count doesn't match expectations.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {file_path}\n"
            f"Run 'python download_dataset.py' first to download the dataset."
        )

    if columns is None:
        columns = ALL_RAW_COLUMNS

    logger.info(f"Loading raw data from: {file_path.name}")

    # Read space-separated file with no header
    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    # The trailing space sometimes creates an extra NaN column — drop it
    df.dropna(axis=1, how="all", inplace=True)

    # Validate column count
    if df.shape[1] != EXPECTED_NUM_COLUMNS:
        raise ValueError(
            f"Expected {EXPECTED_NUM_COLUMNS} columns in {file_path.name}, "
            f"but found {df.shape[1]}. The file may be corrupted."
        )

    # Assign meaningful column names
    df.columns = columns

    # Set correct dtypes
    df[ID_COL] = df[ID_COL].astype(int)
    df[CYCLE_COL] = df[CYCLE_COL].astype(int)

    logger.info(
        f"  ✓ Loaded {file_path.name}: "
        f"{df.shape[0]:,} rows × {df.shape[1]} cols "
        f"| Engines: {df[ID_COL].nunique()}"
    )

    return df


# ═══════════════════════════════════════════════════════════════
#  2. Load Ground-Truth RUL File
# ═══════════════════════════════════════════════════════════════

def load_rul_file(file_path: Optional[Path] = None) -> pd.Series:
    """
    Load the RUL_FD00X.txt ground-truth file.

    This file contains one integer per line — the true Remaining Useful Life
    for each test engine (in the same order as engine IDs in the test data).

    Args:
        file_path: Path to the RUL file. Defaults to RUL_FILE from settings.

    Returns:
        pd.Series of ground-truth RUL values (indexed from 1..N).
    """
    if file_path is None:
        file_path = RUL_FILE

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"RUL file not found: {file_path}\n"
            f"Run 'python download_dataset.py' first."
        )

    logger.info(f"Loading ground-truth RUL from: {file_path.name}")

    rul_values = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=["rul_true"],
        engine="python",
    )

    # Index starts from 1 (engine_id = 1, 2, ..., N)
    rul_values.index = range(1, len(rul_values) + 1)
    rul_values.index.name = ID_COL

    logger.info(
        f"  ✓ Loaded {file_path.name}: "
        f"{len(rul_values)} engines "
        f"| RUL range: {rul_values['rul_true'].min()} – {rul_values['rul_true'].max()} cycles"
    )

    return rul_values["rul_true"]


# ═══════════════════════════════════════════════════════════════
#  3. Calculate RUL for Training Data
# ═══════════════════════════════════════════════════════════════

def calculate_rul(df: pd.DataFrame, cap: Optional[int] = None) -> pd.DataFrame:
    """
    Calculate Remaining Useful Life (RUL) labels for training data.

    Formula:  RUL = max_cycle_of_engine - current_cycle

    Since the training data contains complete run-to-failure trajectories,
    the last cycle of each engine represents failure (RUL = 0).

    Optionally, RUL can be "capped" at a maximum value. This is a common
    technique because very high RUL values (e.g., 300 cycles remaining)
    add noise — the degradation pattern is barely detectable at that stage.

    Args:
        df:  Training DataFrame with engine_id and cycle columns.
        cap: Maximum RUL value (e.g., 125). Values above this are clipped.
             Set to None to disable capping.

    Returns:
        DataFrame with a new 'rul' column appended.
    """
    if cap is None:
        cap = RUL_CAP

    df = df.copy()

    # Get the maximum cycle (= failure point) for each engine
    max_cycles = df.groupby(ID_COL)[CYCLE_COL].max()

    # Merge back and compute RUL
    df = df.merge(
        max_cycles.rename("max_cycle"),
        on=ID_COL,
        how="left",
    )
    df[RUL_COL] = df["max_cycle"] - df[CYCLE_COL]
    df.drop(columns=["max_cycle"], inplace=True)

    # Apply RUL capping
    if cap is not None:
        original_max = df[RUL_COL].max()
        df[RUL_COL] = df[RUL_COL].clip(upper=cap)
        logger.info(f"  ✓ RUL capped at {cap} (original max was {original_max})")
    else:
        logger.info(f"  ✓ RUL calculated without capping (max = {df[RUL_COL].max()})")

    logger.info(
        f"  ✓ RUL statistics: "
        f"mean={df[RUL_COL].mean():.1f}, "
        f"median={df[RUL_COL].median():.1f}, "
        f"min={df[RUL_COL].min()}, "
        f"max={df[RUL_COL].max()}"
    )

    return df


# ═══════════════════════════════════════════════════════════════
#  4. Full Ingestion Pipeline
# ═══════════════════════════════════════════════════════════════

def ingest_data(
    dataset_id: Optional[str] = None,
    rul_cap: Optional[int] = None,
    save_processed: bool = True,
) -> dict:
    """
    Execute the complete data ingestion pipeline:
      1. Load training data from raw text file
      2. Load test data from raw text file
      3. Load ground-truth RUL values
      4. Calculate RUL labels for training data
      5. (Optional) Save processed DataFrames to CSV

    Args:
        dataset_id:     CMAPSS subset to use (e.g., "FD001"). Defaults to settings.
        rul_cap:        Max RUL value for capping. Defaults to settings.
        save_processed: Whether to save the ingested data as CSV files.

    Returns:
        Dictionary with keys:
          - "train_df": Training DataFrame with RUL labels
          - "test_df":  Test DataFrame (no RUL — that's what we predict)
          - "rul_true": Ground-truth RUL Series for test engines
    """
    if dataset_id is None:
        dataset_id = DATASET_ID

    logger.info("=" * 70)
    logger.info(f"  DATA INGESTION PIPELINE — Dataset: {dataset_id}")
    logger.info("=" * 70)

    # ── Resolve file paths ────────────────────────────────────
    train_file = RAW_DATA_DIR / f"train_{dataset_id}.txt"
    test_file = RAW_DATA_DIR / f"test_{dataset_id}.txt"
    rul_file = RAW_DATA_DIR / f"RUL_{dataset_id}.txt"

    # ── Step 1: Load training data ────────────────────────────
    logger.info("\n[Step 1/4] Loading training data...")
    train_df = load_raw_file(train_file)

    # ── Step 2: Load test data ────────────────────────────────
    logger.info("\n[Step 2/4] Loading test data...")
    test_df = load_raw_file(test_file)

    # ── Step 3: Load ground-truth RUL ─────────────────────────
    logger.info("\n[Step 3/4] Loading ground-truth RUL values...")
    rul_true = load_rul_file(rul_file)

    # ── Step 4: Calculate RUL labels for training data ────────
    logger.info("\n[Step 4/4] Calculating RUL labels for training data...")
    train_df = calculate_rul(train_df, cap=rul_cap)

    # ── Save processed data ───────────────────────────────────
    if save_processed:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        train_out = PROCESSED_DATA_DIR / f"train_{dataset_id}_ingested.csv"
        test_out = PROCESSED_DATA_DIR / f"test_{dataset_id}_ingested.csv"
        rul_out = PROCESSED_DATA_DIR / f"rul_true_{dataset_id}.csv"

        train_df.to_csv(train_out, index=False)
        test_df.to_csv(test_out, index=False)
        rul_true.to_csv(rul_out, header=True)

        logger.info(f"\n  💾 Saved processed data:")
        logger.info(f"     → {train_out.name}  ({train_df.shape[0]:,} rows)")
        logger.info(f"     → {test_out.name}   ({test_df.shape[0]:,} rows)")
        logger.info(f"     → {rul_out.name}     ({len(rul_true)} engines)")

    # ── Summary ───────────────────────────────────────────────
    logger.info(f"\n{'=' * 70}")
    logger.info("  INGESTION COMPLETE — Summary")
    logger.info(f"{'=' * 70}")
    logger.info(f"  Training data : {train_df.shape[0]:,} rows × {train_df.shape[1]} cols")
    logger.info(f"                  {train_df[ID_COL].nunique()} engines")
    logger.info(f"  Test data     : {test_df.shape[0]:,} rows × {test_df.shape[1]} cols")
    logger.info(f"                  {test_df[ID_COL].nunique()} engines")
    logger.info(f"  RUL range     : {rul_true.min()} – {rul_true.max()} cycles")
    logger.info(f"  RUL cap       : {rul_cap if rul_cap is not None else RUL_CAP}")
    logger.info(f"{'=' * 70}\n")

    return {
        "train_df": train_df,
        "test_df": test_df,
        "rul_true": rul_true,
    }


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run the data ingestion pipeline standalone:
        python -m src.data_ingestion
    """
    result = ingest_data()
    print(f"\n✅ Training shape: {result['train_df'].shape}")
    print(f"✅ Test shape:     {result['test_df'].shape}")
    print(f"✅ RUL entries:    {len(result['rul_true'])}")
    print(f"\nFirst 5 rows of training data (with RUL):")
    print(result["train_df"].head().to_string(index=False))
