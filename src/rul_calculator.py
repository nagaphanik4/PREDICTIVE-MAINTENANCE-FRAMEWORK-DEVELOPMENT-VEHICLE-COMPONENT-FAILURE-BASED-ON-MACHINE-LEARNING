"""
=============================================================================
RUL (Remaining Useful Life) Calculator
=============================================================================
Computes Remaining Useful Life labels for the NASA CMAPSS dataset.

Mathematical Foundation:
    For TRAINING data (run-to-failure trajectories):
        RUL(engine_i, cycle_t) = max_cycle(engine_i) - cycle_t

        Example: Engine #1 fails at cycle 200
            cycle  1 → RUL = 199
            cycle 50 → RUL = 150
            cycle 200 → RUL = 0  (failure)

    For TEST data (truncated trajectories):
        The ground-truth RUL is provided in RUL_FD00X.txt.
        We attach it to the LAST cycle of each engine in the test set.

    RUL Capping Strategy:
        Early cycles have very high RUL (e.g., 300+), but degradation
        is barely detectable at those stages. Capping RUL at a max value
        (e.g., 125) reduces noise and improves model performance.
        
        Capped_RUL = min(RUL, cap_value)

Reference:
    A. Saxena et al., "Damage Propagation Modeling for Aircraft Engine
    Run-to-Failure Simulation", PHM08, Denver CO, 2008.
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
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    RUL_CAP,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Calculate RUL for Training Data
# ═══════════════════════════════════════════════════════════════

def calculate_training_rul(
    df: pd.DataFrame,
    cap: Optional[int] = None,
) -> pd.DataFrame:
    """
    Calculate RUL labels for training data (run-to-failure trajectories).

    Formula:
        RUL = max_cycle(engine) - current_cycle
        Capped_RUL = min(RUL, cap) if cap is not None

    Args:
        df:  Training DataFrame with engine_id and cycle columns.
        cap: Maximum RUL value for capping. Uses RUL_CAP from settings if None.

    Returns:
        DataFrame with 'rul' column added.
    """
    if cap is None:
        cap = RUL_CAP

    df = df.copy()

    logger.info("  Computing RUL for training data...")

    # Step 1: Find the maximum cycle (failure point) for each engine
    max_cycles = df.groupby(ID_COL)[CYCLE_COL].max()
    logger.info(
        f"    Engine lifespans: "
        f"min={max_cycles.min()}, max={max_cycles.max()}, "
        f"mean={max_cycles.mean():.1f} cycles"
    )

    # Step 2: Merge and compute RUL
    df = df.merge(
        max_cycles.rename("_max_cycle"),
        on=ID_COL,
        how="left",
    )
    df[RUL_COL] = df["_max_cycle"] - df[CYCLE_COL]
    df.drop(columns=["_max_cycle"], inplace=True)

    # Step 3: Apply capping
    if cap is not None:
        rows_capped = (df[RUL_COL] > cap).sum()
        df[RUL_COL] = df[RUL_COL].clip(upper=cap)
        logger.info(
            f"    RUL capped at {cap}: "
            f"{rows_capped:,} rows affected ({rows_capped/len(df)*100:.1f}%)"
        )

    # Step 4: Summary statistics
    logger.info(
        f"    RUL stats → "
        f"mean={df[RUL_COL].mean():.1f}, "
        f"median={df[RUL_COL].median():.1f}, "
        f"std={df[RUL_COL].std():.1f}, "
        f"min={df[RUL_COL].min()}, "
        f"max={df[RUL_COL].max()}"
    )

    return df


# ═══════════════════════════════════════════════════════════════
#  2. Attach Ground-Truth RUL to Test Data
# ═══════════════════════════════════════════════════════════════

def attach_test_rul(
    test_df: pd.DataFrame,
    rul_true: pd.Series,
) -> pd.DataFrame:
    """
    Attach ground-truth RUL to the LAST cycle of each test engine.

    The RUL_FD00X.txt file contains the true RUL for each test engine
    at its last observed cycle. We compute:
        RUL(cycle_t) = rul_true + (max_test_cycle - cycle_t)

    Args:
        test_df:  Test DataFrame with engine_id and cycle columns.
        rul_true: Ground-truth RUL Series indexed by engine_id.

    Returns:
        Test DataFrame with 'rul' column added for all cycles.
    """
    test_df = test_df.copy()

    logger.info("  Attaching ground-truth RUL to test data...")

    # Find the max cycle for each test engine
    max_cycles = test_df.groupby(ID_COL)[CYCLE_COL].max()

    # Create a mapping: for each engine, RUL at any cycle =
    # rul_true + (max_cycle - current_cycle)
    rul_list = []
    for engine_id in test_df[ID_COL].unique():
        engine_mask = test_df[ID_COL] == engine_id
        engine_data = test_df.loc[engine_mask].copy()
        max_cycle = max_cycles[engine_id]
        true_rul = rul_true.loc[engine_id]

        # RUL at each cycle
        engine_data[RUL_COL] = true_rul + (max_cycle - engine_data[CYCLE_COL])
        rul_list.append(engine_data)

    test_df = pd.concat(rul_list, ignore_index=True)

    logger.info(
        f"    Test RUL stats → "
        f"mean={test_df[RUL_COL].mean():.1f}, "
        f"min={test_df[RUL_COL].min()}, "
        f"max={test_df[RUL_COL].max()}"
    )

    return test_df


# ═══════════════════════════════════════════════════════════════
#  3. RUL Distribution Analysis
# ═══════════════════════════════════════════════════════════════

def analyze_rul_distribution(df: pd.DataFrame, dataset_name: str = "Dataset") -> dict:
    """
    Analyze the RUL distribution and return key statistics.

    Args:
        df:           DataFrame with RUL column.
        dataset_name: Name for logging purposes.

    Returns:
        Dictionary with distribution statistics.
    """
    if RUL_COL not in df.columns:
        logger.warning(f"  No RUL column in {dataset_name} — skipping analysis.")
        return {}

    rul = df[RUL_COL]
    stats = {
        "count": len(rul),
        "mean": float(rul.mean()),
        "median": float(rul.median()),
        "std": float(rul.std()),
        "min": int(rul.min()),
        "max": int(rul.max()),
        "q25": float(rul.quantile(0.25)),
        "q75": float(rul.quantile(0.75)),
        "skewness": float(rul.skew()),
        "kurtosis": float(rul.kurtosis()),
        "pct_critical": float((rul < 30).sum() / len(rul) * 100),
        "pct_healthy": float((rul > 100).sum() / len(rul) * 100),
    }

    logger.info(f"\n  📊 RUL Distribution Analysis — {dataset_name}")
    logger.info(f"     Count        : {stats['count']:,}")
    logger.info(f"     Mean ± Std   : {stats['mean']:.1f} ± {stats['std']:.1f}")
    logger.info(f"     Median       : {stats['median']:.1f}")
    logger.info(f"     Range        : [{stats['min']}, {stats['max']}]")
    logger.info(f"     IQR          : [{stats['q25']:.1f}, {stats['q75']:.1f}]")
    logger.info(f"     Critical (<30) : {stats['pct_critical']:.1f}%")
    logger.info(f"     Healthy (>100) : {stats['pct_healthy']:.1f}%")

    return stats


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run RUL calculator standalone:
        python -m src.rul_calculator
    """
    from src.data_ingestion import ingest_data  # type: ignore[import-not-found]

    data = ingest_data(save_processed=False)

    # The ingestion already calculates training RUL, but let's
    # also demonstrate attaching test RUL
    test_with_rul = attach_test_rul(data["test_df"], data["rul_true"])
    analyze_rul_distribution(data["train_df"], "Training")
    analyze_rul_distribution(test_with_rul, "Test")
