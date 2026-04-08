"""
=============================================================================
Data Drift Detection Module
=============================================================================
Monitors incoming prediction data for distribution shifts compared
to the training data. Data drift can degrade model performance over time.

Drift Detection Methods:
  1. Statistical Tests (PSI — Population Stability Index)
  2. Feature-wise Mean/Std Comparison
  3. Distribution Overlap (KL Divergence)

PSI Interpretation:
  - PSI < 0.1  → No significant drift (STABLE)
  - PSI 0.1-0.2 → Moderate drift (WARNING)
  - PSI > 0.2  → Significant drift (ALERT — consider retraining)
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

from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Population Stability Index (PSI)
# ═══════════════════════════════════════════════════════════════

def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Calculate the Population Stability Index (PSI) between two distributions.

    PSI = Σ (actual_pct - expected_pct) × ln(actual_pct / expected_pct)

    Args:
        expected: Reference distribution (training data).
        actual:   New distribution (production data).
        n_bins:   Number of histogram bins.

    Returns:
        PSI value (float).
    """
    # Create bins from expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    # Bin both distributions
    expected_counts = np.histogram(expected, bins=breakpoints)[0]
    actual_counts = np.histogram(actual, bins=breakpoints)[0]

    # Convert to percentages (add small epsilon to avoid division by zero)
    eps = 1e-6
    expected_pct = (expected_counts + eps) / (expected_counts.sum() + eps * n_bins)
    actual_pct = (actual_counts + eps) / (actual_counts.sum() + eps * n_bins)

    # Compute PSI
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

    return float(psi)


def classify_psi(psi: float) -> str:
    """Classify PSI value into drift severity."""
    if psi < 0.1:
        return "STABLE"
    elif psi < 0.2:
        return "WARNING"
    else:
        return "ALERT"


# ═══════════════════════════════════════════════════════════════
#  2. Feature-wise Drift Report
# ═══════════════════════════════════════════════════════════════

def detect_feature_drift(
    train_df: pd.DataFrame,
    new_df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Compare distributions of each feature between training and new data.

    Args:
        train_df:     Training data DataFrame.
        new_df:       New/production data DataFrame.
        feature_cols: Feature columns to check.

    Returns:
        DataFrame with drift metrics per feature.
    """
    drift_records = []

    for col in feature_cols:
        if col not in train_df.columns or col not in new_df.columns:
            continue

        train_vals = train_df[col].dropna().values
        new_vals = new_df[col].dropna().values

        if len(train_vals) == 0 or len(new_vals) == 0:
            continue

        # Statistics comparison
        train_mean = float(np.mean(train_vals))
        new_mean = float(np.mean(new_vals))
        train_std = float(np.std(train_vals))
        new_std = float(np.std(new_vals))

        # PSI
        psi = calculate_psi(train_vals, new_vals)
        severity = classify_psi(psi)

        # Mean shift (as % of training std)
        if train_std > 0:
            mean_shift_pct = abs(new_mean - train_mean) / train_std * 100
        else:
            mean_shift_pct = 0.0

        drift_records.append({
            "feature": col,
            "train_mean": round(float(train_mean), 4),
            "new_mean": round(float(new_mean), 4),
            "train_std": round(float(train_std), 4),
            "new_std": round(float(new_std), 4),
            "mean_shift_%": round(float(mean_shift_pct), 2),
            "psi": round(float(psi), 4),
            "severity": severity,
        })

    drift_df = pd.DataFrame(drift_records)
    return drift_df


# ═══════════════════════════════════════════════════════════════
#  3. Drift Summary
# ═══════════════════════════════════════════════════════════════

def run_drift_check(
    train_df: pd.DataFrame,
    new_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict:
    """
    Run a complete drift check and return a summary report.

    Args:
        train_df:     Training data.
        new_df:       New/production data.
        feature_cols: Feature columns to monitor.

    Returns:
        Dictionary with drift report and recommendations.
    """
    logger.info("\n" + "=" * 70)
    logger.info("  DATA DRIFT DETECTION")
    logger.info("=" * 70)

    drift_df = detect_feature_drift(train_df, new_df, feature_cols)

    if drift_df.empty:
        logger.warning("  No features available for drift analysis.")
        return {"drift_df": drift_df, "recommendation": "NO_DATA"}

    # Summary counts
    n_stable = len(drift_df[drift_df["severity"] == "STABLE"])
    n_warning = len(drift_df[drift_df["severity"] == "WARNING"])
    n_alert = len(drift_df[drift_df["severity"] == "ALERT"])

    logger.info(f"\n  Feature drift summary:")
    logger.info(f"    🟢 Stable  : {n_stable} features")
    logger.info(f"    🟡 Warning : {n_warning} features")
    logger.info(f"    🔴 Alert   : {n_alert} features")

    # Show drifted features
    drifted = drift_df[drift_df["severity"] != "STABLE"]
    if not drifted.empty:
        logger.info(f"\n  Drifted features:")
        for _, row in drifted.iterrows():
            icon = "🟡" if row["severity"] == "WARNING" else "🔴"
            logger.info(
                f"    {icon} {row['feature']}: PSI={row['psi']:.4f} "
                f"(shift={row['mean_shift_%']:.1f}%)"
            )

    # Recommendation
    if n_alert > len(feature_cols) * 0.3:
        recommendation = "RETRAIN"
        logger.warning("  ⚠ RECOMMENDATION: Significant drift detected — RETRAIN model!")
    elif n_warning > len(feature_cols) * 0.5:
        recommendation = "MONITOR"
        logger.info("  ℹ RECOMMENDATION: Moderate drift — monitor closely.")
    else:
        recommendation = "OK"
        logger.info("  ✅ RECOMMENDATION: Data distribution is stable.")

    logger.info(f"{'=' * 70}\n")

    return {
        "drift_df": drift_df,
        "n_stable": n_stable,
        "n_warning": n_warning,
        "n_alert": n_alert,
        "recommendation": recommendation,
    }
