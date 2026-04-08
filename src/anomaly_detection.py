"""
=============================================================================
Anomaly Detection Module
=============================================================================
Detects abnormal engine behavior using two complementary approaches:

  1. Isolation Forest   — Unsupervised tree-based outlier detection
  2. Z-Score Filtering  — Statistical deviation from population mean

Both methods operate on the feature space produced by the engineering
pipeline and return a normalized anomaly score per sample. Higher values
indicate greater likelihood of abnormal degradation.

Reference:
  Liu, F.T., Ting, K.M. & Zhou, Z. (2008). Isolation Forest.
  *Eighth IEEE International Conference on Data Mining.*
=============================================================================
"""

import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
import joblib  # type: ignore[import-not-found]
from sklearn.ensemble import IsolationForest  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import MODELS_DIR, PLOTS_DIR, RANDOM_SEED  # type: ignore[import-not-found]
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Isolation Forest Anomaly Detector
# ═══════════════════════════════════════════════════════════════

class AnomalyDetector:
    """
    Wraps scikit-learn's IsolationForest for engine health anomaly detection.

    Attributes:
        model:      The fitted IsolationForest instance.
        is_fitted:  Whether the model has been trained.
    """

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 200,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray) -> None:
        """Fit the Isolation Forest on training data (healthy baselines)."""
        logger.info(f"    Fitting Isolation Forest on {X.shape[0]:,} samples...")
        start = time.time()
        self.model.fit(X)
        self.is_fitted = True
        logger.info(f"    Isolation Forest fitted in {time.time() - start:.1f}s")

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly scores for each row. Higher = more anomalous.

        The raw `decision_function` returns LOWER values for outliers,
        so we negate it to get an intuitive "higher = more anomalous" score.
        """
        if not self.is_fitted:
            self.fit(X)

        raw_scores = self.model.decision_function(X)  # lower → more anomalous
        anomaly_scores: np.ndarray = -raw_scores     # flip sign
        return anomaly_scores

    def predict_labels(self, X: np.ndarray) -> np.ndarray:
        """Return binary labels: 1 = normal, -1 = anomaly."""
        if not self.is_fitted:
            self.fit(X)
        return self.model.predict(X)

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist the fitted model to disk."""
        save_path = path or (MODELS_DIR / "anomaly_detector.joblib")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, save_path)
        logger.info(f"  💾 Anomaly detector saved: {save_path.name}")
        return save_path

    def load(self, path: Optional[Path] = None) -> None:
        """Load a previously saved model."""
        load_path = path or (MODELS_DIR / "anomaly_detector.joblib")
        if not load_path.exists():
            raise FileNotFoundError(f"Anomaly model not found: {load_path}")
        self.model = joblib.load(load_path)
        self.is_fitted = True
        logger.info(f"  📂 Anomaly detector loaded: {load_path.name}")


# ═══════════════════════════════════════════════════════════════
#  2. Z-Score Based Anomaly Detection
# ═══════════════════════════════════════════════════════════════

def compute_zscore_anomalies(
    df: pd.DataFrame,
    feature_cols: list[str],
    threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Flag rows where ANY feature exceeds `threshold` standard deviations
    from the population mean. This is a simple but effective filter
    for gross sensor faults.

    Args:
        df:           Input DataFrame.
        feature_cols: Columns to check.
        threshold:    Number of standard deviations to flag.

    Returns:
        DataFrame with added columns:
          - zscore_max:       Maximum absolute Z-score across all features
          - zscore_anomaly:   Boolean flag (True if zscore_max > threshold)
    """
    features = df[feature_cols]
    means = features.mean()
    stds = features.std().replace(0, 1)  # prevent division by zero

    z_scores = ((features - means) / stds).abs()
    df = df.copy()
    df["zscore_max"] = z_scores.max(axis=1)
    df["zscore_anomaly"] = df["zscore_max"] > threshold
    return df


# ═══════════════════════════════════════════════════════════════
#  3. Full Anomaly Detection Pipeline
# ═══════════════════════════════════════════════════════════════

def run_anomaly_detection(
    data: dict,
    save_model: bool = True,
) -> dict:
    """
    Run the complete anomaly detection pipeline on training and validation data.

    Args:
        data:       Dictionary with train_df, val_df, feature_cols.
        save_model: Whether to persist the trained Isolation Forest.

    Returns:
        Dictionary with anomaly statistics and the fitted detector.
    """
    logger.info("\n" + "=" * 70)
    logger.info("  🔍 ANOMALY DETECTION")
    logger.info("=" * 70)

    feature_cols = data["feature_cols"]
    X_train = data["train_df"][feature_cols].values.astype(np.float32)
    X_val = data["val_df"][feature_cols].values.astype(np.float32)

    # ── Isolation Forest ──────────────────────────────────────
    detector = AnomalyDetector()
    detector.fit(X_train)

    train_scores = detector.predict_score(X_train)
    val_scores = detector.predict_score(X_val)
    train_labels = detector.predict_labels(X_train)
    val_labels = detector.predict_labels(X_val)

    train_anomalies = int(np.sum(train_labels == -1))
    val_anomalies = int(np.sum(val_labels == -1))

    logger.info(f"  Isolation Forest Results:")
    logger.info(f"    Train anomalies: {train_anomalies:,} / {len(X_train):,} "
                f"({train_anomalies / len(X_train) * 100:.1f}%)")
    logger.info(f"    Val anomalies:   {val_anomalies:,} / {len(X_val):,} "
                f"({val_anomalies / len(X_val) * 100:.1f}%)")

    # ── Z-Score Anomalies ─────────────────────────────────────
    train_zscore = compute_zscore_anomalies(data["train_df"], feature_cols)
    val_zscore = compute_zscore_anomalies(data["val_df"], feature_cols)

    train_z_count = int(train_zscore["zscore_anomaly"].sum())
    val_z_count = int(val_zscore["zscore_anomaly"].sum())

    logger.info(f"\n  Z-Score Anomalies (threshold=3σ):")
    logger.info(f"    Train: {train_z_count:,}")
    logger.info(f"    Val:   {val_z_count:,}")

    if save_model:
        detector.save()

    # ── Plot anomaly distribution ─────────────────────────────
    _plot_anomaly_distribution(val_scores, val_labels)

    return {
        "detector": detector,
        "train_anomaly_count": train_anomalies,
        "val_anomaly_count": val_anomalies,
        "train_scores": train_scores,
        "val_scores": val_scores,
    }


def _plot_anomaly_distribution(scores: np.ndarray, labels: np.ndarray) -> None:
    """Plot the distribution of anomaly scores, coloring outliers."""
    import matplotlib  # type: ignore[import-not-found]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    normal_mask = labels == 1
    anomaly_mask = labels == -1

    ax.hist(scores[normal_mask], bins=50, alpha=0.7,
            color="#2ecc71", label="Normal", edgecolor="white")
    ax.hist(scores[anomaly_mask], bins=20, alpha=0.8,
            color="#e74c3c", label="Anomaly", edgecolor="white")

    ax.set_xlabel("Anomaly Score (higher = more anomalous)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Isolation Forest — Anomaly Score Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    path = PLOTS_DIR / "11_anomaly_score_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  📈 Saved plot: {path.name}")
