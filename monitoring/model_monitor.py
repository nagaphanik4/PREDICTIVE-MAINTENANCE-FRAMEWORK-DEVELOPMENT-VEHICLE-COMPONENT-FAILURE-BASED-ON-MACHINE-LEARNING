"""
=============================================================================
Model Performance Monitor
=============================================================================
Tracks model prediction quality over time and raises alerts when
performance degrades beyond acceptable thresholds.

Monitors:
  - Prediction distribution shifts
  - Running RMSE (if ground truth becomes available)
  - Alert rate (% of CRITICAL predictions)
  - Prediction latency
=============================================================================
"""

import sys
import time
from pathlib import Path
from typing import Optional
from datetime import datetime
from collections import deque

import numpy as np  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import CRITICAL_RUL_THRESHOLD  # type: ignore[import-not-found]
from config.logging_config import logger  # type: ignore[import-not-found]


class ModelMonitor:
    """
    Tracks model predictions and performance metrics in a sliding window.

    Usage:
        monitor = ModelMonitor(window_size=1000)
        monitor.record_prediction(pred_rul=45.2, actual_rul=42)
        stats = monitor.get_stats()
    """

    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.predictions = deque(maxlen=window_size)
        self.actuals = deque(maxlen=window_size)
        self.latencies_ms = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)

    def record_prediction(
        self,
        pred_rul: float,
        actual_rul: Optional[float] = None,
        latency_ms: Optional[float] = None,
    ):
        """Record a single prediction event."""
        self.predictions.append(pred_rul)
        self.timestamps.append(datetime.now())

        if actual_rul is not None:
            self.actuals.append(actual_rul)

        if latency_ms is not None:
            self.latencies_ms.append(latency_ms)

    def get_stats(self) -> dict:
        """
        Compute current monitoring statistics.

        Returns:
            Dictionary with:
              - total_predictions: int
              - mean_predicted_rul: float
              - std_predicted_rul: float
              - critical_rate: float  (% of CRITICAL predictions)
              - running_rmse: float  (if actuals available)
              - mean_latency_ms: float
        """
        if not self.predictions:
            return {"total_predictions": 0}

        preds = np.array(self.predictions)
        stats = {
            "total_predictions": len(preds),
            "mean_predicted_rul": float(np.mean(preds)),
            "std_predicted_rul": float(np.std(preds)),
            "min_predicted_rul": float(np.min(preds)),
            "max_predicted_rul": float(np.max(preds)),
            "critical_rate": float(
                np.sum(preds < CRITICAL_RUL_THRESHOLD) / len(preds) * 100
            ),
        }

        # Running RMSE if actuals are available
        if self.actuals:
            actuals = np.array(self.actuals)
            min_len = min(len(preds), len(actuals))
            stats["running_rmse"] = float(
                np.sqrt(np.mean((preds[-min_len:] - actuals[-min_len:]) ** 2))
            )

        # Latency stats
        if self.latencies_ms:
            lats = np.array(self.latencies_ms)
            stats["mean_latency_ms"] = float(np.mean(lats))
            stats["p95_latency_ms"] = float(np.percentile(lats, 95))
            stats["p99_latency_ms"] = float(np.percentile(lats, 99))

        return stats

    def check_alerts(self) -> list[str]:
        """
        Check for monitoring alerts.

        Returns:
            List of alert messages (empty = all OK).
        """
        alerts = []
        stats = self.get_stats()

        if stats["total_predictions"] == 0:
            return alerts

        # Alert: High critical rate
        if stats["critical_rate"] > 50:
            alerts.append(
                f"🔴 HIGH CRITICAL RATE: {stats['critical_rate']:.1f}% of "
                f"predictions are CRITICAL"
            )

        # Alert: Running RMSE degradation
        if "running_rmse" in stats and stats["running_rmse"] > 40:
            alerts.append(
                f"🟡 PERFORMANCE DEGRADATION: Running RMSE = "
                f"{stats['running_rmse']:.2f} (threshold: 40)"
            )

        # Alert: High latency
        if "p95_latency_ms" in stats and stats["p95_latency_ms"] > 500:
            alerts.append(
                f"⚠ HIGH LATENCY: P95 latency = {stats['p95_latency_ms']:.0f}ms"
            )

        return alerts

    def log_status(self):
        """Log current monitoring status."""
        stats = self.get_stats()
        if stats["total_predictions"] == 0:
            logger.info("  📊 Monitor: No predictions recorded yet.")
            return

        logger.info(f"  📊 Model Monitor Status:")
        logger.info(f"     Predictions      : {stats['total_predictions']}")
        logger.info(f"     Mean predicted RUL: {stats['mean_predicted_rul']:.1f}")
        logger.info(f"     Critical rate     : {stats['critical_rate']:.1f}%")

        if "running_rmse" in stats:
            logger.info(f"     Running RMSE     : {stats['running_rmse']:.2f}")

        if "mean_latency_ms" in stats:
            logger.info(f"     Mean latency     : {stats['mean_latency_ms']:.1f}ms")

        alerts = self.check_alerts()
        if alerts:
            for alert in alerts:
                logger.warning(f"     {alert}")
        else:
            logger.info(f"     Status: ✅ All OK")
