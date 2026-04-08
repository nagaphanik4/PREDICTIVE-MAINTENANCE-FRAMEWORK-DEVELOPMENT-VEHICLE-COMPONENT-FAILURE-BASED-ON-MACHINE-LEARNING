"""
=============================================================================
Hybrid Prediction Logic — Multi-Model Ensemble Scoring
=============================================================================
Fuses predictions from classical ML (RF/XGBoost), deep learning (LSTM),
and anomaly detection (Isolation Forest) into a single **Hybrid Health Score**.

Methodology:
  1. Weighted Average RUL  — Blends tree-based and LSTM RUL predictions
  2. Anomaly Penalty       — Reduces estimated RUL if the engine shows
                             abnormal sensor patterns detected by Isolation Forest
  3. Confidence Level      — Quantifies prediction reliability based on
                             inter-model agreement

This approach is inspired by ensemble-based prognostics research:
  Ramasso, E., & Saxena, A. (2014). Performance Benchmarking and Analysis
  of Prognostic Methods for CMAPSS Datasets.
=============================================================================
"""

import sys
from pathlib import Path
from typing import Optional

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import CRITICAL_RUL_THRESHOLD  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Hybrid Health Score Computation
# ═══════════════════════════════════════════════════════════════

def compute_hybrid_score(
    rf_rul: float,
    lstm_rul: Optional[float] = None,
    anomaly_score: float = 0.0,
    rf_weight: float = 0.6,
    lstm_weight: float = 0.4,
) -> tuple[float, str, str, float]:
    """
    Combine multiple model outputs into a single health assessment.

    Args:
        rf_rul:         RUL from tree-based model (RF / XGBoost).
        lstm_rul:       RUL from LSTM model (None if not available).
        anomaly_score:  Score from Isolation Forest (higher = more abnormal).
        rf_weight:      Weight for tree-based RUL in ensemble.
        lstm_weight:    Weight for LSTM RUL in ensemble.

    Returns:
        Tuple of:
          - final_rul   (float): Adjusted remaining useful life.
          - status      (str):   "CRITICAL" | "WARNING" | "HEALTHY".
          - model_used  (str):   Description of the model(s) used.
          - confidence  (float): 0.0–1.0 confidence level.
    """
    # ── Step 1: Ensemble RUL ──────────────────────────────────
    if lstm_rul is not None and lstm_rul >= 0:
        final_rul = (rf_rul * rf_weight) + (lstm_rul * lstm_weight)
        model_used = "Hybrid (Tree + LSTM)"

        # Confidence from inter-model agreement
        diff = abs(rf_rul - lstm_rul)
        max_rul = max(rf_rul, lstm_rul, 1.0)
        confidence = max(0.0, 1.0 - (diff / max_rul))
    else:
        final_rul = rf_rul
        model_used = "Tree Ensemble"
        confidence = 0.85  # Solo model gets default confidence

    # ── Step 2: Anomaly Penalty ───────────────────────────────
    # If anomaly_score > 0.1, progressively reduce the RUL estimate.
    # This makes the system more conservative when sensors look abnormal.
    if anomaly_score > 0.1:
        penalty_factor = 1.0 - min(anomaly_score * 1.5, 0.5)  # Cap at 50% reduction
        final_rul = final_rul * penalty_factor
        confidence *= 0.9  # Reduce confidence when anomalies are detected
        model_used += " + Anomaly Adj."

    # ── Step 3: Clamp to reasonable ranges ────────────────────
    final_rul = max(final_rul, 0.0)
    confidence = min(max(confidence, 0.0), 1.0)

    # ── Step 4: Status classification ─────────────────────────
    if final_rul < CRITICAL_RUL_THRESHOLD:
        status = "CRITICAL"
    elif final_rul < CRITICAL_RUL_THRESHOLD * 2:
        status = "WARNING"
    else:
        status = "HEALTHY"

    return final_rul, status, model_used, confidence


# ═══════════════════════════════════════════════════════════════
#  2. Batch Hybrid Scoring
# ═══════════════════════════════════════════════════════════════

def compute_batch_hybrid_scores(
    rf_ruls: list[float],
    lstm_ruls: Optional[list[float]] = None,
    anomaly_scores: Optional[list[float]] = None,
) -> list[dict]:
    """
    Compute hybrid scores for a batch of predictions.

    Args:
        rf_ruls:        List of tree-model RUL predictions.
        lstm_ruls:      List of LSTM RUL predictions (or None).
        anomaly_scores: List of anomaly scores (or None).

    Returns:
        List of dicts with keys: final_rul, status, model_used, confidence.
    """
    n = len(rf_ruls)
    _lstm = lstm_ruls if lstm_ruls else [None] * n  # type: ignore[list-item]
    _anoms = anomaly_scores if anomaly_scores else [0.0] * n

    results = []
    for i in range(n):
        rul, status, model, conf = compute_hybrid_score(
            rf_rul=rf_ruls[i],
            lstm_rul=_lstm[i],
            anomaly_score=_anoms[i],
        )
        results.append({
            "final_rul": rul,
            "status": status,
            "model_used": model,
            "confidence": conf,
        })

    return results
