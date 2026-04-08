"""
=============================================================================
Inference Pipeline — Hybrid Prediction Engine
=============================================================================
Handles loading trained models and making predictions on new sensor data.
Integrates:
  - Tree-based model (RF/XGBoost) for primary RUL prediction
  - Anomaly Detection (Isolation Forest) for abnormality scoring
  - Hybrid Health Score for fused multi-model assessment

Used by both the FastAPI service and batch prediction scripts.
=============================================================================
"""

import sys
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
import joblib  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    MODELS_DIR,
    MODEL_REGISTRY_DIR,
    PREDICTIONS_DIR,
    CRITICAL_RUL_THRESHOLD,
)
from config.logging_config import logger  # type: ignore[import-not-found]

try:
    from src.anomaly_detection import AnomalyDetector  # type: ignore[import-not-found]
except ImportError:
    AnomalyDetector = None  # type: ignore[misc, assignment]

try:
    from src.hybrid_health_score import compute_hybrid_score  # type: ignore[import-not-found]
except ImportError:
    compute_hybrid_score = None  # type: ignore[misc, assignment]


class InferenceEngine:
    """
    Production inference engine that fuses tree-model, anomaly detection,
    and hybrid scoring into a single predict() call.

    Usage:
        engine = InferenceEngine()
        engine.load_model("xgboost")
        results = engine.predict_with_status(X)
    """

    def __init__(self) -> None:
        self.model: Any = None
        self.metadata: dict[str, Any] | None = None
        self.model_name: str = ""
        self.feature_columns: list[str] = []

        # Load anomaly detector if available and trained
        self.anomaly_detector: Any = None
        self._load_anomaly_detector()

    def _load_anomaly_detector(self) -> None:
        """Try to load a pre-trained anomaly detector from disk."""
        if AnomalyDetector is None:
            return
        try:
            detector = AnomalyDetector()
            detector.load()
            self.anomaly_detector = detector
        except (FileNotFoundError, Exception):
            # No pre-trained detector yet; will be created after training
            self.anomaly_detector = AnomalyDetector() if AnomalyDetector else None

    def load_model(self, model_name: str = "xgboost") -> None:
        """
        Load a trained model from disk.

        Args:
            model_name: Model name (e.g., "random_forest", "xgboost").
        """
        safe_name = model_name.lower().replace(" ", "_")
        model_path = MODELS_DIR / f"{safe_name}.joblib"
        metadata_path = MODELS_DIR / f"{safe_name}_metadata.joblib"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}\n"
                f"Run the training pipeline first: python main.py"
            )

        self.model = joblib.load(model_path)
        self.model_name = model_name

        if metadata_path.exists():
            loaded_meta = joblib.load(metadata_path)
            meta_dict: dict[str, Any] = loaded_meta if isinstance(loaded_meta, dict) else {}
            self.metadata = meta_dict
            self.feature_columns = meta_dict.get("feature_columns", [])
        else:
            self.metadata = {}

        logger.info(f"  📂 Loaded model: {safe_name} ({type(self.model).__name__})")

    def load_latest_registered(self) -> None:
        """Load the most recently registered model from the registry."""
        MODEL_REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

        model_files = sorted(MODEL_REGISTRY_DIR.glob("best_model_*.joblib"))
        if not model_files:
            raise FileNotFoundError(
                "No registered models found. Run training pipeline first."
            )

        latest = model_files[-1]
        self.model = joblib.load(latest)
        self.model_name = latest.stem
        logger.info(f"  📂 Loaded registered model: {latest.name}")

        registry_files = sorted(MODEL_REGISTRY_DIR.glob("registry_*.json"))
        if registry_files:
            with open(registry_files[-1]) as f:
                reg = json.load(f)
                self.feature_columns = reg.get("feature_columns", [])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make RUL predictions on feature matrix X.

        Args:
            X: Feature matrix (n_samples, n_features).

        Returns:
            Array of predicted RUL values (clipped ≥ 0).
        """
        if self.model is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        predictions = self.model.predict(X)
        predictions = np.clip(predictions, 0, None)
        return predictions

    def predict_with_status(self, X: np.ndarray) -> list[dict]:
        """
        Make predictions with full hybrid health status.

        Returns list of dicts with:
          - predicted_rul:  Adjusted final RUL
          - status:         CRITICAL / WARNING / HEALTHY
          - status_emoji:   Colored indicator
          - anomaly_score:  Isolation Forest anomaly score
          - model_used:     Which model(s) contributed
          - confidence:     0.0–1.0 prediction confidence
        """
        predictions = self.predict(X)

        # ── Anomaly scoring ───────────────────────────────────
        anomaly_scores = np.zeros(len(predictions))
        if self.anomaly_detector is not None:
            try:
                anomaly_scores = self.anomaly_detector.predict_score(X)
            except Exception:
                pass

        results = []
        for pred, a_score in zip(predictions, anomaly_scores):
            # ── Hybrid scoring ────────────────────────────────
            if compute_hybrid_score is not None:
                final_rul, status, model_used, confidence = compute_hybrid_score(
                    rf_rul=float(pred),
                    lstm_rul=None,  # Plug in LSTM here when available
                    anomaly_score=float(a_score),
                )
            else:
                final_rul = float(pred)
                model_used = self.model_name
                confidence = 0.85
                if final_rul < CRITICAL_RUL_THRESHOLD:
                    status = "CRITICAL"
                elif final_rul < CRITICAL_RUL_THRESHOLD * 2:
                    status = "WARNING"
                else:
                    status = "HEALTHY"

            emoji = {"CRITICAL": "🔴", "WARNING": "🟡"}.get(status, "🟢")

            results.append({
                "predicted_rul": float(final_rul),
                "status": status,
                "status_emoji": emoji,
                "anomaly_score": float(a_score),
                "model_used": model_used,
                "confidence": float(confidence),
            })

        return results


# ═══════════════════════════════════════════════════════════════
#  Batch Prediction
# ═══════════════════════════════════════════════════════════════

def run_batch_predictions(
    test_df: pd.DataFrame,
    feature_cols: list[str],
    model_name: str = "xgboost",
    save_results: bool = True,
) -> pd.DataFrame:
    """
    Run batch predictions on test data with full hybrid scoring.

    Args:
        test_df:      Test DataFrame with feature columns.
        feature_cols: List of feature column names.
        model_name:   Model to use for predictions.
        save_results: Whether to save predictions CSV.

    Returns:
        DataFrame with predictions, status, and anomaly scores.
    """
    engine = InferenceEngine()
    engine.load_model(model_name)

    X_test = test_df[feature_cols].values.astype(np.float32)
    results = engine.predict_with_status(X_test)

    pred_df = test_df.copy()
    pred_df["predicted_rul"] = [r["predicted_rul"] for r in results]
    pred_df["health_status"] = [r["status"] for r in results]
    pred_df["anomaly_score"] = [r["anomaly_score"] for r in results]
    pred_df["confidence"] = [r["confidence"] for r in results]

    if save_results:
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        pred_path = PREDICTIONS_DIR / "batch_predictions.csv"
        pred_df.to_csv(pred_path, index=False)
        logger.info(f"  💾 Predictions saved: {pred_path.name}")

    return pred_df
