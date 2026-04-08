"""
=============================================================================
API Route Handlers (Endpoints)
=============================================================================
Defines the FastAPI route handlers for the RUL Prediction API.
=============================================================================
"""

import sys
from pathlib import Path

import numpy as np  # type: ignore[import-not-found]
from fastapi import APIRouter, HTTPException  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from api.schemas import (  # type: ignore[import-not-found]
    SensorReading,
    BatchPredictionRequest,
    RULPrediction,
    BatchPredictionResponse,
    HealthCheckResponse,
    ModelInfoResponse,
)
from config.settings import (  # type: ignore[import-not-found]
    API_VERSION,
    CRITICAL_RUL_THRESHOLD,
)
from config.logging_config import logger  # type: ignore[import-not-found]
from pipelines.inference_pipeline import InferenceEngine  # type: ignore[import-not-found]


# ── Initialize Router ────────────────────────────────────────
router = APIRouter()

# ── Global Inference Engine ───────────────────────────────────
inference_engine = InferenceEngine()
_model_loaded = False


def _ensure_model():
    """Lazy-load the model on first request."""
    global _model_loaded
    if not _model_loaded:
        try:
            inference_engine.load_latest_registered()
            _model_loaded = True
        except FileNotFoundError:
            try:
                inference_engine.load_model("xgboost")
                _model_loaded = True
            except FileNotFoundError:
                try:
                    inference_engine.load_model("gradient_boosting")
                    _model_loaded = True
                except FileNotFoundError:
                    inference_engine.load_model("random_forest")
                    _model_loaded = True


def _reading_to_features(reading: SensorReading) -> np.ndarray:
    """
    Convert a SensorReading to a feature array.
    
    Note: This is a simplified version. In production, you would
    apply the same preprocessing and feature engineering pipeline.
    """
    features = [
        reading.op_setting_1,
        reading.op_setting_2,
        reading.op_setting_3,
        reading.sensor_2,
        reading.sensor_3,
        reading.sensor_4,
        reading.sensor_7,
        reading.sensor_8,
        reading.sensor_9,
        reading.sensor_11,
        reading.sensor_12,
        reading.sensor_13,
        reading.sensor_14,
        reading.sensor_15,
        reading.sensor_17,
        reading.sensor_20,
        reading.sensor_21,
    ]
    return np.array(features, dtype=np.float32)


def _classify_health(rul: float) -> tuple[str, str]:
    """Classify health status based on predicted RUL."""
    if rul < CRITICAL_RUL_THRESHOLD:
        return "CRITICAL", "🔴 Immediate maintenance required!"
    elif rul < CRITICAL_RUL_THRESHOLD * 2:
        return "WARNING", "🟡 Schedule maintenance soon."
    else:
        return "HEALTHY", "🟢 Engine operating normally."


# ═══════════════════════════════════════════════════════════════
#  Endpoints
# ═══════════════════════════════════════════════════════════════

@router.get("/health", response_model=HealthCheckResponse, tags=["System"])
async def health_check():
    """Check API health and model status."""
    return HealthCheckResponse(
        status="healthy",
        model_loaded=_model_loaded,
        model_name=inference_engine.model_name if _model_loaded else "none",
        api_version=API_VERSION,
    )


@router.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info():
    """Get information about the loaded model."""
    _ensure_model()

    metadata = inference_engine.metadata or {}
    return ModelInfoResponse(
        model_name=inference_engine.model_name,
        model_type=type(inference_engine.model).__name__,
        n_features=len(inference_engine.feature_columns),
        metrics=metadata.get("metrics"),
    )


@router.post("/predict", response_model=RULPrediction, tags=["Prediction"])
async def predict_rul(reading: SensorReading):
    """
    Predict RUL for a single engine sensor reading.

    Returns the predicted Remaining Useful Life and health status.
    """
    try:
        _ensure_model()
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model not available. Run training pipeline first. {e}"
        )

    try:
        features = _reading_to_features(reading)

        # Pad or truncate to match model's expected features
        n_expected = len(inference_engine.feature_columns) if inference_engine.feature_columns else features.shape[0]
        if features.shape[0] < n_expected:
            features = np.pad(features, (0, n_expected - features.shape[0]))
        elif features.shape[0] > n_expected:
            features = features[:n_expected]

        prediction_data = inference_engine.predict_with_status(features.reshape(1, -1))[0]
        pred_val = prediction_data["predicted_rul"]
        status = prediction_data["status"]
        a_score = prediction_data.get("anomaly_score", 0.0)
        m_used = prediction_data.get("model_used", "Tree Ensemble")
        conf = prediction_data.get("confidence", 0.85)
        
        # We can map status to the old confidence_note if needed
        if status == "CRITICAL":
            note = "🔴 Immediate maintenance required!"
        elif status == "WARNING":
            note = "🟡 Schedule maintenance soon."
        else:
            note = "🟢 Engine operating normally."

        logger.info(
            f"  Prediction: Engine {reading.engine_id}, "
            f"Cycle {reading.cycle} → RUL={pred_val:.1f} ({status}, Anomaly={a_score:.2f})"
        )



        rounded_rul: float = int(pred_val * 100) / 100.0
        return RULPrediction(
            engine_id=reading.engine_id,
            cycle=reading.cycle,
            predicted_rul=rounded_rul,
            health_status=status,
            anomaly_score=a_score,
            model_used=m_used,
            confidence=conf,
            confidence_note=note,
        )

    except Exception as e:
        logger.error(f"  Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict RUL for a batch of sensor readings.

    Accepts up to 1000 readings at once.
    """
    try:
        _ensure_model()
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model not available. {e}"
        )

    predictions = []
    for reading in request.readings:
        features = _reading_to_features(reading)

        n_expected = len(inference_engine.feature_columns) if inference_engine.feature_columns else features.shape[0]
        if features.shape[0] < n_expected:
            features = np.pad(features, (0, n_expected - features.shape[0]))
        elif features.shape[0] > n_expected:
            features = features[:n_expected]

        prediction_data = inference_engine.predict_with_status(features.reshape(1, -1))[0]
        pred_val = prediction_data["predicted_rul"]
        status = prediction_data["status"]
        a_score = prediction_data.get("anomaly_score", 0.0)
        m_used = prediction_data.get("model_used", "Tree Ensemble")
        conf = prediction_data.get("confidence", 0.85)

        if status == "CRITICAL":
            note = "🔴 Immediate maintenance required!"
        elif status == "WARNING":
            note = "🟡 Schedule maintenance soon."
        else:
            note = "🟢 Engine operating normally."

        pred_val: float = float(pred_val)



        rounded_rul: float = int(pred_val * 100) / 100.0
        predictions.append(RULPrediction(
            engine_id=reading.engine_id,
            cycle=reading.cycle,
            predicted_rul=rounded_rul,
            health_status=status,
            anomaly_score=a_score,
            model_used=m_used,
            confidence=conf,
            confidence_note=note,
        ))

    logger.info(f"  Batch prediction: {len(predictions)} engines processed")

    return BatchPredictionResponse(
        predictions=predictions,
        model_name=inference_engine.model_name,
        total_engines=len(predictions),
    )
