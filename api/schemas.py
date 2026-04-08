"""
=============================================================================
API Request/Response Schemas (Pydantic Models)
=============================================================================
Defines the data models for the FastAPI RUL Prediction service.
=============================================================================
"""

from typing import Optional
from pydantic import BaseModel, Field  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  Request Schemas
# ═══════════════════════════════════════════════════════════════

class SensorReading(BaseModel):
    """A single sensor reading from a turbofan engine."""
    engine_id: int = Field(..., description="Engine unit number", ge=1, le=500)
    cycle: int = Field(..., description="Current operational cycle", ge=1)
    op_setting_1: float = Field(0.0, description="Altitude")
    op_setting_2: float = Field(0.0, description="Mach number")
    op_setting_3: float = Field(0.0, description="Throttle Resolver Angle")
    sensor_2: float = Field(0.0, description="LPC outlet temperature")
    sensor_3: float = Field(0.0, description="HPC outlet temperature")
    sensor_4: float = Field(0.0, description="LPT outlet temperature")
    sensor_7: float = Field(0.0, description="Total temperature at HPC outlet")
    sensor_8: float = Field(0.0, description="Physical fan speed")
    sensor_9: float = Field(0.0, description="Physical core speed")
    sensor_11: float = Field(0.0, description="Static pressure at HPC outlet")
    sensor_12: float = Field(0.0, description="Ratio of fuel flow to Ps30")
    sensor_13: float = Field(0.0, description="Corrected fan speed")
    sensor_14: float = Field(0.0, description="Corrected core speed")
    sensor_15: float = Field(0.0, description="Bypass ratio")
    sensor_17: float = Field(0.0, description="Bleed enthalpy")
    sensor_20: float = Field(0.0, description="HPT coolant bleed")
    sensor_21: float = Field(0.0, description="LPT coolant bleed")

    class Config:
        json_schema_extra = {
            "example": {
                "engine_id": 1,
                "cycle": 125,
                "op_setting_1": 0.0023,
                "op_setting_2": 0.0003,
                "op_setting_3": 100.0,
                "sensor_2": 641.82,
                "sensor_3": 1589.70,
                "sensor_4": 1400.60,
                "sensor_7": 554.36,
                "sensor_8": 2388.06,
                "sensor_9": 9046.19,
                "sensor_11": 47.47,
                "sensor_12": 521.66,
                "sensor_13": 2388.02,
                "sensor_14": 8138.62,
                "sensor_15": 8.4195,
                "sensor_17": 392.0,
                "sensor_20": 39.06,
                "sensor_21": 23.4190,
            }
        }


class BatchPredictionRequest(BaseModel):
    """Batch prediction request with multiple sensor readings."""
    readings: list[SensorReading] = Field(
        ..., description="List of sensor readings", min_length=1, max_length=1000
    )


# ═══════════════════════════════════════════════════════════════
#  Response Schemas
# ═══════════════════════════════════════════════════════════════

class RULPrediction(BaseModel):
    """Single RUL prediction result with hybrid AI scoring."""
    engine_id: int = Field(..., description="Engine unit number")
    cycle: int = Field(..., description="Current cycle")
    predicted_rul: float = Field(..., description="Predicted Remaining Useful Life (cycles)")
    health_status: str = Field(
        ..., description="Health status: CRITICAL, WARNING, or HEALTHY"
    )
    anomaly_score: float = Field(
        0.0, description="Anomaly score from Isolation Forest (higher = more abnormal)"
    )
    model_used: str = Field(
        "Tree Ensemble", description="Model(s) used for prediction"
    )
    confidence: float = Field(
        0.85, description="Prediction confidence (0.0 to 1.0)"
    )
    confidence_note: str = Field(
        "", description="Additional context about the prediction"
    )


class BatchPredictionResponse(BaseModel):
    """Batch prediction response."""
    predictions: list[RULPrediction]
    model_name: str = Field(..., description="Model used for prediction")
    total_engines: int = Field(..., description="Number of predictions made")


class HealthCheckResponse(BaseModel):
    """API health check response."""
    status: str = "healthy"
    model_loaded: bool = False
    model_name: str = ""
    api_version: str = "1.0.0"


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_name: str
    model_type: str
    n_features: int
    metrics: Optional[dict] = None
