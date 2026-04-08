"""
=============================================================================
FastAPI Inference Service — Main Application
=============================================================================
REST API for Predictive Maintenance RUL predictions.

Endpoints:
  GET  /                → API welcome message
  GET  /health          → Health check
  GET  /model/info      → Model information
  POST /predict         → Single engine RUL prediction
  POST /predict/batch   → Batch predictions (up to 1000)

Run:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
=============================================================================
"""

import sys
from pathlib import Path

from fastapi import FastAPI  # type: ignore[import-not-found]
from fastapi.middleware.cors import CORSMiddleware  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    API_TITLE,
    API_VERSION,
    API_HOST,
    API_PORT,
)
from api.endpoints import router  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  FastAPI Application
# ═══════════════════════════════════════════════════════════════

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "A production-grade REST API for predicting Remaining Useful Life (RUL) "
        "of turbofan jet engines using sensor telemetry data.\n\n"
        "Built on the NASA CMAPSS Engine Degradation dataset.\n\n"
        "**Models**: Random Forest, Gradient Boosting, XGBoost\n\n"
        "**Key Features**:\n"
        "- Real-time RUL prediction from sensor readings\n"
        "- Health status classification (CRITICAL / WARNING / HEALTHY)\n"
        "- Batch prediction support (up to 1000 engines)\n"
        "- Auto-documentation via Swagger UI"
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS Middleware ───────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Include Routers ──────────────────────────────────────────
app.include_router(router)


# ── Root Endpoint ─────────────────────────────────────────────
@app.get("/", tags=["System"])
async def root():
    """API welcome endpoint."""
    return {
        "message": "🔧 Predictive Maintenance — RUL Prediction API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health",
    }


# ═══════════════════════════════════════════════════════════════
#  Run with Uvicorn
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn  # type: ignore[import-not-found]
    uvicorn.run(
        "api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
    )
