"""
=============================================================================
Tests — Model Training & Evaluation
=============================================================================
Unit tests for model training, evaluation, and inference modules.
=============================================================================
"""

import sys
from pathlib import Path

import pytest  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import ID_COL, CYCLE_COL, RUL_COL  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def synthetic_xy() -> tuple[np.ndarray, np.ndarray]:
    """Create synthetic feature/target arrays for model testing."""
    np.random.seed(42)
    n_samples = 500
    n_features = 20

    X = np.random.randn(n_samples, n_features).astype(np.float32)
    # Target: simple linear combination + noise
    y = X[:, 0] * 10 + X[:, 1] * 5 + np.random.randn(n_samples) * 2
    y = np.clip(y, 0, 125).astype(np.float32)

    return X, y


@pytest.fixture
def feature_cols():
    """Feature column names for testing."""
    return [f"feature_{i}" for i in range(20)]


# ═══════════════════════════════════════════════════════════════
#  Test: Model Training
# ═══════════════════════════════════════════════════════════════

class TestModelTraining:
    """Tests for model training functions."""

    def test_train_single_model(self, synthetic_xy):
        """Test training a single model."""
        from src.model_training import train_single_model  # type: ignore[import-not-found]

        X, y = synthetic_xy
        n_train = int(len(X) * 0.8)
        X_train, X_val = X[:n_train], X[n_train:]
        y_train, y_val = y[:n_train], y[n_train:]

        model = RandomForestRegressor(n_estimators=10, random_state=42)
        result = train_single_model(model, "RF Test", X_train, y_train, X_val, y_val)

        assert "model" in result
        assert "metrics" in result
        assert result["metrics"]["val_rmse"] >= 0
        assert result["metrics"]["val_r2"] is not None

    def test_prepare_xy(self, synthetic_xy, feature_cols):
        """Test feature/target extraction."""
        from src.model_training import prepare_xy  # type: ignore[import-not-found]

        X, y = synthetic_xy
        df = pd.DataFrame(X, columns=feature_cols)
        df[RUL_COL] = y

        X_out, y_out = prepare_xy(df, feature_cols)
        assert X_out.shape == X.shape
        assert y_out.shape == y.shape


# ═══════════════════════════════════════════════════════════════
#  Test: Model Evaluation
# ═══════════════════════════════════════════════════════════════

class TestModelEvaluation:
    """Tests for evaluation metrics."""

    def test_compute_metrics(self):
        """Test metric computation."""
        from src.model_evaluation import compute_metrics  # type: ignore[import-not-found]

        y_true = np.array([100, 80, 50, 20, 5])
        y_pred = np.array([95, 75, 55, 18, 8])

        metrics = compute_metrics(y_true, y_pred)

        assert "rmse" in metrics
        assert "mae" in metrics
        assert "r2" in metrics
        assert metrics["rmse"] >= 0
        assert metrics["mae"] >= 0
        assert metrics["r2"] <= 1.0

    def test_critical_classification(self):
        """Test critical engine detection metrics."""
        from src.model_evaluation import compute_metrics  # type: ignore[import-not-found]

        # All engines are critical (RUL < 30)
        y_true = np.array([10, 15, 20, 25, 5])
        y_pred = np.array([12, 18, 22, 28, 3])

        metrics = compute_metrics(y_true, y_pred, critical_threshold=30)
        assert metrics["precision"] > 0
        assert metrics["recall"] > 0

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        from src.model_evaluation import compute_metrics  # type: ignore[import-not-found]

        y = np.array([100, 50, 25, 10, 0])
        metrics = compute_metrics(y, y)

        assert metrics["rmse"] == 0.0
        assert metrics["mae"] == 0.0
        assert metrics["r2"] == 1.0


# ═══════════════════════════════════════════════════════════════
#  Test: Inference Pipeline
# ═══════════════════════════════════════════════════════════════

class TestInferencePipeline:
    """Tests for the inference engine."""

    def test_inference_engine_predict_with_status(self):
        """Test prediction with health status classification."""
        from pipelines.inference_pipeline import InferenceEngine  # type: ignore[import-not-found]

        engine = InferenceEngine()
        # Create a simple mock model
        model = RandomForestRegressor(n_estimators=5, random_state=42)
        X = np.random.randn(100, 10).astype(np.float32)
        y = np.clip(np.random.randn(100) * 50 + 50, 0, 125).astype(np.float32)
        model.fit(X, y)

        engine.model = model
        engine.model_name = "test_model"

        results = engine.predict_with_status(X[:5])
        assert len(results) == 5
        for r in results:
            assert "predicted_rul" in r
            assert "status" in r
            assert r["status"] in ("CRITICAL", "WARNING", "HEALTHY")


# ═══════════════════════════════════════════════════════════════
#  Test: Monitoring
# ═══════════════════════════════════════════════════════════════

class TestMonitoring:
    """Tests for monitoring module."""

    def test_model_monitor(self):
        """Test model monitor statistics tracking."""
        from monitoring.model_monitor import ModelMonitor  # type: ignore[import-not-found]

        monitor = ModelMonitor(window_size=100)

        # Record some predictions
        for i in range(50):
            monitor.record_prediction(
                pred_rul=float(np.random.uniform(0, 125)),
                actual_rul=float(np.random.uniform(0, 125)),
                latency_ms=float(np.random.uniform(1, 50)),
            )

        stats = monitor.get_stats()
        assert stats["total_predictions"] == 50
        assert "mean_predicted_rul" in stats
        assert "critical_rate" in stats
        assert "running_rmse" in stats
        assert "mean_latency_ms" in stats

    def test_psi_calculation(self):
        """Test PSI calculation between distributions."""
        from monitoring.data_drift import calculate_psi  # type: ignore[import-not-found]

        np.random.seed(42)
        expected = np.random.normal(0, 1, 1000)
        actual_same = np.random.normal(0, 1, 1000)
        actual_shifted = np.random.normal(2, 1, 1000)

        psi_same = calculate_psi(expected, actual_same)
        psi_shifted = calculate_psi(expected, actual_shifted)

        # Same distribution should have low PSI
        assert psi_same < 0.2
        # Shifted distribution should have higher PSI
        assert psi_shifted > psi_same
