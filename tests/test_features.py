"""
=============================================================================
Tests — Feature Engineering
=============================================================================
Unit tests for the feature engineering module.
=============================================================================
"""

import sys
from pathlib import Path

import pytest  # type: ignore[import-not-found]
import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import ID_COL, CYCLE_COL, SENSOR_COLUMNS  # type: ignore[import-not-found]


@pytest.fixture
def sensor_df() -> pd.DataFrame:
    """Create a small DataFrame with sensor data."""
    np.random.seed(42)
    rows = []
    for engine_id in [1, 2]:
        for cycle in range(1, 21):
            row = {ID_COL: engine_id, CYCLE_COL: cycle}
            for s in range(1, 22):
                row[f"sensor_{s}"] = np.random.uniform(0, 1)
            rows.append(row)
    return pd.DataFrame(rows)


class TestRollingFeatures:
    """Tests for rolling window features."""

    def test_rolling_features_added(self, sensor_df):
        """Test that rolling features are created."""
        from src.feature_engineering import add_rolling_features  # type: ignore[import-not-found]

        result = add_rolling_features(sensor_df, windows=[5])
        # Should have new columns
        assert result.shape[1] > sensor_df.shape[1]
        # Check specific column names
        assert "sensor_2_rmean_5" in result.columns
        assert "sensor_2_rstd_5" in result.columns

    def test_no_nan_after_rolling(self, sensor_df):
        """Verify NaN values are filled."""
        from src.feature_engineering import add_rolling_features  # type: ignore[import-not-found]

        result = add_rolling_features(sensor_df, windows=[5])
        assert result.isnull().sum().sum() == 0


class TestLagFeatures:
    """Tests for lag features."""

    def test_lag_features_added(self, sensor_df):
        """Test that lag features are created."""
        from src.feature_engineering import add_lag_features  # type: ignore[import-not-found]

        result = add_lag_features(sensor_df, lag_steps=[1])
        assert "sensor_2_lag_1" in result.columns

    def test_no_nan_after_lag(self, sensor_df):
        """Verify NaN values are filled."""
        from src.feature_engineering import add_lag_features  # type: ignore[import-not-found]

        result = add_lag_features(sensor_df, lag_steps=[1, 2])
        assert result.isnull().sum().sum() == 0


class TestHealthIndex:
    """Tests for health index computation."""

    def test_health_index_range(self, sensor_df):
        """Test health index is within [0, 1] for normalized data."""
        from src.feature_engineering import add_health_index  # type: ignore[import-not-found]

        result = add_health_index(sensor_df)
        assert "health_index" in result.columns
        assert result["health_index"].min() >= 0
        assert result["health_index"].max() <= 1


class TestCycleFeatures:
    """Tests for cycle-based features."""

    def test_cycle_norm_range(self, sensor_df):
        """Test cycle normalization is in [0, 1]."""
        from src.feature_engineering import add_cycle_features  # type: ignore[import-not-found]

        result = add_cycle_features(sensor_df)
        assert "cycle_norm" in result.columns
        assert result["cycle_norm"].min() >= 0
        assert result["cycle_norm"].max() <= 1

    def test_cycle_squared_exists(self, sensor_df):
        """Test cycle squared feature exists."""
        from src.feature_engineering import add_cycle_features  # type: ignore[import-not-found]

        result = add_cycle_features(sensor_df)
        assert "cycle_squared" in result.columns
