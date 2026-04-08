"""
=============================================================================
Tests — Data Pipeline
=============================================================================
Unit tests for data ingestion, validation, and preprocessing modules.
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

from config.settings import (  # type: ignore[import-not-found]
    ALL_RAW_COLUMNS,
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    SENSOR_COLUMNS,
    EXPECTED_NUM_COLUMNS,
    TRAIN_FILE,
    TEST_FILE,
    RUL_FILE,
)


# ═══════════════════════════════════════════════════════════════
#  Fixtures
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def sample_train_df() -> pd.DataFrame:
    """Create a small synthetic training DataFrame for testing."""
    np.random.seed(42)
    rows = []
    for engine_id in range(1, 6):  # 5 engines
        n_cycles = np.random.randint(50, 100)
        for cycle in range(1, n_cycles + 1):
            row = {
                ID_COL: engine_id,
                CYCLE_COL: cycle,
                "op_setting_1": np.random.uniform(0, 0.01),
                "op_setting_2": np.random.uniform(0, 0.01),
                "op_setting_3": 100.0,  # constant
            }
            for s in range(1, 22):
                row[f"sensor_{s}"] = np.random.uniform(0, 1)
            rows.append(row)

    df = pd.DataFrame(rows)
    return df


@pytest.fixture
def sample_data_dict(sample_train_df) -> dict:
    """Create a mock data dictionary similar to ingest_data() output."""
    df = sample_train_df
    # Calculate RUL
    max_cycles = df.groupby(ID_COL)[CYCLE_COL].max()
    df = df.merge(max_cycles.rename("_max"), on=ID_COL, how="left")
    df[RUL_COL] = df["_max"] - df[CYCLE_COL]
    df.drop(columns=["_max"], inplace=True)

    rul_true = pd.Series(
        [np.random.randint(10, 150) for _ in range(5)],
        index=range(1, 6),
        name="rul_true",
    )

    return {
        "train_df": df,
        "test_df": sample_train_df.copy(),
        "rul_true": rul_true,
    }


# ═══════════════════════════════════════════════════════════════
#  Test: Data Ingestion
# ═══════════════════════════════════════════════════════════════

class TestDataIngestion:
    """Tests for the data ingestion module."""

    def test_raw_data_files_exist(self):
        """Verify that raw data files are present."""
        assert TRAIN_FILE.exists(), f"Train file not found: {TRAIN_FILE}"
        assert TEST_FILE.exists(), f"Test file not found: {TEST_FILE}"
        assert RUL_FILE.exists(), f"RUL file not found: {RUL_FILE}"

    def test_load_raw_file(self):
        """Test loading a raw CMAPSS file."""
        from src.data_ingestion import load_raw_file  # type: ignore[import-not-found]

        df = load_raw_file(TRAIN_FILE)
        assert df is not None
        assert df.shape[1] == EXPECTED_NUM_COLUMNS
        assert ID_COL in df.columns
        assert CYCLE_COL in df.columns

    def test_load_rul_file(self):
        """Test loading ground-truth RUL values."""
        from src.data_ingestion import load_rul_file  # type: ignore[import-not-found]

        rul = load_rul_file()
        assert rul is not None
        assert len(rul) > 0
        assert all(rul >= 0)

    def test_ingest_data_returns_dict(self):
        """Test full ingestion pipeline returns expected structure."""
        from src.data_ingestion import ingest_data  # type: ignore[import-not-found]

        data = ingest_data(save_processed=False)
        assert "train_df" in data
        assert "test_df" in data
        assert "rul_true" in data
        assert RUL_COL in data["train_df"].columns

    def test_rul_column_non_negative(self):
        """Verify RUL values are non-negative."""
        from src.data_ingestion import ingest_data  # type: ignore[import-not-found]

        data = ingest_data(save_processed=False)
        assert (data["train_df"][RUL_COL] >= 0).all()

    def test_rul_column_last_cycle_is_zero(self):
        """Verify last cycle of each engine has RUL=0."""
        from src.data_ingestion import ingest_data  # type: ignore[import-not-found]

        data = ingest_data(save_processed=False)
        df = data["train_df"]
        last_cycles = df.loc[df.groupby(ID_COL)[CYCLE_COL].idxmax()]
        assert bool((last_cycles[RUL_COL] == 0).all())


# ═══════════════════════════════════════════════════════════════
#  Test: Data Validation
# ═══════════════════════════════════════════════════════════════

class TestDataValidation:
    """Tests for the data validation module."""

    def test_validation_report_passes(self, sample_data_dict):
        """Test that synthetic data passes validation."""
        from src.data_validation import validate_data  # type: ignore[import-not-found]

        report = validate_data(
            sample_data_dict["train_df"],
            dataset_name="Test",
            has_rul=True,
            save_report=False,
        )
        # Report should complete without errors
        assert report is not None
        assert len(report.checks) > 0

    def test_schema_validation(self, sample_data_dict):
        """Test schema validation detects correct columns."""
        from src.data_validation import ValidationReport, validate_schema  # type: ignore[import-not-found]

        report = ValidationReport("test")
        validate_schema(sample_data_dict["train_df"], report, has_rul=True)
        # Should pass since we have all expected columns
        check_results = [c["status"] for c in report.checks]
        assert "✓ PASS" in check_results

    def test_missing_values_detection(self, sample_data_dict):
        """Test missing value detection."""
        from src.data_validation import ValidationReport, validate_missing_values  # type: ignore[import-not-found]

        report = ValidationReport("test")
        validate_missing_values(sample_data_dict["train_df"], report)
        assert len(report.checks) == 1
        assert report.checks[0]["status"] == "✓ PASS"


# ═══════════════════════════════════════════════════════════════
#  Test: Data Preprocessing
# ═══════════════════════════════════════════════════════════════

class TestDataPreprocessing:
    """Tests for the preprocessing module."""

    def test_drop_constant_columns(self, sample_data_dict):
        """Test constant column detection and removal."""
        from src.data_preprocessing import drop_constant_columns  # type: ignore[import-not-found]

        df, dropped = drop_constant_columns(sample_data_dict["train_df"])
        # op_setting_3 was set to constant (100.0), should be dropped
        assert "op_setting_3" in dropped
        assert "op_setting_3" not in df.columns

    def test_train_val_split(self, sample_data_dict):
        """Test engine-aware train/validation split."""
        from src.data_preprocessing import split_train_validation  # type: ignore[import-not-found]

        train, val = split_train_validation(sample_data_dict["train_df"])

        # Splits should be non-empty
        assert len(train) > 0
        assert len(val) > 0

        # No engine overlap between splits
        train_df, val_df = train, val
        train_engines = set(train_df[ID_COL].unique())
        val_engines = set(val_df[ID_COL].unique())
        assert train_engines.isdisjoint(val_engines)

    def test_normalization_range(self, sample_data_dict):
        """Test that normalized values are in [0, 1]."""
        from src.data_preprocessing import (  # type: ignore[import-not-found]
            normalize_features,
            get_feature_columns,
        )

        df = sample_data_dict["train_df"]
        feature_cols = get_feature_columns(df)
        train_norm, _, _, scaler = normalize_features(df)

        for col in feature_cols:
            assert train_norm[col].min() >= -0.01  # small float tolerance
            assert train_norm[col].max() <= 1.01
