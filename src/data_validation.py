"""
=============================================================================
Data Validation Module
=============================================================================
Performs comprehensive quality checks and schema validation on the ingested
NASA CMAPSS dataset. This ensures data integrity BEFORE any feature
engineering or model training occurs.

Validation Checks Performed:
  1. Schema Validation    — Column names, count, and data types
  2. Missing Values       — Detect and report NaN / null entries
  3. Duplicate Detection  — Find exact duplicate rows
  4. Range Validation     — Ensure values fall within physically plausible bounds
  5. Constant Sensors     — Identify zero-variance sensors (non-informative)
  6. Trajectory Integrity — Verify cycles are sequential per engine
  7. RUL Label Validation — Confirm RUL decreases monotonically per engine
  8. Statistical Summary  — Descriptive statistics for all columns

The module produces a structured validation report that can be logged
or saved as a text file for audit/supervisor review.
=============================================================================
"""

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    PROCESSED_DATA_DIR,
    ALL_RAW_COLUMNS,
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    SENSOR_COLUMNS,
    OPERATIONAL_SETTINGS,
    EXPECTED_NUM_COLUMNS,
    CONSTANT_SENSOR_STD_THRESHOLD,
    VALID_ENGINE_ID_RANGE,
    VALID_CYCLE_RANGE,
    MIN_CYCLES_PER_ENGINE,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  Validation Report Data Class
# ═══════════════════════════════════════════════════════════════

class ValidationReport:
    """Container for all validation results with a human-readable summary."""

    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.checks: list[dict] = []
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.stats: Optional[pd.DataFrame] = None
        self.constant_sensors: list[str] = []
        self.passed = True

    def add_check(self, name: str, status: str, details: str = ""):
        """Record a validation check result."""
        is_pass = status.upper() in ("PASS", "OK", "✓")
        self.checks.append({
            "check": name,
            "status": "✓ PASS" if is_pass else "✗ FAIL",
            "details": details,
        })
        if not is_pass:
            self.passed = False
            self.errors.append(f"{name}: {details}")

    def add_warning(self, message: str):
        """Record a non-blocking warning."""
        self.warnings.append(message)

    def summary(self) -> str:
        """Generate a formatted summary string."""
        lines = []
        lines.append("=" * 70)
        lines.append(f"  DATA VALIDATION REPORT — {self.dataset_name}")
        lines.append("=" * 70)

        # Checks table
        lines.append(f"\n  {'Check':<35s} {'Status':<10s} {'Details'}")
        lines.append(f"  {'-'*35} {'-'*10} {'-'*30}")
        for c in self.checks:
            lines.append(f"  {c['check']:<35s} {c['status']:<10s} {c['details']}")

        # Warnings
        if self.warnings:
            lines.append(f"\n  ⚠️  WARNINGS ({len(self.warnings)}):")
            for w in self.warnings:
                lines.append(f"     • {w}")

        # Errors
        if self.errors:
            lines.append(f"\n  ❌ ERRORS ({len(self.errors)}):")
            for e in self.errors:
                lines.append(f"     • {e}")

        # Constant sensors
        if self.constant_sensors:
            lines.append(f"\n  📊 Constant (zero-variance) sensors to drop:")
            lines.append(f"     {', '.join(self.constant_sensors)}")

        # Overall verdict
        lines.append(f"\n{'=' * 70}")
        verdict = "✅ ALL CHECKS PASSED" if self.passed else "❌ VALIDATION FAILED"
        lines.append(f"  Overall: {verdict}")
        lines.append("=" * 70)

        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
#  1. Schema Validation
# ═══════════════════════════════════════════════════════════════

def validate_schema(df: pd.DataFrame, report: ValidationReport, has_rul: bool = False):
    """
    Validate that the DataFrame has the expected columns and types.

    Args:
        df:      DataFrame to validate.
        report:  ValidationReport to append results to.
        has_rul: Whether the DataFrame should contain an 'rul' column.
    """
    expected_cols = ALL_RAW_COLUMNS.copy()
    if has_rul:
        expected_cols.append(RUL_COL)

    # Check column count
    if df.shape[1] == len(expected_cols):
        report.add_check(
            "Column count",
            "PASS",
            f"{df.shape[1]} columns (expected {len(expected_cols)})"
        )
    else:
        report.add_check(
            "Column count",
            "FAIL",
            f"Found {df.shape[1]} columns, expected {len(expected_cols)}"
        )

    # Check column names
    missing_cols = set(expected_cols) - set(df.columns)
    extra_cols = set(df.columns) - set(expected_cols)

    if not missing_cols:
        report.add_check(
            "Column names",
            "PASS",
            "All expected columns present"
        )
    else:
        report.add_check(
            "Column names",
            "FAIL",
            f"Missing: {missing_cols}"
        )

    if extra_cols:
        report.add_warning(f"Unexpected extra columns found: {extra_cols}")

    # Check data types
    id_dtype_ok = pd.api.types.is_integer_dtype(df[ID_COL])
    cycle_dtype_ok = pd.api.types.is_integer_dtype(df[CYCLE_COL])

    if id_dtype_ok and cycle_dtype_ok:
        report.add_check(
            "Data types (ID/Cycle)",
            "PASS",
            f"{ID_COL}={df[ID_COL].dtype}, {CYCLE_COL}={df[CYCLE_COL].dtype}"
        )
    else:
        report.add_check(
            "Data types (ID/Cycle)",
            "FAIL",
            f"{ID_COL}={df[ID_COL].dtype} (need int), "
            f"{CYCLE_COL}={df[CYCLE_COL].dtype} (need int)"
        )

    # Check sensor dtypes are numeric
    non_numeric_sensors = [
        col for col in SENSOR_COLUMNS
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col])
    ]
    if not non_numeric_sensors:
        report.add_check(
            "Data types (Sensors)",
            "PASS",
            "All sensor columns are numeric"
        )
    else:
        report.add_check(
            "Data types (Sensors)",
            "FAIL",
            f"Non-numeric sensors: {non_numeric_sensors}"
        )


# ═══════════════════════════════════════════════════════════════
#  2. Missing Value Check
# ═══════════════════════════════════════════════════════════════

def validate_missing_values(df: pd.DataFrame, report: ValidationReport):
    """Check for missing (NaN/null) values across all columns."""
    total_missing = df.isnull().sum().sum()
    cols_with_missing = df.columns[df.isnull().any()].tolist()

    if total_missing == 0:
        report.add_check(
            "Missing values",
            "PASS",
            "No NaN or null values found"
        )
    else:
        missing_detail = {col: int(df[col].isnull().sum()) for col in cols_with_missing}
        report.add_check(
            "Missing values",
            "FAIL",
            f"{total_missing} missing values in columns: {missing_detail}"
        )


# ═══════════════════════════════════════════════════════════════
#  3. Duplicate Row Check
# ═══════════════════════════════════════════════════════════════

def validate_duplicates(df: pd.DataFrame, report: ValidationReport):
    """Check for exact duplicate rows."""
    n_duplicates = df.duplicated().sum()

    if n_duplicates == 0:
        report.add_check(
            "Duplicate rows",
            "PASS",
            "No exact duplicate rows found"
        )
    else:
        report.add_check(
            "Duplicate rows",
            "FAIL",
            f"Found {n_duplicates} duplicate rows"
        )
        report.add_warning(
            f"Duplicate rows should be investigated — "
            f"they may indicate data corruption or repeated measurements."
        )


# ═══════════════════════════════════════════════════════════════
#  4. Range Validation
# ═══════════════════════════════════════════════════════════════

def validate_ranges(df: pd.DataFrame, report: ValidationReport):
    """
    Check that engine_id and cycle values are within physically plausible bounds.
    """
    # Engine ID range
    min_id, max_id = df[ID_COL].min(), df[ID_COL].max()
    id_valid = (
        min_id >= VALID_ENGINE_ID_RANGE[0] and
        max_id <= VALID_ENGINE_ID_RANGE[1]
    )
    if id_valid:
        report.add_check(
            "Engine ID range",
            "PASS",
            f"Range [{min_id}, {max_id}] within expected "
            f"[{VALID_ENGINE_ID_RANGE[0]}, {VALID_ENGINE_ID_RANGE[1]}]"
        )
    else:
        report.add_check(
            "Engine ID range",
            "FAIL",
            f"Range [{min_id}, {max_id}] outside expected bounds"
        )

    # Cycle range
    min_cycle, max_cycle = df[CYCLE_COL].min(), df[CYCLE_COL].max()
    cycle_valid = (
        min_cycle >= VALID_CYCLE_RANGE[0] and
        max_cycle <= VALID_CYCLE_RANGE[1]
    )
    if cycle_valid:
        report.add_check(
            "Cycle range",
            "PASS",
            f"Range [{min_cycle}, {max_cycle}] within expected "
            f"[{VALID_CYCLE_RANGE[0]}, {VALID_CYCLE_RANGE[1]}]"
        )
    else:
        report.add_check(
            "Cycle range",
            "FAIL",
            f"Range [{min_cycle}, {max_cycle}] outside expected bounds"
        )

    # Check for negative sensor values where physically impossible
    # (Most sensors should be positive; we check for any extreme negatives)
    sensor_cols_present = [c for c in SENSOR_COLUMNS if c in df.columns]
    negative_sensors = []
    for col in sensor_cols_present:
        if (df[col] < -1e6).any():
            negative_sensors.append(col)

    if not negative_sensors:
        report.add_check(
            "Sensor value bounds",
            "PASS",
            "No extreme negative sensor values detected"
        )
    else:
        report.add_check(
            "Sensor value bounds",
            "FAIL",
            f"Extremely negative values in: {negative_sensors}"
        )


# ═══════════════════════════════════════════════════════════════
#  5. Constant Sensor Detection
# ═══════════════════════════════════════════════════════════════

def detect_constant_sensors(
    df: pd.DataFrame,
    report: ValidationReport,
    threshold: Optional[float] = None,
) -> list[str]:
    """
    Identify sensors with near-zero variance (non-informative).

    In CMAPSS FD001, known constant sensors include:
    sensor_1, sensor_5, sensor_6, sensor_10, sensor_16, sensor_18, sensor_19

    Args:
        df:        DataFrame to analyze.
        report:    ValidationReport to append results to.
        threshold: Std deviation threshold below which a sensor is "constant".

    Returns:
        List of constant sensor column names.
    """
    if threshold is None:
        threshold = CONSTANT_SENSOR_STD_THRESHOLD

    sensor_cols = [c for c in SENSOR_COLUMNS if c in df.columns]
    sensor_stds = df[sensor_cols].std()
    constant_cols = sensor_stds[sensor_stds < threshold].index.tolist()

    report.constant_sensors = constant_cols

    if constant_cols:
        report.add_check(
            "Constant sensor detection",
            "PASS",
            f"Found {len(constant_cols)} constant sensors: "
            f"{', '.join(constant_cols)}"
        )
        report.add_warning(
            f"These {len(constant_cols)} sensors will be dropped during "
            f"preprocessing as they carry no predictive information."
        )
    else:
        report.add_check(
            "Constant sensor detection",
            "PASS",
            "No constant sensors detected (all have variance > threshold)"
        )

    return constant_cols


# ═══════════════════════════════════════════════════════════════
#  6. Trajectory Integrity Check
# ═══════════════════════════════════════════════════════════════

def validate_trajectory_integrity(df: pd.DataFrame, report: ValidationReport):
    """
    Verify each engine's cycles are sequential (1, 2, 3, ..., N)
    and that each engine has a minimum number of cycles.
    """
    issues = []
    short_engines = []

    for engine_id, group in df.groupby(ID_COL):
        cycles = group[CYCLE_COL].sort_values().values
        expected = np.arange(1, len(cycles) + 1)

        # Check sequentially
        if not np.array_equal(cycles, expected):
            issues.append(engine_id)

        # Check minimum length
        if len(cycles) < MIN_CYCLES_PER_ENGINE:
            short_engines.append((engine_id, len(cycles)))

    if not issues:
        report.add_check(
            "Cycle sequence integrity",
            "PASS",
            f"All {df[ID_COL].nunique()} engines have sequential cycles"
        )
    else:
        shown = ', '.join(str(e) for i, e in enumerate(issues) if i < 10)
        suffix = '...' if len(issues) > 10 else ''
        report.add_check(
            "Cycle sequence integrity",
            "FAIL",
            f"{len(issues)} engines have non-sequential cycles: "
            f"[{shown}]{suffix}"
        )

    if not short_engines:
        report.add_check(
            "Minimum trajectory length",
            "PASS",
            f"All engines have ≥ {MIN_CYCLES_PER_ENGINE} cycles"
        )
    else:
        shown = ', '.join(str(e) for i, e in enumerate(short_engines) if i < 5)
        suffix = '...' if len(short_engines) > 5 else ''
        report.add_check(
            "Minimum trajectory length",
            "FAIL",
            f"{len(short_engines)} engines below minimum: "
            f"[{shown}]{suffix}"
        )


# ═══════════════════════════════════════════════════════════════
#  7. RUL Label Validation
# ═══════════════════════════════════════════════════════════════

def validate_rul_labels(df: pd.DataFrame, report: ValidationReport):
    """
    If the DataFrame contains an RUL column, verify:
      - RUL is non-negative
      - RUL decreases monotonically within each engine
      - The last cycle of each engine has RUL = 0 (or RUL ≤ cap)
    """
    if RUL_COL not in df.columns:
        report.add_warning("No RUL column found — skipping RUL validation.")
        return

    # Check non-negative
    negative_rul = (df[RUL_COL] < 0).sum()
    if negative_rul == 0:
        report.add_check(
            "RUL non-negative",
            "PASS",
            "All RUL values ≥ 0"
        )
    else:
        report.add_check(
            "RUL non-negative",
            "FAIL",
            f"{negative_rul} rows have negative RUL"
        )

    # Check monotonic decrease within each engine
    non_monotonic = []
    for engine_id, group in df.groupby(ID_COL):
        sorted_group = group.sort_values(CYCLE_COL)
        rul_diffs = sorted_group[RUL_COL].diff().dropna()
        # RUL should decrease (diff ≤ 0), except when capped (diff = 0)
        if (rul_diffs > 0).any():
            non_monotonic.append(engine_id)

    if not non_monotonic:
        report.add_check(
            "RUL monotonic decrease",
            "PASS",
            "RUL decreases (or stays flat when capped) for all engines"
        )
    else:
        shown = ', '.join(str(e) for i, e in enumerate(non_monotonic) if i < 10)
        report.add_check(
            "RUL monotonic decrease",
            "FAIL",
            f"{len(non_monotonic)} engines have increasing RUL: "
            f"[{shown}]"
        )

    # Check last cycle has RUL = 0
    last_cycles = df.loc[df.groupby(ID_COL)[CYCLE_COL].idxmax()]
    non_zero_end = last_cycles[last_cycles[RUL_COL] != 0]
    if len(non_zero_end) == 0:
        report.add_check(
            "RUL terminal value",
            "PASS",
            "All engines end with RUL = 0 (failure point)"
        )
    else:
        report.add_check(
            "RUL terminal value",
            "FAIL",
            f"{len(non_zero_end)} engines don't end at RUL=0"
        )


# ═══════════════════════════════════════════════════════════════
#  8. Statistical Summary
# ═══════════════════════════════════════════════════════════════

def compute_statistical_summary(df: pd.DataFrame, report: ValidationReport):
    """Compute and attach descriptive statistics for sensor columns."""
    sensor_cols = [c for c in SENSOR_COLUMNS if c in df.columns]
    stats = df[sensor_cols].describe().T
    stats["variance"] = df[sensor_cols].var()
    report.stats = stats.round(4)

    report.add_check(
        "Statistical summary",
        "PASS",
        f"Computed stats for {len(sensor_cols)} sensors"
    )


# ═══════════════════════════════════════════════════════════════
#  Complete Validation Pipeline
# ═══════════════════════════════════════════════════════════════

def validate_data(
    df: pd.DataFrame,
    dataset_name: str = "Training Data",
    has_rul: bool = False,
    save_report: bool = True,
) -> ValidationReport:
    """
    Run all validation checks on a DataFrame.

    Args:
        df:           DataFrame to validate.
        dataset_name: Human-readable name for the report header.
        has_rul:      Whether the DataFrame contains RUL labels.
        save_report:  Whether to save the report to a text file.

    Returns:
        ValidationReport with all check results.
    """
    logger.info(f"\n{'=' * 70}")
    logger.info(f"  VALIDATING: {dataset_name}")
    logger.info(f"{'=' * 70}")

    report = ValidationReport(dataset_name)

    # Run all checks
    logger.info("  [1/8] Schema validation...")
    validate_schema(df, report, has_rul=has_rul)

    logger.info("  [2/8] Missing value check...")
    validate_missing_values(df, report)

    logger.info("  [3/8] Duplicate detection...")
    validate_duplicates(df, report)

    logger.info("  [4/8] Range validation...")
    validate_ranges(df, report)

    logger.info("  [5/8] Constant sensor detection...")
    detect_constant_sensors(df, report)

    logger.info("  [6/8] Trajectory integrity...")
    validate_trajectory_integrity(df, report)

    logger.info("  [7/8] RUL label validation...")
    if has_rul:
        validate_rul_labels(df, report)
    else:
        report.add_check("RUL validation", "PASS", "Skipped (no RUL column)")

    logger.info("  [8/8] Statistical summary...")
    compute_statistical_summary(df, report)

    # Print report
    report_text = report.summary()
    logger.info(f"\n{report_text}")

    # Save report to file
    if save_report:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = dataset_name.lower().replace(" ", "_")
        report_path = PROCESSED_DATA_DIR / f"validation_report_{safe_name}.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_text)
            f.write("\n\n--- Sensor Statistics ---\n\n")
            stats_df = report.stats
            if stats_df is not None:
                f.write(stats_df.to_string())
        logger.info(f"  📄 Report saved to: {report_path.name}")

    return report


# ═══════════════════════════════════════════════════════════════
#  Convenience: Validate Both Train & Test Together
# ═══════════════════════════════════════════════════════════════

def validate_all(data: dict, save_reports: bool = True) -> dict:
    """
    Validate all DataFrames returned from the ingestion pipeline.

    Args:
        data: Dictionary from ingest_data() with keys:
              "train_df", "test_df", "rul_true"
        save_reports: Whether to save report files.

    Returns:
        Dictionary of ValidationReport objects:
          {"train": report, "test": report}
    """
    logger.info("\n" + "█" * 70)
    logger.info("  RUNNING FULL DATA VALIDATION SUITE")
    logger.info("█" * 70)

    reports = {}

    # Validate training data (should have RUL column)
    reports["train"] = validate_data(
        df=data["train_df"],
        dataset_name="Training Data (FD001)",
        has_rul=True,
        save_report=save_reports,
    )

    # Validate test data (no RUL column)
    reports["test"] = validate_data(
        df=data["test_df"],
        dataset_name="Test Data (FD001)",
        has_rul=False,
        save_report=save_reports,
    )

    # Cross-validate: test engines should have RUL ground truth
    n_test_engines = data["test_df"][ID_COL].nunique()
    n_rul_entries = len(data["rul_true"])
    if n_test_engines == n_rul_entries:
        logger.info(
            f"\n  ✓ Cross-check: {n_test_engines} test engines = "
            f"{n_rul_entries} RUL ground-truth entries"
        )
    else:
        logger.warning(
            f"\n  ✗ Cross-check MISMATCH: {n_test_engines} test engines vs "
            f"{n_rul_entries} RUL ground-truth entries"
        )

    # Overall summary
    all_passed = all(r.passed for r in reports.values())
    logger.info(f"\n{'█' * 70}")
    if all_passed:
        logger.info("  ✅ ALL VALIDATION SUITES PASSED — Data is clean and ready!")
    else:
        logger.warning("  ❌ SOME VALIDATIONS FAILED — Review reports above.")
    logger.info("█" * 70 + "\n")

    return reports


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run validation standalone:
        python -m src.data_validation

    Prerequisites: Run data ingestion first:
        python -m src.data_ingestion
    """
    from src.data_ingestion import ingest_data  # type: ignore[import-not-found]

    # Ingest data first
    data = ingest_data(save_processed=True)

    # Run validation
    reports = validate_all(data)

    # Print constant sensors
    if reports["train"].constant_sensors:
        print(f"\n📊 Constant sensors to drop: {reports['train'].constant_sensors}")
