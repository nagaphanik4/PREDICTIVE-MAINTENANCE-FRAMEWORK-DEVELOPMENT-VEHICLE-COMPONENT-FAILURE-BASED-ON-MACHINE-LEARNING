"""
=============================================================================
🔧 Predictive Maintenance System — Main Entry Point (Hybrid AI Edition)
=============================================================================
Run the entire system with a single command:

    python main.py

This will:
   1. Load the NASA CMAPSS Turbofan Engine Degradation Dataset
   2. Validate data quality and schema integrity
   3. Preprocess data (drop constants, normalize, split)
   4. Engineer temporal features (rolling stats, lags, health index)
   5. Train 3 ML models (Random Forest, GBM, XGBoost)
   6. Evaluate and compare models
   7. Run Anomaly Detection (Isolation Forest + Z-Score)
   8. Run K-Fold Cross-Validation (GroupKFold by engine)
   9. Generate SHAP Explainability analysis
  10. Generate diagnostic visualizations
  11. Register the best model in the model registry
  12. Run data drift detection (train vs test)

Optional flags:
    python main.py --skip-plots     (skip visualization generation)
    python main.py --skip-tests     (skip running unit tests)
    python main.py --api            (start the FastAPI server after training)
=============================================================================
"""

import sys
import argparse
from pathlib import Path

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


def main():
    """Main entry point — orchestrates the entire PDM system."""
    parser = argparse.ArgumentParser(
        description="Predictive Maintenance System — Run Everything"
    )
    parser.add_argument(
        "--skip-plots", action="store_true",
        help="Skip generating visualization plots"
    )
    parser.add_argument(
        "--skip-tests", action="store_true",
        help="Skip running unit tests"
    )
    parser.add_argument(
        "--api", action="store_true",
        help="Start the FastAPI server after training"
    )
    args = parser.parse_args()

    from config.logging_config import logger  # type: ignore[import-not-found]

    logger.info("\n")
    logger.info("╔══════════════════════════════════════════════════════════════════╗")
    logger.info("║  🔧 PREDICTIVE MAINTENANCE SYSTEM — Hybrid AI Pipeline         ║")
    logger.info("║  NASA CMAPSS Turbofan Engine Degradation Dataset                ║")
    logger.info("║  ML + Deep Learning + Anomaly Detection + XAI                   ║")
    logger.info("╚══════════════════════════════════════════════════════════════════╝")

    # ── Step 1: Run Training Pipeline ─────────────────────────
    from pipelines.training_pipeline import run_training_pipeline  # type: ignore[import-not-found]

    results = run_training_pipeline(
        save_artifacts=True,
        generate_plots=not args.skip_plots,
        register_model=True,
    )

    # ── Step 2: Run Drift Detection ───────────────────────────
    logger.info("\n📡 Running data drift detection (train vs test)...")
    try:
        from monitoring.data_drift import run_drift_check  # type: ignore[import-not-found]

        data = results["data"]
        drift_result = run_drift_check(
            train_df=data["train_df"],
            new_df=data["test_df"],
            feature_cols=data.get("feature_cols", []),
        )
    except Exception as e:
        logger.warning(f"  Drift detection skipped: {e}")

    # ── Step 3: Run Tests ─────────────────────────────────────
    if not args.skip_tests:
        logger.info("\n🧪 Running unit tests...")
        try:
            import pytest  # type: ignore[import-not-found]
            test_result = pytest.main([
                str(_project_root / "tests"),
                "-v",
                "--tb=short",
                "-q",
            ])
            if test_result == 0:
                logger.info("  ✅ All tests passed!")
            else:
                logger.warning(f"  ⚠ Some tests failed (exit code: {test_result})")
        except Exception as e:
            logger.warning(f"  Tests skipped: {e}")

    # ── Final Summary ─────────────────────────────────────────
    eval_results = results["evaluation_results"]
    best_name = eval_results["best_model_name"]
    best_metrics = eval_results["evaluations"][best_name]["metrics"]

    logger.info("\n")
    logger.info("╔══════════════════════════════════════════════════════════════════╗")
    logger.info("║              ✅ HYBRID AI PIPELINE COMPLETE                     ║")
    logger.info("╠══════════════════════════════════════════════════════════════════╣")
    logger.info(f"║  Best Model     : {best_name:<44s} ║")
    logger.info(f"║  Val RMSE       : {best_metrics['rmse']:<44.2f} ║")
    logger.info(f"║  Val R²         : {best_metrics['r2']:<44.4f} ║")
    logger.info(f"║  Val MAE        : {best_metrics['mae']:<44.2f} ║")
    logger.info(f"║  Pipeline Time  : {results['pipeline_time_seconds']:<44.1f} ║")

    # Show new hybrid metrics if available
    if results.get('anomaly_results'):
        anom_count = results['anomaly_results'].get('val_anomaly_count', 'N/A')
        logger.info(f"║  Anomalies(val) : {str(anom_count):<44s} ║")
    if results.get('cv_results'):
        cv_rmse = f"{results['cv_results']['mean_rmse']:.2f} ± {results['cv_results']['std_rmse']:.2f}"
        logger.info(f"║  CV RMSE        : {cv_rmse:<44s} ║")

    logger.info("╚══════════════════════════════════════════════════════════════════╝")

    # ── Optional: Start API Server ────────────────────────────
    if args.api:
        logger.info("\n🚀 Starting FastAPI server...")
        logger.info("   Swagger UI: http://localhost:8000/docs")
        logger.info("   ReDoc:      http://localhost:8000/redoc")
        logger.info("   Press Ctrl+C to stop.\n")

        import uvicorn  # type: ignore[import-not-found]
        from config.settings import API_HOST, API_PORT  # type: ignore[import-not-found]

        uvicorn.run(
            "api.main:app",
            host=API_HOST,
            port=API_PORT,
            reload=False,
        )

    return results


if __name__ == "__main__":
    main()
