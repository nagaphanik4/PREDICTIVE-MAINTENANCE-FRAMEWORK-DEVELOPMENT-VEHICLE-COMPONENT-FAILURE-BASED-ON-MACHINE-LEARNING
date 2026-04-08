"""
=============================================================================
Training Pipeline — End-to-End Orchestration (Hybrid AI Edition)
=============================================================================
Chains every step of the ML pipeline into a single reproducible workflow:

   1. Data Ingestion       → Load raw CMAPSS data
   2. Data Validation      → Quality checks & schema validation
   3. Data Preprocessing   → Drop constants, normalize, split
   4. Feature Engineering  → Rolling stats, lags, health index
   5. Model Training       → RF, GBM, XGBoost
   6. Model Evaluation     → Metrics, comparison, feature importance
   7. Anomaly Detection    → Isolation Forest + Z-Score   [NEW]
   8. Cross-Validation     → Grouped K-Fold (best model)  [NEW]
   9. Explainability       → SHAP / Feature Importance    [NEW]
  10. Visualization        → All diagnostic plots
  11. Model Registration   → Register best model if it passes threshold

This pipeline is designed to be idempotent — running it multiple times
produces the same results (given the same random seed).
=============================================================================
"""

import sys
import time
from pathlib import Path

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.logging_config import logger  # type: ignore[import-not-found]

from src.data_ingestion import ingest_data  # type: ignore[import-not-found]
from src.data_validation import validate_all  # type: ignore[import-not-found]
from src.data_preprocessing import preprocess_data  # type: ignore[import-not-found]
from src.feature_engineering import engineer_features  # type: ignore[import-not-found]
from src.model_training import train_all_models  # type: ignore[import-not-found]
from src.model_evaluation import (  # type: ignore[import-not-found]
    evaluate_all_models,
    register_best_model,
)
from src.visualization import generate_all_plots  # type: ignore[import-not-found]


def run_training_pipeline(
    save_artifacts: bool = True,
    generate_plots: bool = True,
    register_model: bool = True,
) -> dict:
    """
    Execute the complete training pipeline end-to-end.

    Args:
        save_artifacts: Save intermediate CSVs and reports.
        generate_plots: Generate all visualization plots.
        register_model: Register the best model in the registry.

    Returns:
        Dictionary with all pipeline outputs:
          - data: preprocessed data
          - training_results: model training outputs
          - evaluation_results: evaluation metrics
          - validation_reports: data quality reports
          - anomaly_results: anomaly detection outputs
          - cv_results: cross-validation results
    """
    pipeline_start = time.time()

    logger.info("\n" + "█" * 70)
    logger.info("  🚀 STARTING FULL TRAINING PIPELINE (Hybrid AI Edition)")
    logger.info("█" * 70)

    # ── Step 1: Data Ingestion ────────────────────────────────
    logger.info("\n\n📥 STEP 1/11: Data Ingestion")
    data = ingest_data(save_processed=save_artifacts)

    # ── Step 2: Data Validation ───────────────────────────────
    logger.info("\n\n🔍 STEP 2/11: Data Validation")
    validation_reports = validate_all(data, save_reports=save_artifacts)

    all_passed = all(r.passed for r in validation_reports.values())
    if not all_passed:
        logger.warning(
            "  ⚠ Some validation checks failed. "
            "Proceeding with caution..."
        )

    # ── Step 3: Data Preprocessing ────────────────────────────
    logger.info("\n\n🔧 STEP 3/11: Data Preprocessing")
    data = preprocess_data(data, save_processed=save_artifacts)

    # ── Step 4: Feature Engineering ───────────────────────────
    logger.info("\n\n🧪 STEP 4/11: Feature Engineering")
    data = engineer_features(data, save_processed=save_artifacts)

    # ── Step 5: Model Training ────────────────────────────────
    logger.info("\n\n🤖 STEP 5/11: Model Training")
    training_results = train_all_models(data, save_models=save_artifacts)

    # ── Step 6: Model Evaluation ──────────────────────────────
    logger.info("\n\n📊 STEP 6/11: Model Evaluation")
    evaluation_results = evaluate_all_models(
        training_results, save_reports=save_artifacts
    )

    # ── Step 7: Anomaly Detection [NEW] ───────────────────────
    anomaly_results = None
    logger.info("\n\n🔍 STEP 7/11: Anomaly Detection")
    try:
        from src.anomaly_detection import run_anomaly_detection  # type: ignore[import-not-found]
        anomaly_results = run_anomaly_detection(data, save_model=save_artifacts)
    except Exception as e:
        logger.warning(f"  Anomaly detection skipped: {e}")

    # ── Step 8: Cross-Validation [NEW] ────────────────────────
    cv_results = None
    logger.info("\n\n🔄 STEP 8/11: K-Fold Cross-Validation")
    try:
        from src.cross_validation import run_cross_validation  # type: ignore[import-not-found]
        from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-not-found]
        from config.settings import RF_PARAMS  # type: ignore[import-not-found]

        best_name = evaluation_results["best_model_name"]
        cv_results = run_cross_validation(
            data=data,
            model_factory=lambda: RandomForestRegressor(**RF_PARAMS),
            model_name=best_name,
            n_splits=5,
        )
    except Exception as e:
        logger.warning(f"  Cross-validation skipped: {e}")

    # ── Step 9: Explainability [NEW] ──────────────────────────
    xai_results = None
    logger.info("\n\n🧠 STEP 9/11: Explainability (XAI)")
    try:
        from src.explainability import explain_with_shap  # type: ignore[import-not-found]

        best_name = evaluation_results["best_model_name"]
        best_model = training_results["models"][best_name]["model"]
        X_val = training_results["X_val"]
        feature_cols = data["feature_cols"]

        xai_results = explain_with_shap(
            model=best_model,
            X_sample=X_val,
            feature_names=feature_cols,
        )

        if xai_results is None:
            logger.info("  SHAP unavailable — using built-in feature importance.")
    except Exception as e:
        logger.warning(f"  Explainability skipped: {e}")

    # ── Step 10: Visualization ────────────────────────────────
    if generate_plots:
        logger.info("\n\n📈 STEP 10/11: Visualization")
        generate_all_plots(data, training_results, evaluation_results)
    else:
        logger.info("\n\n📈 STEP 10/11: Visualization (SKIPPED)")

    # ── Step 11: Model Registration ───────────────────────────
    registered_path = None
    if register_model:
        logger.info("\n\n📦 STEP 11/11: Model Registration")
        registered_path = register_best_model(evaluation_results, training_results)
    else:
        logger.info("\n\n📦 STEP 11/11: Model Registration (SKIPPED)")

    # ── Pipeline Summary ──────────────────────────────────────
    pipeline_time = time.time() - pipeline_start

    logger.info("\n\n" + "█" * 70)
    logger.info("  ✅ TRAINING PIPELINE COMPLETE (Hybrid AI Edition)")
    logger.info("█" * 70)
    logger.info(f"  Total time       : {pipeline_time:.1f}s ({pipeline_time/60:.1f} min)")
    logger.info(f"  Best model       : {evaluation_results['best_model_name']}")

    best_name = evaluation_results["best_model_name"]
    best_metrics = evaluation_results["evaluations"][best_name]["metrics"]
    logger.info(f"  Best RMSE        : {best_metrics['rmse']:.2f}")
    logger.info(f"  Best R²          : {best_metrics['r2']:.4f}")
    logger.info(f"  Model registered : {'✅ Yes' if registered_path else '❌ No'}")
    logger.info(f"  Train shape      : {data['train_df'].shape}")
    logger.info(f"  Val shape        : {data['val_df'].shape}")
    logger.info(f"  Features         : {len(data['feature_cols'])}")

    if anomaly_results:
        logger.info(f"  Anomalies (val)  : {anomaly_results.get('val_anomaly_count', 'N/A')}")
    if cv_results:
        logger.info(f"  CV RMSE          : {cv_results['mean_rmse']:.2f} ± {cv_results['std_rmse']:.2f}")

    logger.info("█" * 70 + "\n")

    return {
        "data": data,
        "training_results": training_results,
        "evaluation_results": evaluation_results,
        "validation_reports": validation_reports,
        "registered_model_path": registered_path,
        "pipeline_time_seconds": pipeline_time,
        "anomaly_results": anomaly_results,
        "cv_results": cv_results,
        "xai_results": xai_results,
    }


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run training pipeline standalone:
        python -m pipelines.training_pipeline
    """
    results = run_training_pipeline()
    print(f"\n🏆 Best model: {results['evaluation_results']['best_model_name']}")
