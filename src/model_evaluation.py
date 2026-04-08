"""
=============================================================================
Model Evaluation Module
=============================================================================
Comprehensive evaluation framework for RUL prediction models.

Metrics Computed:
  - RMSE (Root Mean Squared Error)    — Primary metric for regression
  - MAE  (Mean Absolute Error)        — Robust to outliers
  - R²   (Coefficient of Determination) — Variance explained
  - MAPE (Mean Absolute % Error)      — Scale-independent accuracy
  - Precision / Recall / F1 for "Critical" classification (RUL < 30)

Additional Analysis:
  - Per-model comparison table
  - Residual analysis (bias, heteroscedasticity)
  - Feature importance ranking (for tree-based models)
  - Model registration (saves "best" model to registry)
=============================================================================
"""

import sys
import json
import time
from pathlib import Path
from typing import Optional
from datetime import datetime

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
import joblib  # type: ignore[import-not-found]
from sklearn.metrics import (  # type: ignore[import-not-found]
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    MODELS_DIR,
    MODEL_REGISTRY_DIR,
    PROCESSED_DATA_DIR,
    RMSE_THRESHOLD,
    CRITICAL_RUL_THRESHOLD,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Compute All Metrics
# ═══════════════════════════════════════════════════════════════

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    critical_threshold: int = CRITICAL_RUL_THRESHOLD,
) -> dict:
    """
    Compute a comprehensive set of evaluation metrics.

    Args:
        y_true:             Ground-truth RUL values.
        y_pred:             Predicted RUL values.
        critical_threshold: RUL below this = "critical" (for classification metrics).

    Returns:
        Dictionary of metric names → values.
    """
    y_true = np.array(y_true, dtype=np.float64)
    y_pred = np.array(y_pred, dtype=np.float64)

    # --- Regression Metrics ---
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # MAPE (avoid division by zero)
    non_zero_mask = y_true > 0
    if non_zero_mask.sum() > 0:
        mape = float(
            np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
        )
    else:
        mape = float("inf")

    # --- Residual Analysis ---
    residuals = y_true - y_pred
    mean_residual = float(np.mean(residuals))
    std_residual = float(np.std(residuals))

    # --- Classification Metrics (Critical Engine Detection) ---
    y_true_critical = (y_true < critical_threshold).astype(int)
    y_pred_critical = (y_pred < critical_threshold).astype(int)

    precision = float(precision_score(y_true_critical, y_pred_critical, zero_division=0))
    recall = float(recall_score(y_true_critical, y_pred_critical, zero_division=0))
    f1 = float(f1_score(y_true_critical, y_pred_critical, zero_division=0))

    cm = confusion_matrix(y_true_critical, y_pred_critical)
    tn = int(cm[0, 0]) if cm.shape == (2, 2) else 0
    fp = int(cm[0, 1]) if cm.shape == (2, 2) else 0
    fn = int(cm[1, 0]) if cm.shape == (2, 2) else 0
    tp = int(cm[1, 1]) if cm.shape == (2, 2) else 0

    return {
        # Regression
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
        # Residuals
        "mean_residual": mean_residual,
        "std_residual": std_residual,
        # Classification (critical detection)
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "critical_threshold": critical_threshold,
    }


# ═══════════════════════════════════════════════════════════════
#  2. Feature Importance
# ═══════════════════════════════════════════════════════════════

def get_feature_importance(
    model,
    feature_cols: list[str],
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Extract and rank feature importances from a tree-based model.

    Args:
        model:        Trained model with feature_importances_ attribute.
        feature_cols: List of feature column names.
        top_n:        Number of top features to return.

    Returns:
        DataFrame with columns ['feature', 'importance'] sorted descending.
    """
    if not hasattr(model, "feature_importances_"):
        logger.warning("  Model doesn't have feature_importances_ — skipping.")
        return pd.DataFrame(columns=["feature", "importance"])

    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    return importance_df.head(top_n)


# ═══════════════════════════════════════════════════════════════
#  3. Evaluate All Models
# ═══════════════════════════════════════════════════════════════

def evaluate_all_models(
    training_results: dict,
    save_reports: bool = True,
) -> dict:
    """
    Evaluate all trained models and produce comprehensive reports.

    Args:
        training_results: Dictionary from train_all_models() containing
                         "models", "X_val", "y_val", "feature_cols".
        save_reports: Whether to save evaluation reports.

    Returns:
        Dictionary with:
          "evaluations": {model_name: {metrics, feature_importance, ...}}
          "comparison_df": pd.DataFrame
          "best_model_name": str
          "best_model": model object
    """
    logger.info("\n" + "=" * 70)
    logger.info("  MODEL EVALUATION PIPELINE")
    logger.info("=" * 70)

    models = training_results["models"]
    X_val = training_results["X_val"]
    y_val = training_results["y_val"]
    feature_cols = training_results["feature_cols"]

    evaluations = {}

    for model_name, model_result in models.items():
        logger.info(f"\n  📊 Evaluating: {model_name}")
        logger.info(f"  {'─' * 40}")

        model = model_result["model"]
        y_pred = model_result["y_val_pred"]

        # Compute metrics
        metrics = compute_metrics(y_val, y_pred)
        evaluations[model_name] = {
            "metrics": metrics,
            "y_pred": y_pred,
        }

        # Feature importance
        importance_df = get_feature_importance(model, feature_cols)
        evaluations[model_name]["feature_importance"] = importance_df

        # Log results
        logger.info(f"    RMSE      : {metrics['rmse']:.2f}")
        logger.info(f"    MAE       : {metrics['mae']:.2f}")
        logger.info(f"    R²        : {metrics['r2']:.4f}")
        logger.info(f"    MAPE      : {metrics['mape']:.2f}%")
        logger.info(f"    Precision : {metrics['precision']:.4f}")
        logger.info(f"    Recall    : {metrics['recall']:.4f}")
        logger.info(f"    F1 Score  : {metrics['f1']:.4f}")

        if not importance_df.empty:
            top3 = importance_df.head(3)
            logger.info(f"    Top 3 features:")
            for _, row in top3.iterrows():
                logger.info(f"      {row['feature']}: {row['importance']:.4f}")

    # Build comparison table
    comparison_rows = []
    for name, ev in evaluations.items():
        m = ev["metrics"]
        comparison_rows.append({
            "Model": name,
            "RMSE": round(m["rmse"], 2),
            "MAE": round(m["mae"], 2),
            "R²": round(m["r2"], 4),
            "MAPE (%)": round(m["mape"], 2),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1": round(m["f1"], 4),
        })

    comparison_df = pd.DataFrame(comparison_rows)

    # Find best model
    best_name = min(evaluations, key=lambda k: evaluations[k]["metrics"]["rmse"])
    best_model = models[best_name]["model"]
    best_rmse = evaluations[best_name]["metrics"]["rmse"]

    # ── Save reports ──────────────────────────────────────────
    if save_reports:
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Save comparison CSV
        comparison_df.to_csv(
            PROCESSED_DATA_DIR / "model_comparison.csv", index=False
        )

        # Save detailed evaluation report
        report_lines = []
        report_lines.append("=" * 70)
        report_lines.append("  MODEL EVALUATION REPORT")
        report_lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("=" * 70)
        report_lines.append(f"\n{comparison_df.to_string(index=False)}")
        report_lines.append(f"\n\n🏆 Best Model: {best_name} (RMSE: {best_rmse:.2f})")
        report_lines.append(f"\nRMSE Threshold: {RMSE_THRESHOLD}")
        report_lines.append(
            f"Passes Threshold: {'✅ YES' if best_rmse < RMSE_THRESHOLD else '❌ NO'}"
        )

        for name, ev in evaluations.items():
            report_lines.append(f"\n\n{'─' * 50}")
            report_lines.append(f"  {name} — Detailed Metrics")
            report_lines.append(f"{'─' * 50}")
            for metric, value in ev["metrics"].items():
                report_lines.append(f"  {metric:<25s}: {value}")

            fi_df = ev.get("feature_importance")
            if isinstance(fi_df, pd.DataFrame) and not fi_df.empty:  # type: ignore
                report_lines.append(f"\n  Top 10 Feature Importances:")
                for _, row in fi_df.head(10).iterrows():  # type: ignore
                    report_lines.append(
                        f"    {row['feature']:<40s}: {row['importance']:.6f}"
                    )

        report_path = PROCESSED_DATA_DIR / "evaluation_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))
        logger.info(f"  📄 Report saved: {report_path.name}")

    # ── Summary ───────────────────────────────────────────────
    logger.info(f"\n{'=' * 70}")
    logger.info("  EVALUATION COMPLETE — Model Comparison")
    logger.info(f"{'=' * 70}")
    logger.info(f"\n{comparison_df.to_string(index=False)}")
    logger.info(f"\n  🏆 Best Model: {best_name} (RMSE: {best_rmse:.2f})")
    logger.info(f"  RMSE Threshold: {RMSE_THRESHOLD}")
    logger.info(
        f"  Status: {'✅ PASSES' if best_rmse < RMSE_THRESHOLD else '❌ FAILS'} threshold"
    )
    logger.info(f"{'=' * 70}\n")

    return {
        "evaluations": evaluations,
        "comparison_df": comparison_df,
        "best_model_name": best_name,
        "best_model": best_model,
    }


# ═══════════════════════════════════════════════════════════════
#  4. Register Best Model
# ═══════════════════════════════════════════════════════════════

def register_best_model(
    evaluation_results: dict,
    training_results: dict,
) -> Optional[Path]:
    """
    Register the best model in the model registry if it passes
    the RMSE threshold.

    Args:
        evaluation_results: Dictionary from evaluate_all_models().
        training_results:   Dictionary from train_all_models().

    Returns:
        Path to the registered model, or None if it fails threshold.
    """
    best_name = evaluation_results["best_model_name"]
    best_model = evaluation_results["best_model"]
    best_rmse = evaluation_results["evaluations"][best_name]["metrics"]["rmse"]

    if best_rmse >= RMSE_THRESHOLD:
        logger.warning(
            f"  ❌ Best model {best_name} (RMSE={best_rmse:.2f}) "
            f"fails threshold ({RMSE_THRESHOLD}). NOT registering."
        )
        return None

    MODEL_REGISTRY_DIR.mkdir(parents=True, exist_ok=True)

    # Generate version tag
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    version = f"v_{timestamp}"

    # Save model
    model_path = MODEL_REGISTRY_DIR / f"best_model_{version}.joblib"
    joblib.dump(best_model, model_path)

    # Save registry metadata
    registry_entry = {
        "version": version,
        "model_name": best_name,
        "model_type": type(best_model).__name__,
        "rmse": best_rmse,
        "all_metrics": evaluation_results["evaluations"][best_name]["metrics"],
        "feature_columns": training_results["feature_cols"],
        "registered_at": datetime.now().isoformat(),
        "model_file": str(model_path.name),
    }

    registry_path = MODEL_REGISTRY_DIR / f"registry_{version}.json"
    with open(registry_path, "w") as f:
        json.dump(registry_entry, f, indent=2, default=str)

    logger.info(f"\n  ✅ Model Registered!")
    logger.info(f"     Version : {version}")
    logger.info(f"     Model   : {best_name}")
    logger.info(f"     RMSE    : {best_rmse:.2f}")
    logger.info(f"     Path    : {model_path.name}")

    return model_path


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run model evaluation standalone:
        python -m src.model_evaluation
    """
    from src.data_ingestion import ingest_data  # type: ignore[import-not-found]
    from src.data_preprocessing import preprocess_data  # type: ignore[import-not-found]
    from src.feature_engineering import engineer_features  # type: ignore[import-not-found]
    from src.model_training import train_all_models  # type: ignore[import-not-found]

    data = ingest_data(save_processed=False)
    data = preprocess_data(data, save_processed=False)
    data = engineer_features(data, save_processed=False)
    training_results = train_all_models(data, save_models=True)
    eval_results = evaluate_all_models(training_results)
    register_best_model(eval_results, training_results)
