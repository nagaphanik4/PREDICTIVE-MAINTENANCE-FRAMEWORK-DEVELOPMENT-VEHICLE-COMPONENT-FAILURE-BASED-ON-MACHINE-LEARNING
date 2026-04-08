"""
=============================================================================
Model Training Module
=============================================================================
Trains multiple regression models to predict Remaining Useful Life (RUL).

Models Implemented:
  1. Random Forest Regressor      — Ensemble of decision trees (bagging)
  2. Gradient Boosting Regressor  — Sequential boosting (sklearn)
  3. XGBoost Regressor            — Optimized gradient boosting with regularization

Training Strategy:
  - All models are trained on the same feature set
  - Hyperparameters are centralized in config/settings.py
  - Models are evaluated on the validation set during training
  - Early stopping can be triggered if validation RMSE plateaus

Model Persistence:
  - Each trained model is serialized via joblib
  - Metadata (params, training time, metrics) is saved alongside
=============================================================================
"""

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
import joblib  # type: ignore[import-not-found]
from sklearn.ensemble import (  # type: ignore[import-not-found]
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.metrics import (  # type: ignore[import-not-found]
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

try:
    import xgboost as xgb  # type: ignore[import-not-found]
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    MODELS_DIR,
    MODEL_REGISTRY_DIR,
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    RF_PARAMS,
    GBM_PARAMS,
    XGBOOST_PARAMS,
    RANDOM_SEED,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  Helper: Prepare X and y
# ═══════════════════════════════════════════════════════════════

def prepare_xy(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix X and target vector y from a DataFrame.

    Args:
        df:           DataFrame with features and RUL column.
        feature_cols: List of feature column names.

    Returns:
        Tuple of (X, y) as numpy arrays.
    """
    X = df[feature_cols].values.astype(np.float32)
    y = df[RUL_COL].values.astype(np.float32)
    return X, y


# ═══════════════════════════════════════════════════════════════
#  1. Train a Single Model
# ═══════════════════════════════════════════════════════════════

def train_single_model(
    model,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> dict:
    """
    Train a single model, evaluate on validation set, and return results.

    Args:
        model:      Sklearn-compatible regressor instance.
        model_name: Human-readable name (e.g., "Random Forest").
        X_train:    Training feature matrix.
        y_train:    Training target vector.
        X_val:      Validation feature matrix.
        y_val:      Validation target vector.

    Returns:
        Dictionary with model, predictions, metrics, and timing info.
    """
    logger.info(f"\n  {'─' * 50}")
    logger.info(f"  🔧 Training: {model_name}")
    logger.info(f"  {'─' * 50}")
    logger.info(f"    Train samples : {X_train.shape[0]:,}")
    logger.info(f"    Features      : {X_train.shape[1]}")
    logger.info(f"    Val samples   : {X_val.shape[0]:,}")

    # Train
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time

    logger.info(f"    Training time : {train_time:.2f}s")

    # Predict
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)

    # Compute metrics
    train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
    val_rmse = float(np.sqrt(mean_squared_error(y_val, y_val_pred)))
    train_mae = float(mean_absolute_error(y_train, y_train_pred))
    val_mae = float(mean_absolute_error(y_val, y_val_pred))
    train_r2 = float(r2_score(y_train, y_train_pred))
    val_r2 = float(r2_score(y_val, y_val_pred))

    logger.info(f"    ─── Results ───")
    logger.info(f"    Train RMSE : {train_rmse:.2f}")
    logger.info(f"    Val RMSE   : {val_rmse:.2f}")
    logger.info(f"    Train MAE  : {train_mae:.2f}")
    logger.info(f"    Val MAE    : {val_mae:.2f}")
    logger.info(f"    Train R²   : {train_r2:.4f}")
    logger.info(f"    Val R²     : {val_r2:.4f}")

    # Check for overfitting
    overfit_ratio = val_rmse / train_rmse if train_rmse > 0 else float("inf")
    if overfit_ratio > 1.5:
        logger.warning(
            f"    ⚠ Potential overfitting! Val/Train RMSE ratio: {overfit_ratio:.2f}"
        )

    return {
        "model": model,
        "model_name": model_name,
        "y_train_pred": y_train_pred,
        "y_val_pred": y_val_pred,
        "metrics": {
            "train_rmse": train_rmse,
            "val_rmse": val_rmse,
            "train_mae": train_mae,
            "val_mae": val_mae,
            "train_r2": train_r2,
            "val_r2": val_r2,
        },
        "train_time_seconds": train_time,
    }


# ═══════════════════════════════════════════════════════════════
#  2. Save Model to Disk
# ═══════════════════════════════════════════════════════════════

def save_model(
    model,
    model_name: str,
    metrics: dict,
    feature_cols: list[str],
) -> Path:
    """
    Serialize a trained model and its metadata to disk.

    Args:
        model:        Trained model instance.
        model_name:   Model name for the filename.
        metrics:      Dictionary of evaluation metrics.
        feature_cols: List of feature column names used.

    Returns:
        Path to the saved model file.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    safe_name = model_name.lower().replace(" ", "_")
    model_path = MODELS_DIR / f"{safe_name}.joblib"

    # Save model
    joblib.dump(model, model_path)
    logger.info(f"  💾 Model saved: {model_path.name}")

    # Save metadata
    metadata = {
        "model_name": model_name,
        "model_type": type(model).__name__,
        "metrics": metrics,
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
    }

    metadata_path = MODELS_DIR / f"{safe_name}_metadata.joblib"
    joblib.dump(metadata, metadata_path)
    logger.info(f"  💾 Metadata saved: {metadata_path.name}")

    return model_path


# ═══════════════════════════════════════════════════════════════
#  3. Train All Models
# ═══════════════════════════════════════════════════════════════

def train_all_models(
    data: dict,
    save_models: bool = True,
) -> dict:
    """
    Train all three models (RF, GBM, XGBoost) and compare.

    Args:
        data: Dictionary with "train_df", "val_df", "feature_cols"
        save_models: Whether to save trained models to disk.

    Returns:
        Dictionary with model results:
          {
            "models": {"Random Forest": {...}, "GBM": {...}, "XGBoost": {...}},
            "best_model_name": str,
            "comparison_df": pd.DataFrame
          }
    """
    logger.info("\n" + "=" * 70)
    logger.info("  MODEL TRAINING PIPELINE")
    logger.info("=" * 70)

    feature_cols = data["feature_cols"]
    X_train, y_train = prepare_xy(data["train_df"], feature_cols)
    X_val, y_val = prepare_xy(data["val_df"], feature_cols)

    logger.info(f"  Feature dimensions: {X_train.shape[1]} columns")
    logger.info(f"  Train samples: {X_train.shape[0]:,}")
    logger.info(f"  Val samples:   {X_val.shape[0]:,}")

    models_to_train = [
        ("Random Forest", RandomForestRegressor(**RF_PARAMS)),
        ("Gradient Boosting", GradientBoostingRegressor(**GBM_PARAMS)),
    ]

    if HAS_XGBOOST:
        models_to_train.append(
            ("XGBoost", xgb.XGBRegressor(**XGBOOST_PARAMS))
        )
    else:
        logger.warning("  ⚠ XGBoost not installed — skipping XGBoost model.")

    # Train each model
    results = {}
    for model_name, model in models_to_train:
        result = train_single_model(
            model, model_name, X_train, y_train, X_val, y_val
        )
        results[model_name] = result

        if save_models:
            save_model(model, model_name, result["metrics"], feature_cols)

    # Build comparison table
    comparison_rows = []
    for name, r in results.items():
        m = r["metrics"]
        comparison_rows.append({
            "Model": name,
            "Train RMSE": f"{m['train_rmse']:.2f}",
            "Val RMSE": f"{m['val_rmse']:.2f}",
            "Train MAE": f"{m['train_mae']:.2f}",
            "Val MAE": f"{m['val_mae']:.2f}",
            "Val R²": f"{m['val_r2']:.4f}",
            "Time (s)": f"{r['train_time_seconds']:.2f}",
        })

    comparison_df = pd.DataFrame(comparison_rows)

    # Find best model (lowest val RMSE)
    best_name = min(results, key=lambda k: results[k]["metrics"]["val_rmse"])
    best_rmse = results[best_name]["metrics"]["val_rmse"]

    # ── Summary ───────────────────────────────────────────────
    logger.info(f"\n{'=' * 70}")
    logger.info("  MODEL COMPARISON")
    logger.info(f"{'=' * 70}")
    logger.info(f"\n{comparison_df.to_string(index=False)}")
    logger.info(f"\n  🏆 Best Model: {best_name} (Val RMSE: {best_rmse:.2f})")
    logger.info(f"{'=' * 70}\n")

    return {
        "models": results,
        "best_model_name": best_name,
        "comparison_df": comparison_df,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
    }


# ═══════════════════════════════════════════════════════════════
#  4. Load a Saved Model
# ═══════════════════════════════════════════════════════════════

def load_model(model_name: str) -> tuple:
    """
    Load a saved model and its metadata from disk.

    Args:
        model_name: Model name (e.g., "random_forest", "xgboost").

    Returns:
        Tuple of (model, metadata).
    """
    safe_name = model_name.lower().replace(" ", "_")
    model_path = MODELS_DIR / f"{safe_name}.joblib"
    metadata_path = MODELS_DIR / f"{safe_name}_metadata.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)
    metadata = joblib.load(metadata_path) if metadata_path.exists() else {}

    logger.info(f"  📂 Loaded model: {model_path.name}")
    return model, metadata


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run model training standalone:
        python -m src.model_training
    """
    from src.data_ingestion import ingest_data  # type: ignore[import-not-found]
    from src.data_preprocessing import preprocess_data  # type: ignore[import-not-found]
    from src.feature_engineering import engineer_features  # type: ignore[import-not-found]

    data = ingest_data(save_processed=False)
    data = preprocess_data(data, save_processed=False)
    data = engineer_features(data, save_processed=False)
    results = train_all_models(data)

    print(f"\n🏆 Best model: {results['best_model_name']}")
    print(f"\n{results['comparison_df'].to_string(index=False)}")
