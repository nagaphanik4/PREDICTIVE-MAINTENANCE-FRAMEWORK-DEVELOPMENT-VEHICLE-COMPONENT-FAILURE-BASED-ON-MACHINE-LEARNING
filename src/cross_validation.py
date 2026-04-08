"""
=============================================================================
K-Fold Cross-Validation Module
=============================================================================
Implements Grouped K-Fold cross-validation for RUL prediction, ensuring
that all cycles from the same engine stay in the same fold. This prevents
data leakage that would occur if cycles from one engine appeared in both
train and validation splits.

Methodology:
  - GroupKFold with `engine_id` as the grouping column
  - Evaluates RMSE, MAE, and R² across folds
  - Reports mean ± std for robust performance estimation

Reference:
  Hastie, T., Tibshirani, R. & Friedman, J. (2009). The Elements of
  Statistical Learning. Springer. Chapter 7: Model Assessment and Selection.
=============================================================================
"""

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
from sklearn.model_selection import GroupKFold  # type: ignore[import-not-found]
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    ID_COL, RUL_COL, PLOTS_DIR, RANDOM_SEED,
)
from config.logging_config import logger  # type: ignore[import-not-found]


def run_cross_validation(
    data: dict,
    model_factory: Any,
    model_name: str = "Model",
    n_splits: int = 5,
) -> dict:
    """
    Run Grouped K-Fold cross-validation on the training data.

    Groups by engine_id to prevent data leakage — all cycles from
    one engine stay in the same fold.

    Args:
        data:           Dictionary with 'train_df' and 'feature_cols'.
        model_factory:  A callable that returns a fresh (untrained) model.
                        Example: lambda: RandomForestRegressor(n_estimators=200)
        model_name:     Name of the model being validated.
        n_splits:       Number of cross-validation folds.

    Returns:
        Dictionary with per-fold and aggregate metrics.
    """
    logger.info(f"\n  ─── K-Fold Cross-Validation: {model_name} ({n_splits} folds) ───")

    train_df = data["train_df"]
    feature_cols = data["feature_cols"]
    X = train_df[feature_cols].values.astype(np.float32)
    y = train_df[RUL_COL].values.astype(np.float32)
    groups = train_df[ID_COL].values

    gkf = GroupKFold(n_splits=n_splits)

    fold_results = []
    start_time = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]

        model = model_factory()
        model.fit(X_train_fold, y_train_fold)
        y_pred = model.predict(X_val_fold)

        rmse = float(np.sqrt(mean_squared_error(y_val_fold, y_pred)))
        mae = float(mean_absolute_error(y_val_fold, y_pred))
        r2 = float(r2_score(y_val_fold, y_pred))

        n_engines_train = len(set(groups[train_idx]))
        n_engines_val = len(set(groups[val_idx]))

        fold_results.append({
            "fold": fold_idx + 1,
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "train_engines": n_engines_train,
            "val_engines": n_engines_val,
        })

        logger.info(
            f"    Fold {fold_idx + 1}/{n_splits}: "
            f"RMSE={rmse:.2f}, MAE={mae:.2f}, R²={r2:.4f} "
            f"(Train: {n_engines_train} engines, Val: {n_engines_val} engines)"
        )

    total_time = time.time() - start_time

    # Aggregate
    rmses = [r["rmse"] for r in fold_results]
    maes = [r["mae"] for r in fold_results]
    r2s = [r["r2"] for r in fold_results]

    summary = {
        "model_name": model_name,
        "n_splits": n_splits,
        "mean_rmse": float(np.mean(rmses)),
        "std_rmse": float(np.std(rmses)),
        "mean_mae": float(np.mean(maes)),
        "std_mae": float(np.std(maes)),
        "mean_r2": float(np.mean(r2s)),
        "std_r2": float(np.std(r2s)),
        "fold_results": fold_results,
        "cv_time_seconds": total_time,
    }

    logger.info(f"\n    ─── Summary ───")
    logger.info(f"    RMSE : {summary['mean_rmse']:.2f} ± {summary['std_rmse']:.2f}")
    logger.info(f"    MAE  : {summary['mean_mae']:.2f} ± {summary['std_mae']:.2f}")
    logger.info(f"    R²   : {summary['mean_r2']:.4f} ± {summary['std_r2']:.4f}")
    logger.info(f"    Time : {total_time:.1f}s")

    # Plot
    _plot_cv_results(fold_results, model_name)

    return summary


def _plot_cv_results(fold_results: list[dict], model_name: str) -> None:
    """Plot RMSE across CV folds as a bar chart with mean line."""
    import matplotlib  # type: ignore[import-not-found]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    folds = [r["fold"] for r in fold_results]
    rmses = [r["rmse"] for r in fold_results]
    mean_rmse = float(np.mean(rmses))

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#3498db" if r < mean_rmse else "#e74c3c" for r in rmses]
    ax.bar(folds, rmses, color=colors, edgecolor="white", width=0.6)
    ax.axhline(y=mean_rmse, color="#2c3e50", linestyle="--", linewidth=2,
               label=f"Mean RMSE = {mean_rmse:.2f}")

    ax.set_xlabel("Fold", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title(f"{model_name} — {len(folds)}-Fold Cross-Validation", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", alpha=0.3)

    safe_name = model_name.lower().replace(" ", "_")
    path = PLOTS_DIR / f"13_cv_{safe_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  📈 Saved plot: {path.name}")
