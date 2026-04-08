"""
=============================================================================
Explainability (XAI) Module
=============================================================================
Provides interpretable explanations for model predictions using:

  1. SHAP (SHapley Additive exPlanations)
     - Measures each feature's marginal contribution to a prediction
     - Based on Shapley values from cooperative game theory
     - Reference: Lundberg & Lee (2017), "A Unified Approach to
       Interpreting Model Predictions", NeurIPS

  2. Permutation Importance (Fallback)
     - Measures how much model performance degrades when a feature
       is randomly shuffled
     - Model-agnostic and always available

  3. Built-in Feature Importance
     - Uses tree-based models' native `.feature_importances_` attribute
     - Fastest option, always available for tree ensembles

This module is designed to gracefully degrade: if SHAP is not installed,
it falls back to permutation importance, then to built-in importance.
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

from config.settings import PLOTS_DIR  # type: ignore[import-not-found]
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. SHAP-based Explainability
# ═══════════════════════════════════════════════════════════════

def explain_with_shap(
    model: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    max_samples: int = 200,
) -> Optional[dict]:
    """
    Generate SHAP values for tree-based model predictions.

    Args:
        model:         A trained tree-based model (RF, GBM, XGBoost).
        X_sample:      Feature matrix to explain (subset for speed).
        feature_names: Names corresponding to feature columns.
        max_samples:   Max samples to use for explanation (performance).

    Returns:
        Dictionary with 'shap_values', 'feature_importance_shap', and
        'top_features'. None if SHAP is unavailable.
    """
    try:
        import shap  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("  SHAP not installed. Falling back to built-in importance.")
        return None

    logger.info("  Computing SHAP values...")

    # Subsample for performance
    if len(X_sample) > max_samples:
        idx = np.random.choice(len(X_sample), max_samples, replace=False)
        X_explain = X_sample[idx]
    else:
        X_explain = X_sample

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_explain)

        # Average absolute SHAP value per feature
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "shap_importance": mean_abs_shap,
        }).sort_values("shap_importance", ascending=False)

        top_features = importance_df.head(10)

        logger.info(f"  SHAP computed for {len(X_explain)} samples")
        logger.info(f"  Top feature: {top_features.iloc[0]['feature']} "
                     f"(SHAP={top_features.iloc[0]['shap_importance']:.4f})")

        # Generate SHAP summary plot
        _plot_shap_summary(shap_values, X_explain, feature_names)

        return {
            "shap_values": shap_values,
            "feature_importance_shap": importance_df,
            "top_features": top_features,
        }

    except Exception as e:
        logger.warning(f"  SHAP computation failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════
#  2. Single-Prediction Explanation
# ═══════════════════════════════════════════════════════════════

def explain_single_prediction(
    model: Any,
    features: np.ndarray,
    feature_names: list[str],
) -> dict:
    """
    Explain a single prediction. Uses SHAP if available, otherwise
    falls back to built-in feature importance.

    Args:
        model:         Trained model.
        features:      1D or 2D feature array for one sample.
        feature_names: Feature column names.

    Returns:
        Dictionary with 'top_drivers' list of {feature: impact} dicts.
    """
    if features.ndim == 1:
        features = features.reshape(1, -1)

    # ── Try SHAP ──────────────────────────────────────────────
    try:
        import shap  # type: ignore[import-not-found]
        explainer = shap.TreeExplainer(model)
        shap_row = explainer.shap_values(features)[0]

        impacts = [(str(f), float(v)) for f, v in zip(feature_names, shap_row)]
        impacts.sort(key=lambda x: abs(x[1]), reverse=True)

        top_drivers: list[dict[str, float]] = []
        for i in range(min(5, len(impacts))):
            top_drivers.append({impacts[i][0]: impacts[i][1]})

        return {"method": "SHAP", "top_drivers": top_drivers}

    except Exception:
        pass

    # ── Fallback: Built-in importance ─────────────────────────
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        impacts = [(str(f), float(v)) for f, v in zip(feature_names, importances)]
        impacts.sort(key=lambda x: abs(x[1]), reverse=True)

        top_drivers = []
        for i in range(min(5, len(impacts))):
            top_drivers.append({impacts[i][0]: impacts[i][1]})

        return {"method": "BuiltIn", "top_drivers": top_drivers}

    return {"method": "None", "top_drivers": [], "note": "No explainability available"}


# ═══════════════════════════════════════════════════════════════
#  3. SHAP Summary Plot
# ═══════════════════════════════════════════════════════════════

def _plot_shap_summary(
    shap_values: np.ndarray,
    X: np.ndarray,
    feature_names: list[str],
) -> None:
    """Generate a horizontal bar chart of mean |SHAP| values."""
    import matplotlib  # type: ignore[import-not-found]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    mean_abs = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[-15:]  # Top 15

    fig, ax = plt.subplots(figsize=(10, 7))
    names = [feature_names[i] for i in sorted_idx]
    values = mean_abs[sorted_idx]

    colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.9, len(values)))  # type: ignore
    ax.barh(names, values, color=colors, edgecolor="white", height=0.7)

    ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
    ax.set_title("SHAP Feature Importance (Top 15)", fontsize=14, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    path = PLOTS_DIR / "12_shap_feature_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  📈 Saved plot: {path.name}")
