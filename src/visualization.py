"""
=============================================================================
Visualization Module
=============================================================================
All diagnostic, analysis, and presentation plots for the PDM system.

Plots Generated:
  1. Sensor Degradation Profiles   — Raw sensor trends per engine
  2. RUL Distribution              — Histogram & KDE of RUL values
  3. Correlation Heatmap           — Sensor-to-sensor correlations
  4. Actual vs Predicted RUL       — 45-degree line scatter
  5. Residual Analysis             — Residual distribution & patterns
  6. Feature Importance            — Horizontal bar chart (top 20)
  7. Model Comparison              — RMSE/MAE bar chart across models
  8. Prediction Timeline           — RUL prediction over cycles (sample engine)
  9. Confusion Matrix Heatmap      — For critical engine detection

All plots are saved to the plots/ directory as high-res PNG files.
=============================================================================
"""

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]
import matplotlib  # type: ignore[import-not-found]
matplotlib.use("Agg")  # Non-interactive backend for saving to files
import matplotlib.pyplot as plt  # type: ignore[import-not-found]
import seaborn as sns  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    PLOTS_DIR,
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    SENSOR_COLUMNS,
    CRITICAL_RUL_THRESHOLD,
)
from config.logging_config import logger  # type: ignore[import-not-found]

# ── Plot Style Configuration ─────────────────────────────────
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")
FIGSIZE_LARGE = (14, 8)
FIGSIZE_MEDIUM = (10, 6)
FIGSIZE_SMALL = (8, 5)
DPI = 150


def _save_plot(fig: plt.Figure, name: str):
    """Save a figure to the plots directory."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  📈 Saved plot: {path.name}")


# ═══════════════════════════════════════════════════════════════
#  1. Sensor Degradation Profiles
# ═══════════════════════════════════════════════════════════════

def plot_sensor_degradation(
    df: pd.DataFrame,
    n_engines: int = 5,
    sensors: Optional[list[str]] = None,
):
    """
    Plot sensor readings over cycles for selected engines.
    Shows how sensor values change as engines approach failure.
    """
    if sensors is None:
        available = [c for c in SENSOR_COLUMNS if c in df.columns]
        sensors = list(available)[:6]  # type: ignore[index]  # Plot first 6 sensors

    engine_ids = list(sorted(df[ID_COL].unique()))[:n_engines]  # type: ignore[index]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Sensor Degradation Profiles (Selected Engines)",
                 fontsize=16, fontweight="bold", y=1.02)

    for idx, (sensor, ax) in enumerate(zip(sensors, axes.flat)):
        for eid in engine_ids:
            engine_data = df[df[ID_COL] == eid]
            ax.plot(
                engine_data[CYCLE_COL],
                engine_data[sensor],
                alpha=0.7,
                linewidth=0.8,
                label=f"Engine {eid}"
            )
        ax.set_title(sensor, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Value")
        if idx == 0:
            ax.legend(fontsize=7, loc="upper left")

    # Hide empty subplots
    for idx in range(len(sensors), len(axes.flat)):
        axes.flat[idx].set_visible(False)

    fig.tight_layout()
    _save_plot(fig, "01_sensor_degradation_profiles")


# ═══════════════════════════════════════════════════════════════
#  2. RUL Distribution
# ═══════════════════════════════════════════════════════════════

def plot_rul_distribution(df: pd.DataFrame, dataset_name: str = "Training"):
    """Plot a histogram + KDE of RUL values."""
    if RUL_COL not in df.columns:
        logger.warning("  No RUL column — skipping distribution plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_LARGE)
    fig.suptitle(f"RUL Distribution — {dataset_name} Data",
                 fontsize=16, fontweight="bold")

    # Histogram with KDE
    axes[0].hist(df[RUL_COL], bins=50, alpha=0.7, color="#3498db",
                 edgecolor="white", density=True)
    df[RUL_COL].plot.kde(ax=axes[0], color="#e74c3c", linewidth=2)
    axes[0].axvline(CRITICAL_RUL_THRESHOLD, color="red", linestyle="--",
                    linewidth=2, label=f"Critical ({CRITICAL_RUL_THRESHOLD})")
    axes[0].set_xlabel("RUL (Cycles)", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].set_title("Distribution (Histogram + KDE)", fontsize=13)
    axes[0].legend()

    # Box plot
    box_props: dict[str, Any] = {"facecolor": "#3498db", "alpha": 0.7}
    median_props: dict[str, Any] = {"color": "red", "linewidth": 2}
    axes[1].boxplot(df[RUL_COL], vert=True, patch_artist=True,
                    boxprops=box_props,
                    medianprops=median_props)
    axes[1].set_ylabel("RUL (Cycles)", fontsize=12)
    axes[1].set_title("Box Plot", fontsize=13)

    fig.tight_layout()
    _save_plot(fig, f"02_rul_distribution_{dataset_name.lower()}")


# ═══════════════════════════════════════════════════════════════
#  3. Correlation Heatmap
# ═══════════════════════════════════════════════════════════════

def plot_correlation_heatmap(df: pd.DataFrame):
    """Plot a sensor-to-sensor correlation heatmap."""
    sensor_cols = [c for c in SENSOR_COLUMNS if c in df.columns]
    if not sensor_cols:
        return

    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df[sensor_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.5,
        cbar_kws={"label": "Correlation"},
        ax=ax,
    )
    ax.set_title("Sensor Correlation Heatmap", fontsize=16, fontweight="bold")

    fig.tight_layout()
    _save_plot(fig, "03_correlation_heatmap")


# ═══════════════════════════════════════════════════════════════
#  4. Actual vs Predicted RUL
# ═══════════════════════════════════════════════════════════════

def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
):
    """Plot actual vs predicted RUL with a 45-degree reference line."""
    fig, ax = plt.subplots(figsize=FIGSIZE_MEDIUM)

    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="#3498db", edgecolors="none")

    # 45-degree line (perfect prediction)
    max_val = max(float(y_true.max()), float(y_pred.max()))
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect Prediction")

    # ±10 band
    ax.fill_between(
        [0, max_val], [0 - 10, max_val - 10], [0 + 10, max_val + 10],
        alpha=0.15, color="green", label="±10 Cycle Band"
    )

    ax.set_xlabel("Actual RUL (Cycles)", fontsize=12)
    ax.set_ylabel("Predicted RUL (Cycles)", fontsize=12)
    ax.set_title(f"Actual vs Predicted RUL — {model_name}",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(0, max_val * 1.05)
    ax.set_ylim(0, max_val * 1.05)
    ax.set_aspect("equal")

    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    _save_plot(fig, f"04_actual_vs_predicted_{safe_name}")


# ═══════════════════════════════════════════════════════════════
#  5. Residual Analysis
# ═══════════════════════════════════════════════════════════════

def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
):
    """Plot residual distribution and residual vs predicted."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_LARGE)
    fig.suptitle(f"Residual Analysis — {model_name}",
                 fontsize=16, fontweight="bold")

    # Residual histogram
    axes[0].hist(residuals, bins=50, alpha=0.7, color="#2ecc71",
                 edgecolor="white", density=True)
    axes[0].axvline(0, color="red", linestyle="--", linewidth=2)
    axes[0].set_xlabel("Residual (Actual - Predicted)", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].set_title("Residual Distribution", fontsize=13)

    # Residual vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.3, s=10,
                    color="#e74c3c", edgecolors="none")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Predicted RUL", fontsize=12)
    axes[1].set_ylabel("Residual", fontsize=12)
    axes[1].set_title("Residuals vs Predicted", fontsize=13)

    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    _save_plot(fig, f"05_residuals_{safe_name}")


# ═══════════════════════════════════════════════════════════════
#  6. Feature Importance
# ═══════════════════════════════════════════════════════════════

def plot_feature_importance(
    importance_df: pd.DataFrame,
    model_name: str = "Model",
    top_n: int = 20,
):
    """Plot horizontal bar chart of feature importances."""
    if importance_df.empty:
        return

    plot_df = importance_df.head(top_n).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6.0, top_n * 0.35)))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(plot_df)))

    ax.barh(plot_df["feature"], plot_df["importance"], color=colors, edgecolor="white")
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}",
                 fontsize=14, fontweight="bold")

    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    _save_plot(fig, f"06_feature_importance_{safe_name}")


# ═══════════════════════════════════════════════════════════════
#  7. Model Comparison
# ═══════════════════════════════════════════════════════════════

def plot_model_comparison(comparison_df: pd.DataFrame):
    """Plot bar chart comparing RMSE and MAE across models."""
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_LARGE)
    fig.suptitle("Model Comparison", fontsize=16, fontweight="bold")

    models = comparison_df["Model"].tolist()

    # RMSE comparison
    rmse_vals = comparison_df["RMSE"].astype(float).tolist()
    colors_rmse = ["#2ecc71" if v == min(rmse_vals) else "#3498db" for v in rmse_vals]
    axes[0].bar(models, rmse_vals, color=colors_rmse, edgecolor="white", width=0.5)
    axes[0].set_ylabel("RMSE", fontsize=12)
    axes[0].set_title("RMSE (lower is better)", fontsize=13)
    for i, v in enumerate(rmse_vals):
        axes[0].text(i, v + 0.3, f"{v:.2f}", ha="center", fontsize=11, fontweight="bold")

    # R² comparison
    if "R²" in comparison_df.columns:
        r2_vals = comparison_df["R²"].astype(float).tolist()
        colors_r2 = ["#2ecc71" if v == max(r2_vals) else "#e74c3c" for v in r2_vals]
        axes[1].bar(models, r2_vals, color=colors_r2, edgecolor="white", width=0.5)
        axes[1].set_ylabel("R²", fontsize=12)
        axes[1].set_title("R² Score (higher is better)", fontsize=13)
        for i, v in enumerate(r2_vals):
            axes[1].text(i, v + 0.005, f"{v:.4f}", ha="center", fontsize=11, fontweight="bold")

    fig.tight_layout()
    _save_plot(fig, "07_model_comparison")


# ═══════════════════════════════════════════════════════════════
#  8. Prediction Timeline (Single Engine)
# ═══════════════════════════════════════════════════════════════

def plot_prediction_timeline(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    engine_ids: Optional[list[int]] = None,
    model_name: str = "Model",
):
    """
    Plot actual vs predicted RUL over time for selected engines.
    """
    if RUL_COL not in df.columns:
        return

    if engine_ids is None:
        engine_ids = list(sorted(df[ID_COL].unique()))[:3]  # type: ignore[index]

    fig, axes = plt.subplots(1, len(engine_ids), figsize=(6 * len(engine_ids), 5))
    if len(engine_ids) == 1:
        axes = [axes]

    fig.suptitle(f"RUL Prediction Timeline — {model_name}",
                 fontsize=16, fontweight="bold")

    df_plot = df.copy()
    df_plot["_pred_rul"] = y_pred

    for ax, eid in zip(axes, engine_ids):
        engine = df_plot[df_plot[ID_COL] == eid].sort_values(CYCLE_COL)

        ax.plot(engine[CYCLE_COL], engine[RUL_COL],
                label="Actual RUL", color="#3498db", linewidth=2)
        ax.plot(engine[CYCLE_COL], engine["_pred_rul"],
                label="Predicted RUL", color="#e74c3c", linewidth=2, linestyle="--")
        ax.axhline(CRITICAL_RUL_THRESHOLD, color="orange", linestyle=":",
                   linewidth=1.5, label=f"Critical ({CRITICAL_RUL_THRESHOLD})")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("RUL")
        ax.set_title(f"Engine {eid}", fontsize=12)
        ax.legend(fontsize=8)

    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    _save_plot(fig, f"08_prediction_timeline_{safe_name}")


# ═══════════════════════════════════════════════════════════════
#  9. RUL across Engines (Last Cycle)
# ═══════════════════════════════════════════════════════════════

def plot_engine_rul_comparison(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str = "Model",
):
    """
    Bar chart comparing actual vs predicted RUL for the last cycle
    of each engine (useful for test set evaluation).
    """
    if RUL_COL not in df.columns:
        return

    df_plot = df.copy()
    df_plot["_pred_rul"] = y_pred

    # Get last cycle per engine
    last_cycles = df_plot.loc[df_plot.groupby(ID_COL)[CYCLE_COL].idxmax()]
    last_cycles = last_cycles.sort_values(ID_COL).head(20)  # Limit to 20 engines

    fig, ax = plt.subplots(figsize=FIGSIZE_LARGE)

    x = np.arange(len(last_cycles))
    width = 0.35

    ax.bar(x - width / 2, last_cycles[RUL_COL], width,
           label="Actual RUL", color="#3498db", edgecolor="white")
    ax.bar(x + width / 2, last_cycles["_pred_rul"], width,
           label="Predicted RUL", color="#e74c3c", edgecolor="white")

    ax.set_xlabel("Engine ID", fontsize=12)
    ax.set_ylabel("RUL (Cycles)", fontsize=12)
    ax.set_title(f"Actual vs Predicted RUL per Engine — {model_name}",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(last_cycles[ID_COL].astype(int), fontsize=8)
    ax.legend()

    fig.tight_layout()
    safe_name = model_name.lower().replace(" ", "_")
    _save_plot(fig, f"09_engine_rul_comparison_{safe_name}")


# ═══════════════════════════════════════════════════════════════
#  10. Generate All Visualizations
# ═══════════════════════════════════════════════════════════════

def generate_all_plots(
    data: dict,
    training_results: dict,
    evaluation_results: dict,
):
    """
    Generate the complete set of diagnostic visualizations.

    Args:
        data:               Preprocessed data dictionary.
        training_results:   Results from train_all_models().
        evaluation_results: Results from evaluate_all_models().
    """
    logger.info("\n" + "=" * 70)
    logger.info("  VISUALIZATION PIPELINE")
    logger.info("=" * 70)

    train_df = data.get("train_df")
    val_df = data.get("val_df")
    y_val = training_results.get("y_val")
    evaluations = evaluation_results.get("evaluations", {})
    best_name = evaluation_results.get("best_model_name")

    # 1. Sensor degradation
    logger.info("\n  [1/7] Sensor degradation profiles...")
    if train_df is not None:
        plot_sensor_degradation(train_df)

    # 2. RUL distribution
    logger.info("  [2/7] RUL distribution...")
    if train_df is not None and RUL_COL in train_df.columns:
        plot_rul_distribution(train_df, "Training")

    # 3. Correlation heatmap
    logger.info("  [3/7] Correlation heatmap...")
    if train_df is not None:
        plot_correlation_heatmap(train_df)

    # 4-6. Per-model plots
    for model_name, ev in evaluations.items():
        logger.info(f"  [4-6/7] Plots for {model_name}...")
        y_pred = ev["y_pred"]

        plot_actual_vs_predicted(y_val, y_pred, model_name)
        plot_residuals(y_val, y_pred, model_name)

        if "feature_importance" in ev and not ev["feature_importance"].empty:
            plot_feature_importance(ev["feature_importance"], model_name)

    # 7. Model comparison
    logger.info("  [7/7] Model comparison chart...")
    comparison_df = evaluation_results.get("comparison_df")
    if comparison_df is not None:
        plot_model_comparison(comparison_df)

    # Prediction timeline for best model
    if best_name and val_df is not None and best_name in evaluations:
        logger.info(f"  [Bonus] Prediction timeline for {best_name}...")
        plot_prediction_timeline(
            val_df,
            evaluations[best_name]["y_pred"],
            model_name=best_name,
        )
        plot_engine_rul_comparison(
            val_df,
            evaluations[best_name]["y_pred"],
            model_name=best_name,
        )

    logger.info(f"\n  ✅ All plots saved to: {PLOTS_DIR}/")
    logger.info(f"{'=' * 70}\n")


# ═══════════════════════════════════════════════════════════════
#  CLI Entry Point
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    """
    Run visualization standalone:
        python -m src.visualization
    """
    from src.data_ingestion import ingest_data  # type: ignore[import-not-found]
    from src.data_preprocessing import preprocess_data  # type: ignore[import-not-found]
    from src.feature_engineering import engineer_features  # type: ignore[import-not-found]
    from src.model_training import train_all_models  # type: ignore[import-not-found]
    from src.model_evaluation import evaluate_all_models  # type: ignore[import-not-found]

    data = ingest_data(save_processed=False)
    data = preprocess_data(data, save_processed=False)
    data = engineer_features(data, save_processed=False)
    training_results = train_all_models(data, save_models=False)
    eval_results = evaluate_all_models(training_results, save_reports=False)
    generate_all_plots(data, training_results, eval_results)
