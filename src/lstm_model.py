"""
=============================================================================
LSTM Deep Learning Model for RUL Prediction
=============================================================================
Implements a Long Short-Term Memory (LSTM) neural network for predicting
Remaining Useful Life (RUL) from sequential sensor data.

Why LSTM?
  - Captures long-range temporal dependencies in sensor degradation
  - Models non-linear degradation patterns that linear models miss
  - Proven in prognostics literature for RUL prediction (Zheng et al., 2017)

Architecture:
  Input (sequence_length × features) →
  LSTM(64) → Dropout(0.3) →
  LSTM(32) → Dropout(0.3) →
  Dense(16, relu) →
  Dense(1, linear)   → RUL prediction

Training:
  - Loss: Mean Squared Error
  - Optimizer: Adam (lr=0.001)
  - Early stopping on validation loss (patience=10)
  - Batch size: 64
=============================================================================
"""

import sys
import time
from pathlib import Path
from typing import Optional, Any

import numpy as np  # type: ignore[import-not-found]
import pandas as pd  # type: ignore[import-not-found]

# ── Ensure project root is on sys.path ────────────────────────
_project_root = Path(__file__).parent.parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import (  # type: ignore[import-not-found]
    MODELS_DIR,
    PLOTS_DIR,
    ID_COL,
    CYCLE_COL,
    RUL_COL,
    RANDOM_SEED,
)
from config.logging_config import logger  # type: ignore[import-not-found]


# ═══════════════════════════════════════════════════════════════
#  1. Sequence Window Creation
# ═══════════════════════════════════════════════════════════════

SEQUENCE_LENGTH = 30  # Number of past cycles to use as input

def create_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    sequence_length: int = SEQUENCE_LENGTH,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create sliding-window sequences for LSTM input.

    For each engine, create overlapping windows of `sequence_length`
    consecutive cycles. The target is the RUL at the last cycle of
    each window.

    Args:
        df:              DataFrame sorted by engine_id and cycle.
        feature_cols:    Feature columns to include in sequences.
        sequence_length: Number of timesteps per sequence.

    Returns:
        Tuple of (X_sequences, y_targets).
        X shape: (n_samples, sequence_length, n_features)
        y shape: (n_samples,)
    """
    X_list = []
    y_list = []

    for eid in df[ID_COL].unique():
        engine_df = df[df[ID_COL] == eid].sort_values(CYCLE_COL)
        features = engine_df[feature_cols].values
        targets = engine_df[RUL_COL].values

        if len(features) < sequence_length:
            # Pad short sequences with the first row
            pad_length = sequence_length - len(features)
            pad = np.tile(features[0], (pad_length, 1))
            features = np.vstack([pad, features])
            pad_t = np.full(pad_length, targets[0])
            targets = np.concatenate([pad_t, targets])

        for i in range(sequence_length, len(features) + 1):
            X_list.append(features[i - sequence_length:i])
            y_list.append(targets[i - 1])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    return X, y


# ═══════════════════════════════════════════════════════════════
#  2. Build LSTM Model
# ═══════════════════════════════════════════════════════════════

def build_lstm_model(
    n_features: int,
    sequence_length: int = SEQUENCE_LENGTH,
) -> Any:
    """
    Build a 2-layer LSTM model for RUL regression.

    Architecture:
      LSTM(64) → Dropout(0.3) → LSTM(32) → Dropout(0.3) →
      Dense(16, relu) → Dense(1, linear)

    Args:
        n_features:      Number of input features per timestep.
        sequence_length: Number of timesteps in each sequence.

    Returns:
        Compiled Keras Sequential model.
    """
    from tensorflow.keras.models import Sequential  # type: ignore[import-not-found]
    from tensorflow.keras.layers import LSTM, Dense, Dropout  # type: ignore[import-not-found]
    from tensorflow.keras.optimizers import Adam  # type: ignore[import-not-found]

    model = Sequential([
        LSTM(64,
             input_shape=(sequence_length, n_features),
             return_sequences=True,
             name="lstm_1"),
        Dropout(0.3, name="dropout_1"),
        LSTM(32,
             return_sequences=False,
             name="lstm_2"),
        Dropout(0.3, name="dropout_2"),
        Dense(16, activation="relu", name="dense_hidden"),
        Dense(1, activation="linear", name="output"),
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )

    return model


# ═══════════════════════════════════════════════════════════════
#  3. Train LSTM Model
# ═══════════════════════════════════════════════════════════════

def train_lstm(
    data: dict,
    epochs: int = 50,
    batch_size: int = 64,
    patience: int = 10,
) -> dict:
    """
    Train the LSTM model on sequential sensor data.

    Args:
        data:       Dictionary with train_df, val_df, feature_cols.
        epochs:     Maximum training epochs.
        batch_size: Training batch size.
        patience:   Early stopping patience.

    Returns:
        Dictionary with trained model, history, predictions, and metrics.
    """
    from tensorflow.keras.callbacks import EarlyStopping  # type: ignore[import-not-found]
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score  # type: ignore[import-not-found]

    import tensorflow as tf  # type: ignore[import-not-found]
    tf.random.set_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    logger.info("\n" + "=" * 70)
    logger.info("  🧠 LSTM DEEP LEARNING MODEL")
    logger.info("=" * 70)

    feature_cols = data["feature_cols"]

    # Create sequences
    logger.info(f"  Creating sequences (window={SEQUENCE_LENGTH})...")
    X_train, y_train = create_sequences(data["train_df"], feature_cols)
    X_val, y_val = create_sequences(data["val_df"], feature_cols)

    logger.info(f"    Train sequences: {X_train.shape}")
    logger.info(f"    Val sequences:   {X_val.shape}")
    logger.info(f"    Features/step:   {X_train.shape[2]}")

    # Build model
    model = build_lstm_model(
        n_features=X_train.shape[2],
        sequence_length=X_train.shape[1],
    )

    model.summary(print_fn=lambda x: logger.info(f"    {x}"))

    # Callbacks
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=1,
    )

    # Train
    logger.info(f"\n  Training LSTM ({epochs} epochs, batch={batch_size})...")
    start_time = time.time()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1,
    )

    train_time = time.time() - start_time
    logger.info(f"  Training time: {train_time:.1f}s")

    # Predict
    y_train_pred = model.predict(X_train, verbose=0).flatten()
    y_val_pred = model.predict(X_val, verbose=0).flatten()

    # Metrics
    train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
    val_rmse = float(np.sqrt(mean_squared_error(y_val, y_val_pred)))
    train_mae = float(mean_absolute_error(y_train, y_train_pred))
    val_mae = float(mean_absolute_error(y_val, y_val_pred))
    train_r2 = float(r2_score(y_train, y_train_pred))
    val_r2 = float(r2_score(y_val, y_val_pred))

    logger.info(f"\n  ─── LSTM Results ───")
    logger.info(f"    Train RMSE : {train_rmse:.2f}")
    logger.info(f"    Val RMSE   : {val_rmse:.2f}")
    logger.info(f"    Train MAE  : {train_mae:.2f}")
    logger.info(f"    Val MAE    : {val_mae:.2f}")
    logger.info(f"    Train R²   : {train_r2:.4f}")
    logger.info(f"    Val R²     : {val_r2:.4f}")

    # Save model
    model_path = MODELS_DIR / "lstm_model.keras"
    model.save(model_path)
    logger.info(f"  💾 LSTM model saved: {model_path.name}")

    # Plot training curves
    _plot_training_curves(history)

    return {
        "model": model,
        "history": history.history,
        "y_train": y_train,
        "y_val": y_val,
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
#  4. Plot Training Curves
# ═══════════════════════════════════════════════════════════════

def _plot_training_curves(history) -> None:
    """Plot LSTM training loss and MAE curves."""
    import matplotlib  # type: ignore[import-not-found]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-not-found]

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    h = history.history

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("LSTM Training Curves", fontsize=16, fontweight="bold")

    # Loss curve
    axes[0].plot(h["loss"], label="Train Loss", linewidth=2, color="#3498db")
    axes[0].plot(h["val_loss"], label="Val Loss", linewidth=2, color="#e74c3c")
    axes[0].set_xlabel("Epoch", fontsize=12)
    axes[0].set_ylabel("MSE Loss", fontsize=12)
    axes[0].set_title("Loss Over Epochs", fontsize=13)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    # MAE curve
    axes[1].plot(h["mae"], label="Train MAE", linewidth=2, color="#2ecc71")
    axes[1].plot(h["val_mae"], label="Val MAE", linewidth=2, color="#f39c12")
    axes[1].set_xlabel("Epoch", fontsize=12)
    axes[1].set_ylabel("MAE", fontsize=12)
    axes[1].set_title("MAE Over Epochs", fontsize=13)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = PLOTS_DIR / "10_lstm_training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"  📈 Saved plot: {path.name}")
