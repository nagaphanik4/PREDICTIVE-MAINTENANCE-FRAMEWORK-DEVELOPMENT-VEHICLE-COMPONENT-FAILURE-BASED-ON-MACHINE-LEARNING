"""
=============================================================================
Batch Prediction Generator
=============================================================================
Run this script to generate predictions for all test dataset engines.
It will output a CSV file containing Health Status, RUL, and Anomaly metrics.

Usage:
    python generate_predictions.py
=============================================================================
"""

import sys
import pandas as pd  # type: ignore[import-not-found]
from pathlib import Path
import joblib  # type: ignore[import-not-found]

# Ensure project root is on sys.path
_project_root = Path(__file__).parent.resolve()
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from config.settings import MODELS_DIR, PREDICTIONS_DIR  # type: ignore[import-not-found]
from config.logging_config import logger  # type: ignore[import-not-found]
from pipelines.inference_pipeline import run_batch_predictions  # type: ignore[import-not-found]

def main():
    logger.info("Starting Batch Prediction Generation...")
    
    # 1. Paths
    test_data_path = _project_root / "data" / "processed" / "test_engineered.csv"
    meta_path = MODELS_DIR / "random_forest_metadata.joblib"

    if not test_data_path.exists():
        logger.error(f"Test data not found at {test_data_path}. Run 'python main.py' first.")
        return
        
    if not meta_path.exists():
        logger.error(f"Model metadata not found at {meta_path}. Run 'python main.py' first.")
        return

    # 2. Load Data & Metadata
    logger.info("Loading test dataset...")
    df = pd.read_csv(test_data_path)
    df = df.dropna()

    meta = joblib.load(meta_path)
    feature_cols = meta.get("feature_columns", [])

    # 3. Generate Predictions
    logger.info("Running hybrid models across all engines...")
    results_df = run_batch_predictions(
        test_df=df,
        feature_cols=feature_cols,
        model_name="random_forest",
        save_results=True
    )

    logger.info(f"✅ Success! Generated {len(results_df)} predictions.")
    logger.info(f"📁 File saved to: {PREDICTIONS_DIR / 'batch_predictions.csv'}")

if __name__ == "__main__":
    main()
