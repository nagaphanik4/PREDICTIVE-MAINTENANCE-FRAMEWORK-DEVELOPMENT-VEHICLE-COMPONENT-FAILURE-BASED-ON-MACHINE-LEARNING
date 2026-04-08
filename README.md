# 🔧 Predictive Maintenance System — Turbofan Engine RUL Prediction

A **production-grade Machine Learning pipeline** that predicts the **Remaining Useful Life (RUL)** of turbofan jet engines using sensor telemetry data from the NASA CMAPSS dataset.

> Think of it like a "check engine light" that doesn't just say *something is wrong* — it tells you **exactly how many operational cycles** you have left before failure.

---

## 🎯 What This System Does

| Capability | Description |
|---|---|
| **Data Ingestion** | Loads 26-column run-to-failure sensor data from NASA CMAPSS files |
| **Data Validation** | 8-check quality suite (schema, missing values, duplicates, ranges, etc.) |
| **Feature Engineering** | Rolling stats, lag features, health index, rate of change |
| **Model Training** | Random Forest, Gradient Boosting, XGBoost comparison |
| **Model Evaluation** | RMSE, MAE, R², MAPE, Precision/Recall/F1 for critical detection |
| **Visualization** | 9 diagnostic plots (sensor profiles, residuals, feature importance, etc.) |
| **REST API** | FastAPI service with single & batch prediction endpoints |
| **Monitoring** | Data drift detection (PSI) and model performance tracking |

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
```bash
python download_dataset.py
```

### 3. Run the Full Pipeline
```bash
python main.py
```

This single command will:
- Load & validate the CMAPSS dataset
- Preprocess and engineer features
- Train 3 ML models (RF, GBM, XGBoost)
- Evaluate, compare, and register the best model
- Generate all visualization plots
- Run unit tests

### 4. Start the API Server (Optional)
```bash
python main.py --api
```
Or standalone:
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Then visit: **http://localhost:8000/docs** for Swagger UI.

---

## 📁 Project Structure

```
ML/
├── config/                    # Configuration files
│   ├── settings.py            # Global settings & hyperparameters
│   └── logging_config.py      # Logging configuration
├── data/                      # Data storage
│   ├── raw/                   # Original CMAPSS data files
│   ├── processed/             # Cleaned & engineered features
│   └── predictions/           # Model predictions output
├── src/                       # Core source modules
│   ├── data_ingestion.py      # Data loading from raw files
│   ├── data_validation.py     # Schema validation & quality checks
│   ├── data_preprocessing.py  # Cleaning, normalization, splitting
│   ├── feature_engineering.py # Rolling stats, lag features, health index
│   ├── rul_calculator.py      # RUL label generation
│   ├── model_training.py      # Training pipeline (RF, GBM, XGBoost)
│   ├── model_evaluation.py    # Metrics, comparison, model registry
│   ├── visualization.py       # All plotting functions
│   └── utils.py               # Utility functions
├── models/                    # Serialized trained models
│   └── registry/              # Model versioning metadata
├── pipelines/                 # Pipeline orchestration
│   ├── training_pipeline.py   # Full training workflow
│   └── inference_pipeline.py  # Prediction workflow
├── api/                       # FastAPI inference service
│   ├── main.py                # API application
│   ├── schemas.py             # Pydantic request/response models
│   └── endpoints.py           # API route handlers
├── monitoring/                # Monitoring & drift detection
│   ├── data_drift.py          # PSI-based data drift detection
│   └── model_monitor.py       # Performance tracking & alerting
├── tests/                     # Unit & integration tests
│   ├── test_data_pipeline.py  # Data ingestion & validation tests
│   ├── test_features.py       # Feature engineering tests
│   └── test_model.py          # Model training & evaluation tests
├── plots/                     # Generated visualization plots
├── logs/                      # Application logs
├── main.py                    # 🚀 Single entry point
├── download_dataset.py        # Dataset downloader
└── requirements.txt           # Python dependencies
```

---

## 📊 Dataset: NASA CMAPSS

| Property | Details |
|---|---|
| **Source** | NASA Ames Prognostics Center of Excellence |
| **Dataset** | C-MAPSS Turbofan Engine Degradation Simulation |
| **Subset Used** | FD001 (1 operating condition, 1 fault mode) |
| **Training** | 100 engines, run-to-failure trajectories |
| **Test** | 100 engines, truncated trajectories |
| **Columns** | 26 (engine_id, cycle, 3 settings, 21 sensors) |

---

## 🧪 Models & Results

Three ensemble models are trained and compared:

| Model | Description |
|---|---|
| **Random Forest** | Bagging ensemble of decision trees |
| **Gradient Boosting** | Sequential boosting (scikit-learn) |
| **XGBoost** | Optimized gradient boosting with L1/L2 regularization |

Evaluation metrics include:
- **RMSE** — Root Mean Squared Error (primary)
- **MAE** — Mean Absolute Error
- **R²** — Variance explained
- **F1** — For critical engine detection (RUL < 30)

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Welcome message |
| `GET` | `/health` | Health check & model status |
| `GET` | `/model/info` | Loaded model information |
| `POST` | `/predict` | Single engine RUL prediction |
| `POST` | `/predict/batch` | Batch prediction (up to 1000) |

### Example Request
```json
POST /predict
{
  "engine_id": 1,
  "cycle": 125,
  "sensor_2": 641.82,
  "sensor_3": 1589.70,
  "sensor_4": 1400.60,
  "sensor_7": 554.36,
  "sensor_8": 2388.06,
  "sensor_9": 9046.19,
  "sensor_11": 47.47,
  "sensor_12": 521.66,
  "sensor_13": 2388.02,
  "sensor_14": 8138.62,
  "sensor_15": 8.42,
  "sensor_17": 392.0,
  "sensor_20": 39.06,
  "sensor_21": 23.42
}
```

### Example Response
```json
{
  "engine_id": 1,
  "cycle": 125,
  "predicted_rul": 32.45,
  "health_status": "WARNING",
  "confidence_note": "🟡 Schedule maintenance soon."
}
```

---

## 📈 Visualizations Generated

| # | Plot | Description |
|---|---|---|
| 1 | Sensor Degradation Profiles | Raw sensor trends showing degradation |
| 2 | RUL Distribution | Histogram + KDE of target variable |
| 3 | Correlation Heatmap | Sensor-to-sensor correlations |
| 4 | Actual vs Predicted | 45° scatter with ±10 band |
| 5 | Residual Analysis | Residual distribution & patterns |
| 6 | Feature Importance | Top 20 features (horizontal bar) |
| 7 | Model Comparison | RMSE & R² bar charts |
| 8 | Prediction Timeline | RUL over cycles (sample engines) |
| 9 | Engine RUL Comparison | Actual vs predicted per engine |

---

## 🛠️ Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.10+ |
| Data Processing | pandas, numpy |
| ML Frameworks | scikit-learn, XGBoost |
| Visualization | matplotlib, seaborn |
| API Framework | FastAPI + Uvicorn |
| Model Serialization | joblib |
| Data Validation | Pydantic |
| Testing | pytest |

---

## 📝 Command Reference

```bash
# Full pipeline (data → train → evaluate → plots → tests)
python main.py

# Skip plots for faster execution
python main.py --skip-plots

# Skip tests
python main.py --skip-tests

# Run pipeline and start API server
python main.py --api

# Run only tests
pytest tests/ -v

# Run only API server
uvicorn api.main:app --reload

# Download dataset only
python download_dataset.py
```

---

## 📚 References

1. A. Saxena, K. Goebel, D. Simon, and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, PHM08, Denver CO, 2008.
2. NASA Ames Prognostics Center of Excellence (PCoE) — CMAPSS Dataset.
