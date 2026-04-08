# 🏗️ Predictive Maintenance: End-to-End Hybrid Visual Architecture

This document provides a detailed visual representation of the entire Predictive Maintenance (PdM) ecosystem. We have updated our original ML pipeline to a **Hybrid AI Architecture** (integrating Deep Learning, classic ML, and Anomaly Detection) to provide robust, explainable, and multi-faceted predictions.

## 1. High-Level Enterprise Architecture (Updated with Add-ons)

This diagram shows the interconnected layers of the advanced hybrid system. Notice the **purple** nodes indicating our premium additions: Deep Learning (LSTM), Anomaly Detection, Hybrid Scoring, and SHAP Explainability.

```mermaid
graph TD
    classDef dataLayer fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef processLayer fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px;
    classDef mlLayer fill:#fff3e0,stroke:#e65100,stroke-width:2px;
    classDef serveLayer fill:#fce4ec,stroke:#880e4f,stroke-width:2px;
    classDef newLayer fill:#f3e5f5,stroke:#4a148c,stroke-width:2px,stroke-dasharray: 5 5;

    subgraph Data Sources [1. Data Layer]
        A[(NASA CMAPSS Data)]:::dataLayer
        B(Live Engine Telemetry):::dataLayer
    end

    subgraph Pipeline [2. Preprocessing & Feature Eng]
        C[Data Ingestion & Quality Auth]:::processLayer
        E[Feature Eng: Rolling, Lags, Differencing]:::processLayer
        SEQ[Sequence Windowing for DL]:::newLayer
    end

    subgraph AI [3. Hybrid ML & DL Engines]
        G[Tree Ensembles: RF & XGBoost]:::mlLayer
        LSTM[Deep Learning: LSTM Networks]:::newLayer
        AD[Anomaly Detection: Isolation Forest & Z-Score]:::newLayer
    end

    subgraph Analytics [4. Aggregation & Explainability]
        SHAP[SHAP Feature Impact Analysis]:::newLayer
        LT[Lead-Time & Early Warning Analysis]:::newLayer
        HS{Hybrid Health Score Engine}:::newLayer
    end

    subgraph Deployment [5. Serving & UI Layer]
        J[FastAPI REST Service]:::serveLayer
        L((Streamlit Interactive Dashboard)):::newLayer
    end

    A --> C
    B -.->|Future Stream| C
    C --> E
    E --> G
    E --> AD
    E --> SEQ
    SEQ --> LSTM
    
    G --> HS
    LSTM --> HS
    AD --> HS

    G --> SHAP
    LSTM --> SHAP

    HS --> LT

    HS --> J
    LT --> J
    SHAP --> J
    J --> L
```

---

## 2. Hybrid Health Score Engine (The Math Visualization)

To improve accuracy and limit false alarms, we don't rely on just one model. We use a **Hybrid Scoring** approach combining our three main intelligence engines.

```mermaid
flowchart LR
    classDef model fill:#fff3e0,stroke:#e65100;
    classDef new fill:#f3e5f5,stroke:#4a148c;

    M1[XGBoost Predicted RUL]:::model --> H(Weighted Aggregation)
    M2[LSTM Sequence RUL]:::new --> H
    M3[Isolation Forest Anomaly Density]:::new --> H

    H --> S{Overall Hybrid Crisis Score}
    S --> A[🟢 HEALTHY]
    S --> B[🟡 WARNING]
    S --> C[🔴 CRITICAL]
```

---

## 3. Explainable AI (XAI) CI/CD Deployment Workflow

This illustrates how the Streamlit Dashboard requests a prediction from the FastAPI service, and how the SHAP explainability provides trust to the maintenance worker.

```mermaid
sequenceDiagram
    participant Worker as Maintenance Worker
    participant UI as Streamlit Dashboard (NEW)
    participant API as FastAPI Gateway
    participant Cache as Feature/Sequence Store
    participant Hybrid as Hybrid Score Engine (NEW)
    participant Model as ML + LSTM + Isolation Forest
    participant SHAP as SHAP Explainer (NEW)

    Worker->>UI: Select Engine ID 125
    UI->>API: Request Health Status (Cycle 125)
    API->>Cache: Retrieve historical sequences
    Cache-->>API: Return prepared tensors
    API->>Model: Execute multi-model predictions
    Model-->>API: Return (XGB RUL, LSTM RUL, Anomaly Count)
    API->>Hybrid: Calculate Final Health Score
    Hybrid-->>API: Score: 0.82 (CRITICAL)
    API->>SHAP: Generate interpretability report
    SHAP-->>API: "Sensor 11 and Sensor 9 drove the prediction"
    
    API->>UI: Send: Score + RUL + SHAP Plot
    
    alt RUL < 30
        UI->>Worker: 🔴 ALERT: Critical Maintenance! (SHAP evidence shown)
    else RUL >= 30
        UI->>Worker: 🟢 Status Normal.
    end
```
