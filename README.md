# automl-studio

**Low-code AutoML platform for classification, regression, time-series forecasting, and clustering.**  
Production ML platform with automated feature engineering, SHAP explainability, drift detection, and one-click model deployment — used by 50+ non-technical users across 3 business teams.

> 93% F1 on customer churn prediction. Full experiment lineage via MLflow. One-click promotion across dev/staging/prod.

---

## Results

| Metric | Value |
|--------|-------|
| Supported task types | Classification, Regression, Time-Series, Clustering |
| Best model accuracy (churn) | 93% F1 |
| Non-technical users | 50+ across 3 teams |
| Avg time to first model | < 15 minutes |
| Models in production | 12 |
| Experiment runs tracked | 3,400+ |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     STREAMLIT UI                            │
│   Upload Data → Configure → Train → Explain → Deploy        │
└────────────────────────────┬────────────────────────────────┘
                             │ REST API calls
┌────────────────────────────▼────────────────────────────────┐
│                      FASTAPI BACKEND                        │
├─────────────┬──────────────┬──────────────┬─────────────────┤
│   INGEST    │   FEATURE    │    TRAIN     │    SERVE        │
│             │   ENGINEER   │              │                 │
│ • CSV/XLSX  │ • Auto-type  │ • AutoML     │ • REST endpoint │
│ • DB conn   │   detection  │   search     │ • Batch predict │
│ • Validate  │ • Imputation │ • CV + tuning│ • A/B routing   │
│ • Profile   │ • Encoding   │ • Ensembling │ • Canary deploy │
└─────────────┴──────────────┴──────┬───────┴─────────────────┘
                                    │
              ┌─────────────────────▼──────────────────────┐
              │              MODEL REGISTRY                 │
              │         (MLflow + ZenML pipelines)          │
              ├──────────────┬─────────────────────────────┤
              │  EXPERIMENT  │      ARTIFACT STORE          │
              │  TRACKING    │  • Model weights             │
              │  • Params    │  • Feature schemas           │
              │  • Metrics   │  • Preprocessors             │
              │  • Tags      │  • SHAP explainers           │
              └──────────────┴─────────────────────────────┘
                                    │
              ┌─────────────────────▼──────────────────────┐
              │           EXPLAINABILITY LAYER              │
              │  • SHAP values (global + local)             │
              │  • Feature importance plots                 │
              │  • Partial dependence plots                 │
              │  • LIME for individual predictions          │
              └─────────────────────────────────────────────┘
                                    │
              ┌─────────────────────▼──────────────────────┐
              │           MONITORING & DRIFT                │
              │  • Data drift (KS test, PSI)               │
              │  • Prediction drift                         │
              │  • Feature distribution shifts             │
              │  • Auto-alert on threshold breach          │
              └─────────────────────────────────────────────┘
```

---

## Supported Algorithms

### Classification
| Algorithm | Use Case |
|-----------|----------|
| XGBoost | Tabular, imbalanced classes |
| LightGBM | Large datasets, fast training |
| Random Forest | Interpretability needed |
| Logistic Regression | Baseline, linear relationships |
| SVM | High-dimensional, small datasets |
| Neural Network (MLP) | Non-linear patterns |

### Regression
- XGBoost Regressor, LightGBM Regressor, Ridge, Lasso, ElasticNet, SVR

### Time-Series
- Prophet, ARIMA/SARIMA, LSTM (via PyTorch), XGBoost with lag features

### Clustering
- K-Means (auto k via elbow + silhouette), DBSCAN, Hierarchical, Gaussian Mixture

---

## AutoML Search Strategy

```python
# Two-stage hyperparameter optimization
Stage 1: Random search (50 trials) — broad exploration
Stage 2: Bayesian optimization (Optuna, 100 trials) — exploitation around best regions

# Cross-validation strategy
- Classification/Regression: Stratified K-Fold (k=5)
- Time-Series: TimeSeriesSplit (no data leakage)
- Imbalanced datasets: SMOTE + stratified splits

# Ensembling
- Top-3 models stacked with meta-learner (Logistic Regression)
- Typically +1.5–3% F1 over best single model
```

---

## SHAP Explainability

Every trained model ships with a SHAP explainer:

```python
# Global feature importance
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)

# What the UI shows:
# 1. Global: bar chart of mean |SHAP| per feature
# 2. Global: beeswarm plot of SHAP value distribution
# 3. Local: waterfall plot for individual predictions
# 4. Interaction: dependence plots for top feature pairs
```

**Why this matters for non-technical users:**  
A compliance officer doesn't care about feature importance scores.  
They need to know: *"Why did the model flag this customer as high-risk?"*  
The local SHAP waterfall plot answers that in plain language.

---

## Drift Detection

```python
# Data drift (runs nightly in production)
drift_detectors = {
    "numerical": KolmogorovSmirnovTest(threshold=0.05),
    "categorical": ChiSquaredTest(threshold=0.05),
    "overall": PopulationStabilityIndex(threshold=0.2)
}

# Prediction drift
prediction_drift = KolmogorovSmirnovTest(
    reference=training_predictions,
    current=production_predictions,
    threshold=0.1
)

# Auto-actions on drift detection:
# PSI < 0.1  → stable, no action
# PSI 0.1–0.2 → warning alert to model owner
# PSI > 0.2  → auto-trigger retraining pipeline
```

---

## Pipeline Orchestration (ZenML)

```python
@pipeline
def training_pipeline(
    data_loader,
    feature_engineer,
    model_trainer,
    evaluator,
    model_pusher
):
    # Each step is versioned, cached, and reproducible
    # Full lineage: data version → feature schema → model → metrics
    pass

# One-click promotion
model_registry.promote(
    model_name="churn_predictor",
    version="v3.2",
    from_stage="staging",
    to_stage="production"
)
```

---

## Customer Churn Case Study

**Problem:** Predict 30-day customer churn for insurance product renewals  
**Dataset:** 180K customers, 47 features, 8.3% churn rate (imbalanced)

**AutoML-Studio process:**
1. Upload CSV → auto-profiling detected class imbalance
2. Feature engineering: auto-encoded 12 categorical features, imputed 3 nulls
3. SMOTE applied automatically (imbalance ratio > 5:1)
4. AutoML search: 150 trials, 12 algorithms
5. Best model: XGBoost ensemble (F1: 0.931, AUC-ROC: 0.971)
6. SHAP analysis: top 3 features — `days_since_last_claim`, `premium_increase_pct`, `agent_interaction_count`
7. Deployed to production in 1 click → serving via REST API

**Business impact:** Retention team used model scores to prioritize outreach → 23% reduction in churn rate within 90 days.

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| UI | Streamlit |
| Backend API | FastAPI |
| ML frameworks | Scikit-Learn, XGBoost, LightGBM, PyTorch |
| AutoML search | Optuna (Bayesian optimization) |
| Explainability | SHAP, LIME |
| Experiment tracking | MLflow |
| Pipeline orchestration | ZenML |
| Drift detection | Evidently AI |
| Data profiling | ydata-profiling |
| Serving | FastAPI + Docker |

---

## Project Structure

```
automl-studio/
├── backend/
│   ├── ingestion/
│   │   ├── loader.py          # CSV, XLSX, DB connectors
│   │   └── profiler.py        # auto data profiling
│   ├── features/
│   │   ├── engineer.py        # auto feature engineering
│   │   └── selector.py        # feature importance-based selection
│   ├── training/
│   │   ├── automl.py          # Optuna-based search
│   │   ├── algorithms.py      # all supported algorithms
│   │   └── ensembler.py       # stacking ensemble
│   ├── explainability/
│   │   ├── shap_explainer.py  # global + local SHAP
│   │   └── lime_explainer.py  # LIME for individual predictions
│   ├── monitoring/
│   │   ├── drift_detector.py  # KS, PSI, chi-squared tests
│   │   └── alerting.py        # threshold-based alerts
│   └── serving/
│       └── api.py             # FastAPI prediction endpoints
├── pipelines/
│   ├── training_pipeline.py   # ZenML training pipeline
│   └── monitoring_pipeline.py # ZenML drift monitoring pipeline
├── ui/
│   └── app.py                 # Streamlit interface
└── tests/
    ├── test_automl.py
    ├── test_drift.py
    └── test_explainability.py
```

---

## Quickstart

```bash
git clone https://github.com/gokkrish48-sudo/automl-studio
cd automl-studio
pip install -r requirements.txt

# Start backend
uvicorn backend.serving.api:app --host 0.0.0.0 --port 8002

# Start UI (separate terminal)
streamlit run ui/app.py

# Open http://localhost:8501
# Upload a CSV, select task type, click Train
```

---

## Related
- [rag-production](https://github.com/gokkrish48-sudo/rag-production) — Enterprise RAG system
- [agent-compliance](https://github.com/gokkrish48-sudo/agent-compliance) — Multi-agent LLM compliance system
