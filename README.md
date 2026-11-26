# 🫀 Dual-Track Cardiovascular Disease Diagnosis & PTB-XL 12-Lead ECG XAI System

An end-to-end, zero-data-leakage Machine Learning system combining:
1. **Track 1 — Clinical Coronary Artery Disease (CAD) Screening & 5-Grade Severity (`0..4`):**
   - Binary Screening (`0`: *"Không ghi nhận dấu hiệu hẹp động mạch vành đáng kể (<50%)"*, `1`: *"Nguy cơ Bệnh Động Mạch Vành (CAD — Nghi ngờ hẹp mạch vành >50%)"*) with tuned clinical decision threshold ($t^* = 0.41$, Test Recall $= 0.9474 \ge 0.90$).
   - 5-Grade Coronary Severity (`Độ 0` through `Độ 4`) with $5 \times 5$ Confusion Matrix, Micro-F1, and Macro-F1.
   - Rule-assisted **Vietnamese Clinical Narrative Generator** (`src/clinical_reporting.py`) combining hemodynamic/ECG inputs (`cp`, `exang`, `oldpeak`, `slope`, `ca`, `thal`, `trestbps`, `chol`) and local SHAP waterfall values into structured clinical findings, recommendations, and medical disclaimer.
2. **Track 2 — PTB-XL 100Hz 12-Lead ECG 5-Disease Diagnosis (`NORM`, `MI`, `STTC`, `CD`, `HYP`):**
   - Real PhysioNet PTB-XL 100Hz 12-lead ECG waveforms (`data/raw/ptbxl/`, `21,799` raw records audited, `16,307` single-superclass records mapped, `194` time-domain, morphological, and FFT spectral band power features extracted across all 12 leads and cached in `data/processed/ptbxl_features.parquet`).
   - Strict patient-disjoint splitting via `strat_fold`: **Folds 1–8 = Train**, **Fold 9 = Validation**, **Fold 10 = Test** (0 patient overlap across splits).
   - High-dimensional reduction (`PCA` with $K_{95}=58, K_{99}=99$, `TruncatedSVD`, and `4D Supervised LDA`) and 8-model multi-class benchmark (`SoftmaxRegressionScratch`, `LogisticRegression`, `k-NN`, `GaussianNB`, `SVM_RBF_Calibrated`, `MLP_128x64`, `LightGBM`, `XGBoost`).

---

## 🏗️ Repository Architecture

```text
heart-disease-diagnosis/
├── PROJECT_PLAN.md                 # Engineering Specification
├── README.md                       # Complete System Documentation
├── requirements.txt                # Pinned Python dependencies (incl. wfdb, pyarrow, nbclient)
├── pytest.ini                      # Pytest configuration
├── docker-compose.yml              # Container orchestration (FastAPI + Streamlit)
├── data/
│   ├── raw/                        # uci_heart.csv, kaggle_cardio.csv, ptbxl/ (metadata + 100Hz records100/)
│   └── processed/                  # Stratified splits + ptbxl_features.parquet + audit JSON reports
├── notebooks/
│   ├── 01_eda_and_audit.ipynb      # 4-Criteria Data Audit & EDA (executed with outputs)
│   ├── 02_dim_reduction.ipynb      # PCA (Scree, K95, K99, 2D/3D), LDA, TruncatedSVD (executed)
│   ├── 03_scratch_verify.ipynb     # Pure NumPy vs Scikit-Learn verification (executed)
│   ├── 04_model_benchmark.ipynb    # UCI Binary & 5-Class Benchmark Matrix (executed)
│   ├── 05_xai_shap_report.ipynb    # Clinical Threshold Tuning, SHAP & Vietnamese CAD Report (executed)
│   └── 06_ptbxl_ecg_5disease.ipynb # PTB-XL 12-Lead ECG 5-Disease Benchmark & PCA/LDA (executed)
├── src/
│   ├── config.py                   # Paths, RANDOM_STATE=42, clinical bounds, PTB-XL superclass mappings
│   ├── clinical_reporting.py       # Track 1 Vietnamese CAD labels, severity grades, narrative & disclaimer
│   ├── data_loader.py              # UCI & Kaggle downloader, 4-criteria audit, StratifiedShuffleSplit
│   ├── preprocessing.py            # ClinicalOutlierHandler, FlexibleImputer, MedicalFeatureEngineer, TabularEncoderScaler
│   ├── dim_reduction.py            # PCA, SafeLDATransformer, TruncatedSVD & visualizations
│   ├── ptbxl_pipeline.py           # Track 2 PhysioNet PTB-XL downloader, 194-feature extractor, strat_fold splitter, PCA/SVD/LDA
│   ├── models/
│   │   ├── scratch_models.py       # LogisticRegressionScratch, SoftmaxRegressionScratch, PerceptronScratch, MLPScratch
│   │   ├── train_pipeline.py       # Track 1 Stratified 5-Fold GridSearchCV, Platt Scaling, SMOTE, MLflow
│   │   └── train_ptbxl.py          # Track 2 PTB-XL 5-Disease Multi-class Benchmark & SHAP
│   ├── evaluate.py                 # Binary & 5x5 Multiclass metrics, Calibration, Threshold Tuning
│   └── explain.py                  # SHAP Global Summary & Single-Patient Local Waterfall
├── api/
│   ├── main.py                     # FastAPI endpoints (/health, /predict/binary, /predict/multiclass, /explain, /predict/ecg)
│   ├── schemas.py                  # Strict Pydantic biological validators + CAD & ECG response schemas
│   └── Dockerfile                  # FastAPI container image
├── web/
│   ├── app.py                      # 3-Tab Streamlit UI (Tab 1: CAD + Report + SHAP, Tab 2: Model Arena, Tab 3: PTB-XL 12-Lead ECG)
│   └── Dockerfile                  # Streamlit container image
├── tests/
│   ├── test_preprocessing.py       # Anti-leakage, 0 NaN/Inf, feature engineering tests
│   ├── test_scratch_models.py      # Monotonic loss & accuracy parity (<= 3% diff) vs sklearn
│   ├── test_pipeline.py            # Probability bounds, Softmax sum=1.0, Recall >= 0.90, SHAP additivity
│   ├── test_api.py                 # HTTP 200 valid requests & HTTP 422 physiological violations
│   ├── test_clinical_reporting.py  # Track 1 Vietnamese CAD label mappings & clinical narrative tests
│   └── test_ptbxl.py               # Track 2 Fold 10 patient isolation, 0 NaN/Inf, 4D LDA, Softmax sum=1.0, /predict/ecg
└── artifacts/
    ├── best_pipeline.joblib        # Exported best binary CAD pipeline + tuned threshold t*
    ├── best_binary_pipeline.joblib # Full binary CAD pipeline bundle + SHAP background medoids
    ├── best_multi_pipeline.joblib  # Full 5-class CAD severity pipeline bundle
    ├── best_ptbxl_pipeline.joblib  # Full PTB-XL 5-disease 12-lead ECG pipeline + Fold 10 demo records
    ├── metrics_summary.json        # Complete Track 1 & Track 2 summary metrics
    └── ptbxl_metrics_summary.json  # Complete PTB-XL 5-disease benchmark matrix & per-class metrics
```

---

## 🚀 Quickstart & Execution Commands

### 1. Run Complete Automated Test Suite (`pytest`)
```bash
.venv/bin/pytest -v
```

### 2. Launch FastAPI REST Backend (`:8000`)
```bash
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```
- Interactive OpenAPI Docs: `http://localhost:8000/docs`
- Endpoints: `GET /health`, `POST /predict/binary`, `POST /predict/multiclass`, `POST /explain`, `POST /predict/ecg`

### 3. Launch 3-Tab Streamlit Clinical Web UI (`:8501`)
```bash
.venv/bin/streamlit run web/app.py --server.port 8501
```
- Web UI: `http://localhost:8501`

### 4. Launch Full Containerized Stack via Docker Compose
```bash
docker compose up --build
```
