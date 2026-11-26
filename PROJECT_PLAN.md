# PROJECT_PLAN.md — Hệ Thống Chẩn Đoán Bệnh Tim Mạch (Agent Execution Spec)

> **Target Reader:** AI Coding Agent / ML Engineer  
> **Project Name:** `heart-disease-diagnosis`  
> **Execution Mode:** Phased, Test-Driven, Anti-Leakage ML Pipeline  
> **Global Constants:** `RANDOM_STATE = 42`, `CV_FOLDS = 5`, `TARGET_RECALL_MIN = 0.90`

---

## 1. MISSION & SYSTEM CONSTRAINTS (RÀNG BUỘC CỨNG)

### 1.1. Mục tiêu cốt lõi
Xây dựng hệ thống Học máy chẩn đoán bệnh tim mạch khép kín (End-to-End), kết hợp chặt chẽ kiến thức nền tảng (tự cài đặt toán học + thuật toán cổ điển) và tiêu chuẩn triển khai thực tế, giải quyết đồng thời 2 bài toán:
1. **Task A — Binary Classification (Sàng lọc nhị phân):** Dự đoán nhãn `0` (Không bệnh) hoặc `1` (Có bệnh) kèm xác suất nguy cơ hiệu chỉnh $p \in [0, 1]$.
2. **Task B — Multi-class Classification (Phân loại đa lớp):** Dự đoán 5 mức độ nghiêm trọng mạch vành `0, 1, 2, 3, 4` kèm phân phối xác suất $\sum_{c=0}^{4} p_c = 1$.

### 1.2. Quy tắc bất di bất dịch (HARD RULES FOR AGENT)
* **[RULE-01] ZERO DATA LEAKAGE:** Phải chia tập `Train / Val / Test` **trước khi** thực hiện bất kỳ thao tác thống kê nào. Mọi bộ biến đổi (`Imputer`, `OutlierClipper`, `Scaler`, `PCA`, `LDA`, `SVD`, `SMOTE`) **CHỈ** được `.fit()` trên tập `Train` (hoặc từng fold train trong CV), sau đó `.transform()` lên `Val` và `Test`.
* **[RULE-02] REPRODUCIBILITY:** Mọi hàm có tính ngẫu nhiên (`train_test_split`, `StratifiedKFold`, `SMOTE`, `SVC`, `MLPClassifier`, `XGBClassifier`, `numpy.random`) bắt buộc truyền `random_state=42`.
* **[RULE-03] CLINICAL PRIORITY:** Không chọn mô hình tốt nhất chỉ dựa trên `Accuracy`. Ưu tiên tối đa hóa **Recall (Độ nhạy)** (giảm thiểu Âm tính giả `FN` — bỏ sót người bệnh) kết hợp **PR-AUC / ROC-AUC / Macro-F1**.
* **[RULE-04] MATH VERIFICATION:** Các thuật toán tự cài đặt bằng NumPy (*from-scratch*) phải có bài test đối chiếu độ lệch hiệu năng so với `scikit-learn` dưới ngưỡng cho phép.
* **[RULE-05] STRICT VALIDATION:** API đầu vào bắt buộc kiểm tra miền giá trị sinh học hợp lệ bằng `Pydantic` (chặn dữ liệu phi lý như huyết áp âm, `ap_hi <= ap_lo`).

---

## 2. TECH STACK & PROFILES

### 2.1. Full Production Stack (22 công nghệ — 6 nhóm)
| Nhóm | Số lượng | Danh sách thư viện / công nghệ | Vai trò thực thi |
| :--- | :---: | :--- | :--- |
| **Core & Math** | 4 | `Python 3.11+`, `NumPy`, `Pandas`, `SciPy` | Xử lý bảng, đại số tuyến tính, tự cài đặt thuật toán. |
| **ML & DL** | 5 | `scikit-learn`, `imbalanced-learn`, `XGBoost`, `LightGBM`, `PyTorch` | Pipeline, giảm chiều, 6 nhóm mô hình, SMOTE, MLP sâu. |
| **Viz & XAI** | 4 | `Matplotlib`, `Seaborn`, `Plotly`, `SHAP` | EDA, PCA 3D, Decision Boundary, SHAP Global/Local. |
| **Ops & Test** | 2 | `MLflow`, `Pytest` | Tracking siêu tham số/metrics, Unit & API tests. |
| **Web & API** | 5 | `FastAPI`, `Uvicorn`, `Pydantic`, `Joblib`, `Streamlit` *(hoặc React+Tailwind)* | Serving REST API, validation, UI chẩn đoán. |
| **Deployment** | 2 | `Docker`, `Docker Compose` | Đóng gói và chạy toàn bộ hệ thống bằng 1 lệnh. |

### 2.2. MVP Academic Profile (8 công nghệ tinh gọn — tùy chọn)
Nếu chạy chế độ rút gọn đồ án môn học: `Python`, `NumPy`, `Pandas`, `scikit-learn`, `Matplotlib`, `Seaborn`, `SHAP`, `Streamlit`.

---

## 3. REPOSITORY ARCHITECTURE (CẤU TRÚC THƯ MỤC BẮT BUỘC)

Agent phải khởi tạo và tuân thủ đúng cấu trúc sau:

```text
heart-disease-diagnosis/
├── PROJECT_PLAN.md                 # File kế hoạch gốc này
├── requirements.txt                # Danh sách dependencies cố định version
├── docker-compose.yml              # Orchestrate backend + frontend
├── data/
│   ├── raw/                        # READ-ONLY: uci_heart.csv, kaggle_cardio.csv
│   └── processed/                  # Train/Val/Test splits đã lưu
├── notebooks/
│   ├── 01_eda_and_audit.ipynb      # Kiểm toán 4 tiêu chí + EDA
│   ├── 02_dim_reduction.ipynb      # PCA (Scree, 2D/3D), LDA, TruncatedSVD
│   ├── 03_scratch_verify.ipynb     # Kiểm chứng code tay vs sklearn
│   ├── 04_model_benchmark.ipynb    # Ma trận so sánh toàn bộ mô hình
│   └── 05_xai_shap_report.ipynb    # Phân tích SHAP Global & Local
├── src/
│   ├── config.py                   # Paths, RANDOM_STATE, clinical bounds, feature lists
│   ├── data_loader.py              # Load & audit 4 tiêu chí dữ liệu thô
│   ├── preprocessing.py            # Custom transformers: Outlier, Imputer, FeatureEng, Scaler
│   ├── dim_reduction.py            # PCA, LDA, TruncatedSVD wrappers + plotting
│   ├── models/
│   │   ├── scratch_models.py       # LogisticRegressionScratch, SoftmaxRegressionScratch, PerceptronScratch, MLPScratch
│   │   └── train_pipeline.py       # Sklearn Pipeline + GridSearchCV + Calibration + MLflow logging
│   ├── evaluate.py                 # Confusion Matrix, F1 (Micro/Macro), ROC/PR-AUC, Brier, Threshold Tuning
│   └── explain.py                  # SHAP Explainer wrapper (Global + Local Waterfall)
├── api/
│   ├── main.py                     # FastAPI app (/health, /predict/binary, /predict/multiclass, /explain)
│   ├── schemas.py                  # Pydantic schemas với clinical range validators
│   └── Dockerfile
├── web/
│   ├── app.py                      # Streamlit UI (Tab 1: Diagnosis + SHAP, Tab 2: Model Arena + PCA/LDA)
│   └── Dockerfile
├── tests/
│   ├── test_preprocessing.py       # Kiểm tra NaN/Inf, chống rò rỉ, đúng kích thước đầu ra
│   ├── test_scratch_models.py      # Kiểm tra hội tụ & khớp kết quả với sklearn
│   ├── test_pipeline.py            # Kiểm tra xác suất [0,1], tổng Softmax = 1.0
│   └── test_api.py                 # Kiểm tra HTTP 200 (hợp lệ) và 422 (chỉ số phi lý)
└── artifacts/
    ├── best_binary_pipeline.joblib # Full pipeline + optimal threshold
    ├── best_multi_pipeline.joblib  # Full pipeline cho bài toán 5 lớp
    └── metrics_summary.json        # Kết quả benchmark tổng hợp
```

---

## 4. DATA CONTRACTS & I/O SPECIFICATIONS

### 4.1. Bộ dữ liệu sử dụng
1. **Tier 1 — UCI Heart Disease (`data/raw/uci_heart.csv`):**
   * **Quy mô:** ~303 (Cleveland) đến ~920 mẫu (Combined).
   * **Input (13 cột):** `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`.
   * **Target:** `num` (`0..4` cho Multi-class; ánh xạ `num > 0 -> 1` cho Binary).
   * **Vai trò:** Chạy code tay NumPy, PCA/LDA/SVD, bài toán đa lớp (Softmax), và benchmark đầy đủ.
2. **Tier 2 — Kaggle Cardiovascular Disease (`data/raw/kaggle_cardio.csv`):**
   * **Quy mô:** 70,000 mẫu.
   * **Input (11 cột):** `age` (đổi từ ngày sang năm), `gender`, `height`, `weight`, `ap_hi`, `ap_lo`, `cholesterol`, `gluc`, `smoke`, `alco`, `active`.
   * **Target:** `cardio` (`0` / `1`).
   * **Vai trò:** Kiểm thử khả năng mở rộng, tốc độ Lazy Learning (k-NN) vs Eager Learning (SVM/MLP/Logistic), xử lý nhiễu lớn.
3. **Tier 3 (Optional) — PTB-XL ECG:** 21,799 bản ghi 12 chuyển đạo, 5 siêu lớp (`NORM`, `MI`, `STTC`, `CD`, `HYP`) để thử nghiệm nén chiều hàng trăm đặc trưng bằng `TruncatedSVD` / `PCA`.

### 4.2. Hợp đồng biến đổi Input / Output qua 3 tầng
| Tầng | Input Shape & Type | Output Shape & Type |
| :--- | :--- | :--- |
| **Layer 1: Preprocessing** | Raw Tabular DataFrame ($N \times 13$ hoặc $N \times 11$) | Clean Scaled Matrix $X \in \mathbb{R}^{N \times D}$ với $D \in [18, 25]$ (sau Feature Eng + One-Hot + Scaler). |
| **Layer 2: Dim Reduction** *(Optional branch)* | $X \in \mathbb{R}^{N \times D}$ | $Z \in \mathbb{R}^{N \times K}$ ($K < D$):<br>• **PCA:** $K$ nhỏ nhất sao cho $r_K \ge 0.95$ (và $0.99$).<br>• **LDA:** $K = 1$ (Binary) hoặc $K \le 4$ (5-class).<br>• **SVD:** $K$ cấu hình trên ma trận thưa. |
| **Layer 3: Model & API** | 1 hồ sơ bệnh nhân JSON (`11–13` trường thô) | • **Binary:** `{prediction: 0|1, probability: float[0,1], risk_level: "Low"|"Medium"|"High", threshold_used: float}`.<br>• **Multi-class:** `{prediction: 0..4, probabilities: float[5] (sum=1.0)}`.<br>• **Explain:** `{top_features: [{feature, value, shap_value}]}` (Top 5). |

---

## 5. PHASED EXECUTION PLAN (QUY TRÌNH THỰC THI TỪNG BƯỚC)

### PHASE 1: Data Audit & Anti-Leakage Splitting
**Files:** `src/config.py`, `src/data_loader.py`, `notebooks/01_eda_and_audit.ipynb`
1. Load dữ liệu từ `data/raw/` và chạy hàm `audit_dataset(df)` kiểm tra đủ **4 tiêu chí**:
   * **Integrity (Trung thực):** Ghi nhận số dòng vi phạm biên y khoa (VD: `ap_hi <= ap_lo`, `ap_hi < 50` hoặc `> 260`, `ap_lo < 30` hoặc `> 180`, `chol <= 0`, `trestbps <= 0`, `age <= 0`).
   * **Completeness (Đầy đủ):** Đếm số lượng và tỷ lệ `%` giá trị thiếu (`NaN`, `?`, chuỗi rỗng) trên từng cột.
   * **Homogeneity (Đồng nhất):** Chuẩn hóa đơn vị (VD: `age_years = age_days / 365.25` trên Kaggle Cardio; chuẩn hóa giới tính về `0/1`).
   * **Structures (Cấu trúc):** Tách rõ danh sách `NUMERICAL_COLS`, `CATEGORICAL_NOMINAL_COLS`, `CATEGORICAL_ORDINAL_COLS`.
2. Chia tập bằng `StratifiedShuffleSplit` (tỷ lệ `70% Train / 15% Val / 15% Test`, `random_state=42`) và lưu vào `data/processed/`.

### PHASE 2: Noise Removal, Cleaning & Feature Engineering
**Files:** `src/preprocessing.py`, `tests/test_preprocessing.py`
*Lưu ý: Mọi transformer kế thừa `BaseEstimator, TransformerMixin` của `scikit-learn` để gắn vào `Pipeline`.*
1. **Xử lý nhiễu & Ngoại lai (Cleaning — Bước 2A):**
   * Loại bỏ / cắt (clip) lỗi nhập liệu theo biên y khoa đã định nghĩa trong `config.py`.
   * Áp dụng kiểm tra IQR kết hợp ngưỡng lâm sàng (bảo toàn các ca bệnh nặng thực sự, chỉ loại lỗi đo/nhập).
   * Xử lý giá trị thiếu: Cài đặt tùy chọn so sánh 3 chiến lược: `median`, `class_mean`, và `KNNImputer(n_neighbors=5)`.
2. **Tạo đặc trưng & Biến đổi (Transforming — Bước 2B):**
   * **Feature Creation:**
     * `bmi = weight / ((height / 100) ** 2)` (nếu có chiều cao/cân nặng).
     * `pulse_pressure = ap_hi - ap_lo`.
     * `map_pressure = ap_lo + (pulse_pressure / 3.0)`.
   * **Discretization:** Tạo phiên bản rời rạc hóa (nhóm tuổi, phân độ huyết áp) phục vụ riêng cho `CategoricalNB`.
   * **Encoding:** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` cho các biến định danh (`cp`, `restecg`, `thal`, `slope`).
   * **Scaling:** `StandardScaler()` (mặc định bắt buộc cho PCA, k-NN, SVM, Logistic/Softmax, MLP) và hỗ trợ chuyển sang `MinMaxScaler()` để đối chứng với k-NN.

### PHASE 3: Dimensionality Reduction & Visualization
**Files:** `src/dim_reduction.py`, `notebooks/02_dim_reduction.ipynb`
1. **PCA (Unsupervised):**
   * Thực hiện trên dữ liệu đã chuẩn hóa `StandardScaler`.
   * Tính tỷ lệ phương sai tích lũy $r_K = \frac{\sum_{i=1}^{K} \lambda_i}{\sum_{i=1}^{D} \lambda_i}$.
   * Lưu biểu đồ Scree Plot, xuất giá trị $K_{95}$ ($r_K \ge 0.95$) và $K_{99}$ ($r_K \ge 0.99$).
   * Vẽ scatter plot 2D `(PC1, PC2)` và 3D `(PC1, PC2, PC3)` tô màu theo nhãn bệnh.
2. **LDA (Supervised):**
   * Tìm phép chiếu tối đa hóa $J(W) = \frac{\text{trace}(W^T S_B W)}{\text{trace}(W^T S_W W)}$ với $K \le C - 1$.
   * Binary ($C=2 \Rightarrow K=1$): Vẽ biểu đồ phân bố mật độ (KDE/Histogram) 2 lớp trên trục LD1.
   * Multi-class ($C=5 \Rightarrow K \in \{2, 3, 4\}$): Vẽ scatter 2D/3D so sánh trực quan khả năng tách lớp giữa **LDA** và **PCA**.
3. **Truncated SVD:**
   * Áp dụng `TruncatedSVD(n_components=k, random_state=42)` lên ma trận thưa sau One-Hot (hoặc dữ liệu ECG), tính sai số tái tạo (Frobenius norm giữa $A$ và `inverse_transform(Z)`).

### PHASE 4: From-Scratch NumPy Implementations (Core Academic Module)
**Files:** `src/models/scratch_models.py`, `notebooks/03_scratch_verify.ipynb`, `tests/test_scratch_models.py`
Agent phải tự cài đặt **chỉ dùng `NumPy`** 4 lớp sau theo chuẩn API `.fit(X, y)`, `.predict_proba(X)`, `.predict(X)`:
1. **`LogisticRegressionScratch`:**
   * Hàm Sigmoid $\sigma(s) = \frac{1}{1 + e^{-s}}$ (có `np.clip` chống tràn số).
   * Hàm mất mát Binary Cross-Entropy + điều chuẩn L2 ($\lambda$).
   * Cập nhật trọng số bằng Gradient Descent / Mini-batch SGD; lưu `loss_history_`.
2. **`SoftmaxRegressionScratch`:**
   * Bắt buộc dùng công thức `softmax_stable(Z)`: trừ `np.max(Z, axis=1, keepdims=True)` trước khi tính `np.exp`.
   * Mã hóa One-Hot cho nhãn đa lớp, tính Multi-class Cross-Entropy + L2, tối ưu bằng Mini-batch SGD; lưu `loss_history_`.
3. **`PerceptronScratch`:**
   * Cài đặt luật cập nhật $w \leftarrow w + \eta (y_i - o_i) x_i$ và luật Delta (Gradient Descent) cho trường hợp không khả tách tuyến tính.
4. **`MLPScratch` (1 tầng ẩn):**
   * Feedforward + Backpropagation dạng ma trận với hàm kích hoạt Sigmoid $f'(u) = o \odot (1 - o)$ và đạo hàm tầng ra/tầng ẩn.
* **Kiểm chứng:** Chạy trên `uci_heart.csv` và kiểm tra `abs(acc_scratch - acc_sklearn) <= 0.03`.

### PHASE 5: Modeling, Hyperparameter Tuning & Benchmark Matrix
**Files:** `src/models/train_pipeline.py`, `notebooks/04_model_benchmark.ipynb`
Huấn luyện và đánh giá bằng **Stratified 5-Fold Cross-Validation**, log toàn bộ thí nghiệm vào **MLflow**. Chạy trên **3 phiên bản đặc trưng**: `(1) Scaled Raw`, `(2) PCA (95%)`, `(3) LDA`.

| # | Mô hình | Không gian tìm kiếm siêu tham số (`GridSearchCV`) | Ghi chú kỹ thuật bắt buộc |
| :-: | :--- | :--- | :--- |
| 1 | **k-NN** | `n_neighbors`: `[3, 5, 7, 9, 11, 15, 21]`, `metric`: `['euclidean', 'manhattan']`, `weights`: `['uniform', 'distance']` | Chọn $k$ lẻ cho nhị phân; đo thời gian `predict_time_ms` để minh chứng *Lazy Learning*. |
| 2 | **Naïve Bayes** | `GaussianNB(var_smoothing=[1e-9, 1e-7, 1e-5])`; `CategoricalNB(alpha=[0.1, 0.5, 1.0, 2.0])` | Làm mượt Laplace/m-estimate chống xác suất 0; tính trong miền $\log$. |
| 3 | **Logistic / Softmax** | `C`: `[0.01, 0.1, 1, 10, 100]`, `penalty`: `['l1', 'l2']`, `class_weight`: `[None, 'balanced']` | Xuất hệ số $w_i$ & Odds Ratio $e^{w_i}$ để diễn giải y khoa. |
| 4 | **SVM** | `kernel`: `['linear', 'poly', 'rbf']`, `C`: `[0.1, 1, 10, 100]`, `degree`: `[2, 3]`, `gamma`: `['scale', 0.01, 0.1]` | Bọc bằng `CalibratedClassifierCV(method='sigmoid')` (Platt Scaling) để xuất xác suất chuẩn. |
| 5 | **MLP** | `hidden_layer_sizes`: `[(64,), (128, 64), (128, 64, 32)]`, `activation`: `['logistic', 'tanh', 'relu']`, `alpha`: `[1e-4, 1e-2]` | Bật `early_stopping=True`; so sánh optimizer `sgd` vs `adam`. |
| 6 | **SOTA (Mở rộng)** | `RandomForest`, `XGBoost`, `LightGBM` kết hợp `imblearn.pipeline.Pipeline` + `SMOTE(random_state=42)` | Chỉ áp dụng SMOTE bên trong tập Train của mỗi Fold. |

### PHASE 6: Clinical Evaluation, Threshold Tuning & XAI
**Files:** `src/evaluate.py`, `src/explain.py`, `notebooks/05_xai_shap_report.ipynb`
1. **Metrics chuẩn hóa:**
   * **Binary:** Confusion Matrix (`TP, FP, TN, FN`), `Accuracy`, `Precision`, `Recall`, `Specificity`, `F1`, `ROC-AUC`, `PR-AUC`, `Brier Score`, `Inference Latency (ms)`.
   * **Multi-class:** Confusion Matrix $5 \times 5$, `Accuracy`, `Precision/Recall/F1` theo cả **Micro-averaging** và **Macro-averaging**.
2. **Threshold Tuning (Chỉ dùng tập Validation):**
   * Quét ngưỡng $t \in [0.10, 0.90]$ bước nhảy `0.01`.
   * Chọn $t^*$ tối ưu đạt `Recall >= 0.90` đồng thời tối đa hóa `F1` / `Specificity`. Lưu $t^*$ đi kèm model vào `artifacts/best_binary_pipeline.joblib`.
3. **Explainable AI (`SHAP`):**
   * Dùng `TreeExplainer` (cho XGBoost/LightGBM/RF), `LinearExplainer` (cho Logistic), hoặc `KernelExplainer` (cho SVM/MLP/k-NN).
   * Xuất **SHAP Summary Plot** (Global) và hàm `explain_single_patient(patient_dict)` trả về Top 5 yếu tố đóng góp dương/âm (Local Waterfall).

### PHASE 7: Serving API, Web UI, Automated Tests & Docker
**Files:** `api/schemas.py`, `api/main.py`, `web/app.py`, `tests/*.py`, `docker-compose.yml`
1. **FastAPI Backend (`api/`):**
   * `GET /health`: Trả về `{"status": "ok", "models_loaded": true}`.
   * `POST /predict/binary`: Validate input bằng `Pydantic` (`Field(..., ge=..., le=...)` + `@model_validator` kiểm tra `ap_hi > ap_lo`), trả về dự đoán theo ngưỡng $t^*$.
   * `POST /predict/multiclass`: Trả về xác suất 5 lớp.
   * `POST /explain`: Trả về Top 5 SHAP values cho hồ sơ đầu vào.
2. **Streamlit Frontend (`web/app.py`):**
   * **Tab 1 — Chẩn đoán lâm sàng:** Form nhập liệu + 3 nút load hồ sơ mẫu (Thấp / Trung bình / Cao) + Gauge xác suất + Biểu đồ SHAP Waterfall.
   * **Tab 2 — Đấu trường mô hình (Model Arena):** So sánh trực tiếp dự đoán của k-NN, Naïve Bayes, Logistic, SVM, MLP trên cùng 1 bệnh nhân + Bảng Metrics + Biểu đồ PCA/LDA 3D tương tác (`Plotly`).
3. **Testing & Docker:**
   * Chạy `pytest -v` qua toàn bộ 4 file test.
   * Viết `Dockerfile` cho `api/` và `web/`, kết nối qua `docker-compose.yml` (chạy 1 lệnh `docker compose up --build`).

---

## 6. DEFINITION OF DONE (TIÊU CHÍ NGHIỆM THU CHO AGENT)

Agent chỉ được phép báo cáo hoàn thành dự án khi **TẤT CẢ** các điều kiện sau đều đạt `PASS`:

- [ ] **Pipeline Integrity:** `pytest tests/test_preprocessing.py` PASS (0 `NaN`, 0 `Inf`, không rò rỉ dữ liệu từ tập Test).
- [ ] **Math Verification:** `pytest tests/test_scratch_models.py` PASS (`loss_history_` giảm đơn điệu; chênh lệch độ chính xác giữa code tay và `sklearn` $\le 3\%$).
- [ ] **Model Benchmark:** File `artifacts/metrics_summary.json` chứa đủ kết quả so sánh của ít nhất 6 nhóm mô hình trên cả 3 phiên bản dữ liệu (`Raw Scaled`, `PCA`, `LDA`).
- [ ] **Clinical Threshold:** Mô hình nhị phân tốt nhất sau tinh chỉnh ngưỡng đạt `Recall >= 0.90` trên tập Test (hoặc ghi rõ trade-off nếu tập dữ liệu không đạt được mà vẫn giữ Specificity hợp lý).
- [ ] **XAI Functional:** Hàm `explain_single_patient()` trả về đúng Top 5 đặc trưng và tổng giá trị SHAP khớp với đầu ra mô hình.
- [ ] **API & Validation:** `pytest tests/test_api.py` PASS (request hợp lệ trả `200`, request vi phạm biên y khoa trả `422`).
- [ ] **Containerization:** `docker compose up --build` khởi chạy thành công cả API (`:8000/docs`) và Web UI (`:8501`) không lỗi.