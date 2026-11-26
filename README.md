<div align="center">

<img src="assets/hero_drone_3d_heart.svg" alt="Heart-AI Autonomous Scanner Drone projecting 3D Human Body and 3D Heart Hologram" width="100%"/>

<br/>

# 🫀 HEART-AI — Hệ Thống Chẩn Đoán Bệnh Tim Mạch Hai Nhánh (Dual-Track ML & XAI)

**Sàng lọc Bệnh Động Mạch Vành (CAD) · Phân độ Tổn thương 5 Mức độ · Chẩn đoán 5 Bệnh Tim Mạch từ ECG 12 Chuyển Đạo (PTB-XL 100Hz)**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![SHAP XAI](https://img.shields.io/badge/Explainable_AI-SHAP-FF2A5F?style=for-the-badge)](https://shap.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Pytest](https://img.shields.io/badge/Pytest-25%2F25_PASSED-10B981?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![CAD Recall](https://img.shields.io/badge/CAD_Recall-94.74%25_(t*%3D0.41)-E11D48?style=for-the-badge)](#3-kết-quả-thực-nghiệm-thực-tế)

<br/>

[Tổng quan](#-1-tổng-quan-hệ-thống-hai-nhánh) ·
[Kiến trúc](#-2-kiến-trúc-chống-rò-rỉ--pipeline-3-tầng) ·
[Kết quả Benchmark](#-3-kết-quả-thực-nghiệm-thực-tế) ·
[Biểu đồ trực quan](#-4-trực-quan-hóa-kết-quả) ·
[REST API & UI](#-5-giao-diện-web-3-tab--rest-api) ·
[Cài đặt & Chạy](#-6-hướng-dẫn-cài-đặt--khởi-chạy)

</div>

<img src="assets/ecg_divider.svg" width="100%"/>

## 🌟 1. Tổng quan Hệ thống Hai nhánh

**Heart-AI** là hệ thống Học máy chẩn đoán tim mạch khép kín (**End-to-End**), kết hợp chặt chẽ giữa **nền tảng toán học tự cài đặt bằng NumPy**, **quy trình tiền xử lý chống rò rỉ dữ liệu tuyệt đối (Zero Data Leakage)** và **tiêu chuẩn triển khai lâm sàng thực tế**.

<table>
<tr>
<td width="50%" valign="top">

### 🩺 Track 1 — Bệnh Động Mạch Vành (CAD)
* **Dữ liệu:** UCI Heart Disease (`920` hồ sơ từ 4 trung tâm) & Kaggle Cardio (`70.000` mẫu kiểm thử tốc độ suy luận).
* **Bài toán Nhị phân (`0 / 1`):** Sàng lọc nguy cơ hẹp động mạch vành `>50%`, tinh chỉnh ngưỡng lâm sàng `t* = 0.41` trên tập Validation giúp đạt **Recall = 94.74%** trên tập Test.
* **Bài toán 5 Mức độ (`Độ 0 .. Độ 4`):** Phân tầng từ mạch vành bình thường đến tổn thương đa nhánh / nguy cơ biến cố cấp.
* **XAI & Báo cáo Tiếng Việt:** Kết hợp **SHAP Waterfall** + `Logistic Odds Ratio` + tập luật lâm sàng (`src/clinical_reporting.py`).

</td>
<td width="50%" valign="top">

### 📈 Track 2 — ECG 12 Chuyển Đạo (PTB-XL 100Hz)
* **Dữ liệu:** PhysioNet PTB-XL v1.0.3 (`21.799` bản ghi kiểm toán → `16.307` đơn siêu lớp → `2.322` sóng ECG 100Hz cân bằng).
* **Chống rò rỉ Bệnh nhân:** Sử dụng `strat_fold` chính thức (**Folds 1–8 Train · Fold 9 Val · Fold 10 Test**), đảm bảo **0 bệnh nhân chồng chéo**.
* **Trích xuất Đặc trưng:** `194` đặc trưng miền thời gian, hình thái QRS & phổ tần số **FFT (0.5–40Hz)** trên đủ 12 chuyển đạo (`I, II, III, aVR, aVL, aVF, V1–V6`).
* **5 Bệnh Đích Danh:** `NORM`, `MI` (Nhồi máu cơ tim), `STTC` (Thiếu máu ST-T), `CD` (Rối loạn dẫn truyền), `HYP` (Phì đại cơ tim).

</td>
</tr>
</table>

<img src="assets/ecg_divider.svg" width="100%"/>

## 🏗️ 2. Kiến trúc Chống rò rỉ & Pipeline 3 Tầng

Mọi phép biến đổi thống kê (`ClinicalOutlierHandler`, `FlexibleImputer`, `TabularEncoderScaler`, `PCA`, `TruncatedSVD`, `SafeLDATransformer`, `SMOTE`) **chỉ được `.fit()` trên tập Train** (hoặc bên trong từng fold huấn luyện CV) và `.transform()` lên Validation/Test.

```mermaid
flowchart LR
    subgraph DATA["1. Dữ liệu & Tách chống rò rỉ"]
        D1["UCI Heart (920)<br/>Stratified 70/15/15"]
        D2["Kaggle Cardio (70,000)<br/>Stratified 70/15/15"]
        D3["PTB-XL 100Hz (2,322)<br/>Patient-Disjoint strat_fold"]
    end

    subgraph L1["2. Tiền xử lý & Đặc trưng (Layer 1)"]
        P1["ClinicalOutlierHandler<br/>chol/bp=0 -> NaN, ap_hi > ap_lo"]
        P2["FlexibleImputer (KNN/Median)<br/>+ BMI, Pulse Pressure, MAP"]
        P3["194D ECG Time + FFT Features<br/>OneHotEncoder + StandardScaler"]
    end

    subgraph L2["3. Giảm chiều (Layer 2)"]
        R1["Raw Scaled<br/>28D (UCI) / 194D (PTB-XL)"]
        R2["PCA (95% Var)<br/>K=13 (UCI) / K=58 (PTB-XL)"]
        R3["Supervised LDA<br/>K=1 (Binary) / K=4 (5-Class)"]
    end

    subgraph L3["4. Mô hình, XAI & Triển khai (Layer 3)"]
        M1["Track 1: SVM Platt (t*=0.41)<br/>+ LightGBM 5-Class + SHAP"]
        M2["Track 2: LightGBM / XGBoost<br/>+ Softmax NumPy (5 Bệnh ECG)"]
        SRV["FastAPI (:8000/docs)<br/>Streamlit 3-Tab (:8501)<br/>Docker Compose"]
    end

    D1 --> P1 --> P2 --> P3
    D2 --> P1
    D3 --> P3
    P3 --> R1 & R2 & R3
    R1 & R2 & R3 --> M1 & M2
    M1 & M2 --> SRV
```

<img src="assets/ecg_divider.svg" width="100%"/>

## 📊 3. Kết quả Thực nghiệm Thực tế

> Toàn bộ chỉ số dưới đây được tính toán trực tiếp trên dữ liệu thật và lưu trong [`artifacts/metrics_summary.json`](artifacts/metrics_summary.json), [`artifacts/ptbxl_metrics_summary.json`](artifacts/ptbxl_metrics_summary.json) và [`artifacts/DATA_AUDIT_REPORT.md`](artifacts/DATA_AUDIT_REPORT.md).

### 3.1. Track 1 — Sàng lọc Nhị phân CAD & Tinh chỉnh Ngưỡng Lâm sàng (`UCI Test Set`)

| Cấu hình Đánh giá (`SVM_Platt`, `raw_scaled`) | Ngưỡng $t$ | Accuracy | Precision | **Recall (Độ nhạy)** | Specificity | F1-Score | ROC-AUC | PR-AUC | Brier | Ma trận Nhầm lẫn (`TN, FP, FN, TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (Tuned)** | `0.41` | 0.8478 | 0.7979 | **0.9740** | 0.6885 | 0.8772 | 0.9506 | 0.9632 | 0.0988 | `42, 19, 2, 75` |
| **Test (Ngưỡng mặc định)** | `0.50` | 0.8406 | 0.8462 | 0.8684 | 0.8065 | 0.8571 | 0.9030 | 0.9066 | 0.1239 | `50, 12, 10, 66` |
| **Test (Sau tinh chỉnh $t^*$)** | **`0.41`** | **0.8623** | **0.8276** | **0.9474** (≥ 0.90) | **0.7581** | **0.8834** | **0.9030** | **0.9066** | **0.1239** | **`47, 15, 4, 72`** |

* **Kiểm chứng Thuật toán Tự cài đặt bằng NumPy (`src/models/scratch_models.py`):** Cả 4 lớp (`LogisticRegressionScratch`, `SoftmaxRegressionScratch` dùng `softmax_stable`, `PerceptronScratch`, `MLPScratch`) đều hội tụ đơn điệu và có độ lệch độ chính xác $\le 3\%$ so với `scikit-learn`.
* **Khả năng mở rộng trên 70.000 mẫu (`Kaggle Cardio` — Lazy vs. Eager Learning):** `k-NN` mất `142.67 ms` để dự đoán 5.000 mẫu Test (**chậm gấp 356 lần** `LogisticRegression` ở `0.40 ms` và **155 lần** `MLP` ở `0.92 ms`), trong khi `LightGBM` đạt `ROC-AUC = 0.7906` với độ trễ chỉ `15.85 ms`.

### 3.2. Track 2 — Chẩn đoán 5 Bệnh Tim Mạch từ ECG 12 Chuyển Đạo (`PTB-XL Test Fold 10`)

| Họ Mô hình | Không gian Đặc trưng | Micro-F1 (Acc) | **Macro-F1** | **OvR Macro ROC-AUC** | Recall `NORM` | Recall `MI` | Recall `STTC` | Recall `CD` | Recall `HYP` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Best Selected)** | `raw_scaled` (194D) | **0.6257** | **0.6260** | 0.8650 | **0.6533** | 0.4933 | 0.6133 | **0.6533** | **0.7414** |
| **LogisticRegression (Softmax)** | `raw_scaled` (194D) | 0.6061 | 0.6074 | 0.8476 | 0.5733 | **0.5200** | 0.6533 | 0.6267 | 0.6724 |
| **XGBoost** | `raw_scaled` (194D) | 0.6061 | 0.6052 | **0.8676** | 0.5467 | 0.4400 | **0.6933** | 0.6400 | **0.7414** |
| **SoftmaxRegressionScratch (NumPy)** | `raw_scaled` (194D) | 0.6006 | 0.6012 | 0.8545 | 0.5867 | 0.4667 | 0.6400 | 0.6267 | 0.7069 |
| **MLP (`128x64`, ReLU)** | `raw_scaled` (194D) | 0.5866 | 0.5875 | 0.8298 | 0.5867 | 0.4933 | 0.5600 | 0.6267 | 0.6897 |
| **SVM (RBF + Platt)** | `lda_4d` (4D) | 0.5950 | 0.5951 | 0.8159 | 0.5867 | **0.5200** | 0.6000 | 0.6400 | 0.6379 |
| **GaussianNB** | `raw_scaled` → `lda_4d` | 0.4469 → 0.5866 | 0.4320 → **0.5886** | 0.7661 → 0.8379 | 0.8133 → 0.5467 | 0.3200 → **0.5200** | 0.2000 → 0.6400 | 0.4667 → 0.5867 | 0.4310 → 0.6552 |
| **k-NN ($k=11$, Distance)** | `raw_scaled` → `lda_4d` | 0.4972 → 0.5587 | 0.4954 → **0.5587** | 0.8035 → 0.8160 | 0.6400 → 0.5867 | 0.2667 → 0.4400 | 0.3867 → 0.5733 | 0.5733 → 0.5867 | 0.6552 → 0.6207 |

> 💡 **Phát hiện nổi bật:** Khi chiếu 194 đặc trưng ECG có độ tương quan cao qua không gian biệt thức có giám sát **LDA 4D**, `GaussianNB` cải thiện mạnh **+15.66% Macro-F1** (`0.4320 → 0.5886`) nhờ giải tỏa vi phạm giả định độc lập có điều kiện.

<img src="assets/ecg_divider.svg" width="100%"/>

## 📈 4. Trực quan hóa Kết quả

<table>
<tr>
<td width="50%" align="center">
  <img src="artifacts/best_binary_evaluation_curves.png" alt="Track 1 Evaluation Curves" width="100%"/><br/>
  <sub><b>Track 1 (CAD):</b> Ma trận nhầm lẫn (t*=0.41), ROC, PR-AUC & Calibration Curve</sub>
</td>
<td width="50%" align="center">
  <img src="artifacts/shap_global_summary.png" alt="Track 1 SHAP Summary" width="100%"/><br/>
  <sub><b>Track 1 (XAI):</b> SHAP Global Feature Importance (cp_4.0, oldpeak, sex, exang, ca)</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="artifacts/ptbxl_confusion_matrix.png" alt="PTB-XL 5x5 Confusion Matrix" width="100%"/><br/>
  <sub><b>Track 2 (PTB-XL):</b> Ma trận nhầm lẫn 5×5 (NORM, MI, STTC, CD, HYP) trên Fold 10</sub>
</td>
<td width="50%" align="center">
  <img src="artifacts/ptbxl_lda_vs_pca_5class.png" alt="PTB-XL LDA vs PCA" width="100%"/><br/>
  <sub><b>Track 2 (Dim Reduction):</b> Khả năng tách lớp của Supervised LDA 2D so với PCA 2D</sub>
</td>
</tr>
</table>

<details>
<summary>🔍 Xem thêm biểu đồ PCA Scree, LDA 1D/2D và SHAP ECG 12 Chuyển Đạo</summary>

<br/>

| UCI PCA Scree ($K_{95}=13$) | UCI LDA vs PCA |
| :---: | :---: |
| <img src="artifacts/pca_scree_plot.png" width="100%"/> | <img src="artifacts/lda_vs_pca_comparison.png" width="100%"/> |

| PTB-XL PCA Scree ($K_{95}=58$) | PTB-XL Global SHAP Importance |
| :---: | :---: |
| <img src="artifacts/ptbxl_pca_scree.png" width="100%"/> | <img src="artifacts/ptbxl_shap_summary.png" width="100%"/> |

</details>

<img src="assets/ecg_divider.svg" width="100%"/>

## 🖥️ 5. Giao diện Web 3 Tab & REST API

### Giao diện Streamlit Interactive (`web/app.py` — `:8501`)
* **Tab 1 — Chẩn đoán lâm sàng CAD & Báo cáo SHAP XAI:** Nạp nhanh 3 hồ sơ mẫu (Thấp / Trung bình / Cao), đồng hồ xác suất Gauge theo ngưỡng `t* = 0.41`, phân độ 5 lớp `Độ 0..Độ 4`, báo cáo nhận định tiếng Việt tự động (`src/clinical_reporting.py`), biểu đồ **SHAP Waterfall** và Ma trận nhầm lẫn `5×5` UCI.
* **Tab 2 — Đấu trường Mô hình (Model Arena) & PCA/LDA 3D:** Đối chiếu trực tiếp 9 họ mô hình trên cùng 1 bệnh nhân + xoay tương tác không gian `PCA 3D` và `LDA 3D`.
* **Tab 3 — Chẩn đoán 5 Bệnh Tim Mạch từ ECG 12 Chuyển Đạo (PTB-XL):** Chọn ca kiểm thử thực tế từ **Test Fold 10** hoặc tải lên file `.csv` / `.npy` `(1000×12)`, vẽ đồng thời 12 chuyển đạo 100Hz và hiển thị phân phối xác suất `NORM`, `MI`, `STTC`, `CD`, `HYP`.

### FastAPI Backend Endpoints (`api/main.py` — `:8000/docs`)

| Method | Endpoint | Mô tả & Ràng buộc Kiểm định (`Pydantic`) |
| :---: | :--- | :--- |
| `GET` | `/health` | Kiểm tra trạng thái dịch vụ và xác nhận nạp đủ 3 pipeline (`binary`, `multiclass`, `ptbxl`). |
| `POST` | `/predict/binary` | Sàng lọc nhị phân CAD (`t*=0.41`), trả về `probability`, `risk_level`, `disease_name`, nhận định & khuyến cáo tiếng Việt; chặn lỗi sinh học (`ap_hi <= ap_lo`, huyết áp âm) với `HTTP 422`. |
| `POST` | `/predict/multiclass` | Dự đoán phân độ tổn thương mạch vành 5 mức độ (`Độ 0..Độ 4`), tổng xác suất Softmax = `1.0`. |
| `POST` | `/explain` | Trả về Top 5 đóng góp **SHAP** cục bộ + `base_value` + báo cáo lâm sàng. |
| `POST` | `/predict/ecg` | Nhận `ecg_id` (Fold 10), vector `194` đặc trưng hoặc mảng sóng `(T, 12)` 100Hz → trả về chẩn đoán 5 bệnh ECG. |

<img src="assets/ecg_divider.svg" width="100%"/>

## 🚀 6. Hướng dẫn Cài đặt & Khởi chạy

### 1. Cài đặt môi trường & Chạy kiểm thử tự động (`25/25 PASSED`)
```bash
git clone git@github.com:phanleon/Heart-AI.git
cd Heart-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Chạy toàn bộ 25 bài kiểm thử (Preprocessing, Scratch NumPy, Pipeline, Clinical Report, PTB-XL, FastAPI)
pytest -v
```

### 2. Khởi chạy FastAPI Backend & Streamlit Web UI
```bash
# Terminal 1: Khởi chạy REST API (:8000/docs)
.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: Khởi chạy Giao diện Web 3 Tab (:8501)
.venv/bin/streamlit run web/app.py --server.port 8501
```

### 3. Chạy toàn bộ hệ thống chỉ bằng 1 lệnh Docker Compose
```bash
docker compose up --build
```
* **Swagger API Docs:** http://localhost:8000/docs
* **Streamlit Web UI:** http://localhost:8501

<details>
<summary>📂 Cấu trúc thư mục & Tài liệu nghiên cứu đi kèm</summary>

```text
Heart-AI/
├── assets/                          # Hero SVG Drone-3D-Human-Heart & ECG divider
├── api/                             # FastAPI backend (main.py, schemas.py, Dockerfile)
├── web/                             # Streamlit 3-Tab Web UI (app.py, Dockerfile)
├── src/                             # Core ML modules, NumPy scratch models, SHAP, PTB-XL pipeline
├── notebooks/ (01 -> 06 .ipynb)     # 6 Notebook nghiên cứu đã thực thi đầy đủ output
├── scripts/                         # audit_all_datasets.py & build_report_docx.py
├── tests/                           # 6 tệp kiểm thử tự động (25/25 PASSED)
├── artifacts/                       # Mô hình .joblib, metrics JSON, DATA_AUDIT_REPORT.md & PNG plots
├── data/                            # UCI, Kaggle & PTB-XL stratified splits + ptbxl_features.parquet
├── BAO_CAO_CHAN_DOAN_BENH_TIM_MACH.docx  # Báo cáo học thuật hoàn chỉnh (Times New Roman 13pt)
└── docker-compose.yml               # Orchestration cho API + Web UI
```

* 📄 **Báo cáo học thuật hoàn chỉnh:** [`BAO_CAO_CHAN_DOAN_BENH_TIM_MACH.docx`](BAO_CAO_CHAN_DOAN_BENH_TIM_MACH.docx)
* 📊 **Báo cáo kiểm toán 3 bộ dữ liệu:** [`artifacts/DATA_AUDIT_REPORT.md`](artifacts/DATA_AUDIT_REPORT.md)
* 📐 **Đặc tả kiến trúc gốc:** [`PROJECT_PLAN.md`](PROJECT_PLAN.md)

</details>

---

> ⚠️ **Khuyến cáo Y khoa:** Hệ thống chỉ phục vụ mục đích nghiên cứu học thuật và hỗ trợ sàng lọc tham chiếu, **không thay thế** chẩn đoán xác định của bác sĩ chuyên khoa Tim mạch hay các kỹ thuật cận lâm sàng chuyên sâu (DSA, MSCT).
