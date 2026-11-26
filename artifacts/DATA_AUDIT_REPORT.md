# BÁO CÁO KIỂM TOÁN DỮ LIỆU & TIỀN XỬ LÝ CHỐNG RÒ RỈ (DATA AUDIT REPORT)

> Toàn bộ số liệu trong báo cáo được trích xuất trực tiếp từ dữ liệu thô (`data/raw/`), tập đã chia (`data/processed/`), và đối chiếu chéo với `data_audit_report.json` & `ptbxl_audit_report.json`.

## Bảng 1 — Tổng quan quy mô & Chia tập chống rò rỉ (Anti-Leakage Split)

| Bộ dữ liệu | Nguồn | Tổng mẫu gốc | Mẫu hợp lệ sau lọc | Tập Train | Tập Val | Tập Test | Tỷ lệ chia / Phương pháp tách |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **UCI Heart Disease** | UCI ML Repository (Cleveland, Hungarian, Switzerland, VA) | 920 | 920 (giữ toàn bộ ca bệnh, quy đổi lỗi 0 về `NaN` để điền khuyết) | 644 (70.0%) | 138 (15.0%) | 138 (15.0%) | `StratifiedShuffleSplit` (70% / 15% / 15%, phân tầng theo nhãn 5 lớp `num`, `random_state=42`) |
| **Kaggle Cardiovascular Disease** | Kaggle Open Dataset (70k records) | 70,000 | 70,000 (giữ toàn bộ mẫu, xử lý cắt biên y khoa & đảo huyết áp trên từng tập) | 49,000 (70.0%) | 10,500 (15.0%) | 10,500 (15.0%) | `StratifiedShuffleSplit` (70% / 15% / 15%, phân tầng theo nhãn `cardio`, `random_state=42`) |
| **PTB-XL 100Hz 12-Lead ECG** | PhysioNet PTB-XL v1.0.3 (`records100/`) | 21,799 | 16,307 bản ghi đơn nhãn (trích xuất 2,322 sóng ECG cân bằng) | 1,600 (68.9%) | 364 (15.7%) | 358 (15.4%) | Patient-disjoint `strat_fold` chính thức: Folds 1–8 (Train) / Fold 9 (Val) / Fold 10 (Test); **0 bệnh nhân trùng lặp** |

## Bảng 2 — Kiểm toán 4 tiêu chí dữ liệu & So sánh Trước – Sau làm sạch

| Bộ dữ liệu | Tổng ô thiếu (`NaN`) trước xử lý | Lỗi phi sinh lý / Ngoại lai phát hiện cụ thể | Phương pháp xử lý trong pipeline | Số chiều gốc -> Sau tiền xử lý -> Sau PCA (95%) -> Sau LDA | Ô `NaN`/`Inf` sau xử lý |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **UCI Heart Disease** | 1,759 ô | 172 dòng vi phạm: `chol == 0` (172), `trestbps == 0` (1), `oldpeak < 0` (12) | `ClinicalOutlierHandler` (chuyển `chol/trestbps <= 0` thành `NaN`, cắt biên y khoa + IQR 3.0) → `FlexibleImputer` (`KNNImputer k=5` / `median` / `class_mean` + mode) → `MedicalFeatureEngineer` (`pulse_pressure`, `map_pressure`, `chol_age_ratio`, `hr_reserve_ratio`, `age_group`, `bp_stage`) → `OneHotEncoder` + `StandardScaler` (chỉ `.fit()` trên Train) | 13 → 28 → 13 (PCA 95%) → 1 (Nhị phân) / 4 (5 lớp) | **0 `NaN` / 0 `Inf`** |
| **Kaggle Cardio 70k** | 0 ô | 1,379 dòng vi phạm: `ap_hi <= ap_lo` (1,236), `ap_lo` ngoài [30, 180] (1,009, gồm 1 giá trị âm), `ap_hi` ngoài [60, 250] (228, gồm 7 giá trị âm), `height` ngoài biên (53), `weight` ngoài biên (7); `age` đơn vị ngày (trung vị 19,703 ngày), `gender` mã {1, 2} | `ClinicalOutlierHandler` (quy đổi `age` ngày → năm `/ 365.25`, `gender {1,2} → {0,1}`, cắt biên y khoa + IQR 3.0, hoán vị/hiệu chỉnh `ap_hi > ap_lo`) → `FlexibleImputer` (`median` + mode) → `MedicalFeatureEngineer` (`bmi`, `pulse_pressure`, `map_pressure`, `age_group`, `bp_stage`) → `OneHotEncoder` + `StandardScaler` (chỉ `.fit()` trên Train) | 11 → 20 → 10 (PCA 95%) → 1 (Nhị phân) | **0 `NaN` / 0 `Inf`** |
| **PTB-XL 100Hz ECG** | 31 ô (cột `demo_age` trong 2,322 mẫu trích xuất) | Loại 5,068 bản ghi đa nhãn (`>1` superclass) và 424 bản ghi không có nhãn chẩn đoán; trong 21,799 bản ghi gốc có 0 dòng thiếu `age` và 0 dòng thiếu `sex` | Lọc đơn nhãn 5 siêu lớp (`NORM, MI, STTC, CD, HYP`) → Trích xuất 194 đặc trưng miền thời gian & phổ FFT (0.5–40Hz) trên 12 chuyển đạo → `SimpleImputer(median)` + `StandardScaler()` (chỉ `.fit()` trên Train Folds 1–8) | 12×1.000 (194 đặc trưng) → 194 → 58 (PCA 95%) → 4 (5 lớp) | **0 `NaN` / 0 `Inf`** |

## Bảng 3 — Phân bố nhãn lớp (Class Distribution) trên toàn bộ bài toán

| Bài toán / Bộ dữ liệu | Nhãn lớp | Tổng cộng | Tập Train | Tập Val | Tập Test |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **UCI Heart (Binary)** | `0 — Không bệnh CAD (<50%)` | 411 (44.67%) | 288 (44.72%) | 61 (44.20%) | 62 (44.93%) |
| **UCI Heart (Binary)** | `1 — Có bệnh CAD (>50%)` | 509 (55.33%) | 356 (55.28%) | 77 (55.80%) | 76 (55.07%) |
| **UCI Heart (5-Class CAD)** | `Độ 0 — Bình thường` | 411 (44.67%) | 288 (44.72%) | 61 (44.20%) | 62 (44.93%) |
| **UCI Heart (5-Class CAD)** | `Độ 1 — Hẹp nhẹ (1 nhánh)` | 265 (28.80%) | 185 (28.73%) | 40 (28.99%) | 40 (28.99%) |
| **UCI Heart (5-Class CAD)** | `Độ 2 — Trung bình (2 nhánh)` | 109 (11.85%) | 76 (11.80%) | 17 (12.32%) | 16 (11.59%) |
| **UCI Heart (5-Class CAD)** | `Độ 3 — Nặng (3 nhánh)` | 107 (11.63%) | 75 (11.65%) | 16 (11.59%) | 16 (11.59%) |
| **UCI Heart (5-Class CAD)** | `Độ 4 — Rất nặng / Nguy cơ cao` | 28 (3.04%) | 20 (3.11%) | 4 (2.90%) | 4 (2.90%) |
| **Kaggle Cardio 70k (Binary)** | `0 — Không bệnh tim mạch` | 35,021 (50.03%) | 24,515 (50.03%) | 5,253 (50.03%) | 5,253 (50.03%) |
| **Kaggle Cardio 70k (Binary)** | `1 — Có bệnh tim mạch` | 34,979 (49.97%) | 24,485 (49.97%) | 5,247 (49.97%) | 5,247 (49.97%) |
| **PTB-XL 100Hz ECG (5-Disease)** | `NORM — Bình thường` | 470 (20.24%) | 320 (20.00%) | 75 (20.60%) | 75 (20.95%) |
| **PTB-XL 100Hz ECG (5-Disease)** | `MI — Nhồi máu cơ tim` | 470 (20.24%) | 320 (20.00%) | 75 (20.60%) | 75 (20.95%) |
| **PTB-XL 100Hz ECG (5-Disease)** | `STTC — Thiếu máu / Biến đổi ST-T` | 470 (20.24%) | 320 (20.00%) | 75 (20.60%) | 75 (20.95%) |
| **PTB-XL 100Hz ECG (5-Disease)** | `CD — Rối loạn dẫn truyền` | 470 (20.24%) | 320 (20.00%) | 75 (20.60%) | 75 (20.95%) |
| **PTB-XL 100Hz ECG (5-Disease)** | `HYP — Phì đại cơ tim` | 442 (19.04%) | 320 (20.00%) | 64 (17.58%) | 58 (16.20%) |

> **Ghi chú PTB-XL:** Trên toàn bộ tập đơn nhãn gốc (16,307 bản ghi trước khi lấy mẫu phân tầng cân bằng theo `strat_fold` để tải sóng 100Hz): `NORM`: 9,097 (55.79%), `MI`: 2,548 (15.63%), `STTC`: 2,387 (14.64%), `CD`: 1,729 (10.60%), `HYP`: 546 (3.35%). Kiểm tra chồng chéo bệnh nhân giữa Train/Val/Test: `train_val=0`, `train_test=0`, `val_test=0`.

## Bảng 4 — Chi tiết thiếu dữ liệu theo từng cột (UCI & Kaggle, kèm PTB-XL)

| Bộ dữ liệu | Tên cột | Số lượng thiếu (`NaN` / `?`) | Tỷ lệ thiếu (%) | Ghi chú xử lý |
| :--- | :--- | :---: | :---: | :--- |
| **UCI Heart (N=920)** | `ca` | 611 | 66.41% | Số mạch vành chính (0–4); thiếu chủ yếu ở tập Hungarian/Switzerland → Điền khuyết `KNNImputer` / `median` + làm tròn |
| **UCI Heart (N=920)** | `thal` | 486 | 52.83% | Thalassemia (3, 6, 7); biến định danh → Điền mode trên tập Train + One-Hot Encoding |
| **UCI Heart (N=920)** | `slope` | 309 | 33.59% | Độ dốc đoạn ST (1, 2, 3) → Điền mode trên tập Train + One-Hot Encoding |
| **UCI Heart (N=920)** | `fbs` | 90 | 9.78% | Đường huyết đói > 120 mg/dl (0/1) → Điền mode trên tập Train |
| **UCI Heart (N=920)** | `oldpeak` | 62 | 6.74% | ST chênh xuống khi gắng sức → Điền khuyết `KNNImputer` / `median` (sau khi cắt biên `[0, 10]`) |
| **UCI Heart (N=920)** | `trestbps` | 59 | 6.41% | Huyết áp tâm thu lúc nghỉ → Thêm 1 giá trị `= 0` chuyển thành `NaN` ở bước làm sạch |
| **UCI Heart (N=920)** | `exang` | 55 | 5.98% | Đau thắt ngực khi gắng sức (0/1) → Điền mode trên tập Train |
| **UCI Heart (N=920)** | `thalach` | 55 | 5.98% | Nhịp tim tối đa đạt được → Điền khuyết `KNNImputer` / `median` |
| **UCI Heart (N=920)** | `chol` | 30 | 3.26% | Cholesterol huyết thanh → Thêm 172 giá trị `= 0` chuyển thành `NaN` ở bước làm sạch |
| **UCI Heart (N=920)** | `restecg` | 2 | 0.22% | Điện tâm đồ lúc nghỉ (0, 1, 2) → Điền mode trên tập Train + One-Hot Encoding |
| **UCI Heart (N=920)** | `age` | 0 | 0.00% | Tuổi (năm) → Đầy đủ 100% |
| **UCI Heart (N=920)** | `cp` | 0 | 0.00% | Loại đau ngực (1–4) → Đầy đủ 100% |
| **UCI Heart (N=920)** | `sex` | 0 | 0.00% | Giới tính (0/1) → Đầy đủ 100% |
| **Kaggle Cardio (N=70,000)** | `age` | 0 | 0.00% | Đầy đủ 100%; chuyển đổi đơn vị từ ngày sang năm (`/ 365.25`) |
| **Kaggle Cardio (N=70,000)** | `gender` | 0 | 0.00% | Đầy đủ 100%; chuẩn hóa mã `{1, 2}` → `{0, 1}` |
| **Kaggle Cardio (N=70,000)** | `height` | 0 | 0.00% | Đầy đủ 100% (`NaN = 0`); phát hiện ngoại lai giá trị âm/vượt biên y khoa |
| **Kaggle Cardio (N=70,000)** | `weight` | 0 | 0.00% | Đầy đủ 100% (`NaN = 0`); phát hiện ngoại lai giá trị âm/vượt biên y khoa |
| **Kaggle Cardio (N=70,000)** | `ap_hi` | 0 | 0.00% | Đầy đủ 100% (`NaN = 0`); phát hiện ngoại lai giá trị âm/vượt biên y khoa |
| **Kaggle Cardio (N=70,000)** | `ap_lo` | 0 | 0.00% | Đầy đủ 100% (`NaN = 0`); phát hiện ngoại lai giá trị âm/vượt biên y khoa |
| **Kaggle Cardio (N=70,000)** | `cholesterol` | 0 | 0.00% | Đầy đủ 100% |
| **Kaggle Cardio (N=70,000)** | `gluc` | 0 | 0.00% | Đầy đủ 100% |
| **Kaggle Cardio (N=70,000)** | `smoke` | 0 | 0.00% | Đầy đủ 100% |
| **Kaggle Cardio (N=70,000)** | `alco` | 0 | 0.00% | Đầy đủ 100% |
| **Kaggle Cardio (N=70,000)** | `active` | 0 | 0.00% | Đầy đủ 100% |
| **PTB-XL ECG (N=2,322)** | `demo_age` | 31 | 1.34% | `SimpleImputer(strategy='median')` fit trên Train Folds 1–8 |
| **PTB-XL ECG (N=2,322)** | `demo_sex` & 192 đặc trưng 12 chuyển đạo | 0 | 0.00% | Đầy đủ 100% sau trích xuất tín hiệu 100Hz & chuẩn hóa `StandardScaler` |
