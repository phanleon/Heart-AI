"""Phase 7 (Upgraded Dual-Track UI): Streamlit Interactive Clinical UI
- Tab 1: Chẩn đoán lâm sàng Bệnh Động Mạch Vành (CAD), Báo cáo Y khoa & SHAP XAI + Ma trận nhầm lẫn 5x5 UCI
- Tab 2: Đấu trường mô hình (Model Arena) & Không gian đặc trưng PCA/LDA 3D
- Tab 3: Chẩn đoán 5 Bệnh Tim Mạch từ Điện tâm đồ 12 Chuyển Đạo (PTB-XL 100Hz ECG: NORM, MI, STTC, CD, HYP)
"""
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.clinical_reporting import (
    CAD_MULTICLASS_SEVERITY_LABELS,
    MEDICAL_DISCLAIMER_VI,
    PTBXL_SUPERCLASS_VIETNAMESE,
    generate_clinical_cad_report,
)
from src.config import (
    ARTIFACTS_DIR,
    BEST_BINARY_PIPELINE_PATH,
    BEST_MULTI_PIPELINE_PATH,
    BEST_PTBXL_PIPELINE_PATH,
    DATA_PROCESSED_DIR,
    METRICS_SUMMARY_PATH,
    MODEL_ARENA_BUNDLE_PATH,
    PTBXL_LEAD_NAMES,
    PTBXL_METRICS_SUMMARY_PATH,
    PTBXL_SUPERCLASSES,
    UCI_FEATURE_COLS,
    UCI_TARGET_BINARY,
    UCI_TARGET_MULTICLASS,
)
from src.dim_reduction import analyze_lda, analyze_pca
from src.explain import explain_single_patient
from src.preprocessing import build_preprocessing_pipeline
from src.ptbxl_pipeline import extract_12lead_signal_features, load_single_ecg_waveform

st.set_page_config(
    page_title="Dual-Track Cardiovascular CAD & PTB-XL 12-Lead ECG Diagnosis",
    page_icon="🫀",
    layout="wide",
)

SAMPLE_PROFILES = {
    "Low Risk (Healthy Young Female)": {
        "age": 38, "sex": 0, "cp": 3, "trestbps": 112, "chol": 182,
        "fbs": 0, "restecg": 0, "thalach": 174, "exang": 0,
        "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3,
    },
    "Medium Risk (Borderline Middle-Aged Male)": {
        "age": 53, "sex": 1, "cp": 2, "trestbps": 136, "chol": 238,
        "fbs": 0, "restecg": 1, "thalach": 146, "exang": 0,
        "oldpeak": 1.1, "slope": 2, "ca": 0, "thal": 6,
    },
    "High Risk (Severe Multi-Vessel CAD Profile)": {
        "age": 64, "sex": 1, "cp": 4, "trestbps": 162, "chol": 288,
        "fbs": 1, "restecg": 2, "thalach": 114, "exang": 1,
        "oldpeak": 2.9, "slope": 3, "ca": 3, "thal": 7,
    },
}


@st.cache_resource
def load_all_bundles():
    bin_b = joblib.load(BEST_BINARY_PIPELINE_PATH)
    multi_b = joblib.load(BEST_MULTI_PIPELINE_PATH)
    arena_b = joblib.load(MODEL_ARENA_BUNDLE_PATH) if MODEL_ARENA_BUNDLE_PATH.exists() else {}
    with open(METRICS_SUMMARY_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    ptbxl_b = joblib.load(BEST_PTBXL_PIPELINE_PATH) if BEST_PTBXL_PIPELINE_PATH.exists() else None
    ptbxl_metrics = None
    if PTBXL_METRICS_SUMMARY_PATH.exists():
        with open(PTBXL_METRICS_SUMMARY_PATH, "r", encoding="utf-8") as f:
            ptbxl_metrics = json.load(f)

    return bin_b, multi_b, arena_b, metrics, ptbxl_b, ptbxl_metrics


@st.cache_data
def compute_3d_projections():
    train_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_train.csv")
    pipe = build_preprocessing_pipeline(dataset_type="uci")
    X_tr = pipe.fit_transform(train_df[UCI_FEATURE_COLS])
    y_bin = train_df[UCI_TARGET_BINARY].to_numpy()
    y_multi = train_df[UCI_TARGET_MULTICLASS].to_numpy()

    pca_res = analyze_pca(X_tr)
    lda_res = analyze_lda(X_tr, y_bin, y_multi)
    return pca_res["Z_train_3d"], lda_res["Z_train_multi"], y_bin, y_multi


st.title("🫀 Dual-Track Cardiovascular Disease Diagnosis & 12-Lead ECG AI System")
st.caption(
    "Track 1: Clinical Coronary Artery Disease (CAD) Screening, 5-Grade Severity & SHAP Narrative • "
    "Track 2: PTB-XL 100Hz 12-Lead ECG 5-Disease Diagnosis (NORM, MI, STTC, CD, HYP)"
)

bin_bundle, multi_bundle, arena_bundle, metrics_summary, ptbxl_bundle, ptbxl_metrics = load_all_bundles()

if "patient_state" not in st.session_state:
    st.session_state["patient_state"] = dict(SAMPLE_PROFILES["Medium Risk (Borderline Middle-Aged Male)"])

tab1, tab2, tab3 = st.tabs([
    "🩺 Tab 1: Chẩn đoán lâm sàng CAD & Báo cáo SHAP XAI",
    "🏟️ Tab 2: Đấu trường mô hình (Model Arena) & PCA/LDA 3D",
    "📈 Tab 3: Chẩn đoán 5 Bệnh Tim Mạch (ECG 12 Chuyển Đạo PTB-XL)",
])

# =====================================================================
# TAB 1: TRACK 1 CLINICAL CAD DIAGNOSIS + STRUCTURED VIETNAMESE REPORT
# =====================================================================
with tab1:
    st.subheader("1. Chọn Hồ sơ Bệnh nhân Mẫu (Sample Clinical Profiles)")
    c_btn1, c_btn2, c_btn3 = st.columns(3)
    if c_btn1.button("🟢 Hồ sơ Nguy cơ Thấp (Low Risk)", use_container_width=True):
        st.session_state["patient_state"] = dict(SAMPLE_PROFILES["Low Risk (Healthy Young Female)"])
    if c_btn2.button("🟡 Hồ sơ Nguy cơ Trung bình (Medium Risk)", use_container_width=True):
        st.session_state["patient_state"] = dict(SAMPLE_PROFILES["Medium Risk (Borderline Middle-Aged Male)"])
    if c_btn3.button("🔴 Hồ sơ Nguy cơ Cao — Hẹp Đa Nhánh (High Risk)", use_container_width=True):
        st.session_state["patient_state"] = dict(SAMPLE_PROFILES["High Risk (Severe Multi-Vessel CAD Profile)"])

    p = st.session_state["patient_state"]

    st.subheader("2. Thông số Lâm sàng Bệnh nhân (13 Chỉ số UCI)")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        age = st.number_input("Age (Tuổi)", min_value=18, max_value=110, value=int(p["age"]))
        sex = st.selectbox("Sex (0=Nữ, 1=Nam)", options=[0, 1], index=int(p["sex"]))
        cp = st.selectbox("Chest Pain (cp 1..4)", options=[1, 2, 3, 4], index=int(p["cp"]) - 1)
        trestbps = st.number_input("Resting Systolic BP (mmHg)", min_value=60, max_value=250, value=int(p["trestbps"]))
    with col2:
        chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=80, max_value=650, value=int(p["chol"]))
        fbs = st.selectbox("Fasting Blood Sugar > 120 (0/1)", options=[0, 1], index=int(p["fbs"]))
        restecg = st.selectbox("Resting ECG (0=Norm, 1=ST-T, 2=LVH)", options=[0, 1, 2], index=int(p["restecg"]))
    with col3:
        thalach = st.number_input("Max Heart Rate (thalach bpm)", min_value=50, max_value=240, value=int(p["thalach"]))
        exang = st.selectbox("Exercise Angina (exang 0/1)", options=[0, 1], index=int(p["exang"]))
        oldpeak = st.number_input("ST Depression (oldpeak mm)", min_value=0.0, max_value=10.0, value=float(p["oldpeak"]), step=0.1)
    with col4:
        slope = st.selectbox("ST Slope (1=Up, 2=Flat, 3=Down)", options=[1, 2, 3], index=int(p["slope"]) - 1)
        ca = st.selectbox("Major Vessels Fluoroscopy (ca 0..4)", options=[0, 1, 2, 3, 4], index=int(p["ca"]))
        thal = st.selectbox("Thalassemia (3=Norm, 6=Fixed, 7=Rev)", options=[3, 6, 7], index=[3, 6, 7].index(int(p["thal"])))

    current_patient = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }
    df_patient = pd.DataFrame([current_patient])

    bin_pipe = bin_bundle["pipeline"]
    opt_t = float(bin_bundle["optimal_threshold"])
    prob_disease = float(bin_pipe.predict_proba(df_patient)[0, 1])
    pred_bin = int(prob_disease >= opt_t)

    multi_pipe = multi_bundle["pipeline"]
    probs_multi = multi_pipe.predict_proba(df_patient)[0]
    pred_multi = int(multi_pipe.predict(df_patient)[0])

    exp_res = explain_single_patient(df_patient, pipeline_bundle=bin_bundle, top_k=8)
    cad_report = generate_clinical_cad_report(
        patient=current_patient,
        binary_prediction=pred_bin,
        probability=prob_disease,
        multiclass_prediction=pred_multi,
        top_shap_features=exp_res["top_features"],
    )

    st.divider()
    g_col, m_col = st.columns([1, 1])

    with g_col:
        st.markdown(f"### Sàng lọc Nhị phân CAD (`{bin_bundle['model_family']}`)")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=prob_disease * 100.0,
            number={"suffix": "%"},
            delta={"reference": opt_t * 100.0, "increasing": {"color": "crimson"}, "decreasing": {"color": "seagreen"}},
            title={"text": f"Xác suất Bệnh Động Mạch Vành (Ngưỡng lâm sàng t* = {opt_t:.2f})"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "crimson" if pred_bin == 1 else "seagreen"},
                "steps": [
                    {"range": [0, opt_t * 75], "color": "#d4edda"},
                    {"range": [opt_t * 75, max(opt_t * 135, 65)], "color": "#fff3cd"},
                    {"range": [max(opt_t * 135, 65), 100], "color": "#f8d7da"},
                ],
                "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.8, "value": opt_t * 100.0},
            },
        ))
        fig_gauge.update_layout(height=310, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

        if pred_bin == 1:
            st.error(f"**KẾT LUẬN SÀNG LỌC:** `{cad_report['disease_name']}` (Xác suất `{prob_disease:.1%}` ≥ `t*={opt_t:.2f}`).")
        else:
            st.success(f"**KẾT LUẬN SÀNG LỌC:** `{cad_report['disease_name']}` (Xác suất `{prob_disease:.1%}` < `t*={opt_t:.2f}`).")

    with m_col:
        st.markdown("### Phân độ Tổn thương Động mạch vành 5 Lớp (`Độ 0 .. Độ 4`)")
        sev_df = pd.DataFrame({
            "Phân độ CAD": [CAD_MULTICLASS_SEVERITY_LABELS[i] for i in range(5)],
            "Probability": probs_multi,
        })
        fig_multi = px.bar(
            sev_df,
            x="Probability",
            y="Phân độ CAD",
            orientation="h",
            text_auto=".1%",
            color="Probability",
            color_continuous_scale="Reds",
            range_x=[0, 1.0],
        )
        fig_multi.update_layout(height=310, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_multi, use_container_width=True)
        st.info(f"**Phân độ dự đoán:** `{cad_report['severity_label']}` (Tổng xác suất Softmax = `{sum(probs_multi):.4f}`)")

    st.subheader("3. Báo cáo Nhận định Lâm sàng Tự động (Structured Clinical CAD Report)")
    rep_col1, rep_col2 = st.columns(2)
    with rep_col1:
        st.markdown("#### 🔍 Các phát hiện lâm sàng & huyết động (Clinical Findings)")
        for item in cad_report["clinical_findings"]:
            st.markdown(f"- {item}")
    with rep_col2:
        st.markdown("#### 🩺 Khuyến nghị tầm soát & theo dõi (Screening Recommendations)")
        for rec in cad_report["recommendations"]:
            st.markdown(f"- {rec}")
    st.warning(cad_report["disclaimer"])

    st.subheader("4. Giải thích Mô hình Cục bộ (Local SHAP Waterfall Explanation)")
    top_feats = exp_res["top_features"]
    wf_fig = go.Figure(go.Waterfall(
        name="SHAP",
        orientation="h",
        measure=["relative"] * len(top_feats),
        y=[f"{item['feature']} (z={item['value']:.2f})" for item in reversed(top_feats)],
        x=[item["shap_value"] for item in reversed(top_feats)],
        connector={"line": {"color": "rgb(63, 63, 63)"}},
        decreasing={"marker": {"color": "#2b8cbe"}},
        increasing={"marker": {"color": "#e34a33"}},
    ))
    wf_fig.update_layout(
        title=f"Local SHAP Feature Contributions (Base Value = {exp_res['base_value']:.3f} → Output = {exp_res['predicted_probability']:.3f})",
        xaxis_title="SHAP Value Contribution to CAD Probability",
        height=360,
    )
    st.plotly_chart(wf_fig, use_container_width=True)

    # Display UCI 5x5 Multi-class Confusion Matrix, Micro-F1, and Macro-F1
    st.subheader("5. Kết quả Đánh giá Đa lớp 5 Mức độ Hẹp Mạch Vành (UCI 5x5 Confusion Matrix)")
    best_uci_multi = multi_bundle.get("model_info") or metrics_summary.get("best_uci_multiclass_model")
    if best_uci_multi:
        tm_m = best_uci_multi["test_metrics"]
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Best 5-Class Model", f"{best_uci_multi['model_family']} ({best_uci_multi['representation']})")
        mc2.metric("Test Micro-F1 / Accuracy", f"{tm_m['f1_micro']:.4f}")
        mc3.metric("Test Macro-F1", f"{tm_m['f1_macro']:.4f}")
        mc4.metric("Macro OvR ROC-AUC", f"{tm_m['roc_auc_ovr_macro']}")

        cm_5x5 = np.asarray(tm_m["confusion_matrix_5x5"], dtype=int)
        fig_cm5 = px.imshow(
            cm_5x5,
            text_auto=True,
            color_continuous_scale="Blues",
            x=[f"Độ {i}" for i in range(5)],
            y=[f"Độ {i}" for i in range(5)],
            labels=dict(x="Dự đoán (Predicted Grade)", y="Thực tế (True Grade)", color="Số ca"),
            title="Ma trận Nhầm lẫn 5x5 (UCI 5-Class Coronary Severity — Test Split)",
        )
        fig_cm5.update_layout(height=400)
        st.plotly_chart(fig_cm5, use_container_width=True)

# =====================================================================
# TAB 2: MODEL ARENA & 3D PCA/LDA FEATURE SPACE
# =====================================================================
with tab2:
    st.subheader("1. Live Model Arena: So sánh Trực tiếp 9 Họ Mô hình trên Hồ sơ Hiện tại")
    arena_rows = []
    for m_name, m_obj in arena_bundle.items():
        m_pipe = m_obj["pipeline"]
        m_t = float(m_obj["optimal_threshold"])
        m_prob = float(m_pipe.predict_proba(df_patient)[0, 1])
        m_pred = int(m_prob >= m_t)
        tm = m_obj["test_metrics_tuned"]
        arena_rows.append({
            "Model Family": m_name,
            "Patient Prob(CAD)": round(m_prob, 4),
            "Tuned Threshold (t*)": round(m_t, 2),
            "Patient Diagnosis": "1 (CAD >50%)" if m_pred == 1 else "0 (Normal <50%)",
            "Test Recall (Tuned)": tm["recall"],
            "Test Specificity": tm["specificity"],
            "Test F1": tm["f1"],
            "Test ROC-AUC": tm["roc_auc"],
            "Test PR-AUC": tm["pr_auc"],
            "Test Brier Score": tm["brier_score"],
            "Latency (ms)": tm["inference_latency_ms"],
        })
    st.dataframe(pd.DataFrame(arena_rows), use_container_width=True)

    st.subheader("2. Ma trận Benchmark Đầy đủ (Raw Scaled vs PCA 95% vs Supervised LDA)")
    matrix_rows = []
    for entry in metrics_summary["binary_benchmark_matrix"]:
        tm = entry.get("test_metrics_tuned") or entry.get("test_metrics")
        matrix_rows.append({
            "Model Family": entry["model_family"],
            "Representation": entry["representation"],
            "CV ROC-AUC": entry["cv_best_roc_auc"],
            "Threshold t*": entry.get("optimal_threshold", 0.5),
            "Test Accuracy": tm["accuracy"],
            "Test Recall": tm["recall"],
            "Test Specificity": tm["specificity"],
            "Test Precision": tm["precision"],
            "Test F1": tm["f1"],
            "Test ROC-AUC": tm["roc_auc"],
            "Test PR-AUC": tm["pr_auc"],
            "Brier Score": tm["brier_score"],
        })
    st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True)

    st.subheader("3. Biểu đồ Không gian Đặc trưng 3D Tương tác (PCA 3D vs Supervised LDA 3D)")
    Z_pca_3d, Z_lda_multi, y_bin_tr, y_multi_tr = compute_3d_projections()
    p3d_col1, p3d_col2 = st.columns(2)

    with p3d_col1:
        df_pca3d = pd.DataFrame({
            "PC1": Z_pca_3d[:, 0],
            "PC2": Z_pca_3d[:, 1],
            "PC3": Z_pca_3d[:, 2],
            "CAD Status": ["CAD (1)" if y == 1 else "Healthy (0)" for y in y_bin_tr],
        })
        fig_pca3d = px.scatter_3d(
            df_pca3d, x="PC1", y="PC2", z="PC3", color="CAD Status",
            title="Unsupervised PCA 3D Projection (PC1, PC2, PC3)",
            opacity=0.75,
        )
        fig_pca3d.update_traces(marker=dict(size=4))
        st.plotly_chart(fig_pca3d, use_container_width=True)

    with p3d_col2:
        df_lda3d = pd.DataFrame({
            "LD1": Z_lda_multi[:, 0],
            "LD2": Z_lda_multi[:, 1],
            "LD3": Z_lda_multi[:, 2],
            "Severity": [f"Độ {c}" for c in y_multi_tr],
        })
        fig_lda3d = px.scatter_3d(
            df_lda3d, x="LD1", y="LD2", z="LD3", color="Severity",
            title="Supervised Multi-Class LDA 3D Projection (LD1, LD2, LD3)",
            opacity=0.75,
        )
        fig_lda3d.update_traces(marker=dict(size=4))
        st.plotly_chart(fig_lda3d, use_container_width=True)

# =====================================================================
# TAB 3: TRACK 2 PTB-XL 100HZ 12-LEAD ECG 5-DISEASE DIAGNOSIS
# =====================================================================
with tab3:
    st.subheader("📈 Chẩn đoán 5 Nhóm Bệnh Tim Mạch từ Điện Tâm Đồ 12 Chuyển Đạo (PTB-XL 100Hz)")
    st.markdown(
        "**5 Siêu lớp Chẩn đoán (Diagnostic Superclasses):** "
        "`NORM` (Bình thường) • `MI` (Nhồi máu cơ tim) • `STTC` (Thiếu máu cục bộ / Biến đổi ST-T) • "
        "`CD` (Rối loạn dẫn truyền) • `HYP` (Phì đại cơ tim)"
    )

    if ptbxl_bundle is None or ptbxl_metrics is None:
        st.warning("PTB-XL pipeline artifact is not yet generated. Run `python -m src.models.train_ptbxl`.")
    else:
        demo_samples = ptbxl_bundle.get("demo_test_fold10_samples", {})
        feature_cols_ptb = ptbxl_bundle["feature_cols"]
        ptb_pipe = ptbxl_bundle["pipeline"]

        src_col1, src_col2 = st.columns([2, 1])
        with src_col1:
            sample_options = {
                f"ECG #{v['ecg_id']} — Nhãn thực tế: {v['true_superclass']} ({v['true_disease_vi']}) [Test Fold 10]": k
                for k, v in demo_samples.items()
            }
            selected_label = st.selectbox(
                "Chọn Bản ghi ECG thực tế từ Tập Kiểm thử độc lập (Held-out Test Fold 10 — Zero Patient Overlap):",
                options=list(sample_options.keys()),
            )
            selected_key = sample_options[selected_label]
            sample_info = demo_samples[selected_key]

        with src_col2:
            uploaded_file = st.file_uploader(
                "Hoặc tải lên tín hiệu ECG 12 chuyển đạo (.csv / .npy, shape 1000x12):",
                type=["csv", "npy"],
            )

        sig_12lead = None
        if uploaded_file is not None:
            if uploaded_file.name.endswith(".npy"):
                sig_12lead = np.load(io.BytesIO(uploaded_file.read()))
            else:
                sig_12lead = pd.read_csv(uploaded_file).to_numpy(dtype=float)
            feat_dict = extract_12lead_signal_features(sig_12lead, fs=100.0, age=60.0, sex=1.0)
            true_label_str = "Uploaded Custom 12-Lead ECG"
        else:
            feat_dict = sample_info["features"]
            true_label_str = f"{sample_info['true_disease_vi']} (Patient ID: {sample_info['patient_id']}, Fold {sample_info['strat_fold']})"
            try:
                sig_12lead = load_single_ecg_waveform(sample_info["filename_lr"])
            except Exception:
                sig_12lead = None

        # Plot 12-lead ECG waveform (first 5 seconds = 500 samples at 100Hz for visual clarity)
        if sig_12lead is not None and sig_12lead.ndim == 2 and sig_12lead.shape[1] == 12:
            st.markdown(f"#### 1. Tín hiệu Điện tâm đồ 12 Chuyển đạo 100Hz (`{true_label_str}`)")
            n_show = min(500, sig_12lead.shape[0])
            t_sec = np.arange(n_show) / 100.0
            fig_ecg = make_subplots(
                rows=4, cols=3,
                subplot_titles=[f"Chuyển đạo {ln}" for ln in PTBXL_LEAD_NAMES],
                shared_xaxes=True,
                vertical_spacing=0.08,
            )
            for idx, ln in enumerate(PTBXL_LEAD_NAMES):
                r_i = (idx // 3) + 1
                c_i = (idx % 3) + 1
                fig_ecg.add_trace(
                    go.Scatter(
                        x=t_sec,
                        y=sig_12lead[:n_show, idx],
                        mode="lines",
                        line=dict(color="#d95f02" if idx in (1, 7, 8, 9) else "#1b9e77", width=1.3),
                        name=ln,
                        showlegend=False,
                    ),
                    row=r_i, col=c_i,
                )
            fig_ecg.update_layout(
                height=520,
                title_text="Biểu đồ Sóng Điện Tâm Đồ 12 Chuyển Đạo (0.0s – 5.0s @ 100Hz, mV)",
                margin=dict(l=20, r=20, t=60, b=20),
            )
            st.plotly_chart(fig_ecg, use_container_width=True)

        # Predict 5-disease probabilities
        df_ecg_in = pd.DataFrame([{c: float(feat_dict.get(c, 0.0)) for c in feature_cols_ptb}])
        probs_5 = ptb_pipe.predict_proba(df_ecg_in)[0]
        pred_idx = int(np.argmax(probs_5))
        pred_sc = PTBXL_SUPERCLASSES[pred_idx]
        pred_vi = PTBXL_SUPERCLASS_VIETNAMESE[pred_sc]

        res_c1, res_c2 = st.columns([1.1, 1])
        with res_c1:
            st.markdown("#### 2. Phân phối Xác suất 5 Bệnh Tim Mạch (Softmax $\\sum p_c = 1.0$)")
            df_p5 = pd.DataFrame({
                "Bệnh lý (Superclass)": [PTBXL_SUPERCLASS_VIETNAMESE[c] for c in PTBXL_SUPERCLASSES],
                "Xác suất": probs_5,
            })
            fig_p5 = px.bar(
                df_p5,
                x="Xác suất",
                y="Bệnh lý (Superclass)",
                orientation="h",
                text_auto=".1%",
                color="Xác suất",
                color_continuous_scale="Tealrose",
                range_x=[0, 1.0],
            )
            fig_p5.update_layout(height=320, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig_p5, use_container_width=True)

        with res_c2:
            st.markdown("#### 3. Kết luận Chẩn đoán Điện tâm đồ & Đặc trưng Đóng góp")
            if pred_sc == "NORM":
                st.success(f"**Chẩn đoán AI (`{ptbxl_bundle['model_family']}`):** {pred_vi} (`{probs_5[pred_idx]:.1%}`)")
            else:
                st.error(f"**Chẩn đoán AI (`{ptbxl_bundle['model_family']}`):** {pred_vi} (`{probs_5[pred_idx]:.1%}`)")
            st.caption(f"**Nhãn thực tế trên bản ghi:** `{true_label_str}`")

            top_shap_df = pd.DataFrame(ptbxl_bundle.get("top_shap_features", [])[:8])
            if not top_shap_df.empty:
                st.markdown("**Top Đặc trưng Chuyển đạo Quan trọng nhất (Global SHAP Ranking):**")
                st.dataframe(top_shap_df, use_container_width=True)

        st.divider()
        st.subheader("4. Bảng Benchmark Toàn diện PTB-XL 5 Bệnh (Raw Scaled vs PCA 95% vs LDA 4D — Test Fold 10)")
        ptb_rows = []
        for entry in ptbxl_metrics["benchmark_matrix"]:
            tm = entry["test_metrics"]
            pc = tm["per_class"]
            ptb_rows.append({
                "Model Family": entry["model_family"],
                "Feature Space": entry["representation"],
                "Test Accuracy": tm["accuracy"],
                "Micro-F1": tm["f1_micro"],
                "Macro-F1": tm["f1_macro"],
                "OvR Macro ROC-AUC": tm["roc_auc_ovr_macro"],
                "Recall NORM": pc["NORM"]["recall"],
                "Recall MI": pc["MI"]["recall"],
                "Recall STTC": pc["STTC"]["recall"],
                "Recall CD": pc["CD"]["recall"],
                "Recall HYP": pc["HYP"]["recall"],
                "Predict Time (ms)": tm["predict_time_ms"],
            })
        st.dataframe(pd.DataFrame(ptb_rows), use_container_width=True)

        st.subheader("5. Trực quan hóa Giảm chiều (PCA/LDA) & Ma trận Nhầm lẫn 5x5 trên PTB-XL")
        img_c1, img_c2, img_c3 = st.columns(3)
        with img_c1:
            if (ARTIFACTS_DIR / "ptbxl_pca_scree.png").exists():
                st.image(str(ARTIFACTS_DIR / "ptbxl_pca_scree.png"), caption="PTB-XL PCA Scree Plot (K95 & K99)")
        with img_c2:
            if (ARTIFACTS_DIR / "ptbxl_lda_vs_pca_5class.png").exists():
                st.image(str(ARTIFACTS_DIR / "ptbxl_lda_vs_pca_5class.png"), caption="PTB-XL Supervised LDA vs Unsupervised PCA")
        with img_c3:
            if (ARTIFACTS_DIR / "ptbxl_confusion_matrix.png").exists():
                st.image(str(ARTIFACTS_DIR / "ptbxl_confusion_matrix.png"), caption="PTB-XL 5x5 Confusion Matrix (Test Fold 10)")

        st.warning(MEDICAL_DISCLAIMER_VI)
