"""Track 1: Clinical Coronary Artery Disease (CAD) Reporting & Vietnamese Narrative Generator."""
from typing import Any, Dict, List, Optional

CAD_BINARY_LABELS: Dict[int, str] = {
    0: "Không ghi nhận dấu hiệu hẹp động mạch vành đáng kể (<50%)",
    1: "Nguy cơ Bệnh Động Mạch Vành (CAD — Nghi ngờ hẹp mạch vành >50%)",
}

CAD_MULTICLASS_SEVERITY_LABELS: Dict[int, str] = {
    0: "Mạch vành bình thường (Độ 0)",
    1: "Bệnh động mạch vành mức độ nhẹ — Tổn thương 1 nhánh (Độ 1)",
    2: "Bệnh động mạch vành mức độ trung bình — Tổn thương 2 nhánh (Độ 2)",
    3: "Bệnh động mạch vành mức độ nặng — Tổn thương 3 nhánh (Độ 3)",
    4: "Bệnh động mạch vành rất nặng — Nguy cơ cao biến cố cấp (Độ 4)",
}

PTBXL_SUPERCLASS_VIETNAMESE: Dict[str, str] = {
    "NORM": "NORM — Điện tâm đồ bình thường (Normal ECG)",
    "MI": "MI — Nhồi máu cơ tim (Myocardial Infarction)",
    "STTC": "STTC — Thiếu máu cục bộ cơ tim / Biến đổi ST-T (ST/T Change)",
    "CD": "CD — Rối loạn dẫn truyền tim (Conduction Disturbance)",
    "HYP": "HYP — Phì đại cơ tim (Myocardial Hypertrophy)",
}

MEDICAL_DISCLAIMER_VI: str = (
    "KHUYẾN CÁO Y KHOA BẮT BUỘC: Kết quả từ hệ thống Học máy chỉ phục vụ mục đích hỗ trợ "
    "sàng lọc lâm sàng và nghiên cứu, KHÔNG thay thế chẩn đoán xác định của bác sĩ chuyên khoa Tim mạch "
    "hoặc kết quả chụp cắt lớp/chụp mạch vành qua da (DSA)."
)


def get_cad_binary_label(prediction: int) -> str:
    """Return explicit clinical Vietnamese label for UCI binary CAD prediction (0 or 1)."""
    return CAD_BINARY_LABELS.get(int(prediction), CAD_BINARY_LABELS[0])


def get_cad_multiclass_label(prediction: int) -> str:
    """Return explicit clinical Vietnamese CAD severity grade for UCI 5-class output (0..4)."""
    return CAD_MULTICLASS_SEVERITY_LABELS.get(int(prediction), CAD_MULTICLASS_SEVERITY_LABELS[0])


def generate_clinical_cad_report(
    patient: Dict[str, Any],
    binary_prediction: int,
    probability: float,
    multiclass_prediction: Optional[int] = None,
    top_shap_features: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Rule-assisted Clinical Narrative Generator combining patient clinical inputs
    (cp, exang, oldpeak, thal, ca, trestbps, chol, thalach, fbs) and top SHAP contributions
    into structured Vietnamese clinical findings, recommendations, and mandatory disclaimer.
    """
    findings: List[str] = []
    recommendations: List[str] = []

    def _safe_int(val: Any, default: int) -> int:
        try:
            if val is None or (isinstance(val, float) and val != val):
                return default
            return int(float(val))
        except Exception:
            return default

    def _safe_float(val: Any, default: float) -> float:
        try:
            if val is None or (isinstance(val, float) and val != val):
                return default
            return float(val)
        except Exception:
            return default

    cp = _safe_int(patient.get("cp"), 3)
    exang = _safe_int(patient.get("exang"), 0)
    oldpeak = _safe_float(patient.get("oldpeak"), 0.0)
    slope = _safe_int(patient.get("slope"), 1)
    thal = _safe_int(patient.get("thal"), 3)
    ca = _safe_float(patient.get("ca"), 0.0)
    trestbps = _safe_float(patient.get("trestbps"), 120.0)
    chol = _safe_float(patient.get("chol"), 200.0)
    thalach = _safe_float(patient.get("thalach"), 150.0)
    fbs = _safe_int(patient.get("fbs"), 0)
    age = _safe_float(patient.get("age"), 50.0)

    # 1. Chest pain & exercise ischemia evaluation
    if cp == 1:
        findings.append("Đau thắt ngực điển hình (Typical Angina — cp=1): gợi ý thiếu máu cơ tim khi gắng sức.")
    elif cp == 2:
        findings.append("Đau ngực không điển hình (Atypical Angina — cp=2): cần theo dõi thiếu máu mạch vành.")
    elif cp == 4:
        findings.append("Hội chứng mạch vành thầm lặng / Không triệu chứng đau điển hình (Asymptomatic — cp=4): thường gặp ở bệnh nhân hẹp mạch vành mạn tính hoặc đái tháo đường.")

    if exang == 1:
        findings.append("Có cơn đau thắt ngực khởi phát khi gắng sức (Exercise-induced angina — exang=1): dấu hiệu lâm sàng đặc hiệu của suy giảm dự trữ tưới máu vành.")

    # 2. ST depression (oldpeak) & slope
    if oldpeak >= 2.0:
        findings.append(f"ST chênh xuống rõ rệt khi gắng sức (oldpeak = {oldpeak:.1f} mm >= 2.0 mm): chỉ điểm thiếu máu cơ tim dưới nội tâm mạc mức độ nặng.")
    elif oldpeak >= 1.0:
        findings.append(f"ST chênh xuống mức độ trung bình khi gắng sức (oldpeak = {oldpeak:.1f} mm): nghi ngờ thiếu máu cục bộ cơ tim.")

    if slope == 2:
        findings.append("Đoạn ST đi ngang khi đạt đỉnh gắng sức (Flat ST slope=2): giảm tưới máu cơ tim.")
    elif slope == 3:
        findings.append("Đoạn ST chúc xuống khi gắng sức (Downsloping ST slope=3): dấu hiệu điện tâm đồ nguy cơ cao của hẹp mạch vành.")

    # 3. Fluoroscopy (ca) & Thalassemia perfusion (thal)
    if ca >= 2:
        findings.append(f"Phát hiện tổn thương vôi hóa/hẹp trên {int(ca)} nhánh động mạch vành chính qua soi huỳnh quang (ca={int(ca)}): gợi ý bệnh mạch vành đa nhánh.")
    elif ca == 1:
        findings.append("Ghi nhận 1 nhánh động mạch vành chính có dấu hiệu tổn thương trên huỳnh quang (ca=1).")

    if thal == 7:
        findings.append("Khuyết xạ tưới máu có hồi phục (Reversible perfusion defect — thal=7): bằng chứng mô cơ tim còn sống nhưng bị thiếu máu cục bộ khi gắng sức.")
    elif thal == 6:
        findings.append("Khuyết xạ tưới máu cố định (Fixed perfusion defect — thal=6): gợi ý vùng sẹo nhồi máu cơ tim cũ.")

    # 4. Hemodynamic & Metabolic risk factors
    if trestbps >= 140:
        findings.append(f"Tăng huyết áp tâm thu lúc nghỉ ({trestbps:.0f} mmHg >= 140 mmHg): làm tăng hậu tải thất trái và nhu cầu oxy cơ tim.")
    if chol >= 240:
        findings.append(f"Rối loạn lipid máu / Tăng Cholesterol toàn phần ({chol:.0f} mg/dL >= 240 mg/dL): yếu tố thúc đẩy mảng xơ vữa mạch vành.")
    if fbs == 1:
        findings.append("Đường huyết lúc đói cao (FBS > 120 mg/dL): nguy cơ tổn thương vi mạch và xơ vữa lan tỏa.")

    max_pred_hr = max(220.0 - age, 100.0)
    if thalach < 0.70 * max_pred_hr:
        findings.append(f"Suy giảm đáp ứng tần số tim tối đa khi gắng sức (thalach = {thalach:.0f} bpm < 70% tần số tim dự kiến): nghi ngờ suy nút xoang hoặc giới hạn gắng sức do thiếu máu.")

    if not findings:
        findings.append("Các chỉ số huyết động, điện tâm đồ gắng sức và chuyển hóa nằm trong giới hạn sinh lý ổn định.")

    # 5. Integrate SHAP explanation context
    shap_summary_notes: List[str] = []
    if top_shap_features:
        pos_feats = [f["feature"] for f in top_shap_features if f.get("shap_value", 0.0) > 0][:3]
        neg_feats = [f["feature"] for f in top_shap_features if f.get("shap_value", 0.0) < 0][:2]
        if pos_feats:
            shap_summary_notes.append(f"Các yếu tố SHAP làm tăng nguy cơ mạnh nhất trên hồ sơ này: {', '.join(pos_feats)}.")
        if neg_feats:
            shap_summary_notes.append(f"Các yếu tố SHAP giúp giảm thiểu nguy cơ: {', '.join(neg_feats)}.")

    # 6. Non-diagnostic clinical screening recommendations
    if binary_prediction == 1 or probability >= 0.41:
        recommendations.append("Khuyến nghị hội chẩn chuyên khoa Nội Tim mạch để đánh giá chỉ định siêu âm tim gắng sức hoặc chụp MSCT động mạch vành.")
        if oldpeak >= 1.5 or ca >= 2 or thal == 7:
            recommendations.append("Ưu tiên tầm soát tổn thương đa nhánh mạch vành và đánh giá phân suất tống máu thất trái (LVEF).")
        if trestbps >= 140 or chol >= 200 or fbs == 1:
            recommendations.append("Kiểm soát tích cực các yếu tố nguy cơ tim mạch chuyển hóa (Huyết áp mục tiêu < 130/80 mmHg, xét nghiệm bộ mỡ máu LDL-C/HbA1c).")
    else:
        recommendations.append("Nguy cơ hẹp động mạch vành có ý nghĩa hiện tại ở mức thấp; duy trì lối sống lành mạnh và khám sức khỏe tim mạch định kỳ 6–12 tháng.")
        if trestbps >= 130 or chol >= 200:
            recommendations.append("Theo dõi huyết áp và điều chỉnh chế độ ăn giảm muối, giảm chất béo bão hòa.")

    disease_name = get_cad_binary_label(binary_prediction)
    sev_idx = multiclass_prediction if multiclass_prediction is not None else (1 if binary_prediction == 1 else 0)
    severity_label = get_cad_multiclass_label(sev_idx)

    return {
        "disease_name": disease_name,
        "severity_label": severity_label,
        "clinical_findings": findings + shap_summary_notes,
        "recommendations": recommendations,
        "disclaimer": MEDICAL_DISCLAIMER_VI,
    }
