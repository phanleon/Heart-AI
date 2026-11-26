"""Unit tests for Track 1 Clinical CAD Reporting & Narrative Generator."""
from src.clinical_reporting import (
    CAD_BINARY_LABELS,
    CAD_MULTICLASS_SEVERITY_LABELS,
    generate_clinical_cad_report,
    get_cad_binary_label,
    get_cad_multiclass_label,
)


def test_cad_binary_and_multiclass_label_mappings():
    assert "Không ghi nhận" in get_cad_binary_label(0)
    assert "Bệnh Động Mạch Vành" in get_cad_binary_label(1)
    for grade in range(5):
        lbl = get_cad_multiclass_label(grade)
        assert f"Độ {grade}" in lbl
        assert lbl == CAD_MULTICLASS_SEVERITY_LABELS[grade]


def test_clinical_narrative_high_risk_findings():
    high_risk_patient = {
        "age": 64,
        "sex": 1,
        "cp": 4,
        "trestbps": 162,
        "chol": 288,
        "fbs": 1,
        "restecg": 2,
        "thalach": 110,
        "exang": 1,
        "oldpeak": 2.8,
        "slope": 3,
        "ca": 3,
        "thal": 7,
    }
    shap_top = [
        {"feature": "ca", "value": 3.0, "shap_value": 0.18},
        {"feature": "oldpeak", "value": 2.8, "shap_value": 0.14},
    ]
    report = generate_clinical_cad_report(
        patient=high_risk_patient,
        binary_prediction=1,
        probability=0.91,
        multiclass_prediction=3,
        top_shap_features=shap_top,
    )
    assert report["disease_name"] == CAD_BINARY_LABELS[1]
    assert report["severity_label"] == CAD_MULTICLASS_SEVERITY_LABELS[3]
    assert len(report["clinical_findings"]) >= 5
    assert any("ST chênh xuống" in f for f in report["clinical_findings"])
    assert any("SHAP" in f for f in report["clinical_findings"])
    assert len(report["recommendations"]) >= 2
    assert "KHUYẾN CÁO Y KHOA" in report["disclaimer"]
