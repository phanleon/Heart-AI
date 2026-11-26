"""Phase 7 (Upgraded Dual-Track): FastAPI REST Backend serving Track 1 CAD Diagnosis + XAI and Track 2 PTB-XL 12-Lead ECG 5-Disease Diagnosis."""
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from api.schemas import (
    BinaryPredictionResponse,
    ECGPredictionRequest,
    ECGPredictionResponse,
    ExplainResponse,
    MulticlassPredictionResponse,
    PatientRecordInput,
)
from src.clinical_reporting import (
    MEDICAL_DISCLAIMER_VI,
    PTBXL_SUPERCLASS_VIETNAMESE,
    generate_clinical_cad_report,
    get_cad_binary_label,
    get_cad_multiclass_label,
)
from src.config import (
    BEST_BINARY_PIPELINE_PATH,
    BEST_MULTI_PIPELINE_PATH,
    BEST_PTBXL_PIPELINE_PATH,
    PTBXL_SUPERCLASSES,
    UCI_FEATURE_COLS,
)
from src.explain import explain_single_patient
from src.ptbxl_pipeline import extract_12lead_signal_features

app = FastAPI(
    title="Dual-Track Cardiovascular Disease Diagnosis & PTB-XL 12-Lead ECG API",
    description=(
        "Track 1: Clinical Coronary Artery Disease (CAD) Screening, 5-Grade Severity & SHAP Narrative Report. "
        "Track 2: PTB-XL 100Hz 12-Lead ECG 5-Disease Superclass Diagnosis (NORM, MI, STTC, CD, HYP)."
    ),
    version="2.0.0",
)

_MODEL_CACHE: Dict[str, Any] = {}


def get_loaded_models() -> Dict[str, Any]:
    """Lazy-load trained binary, multi-class, and PTB-XL ECG pipeline artifacts."""
    if "binary" not in _MODEL_CACHE and BEST_BINARY_PIPELINE_PATH.exists():
        _MODEL_CACHE["binary"] = joblib.load(BEST_BINARY_PIPELINE_PATH)
    if "multiclass" not in _MODEL_CACHE and BEST_MULTI_PIPELINE_PATH.exists():
        _MODEL_CACHE["multiclass"] = joblib.load(BEST_MULTI_PIPELINE_PATH)
    if "ptbxl" not in _MODEL_CACHE and BEST_PTBXL_PIPELINE_PATH.exists():
        _MODEL_CACHE["ptbxl"] = joblib.load(BEST_PTBXL_PIPELINE_PATH)
    return _MODEL_CACHE


def _patient_to_dataframe(patient: PatientRecordInput) -> pd.DataFrame:
    data = patient.model_dump()
    if data.get("ap_hi") is not None:
        data["trestbps"] = data["ap_hi"]
    row = {col: data[col] for col in UCI_FEATURE_COLS}
    return pd.DataFrame([row])


@app.get("/health")
def health_check() -> Dict[str, Any]:
    models = get_loaded_models()
    loaded = ("binary" in models) and ("multiclass" in models)
    return {
        "status": "ok",
        "models_loaded": loaded,
        "ptbxl_loaded": "ptbxl" in models,
    }


@app.post("/predict/binary", response_model=BinaryPredictionResponse)
def predict_binary(patient: PatientRecordInput) -> BinaryPredictionResponse:
    models = get_loaded_models()
    if "binary" not in models:
        raise HTTPException(status_code=503, detail="Binary pipeline artifact is not loaded.")

    bundle = models["binary"]
    pipe = bundle["pipeline"]
    threshold = float(bundle.get("optimal_threshold", 0.5))
    model_family = str(bundle.get("model_family", "BestBinaryPipeline"))

    df = _patient_to_dataframe(patient)
    prob = float(pipe.predict_proba(df)[0, 1])
    pred = int(prob >= threshold)

    multi_pred = None
    if "multiclass" in models:
        multi_pred = int(models["multiclass"]["pipeline"].predict(df)[0])

    if prob < threshold * 0.75:
        risk_level = "Low"
    elif prob < max(threshold * 1.35, 0.65):
        risk_level = "Medium"
    else:
        risk_level = "High"

    report = generate_clinical_cad_report(
        patient=df.iloc[0].to_dict(),
        binary_prediction=pred,
        probability=prob,
        multiclass_prediction=multi_pred,
    )

    return BinaryPredictionResponse(
        prediction=pred,
        probability=round(prob, 4),
        risk_level=risk_level,
        threshold_used=round(threshold, 4),
        model_family=model_family,
        disease_name=report["disease_name"],
        severity_label=report["severity_label"],
        clinical_findings=report["clinical_findings"],
        recommendations=report["recommendations"],
        disclaimer=report["disclaimer"],
    )


@app.post("/predict/multiclass", response_model=MulticlassPredictionResponse)
def predict_multiclass(patient: PatientRecordInput) -> MulticlassPredictionResponse:
    models = get_loaded_models()
    if "multiclass" not in models:
        raise HTTPException(status_code=503, detail="Multiclass pipeline artifact is not loaded.")

    bundle = models["multiclass"]
    pipe = bundle["pipeline"]

    df = _patient_to_dataframe(patient)
    probs_raw = pipe.predict_proba(df)[0]
    probs_list = [round(float(p), 6) for p in probs_raw]
    diff = 1.0 - sum(probs_list)
    max_idx = int(max(range(len(probs_list)), key=lambda i: probs_list[i]))
    probs_list[max_idx] = round(probs_list[max_idx] + diff, 6)

    pred_class = int(pipe.predict(df)[0])
    bin_pred = 1 if pred_class > 0 else 0
    report = generate_clinical_cad_report(
        patient=df.iloc[0].to_dict(),
        binary_prediction=bin_pred,
        probability=1.0 - probs_list[0],
        multiclass_prediction=pred_class,
    )

    return MulticlassPredictionResponse(
        prediction=pred_class,
        probabilities=probs_list,
        severity_label=get_cad_multiclass_label(pred_class),
        disease_name=get_cad_binary_label(bin_pred),
        clinical_findings=report["clinical_findings"],
        recommendations=report["recommendations"],
        disclaimer=report["disclaimer"],
    )


@app.post("/explain", response_model=ExplainResponse)
def explain_prediction(patient: PatientRecordInput) -> ExplainResponse:
    models = get_loaded_models()
    if "binary" not in models:
        raise HTTPException(status_code=503, detail="Binary pipeline artifact is not loaded.")

    df = _patient_to_dataframe(patient)
    exp = explain_single_patient(df, pipeline_bundle=models["binary"], top_k=5)
    threshold = float(models["binary"].get("optimal_threshold", 0.41))
    bin_pred = int(exp["predicted_probability"] >= threshold)
    multi_pred = int(models["multiclass"]["pipeline"].predict(df)[0]) if "multiclass" in models else None

    report = generate_clinical_cad_report(
        patient=df.iloc[0].to_dict(),
        binary_prediction=bin_pred,
        probability=exp["predicted_probability"],
        multiclass_prediction=multi_pred,
        top_shap_features=exp["top_features"],
    )

    return ExplainResponse(
        base_value=exp["base_value"],
        predicted_probability=exp["predicted_probability"],
        shap_sum_plus_base=exp["shap_sum_plus_base"],
        top_features=exp["top_features"],
        disease_name=report["disease_name"],
        severity_label=report["severity_label"],
        clinical_findings=report["clinical_findings"],
        recommendations=report["recommendations"],
        disclaimer=report["disclaimer"],
    )


@app.post("/predict/ecg", response_model=ECGPredictionResponse)
def predict_ecg_5disease(req: ECGPredictionRequest) -> ECGPredictionResponse:
    """
    Track 2 Endpoint: Predict 5 diagnostic ECG superclasses (NORM, MI, STTC, CD, HYP)
    from a PTB-XL Test Fold 10 sample ID, an extracted 12-lead feature dict, or a raw (T, 12) 100Hz waveform.
    """
    models = get_loaded_models()
    if "ptbxl" not in models:
        raise HTTPException(status_code=503, detail="PTB-XL 12-lead ECG pipeline artifact is not loaded.")

    ptb_bundle = models["ptbxl"]
    pipe = ptb_bundle["pipeline"]
    feature_cols: List[str] = ptb_bundle["feature_cols"]
    demo_samples: Dict[str, Any] = ptb_bundle.get("demo_test_fold10_samples", {})

    if req.signal_12lead is not None:
        arr = np.asarray(req.signal_12lead, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 12:
            raise HTTPException(status_code=422, detail="signal_12lead must have shape (T, 12).")
        feat_dict = extract_12lead_signal_features(arr, fs=100.0, age=req.age, sex=req.sex)
    elif req.features is not None:
        feat_dict = dict(req.features)
    elif req.ecg_id is not None:
        key = str(req.ecg_id)
        if key in demo_samples:
            feat_dict = demo_samples[key]["features"]
        else:
            raise HTTPException(
                status_code=404,
                detail=f"ecg_id={req.ecg_id} not found in cached Test Fold 10 demo records. Available IDs: {list(demo_samples.keys())[:10]}",
            )
    else:
        # Default to the first available Test Fold 10 sample if none specified
        if not demo_samples:
            raise HTTPException(status_code=422, detail="Provide ecg_id, features, or signal_12lead.")
        first_key = next(iter(demo_samples))
        feat_dict = demo_samples[first_key]["features"]

    row = {c: float(feat_dict.get(c, 0.0)) for c in feature_cols}
    df_in = pd.DataFrame([row])

    probs_raw = pipe.predict_proba(df_in)[0]
    probs_list = [round(float(p), 6) for p in probs_raw]
    diff = 1.0 - sum(probs_list)
    max_idx = int(max(range(len(probs_list)), key=lambda i: probs_list[i]))
    probs_list[max_idx] = round(probs_list[max_idx] + diff, 6)

    pred_idx = int(np.argmax(probs_list))
    pred_superclass = PTBXL_SUPERCLASSES[pred_idx]
    prob_dict = {sc: probs_list[i] for i, sc in enumerate(PTBXL_SUPERCLASSES)}

    # Compute top contributing features for this patient (z-score magnitude weighted by global SHAP importance)
    top_global = ptb_bundle.get("top_shap_features", [])
    scaler = pipe.named_steps["scaler"]
    imputer = pipe.named_steps["imputer"]
    x_scaled = scaler.transform(imputer.transform(df_in))[0]
    z_map = {col: float(x_scaled[i]) for i, col in enumerate(feature_cols)}

    top_contrib = []
    for item in top_global[:5]:
        fname = item["feature"]
        top_contrib.append({
            "feature": fname,
            "raw_value": round(float(row.get(fname, 0.0)), 4),
            "z_score": round(float(z_map.get(fname, 0.0)), 4),
            "global_shap_importance": round(float(item["mean_abs_shap"]), 5),
        })

    return ECGPredictionResponse(
        predicted_class_index=pred_idx,
        predicted_superclass=pred_superclass,
        disease_name_vi=PTBXL_SUPERCLASS_VIETNAMESE[pred_superclass],
        probabilities=prob_dict,
        probability_list=probs_list,
        top_contributing_features=top_contrib,
        model_family=str(ptb_bundle.get("model_family", "BestPTBXLPipeline")),
        disclaimer=MEDICAL_DISCLAIMER_VI,
    )
