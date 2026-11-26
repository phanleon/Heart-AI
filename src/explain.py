"""Phase 6: Explainable AI (SHAP) wrapper for Global Summary & Local Single-Patient Waterfall explanations."""
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import ARTIFACTS_DIR, BEST_BINARY_PIPELINE_PATH, DATA_PROCESSED_DIR, UCI_FEATURE_COLS


def _extract_preprocessor_and_estimator(pipeline_bundle: Any):
    """Extract (preprocessor, classifier, feature_names, background_X) from saved bundle or Pipeline."""
    if isinstance(pipeline_bundle, dict):
        pipe = pipeline_bundle["pipeline"]
        bg_X = pipeline_bundle.get("background_X")
        feat_names = pipeline_bundle.get("feature_names")
    else:
        pipe = pipeline_bundle
        bg_X = None
        feat_names = None

    # Standard pipeline structure: ('preprocess', Pipeline) or flattened steps -> optional ('dim_red', ...) -> ('clf', estimator)
    pre_steps = []
    clf = None
    for name, step in pipe.steps:
        if name == "clf":
            clf = step
        elif name != "smote":
            pre_steps.append((name, step))

    from sklearn.pipeline import Pipeline as SkPipeline
    pre_pipe = SkPipeline(pre_steps) if pre_steps else None

    if feat_names is None and pre_pipe is not None:
        if "encode_scale" in pre_pipe.named_steps:
            enc = pre_pipe.named_steps["encode_scale"]
            if hasattr(enc, "get_feature_names_out"):
                feat_names = enc.get_feature_names_out()
        elif "preprocess" in pre_pipe.named_steps:
            enc = pre_pipe.named_steps["preprocess"].named_steps.get("encode_scale")
            if enc is not None and hasattr(enc, "get_feature_names_out"):
                feat_names = enc.get_feature_names_out()

    return pipe, pre_pipe, clf, feat_names, bg_X


def compute_shap_values_for_matrix(
    clf: Any,
    X_transformed: np.ndarray,
    background_X: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Compute SHAP values and base_value for positive class (binary class 1) using the appropriate
    SHAP explainer (TreeExplainer, LinearExplainer, or KernelExplainer / Permutation Explainer)
    such that sum(shap_values) + base_value matches the model output.
    """
    clf_name = clf.__class__.__name__.lower()

    # Handle CalibratedClassifierCV or wrapped estimators via probability prediction function
    def predict_pos_prob(X_arr: np.ndarray) -> np.ndarray:
        return clf.predict_proba(X_arr)[:, 1]

    # Try LinearExplainer or TreeExplainer if applicable, otherwise exact Kernel/Additive on probability
    if any(k in clf_name for k in ["xgb", "lgbm", "randomforest", "gradientboosting"]):
        try:
            explainer = shap.TreeExplainer(clf, data=background_X, model_output="probability")
            sv = explainer.shap_values(X_transformed)
            ev = explainer.expected_value
            if isinstance(sv, list):
                sv = sv[1]
                ev = ev[1] if isinstance(ev, (list, np.ndarray)) else ev
            elif sv.ndim == 3:
                sv = sv[:, :, 1]
                ev = ev[1] if isinstance(ev, (list, np.ndarray)) else ev
            return np.asarray(sv, dtype=float), float(np.asarray(ev).ravel()[0])
        except Exception:
            pass

    if "logisticregression" in clf_name and hasattr(clf, "coef_"):
        try:
            explainer = shap.LinearExplainer(clf, background_X)
            sv = explainer.shap_values(X_transformed)
            ev = explainer.expected_value
            if isinstance(sv, list):
                sv = sv[1]
            return np.asarray(sv, dtype=float), float(np.asarray(ev).ravel()[0])
        except Exception:
            pass

    # Universal probability-space KernelExplainer (fast on 20-30 background medoids)
    bg_summary = shap.kmeans(background_X, min(15, len(background_X)))
    k_explainer = shap.KernelExplainer(predict_pos_prob, bg_summary)
    sv = k_explainer.shap_values(X_transformed, silent=True)
    ev = k_explainer.expected_value
    if isinstance(sv, list):
        sv = sv[0]
    return np.asarray(sv, dtype=float), float(np.asarray(ev).ravel()[0])


def explain_single_patient(
    patient_data: Union[Dict[str, Any], pd.DataFrame],
    pipeline_bundle: Optional[Any] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Explain a single patient's cardiovascular disease risk prediction.
    Returns Top-K contributing features (positive/negative SHAP values), base_value,
    model_output_probability, and verifies additive consistency.
    """
    if pipeline_bundle is None:
        pipeline_bundle = joblib.load(BEST_BINARY_PIPELINE_PATH)

    pipe, pre_pipe, clf, feat_names, bg_X = _extract_preprocessor_and_estimator(pipeline_bundle)

    if isinstance(patient_data, dict):
        df_patient = pd.DataFrame([patient_data])
    else:
        df_patient = patient_data.iloc[[0]].copy()

    # Ensure all UCI_FEATURE_COLS exist
    for c in UCI_FEATURE_COLS:
        if c not in df_patient.columns:
            df_patient[c] = np.nan
    df_patient = df_patient[UCI_FEATURE_COLS]

    if bg_X is None:
        train_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_train.csv")
        bg_X = pre_pipe.transform(train_df[UCI_FEATURE_COLS][:100])

    X_trans = pre_pipe.transform(df_patient)
    if feat_names is None or len(feat_names) != X_trans.shape[1]:
        feat_names = [f"feature_{i}" for i in range(X_trans.shape[1])]

    # Compute SHAP values in probability space using KernelExplainer/TreeExplainer so sum(shap) + base == prob
    bg_summary = shap.kmeans(bg_X, min(16, len(bg_X)))
    def pred_fn(X_in: np.ndarray) -> np.ndarray:
        return clf.predict_proba(X_in)[:, 1]

    explainer = shap.KernelExplainer(pred_fn, bg_summary)
    shap_vals = np.asarray(explainer.shap_values(X_trans, silent=True), dtype=float).ravel()
    base_val = float(np.asarray(explainer.expected_value).ravel()[0])
    pred_prob = float(pipe.predict_proba(df_patient)[0, 1])

    shap_sum_plus_base = float(base_val + np.sum(shap_vals))

    # Build sorted list by absolute SHAP magnitude
    items = []
    for fname, fval, sval in zip(feat_names, X_trans.ravel(), shap_vals):
        items.append({
            "feature": str(fname),
            "value": round(float(fval), 4),
            "shap_value": round(float(sval), 5),
            "impact_direction": "increases_risk" if sval >= 0 else "decreases_risk",
        })

    items_sorted = sorted(items, key=lambda d: abs(d["shap_value"]), reverse=True)
    top_features = items_sorted[:top_k]

    return {
        "base_value": round(base_val, 5),
        "predicted_probability": round(pred_prob, 5),
        "shap_sum_plus_base": round(shap_sum_plus_base, 5),
        "additivity_diff": round(abs(pred_prob - shap_sum_plus_base), 6),
        "top_features": top_features,
        "all_features": items_sorted,
    }


def generate_global_shap_summary_plot(
    pipeline_bundle: Optional[Any] = None,
    output_path: Path = ARTIFACTS_DIR / "shap_global_summary.png",
    max_samples: int = 80,
) -> Dict[str, Any]:
    """Generate and save Global SHAP Summary Plot on Test set and return mean(|SHAP|) rankings."""
    if pipeline_bundle is None:
        pipeline_bundle = joblib.load(BEST_BINARY_PIPELINE_PATH)

    pipe, pre_pipe, clf, feat_names, bg_X = _extract_preprocessor_and_estimator(pipeline_bundle)
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_test.csv")
    X_test_raw = test_df[UCI_FEATURE_COLS].iloc[:max_samples]
    X_test_trans = pre_pipe.transform(X_test_raw)

    if bg_X is None:
        train_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_train.csv")
        bg_X = pre_pipe.transform(train_df[UCI_FEATURE_COLS][:100])

    if feat_names is None or len(feat_names) != X_test_trans.shape[1]:
        feat_names = [f"feature_{i}" for i in range(X_test_trans.shape[1])]

    shap_matrix, base_val = compute_shap_values_for_matrix(clf, X_test_trans, bg_X)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_matrix, X_test_trans, feature_names=feat_names, show=False)
    plt.title("Global SHAP Feature Importance Summary (Cardiovascular Risk)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    ranking = sorted(
        [{"feature": str(f), "mean_abs_shap": round(float(m), 5)} for f, m in zip(feat_names, mean_abs)],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )
    return {
        "base_value": round(base_val, 5),
        "global_feature_ranking": ranking[:10],
        "plot_path": str(output_path),
    }
