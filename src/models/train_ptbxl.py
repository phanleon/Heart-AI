"""Track 2: PTB-XL 100Hz 12-Lead ECG 5-Disease Multi-Class Modeling, Benchmark Matrix, and SHAP Explainability."""
import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.clinical_reporting import PTBXL_SUPERCLASS_VIETNAMESE
from src.config import (
    ARTIFACTS_DIR,
    BEST_PTBXL_PIPELINE_PATH,
    METRICS_SUMMARY_PATH,
    PTBXL_IDX_TO_CLASS,
    PTBXL_METRICS_SUMMARY_PATH,
    PTBXL_SUPERCLASSES,
    RANDOM_STATE,
)
from src.dim_reduction import SafeLDATransformer
from src.models.scratch_models import SoftmaxRegressionScratch
from src.ptbxl_pipeline import (
    build_or_load_ptbxl_feature_dataset,
    get_ptbxl_splits,
    run_ptbxl_dimensionality_reduction,
)

warnings.filterwarnings("ignore")


def compute_ptbxl_5class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    fit_time_sec: float = 0.0,
    predict_time_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute full 5-disease multi-class evaluation metrics on PTB-XL:
    - 5x5 Confusion Matrix
    - Accuracy
    - Micro-Precision, Micro-Recall, Micro-F1
    - Macro-Precision, Macro-Recall, Macro-F1
    - Multi-class OvR Macro ROC-AUC
    - Per-class Precision, Recall, and F1 for NORM, MI, STTC, CD, HYP
    """
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=int).ravel()
    labels = list(range(len(PTBXL_SUPERCLASSES)))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    prec_micro = float(precision_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
    rec_micro = float(recall_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
    f1_micro = float(f1_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))

    prec_macro = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    try:
        roc_auc_ovr = float(roc_auc_score(y_true_arr, y_prob, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc_ovr = 0.5

    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )
    per_class = {}
    for idx, sc_name in enumerate(PTBXL_SUPERCLASSES):
        per_class[sc_name] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    return {
        "confusion_matrix_5x5": cm.tolist(),
        "class_names": PTBXL_SUPERCLASSES,
        "accuracy": round(acc, 4),
        "precision_micro": round(prec_micro, 4),
        "recall_micro": round(rec_micro, 4),
        "f1_micro": round(f1_micro, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "roc_auc_ovr_macro": round(roc_auc_ovr, 4),
        "per_class": per_class,
        "fit_time_sec": round(float(fit_time_sec), 4),
        "predict_time_ms": round(float(predict_time_ms), 4),
    }


def _build_ptbxl_pipeline(rep_name: str, estimator: Any) -> SkPipeline:
    """
    Build anti-leakage PTB-XL pipeline:
    SimpleImputer(median) -> StandardScaler() -> optional PCA(0.95) / SafeLDATransformer(4) -> Estimator.
    """
    steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if rep_name == "pca_95":
        steps.append(("dim_red", PCA(n_components=0.95, svd_solver="full", random_state=RANDOM_STATE)))
    elif rep_name == "lda_4d":
        steps.append(("dim_red", SafeLDATransformer(max_components=4)))
    steps.append(("clf", estimator))
    return SkPipeline(steps)


def save_ptbxl_confusion_matrix_plot(
    cm: List[List[int]],
    model_label: str,
    output_path: Path = ARTIFACTS_DIR / "ptbxl_confusion_matrix.png",
) -> None:
    """Plot and save 5x5 Confusion Matrix for PTB-XL Test Fold 10."""
    cm_arr = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(range(len(PTBXL_SUPERCLASSES)))
    ax.set_yticks(range(len(PTBXL_SUPERCLASSES)))
    ax.set_xticklabels(PTBXL_SUPERCLASSES, fontweight="bold")
    ax.set_yticklabels(PTBXL_SUPERCLASSES, fontweight="bold")
    ax.set_xlabel("Predicted Diagnostic Superclass")
    ax.set_ylabel("True Diagnostic Superclass (Test Fold 10)")
    ax.set_title(f"PTB-XL 5-Disease Confusion Matrix ({model_label})")

    max_val = max(int(cm_arr.max()), 1)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = cm_arr[i, j]
            color = "white" if val > 0.55 * max_val else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    plt.colorbar(im, ax=ax)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_ptbxl_shap_summary_plot(
    best_pipe: SkPipeline,
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    feature_cols: List[str],
    output_path: Path = ARTIFACTS_DIR / "ptbxl_shap_summary.png",
) -> List[Dict[str, Any]]:
    """Compute and save Global SHAP / Feature Importance plot on PTB-XL 12-Lead ECG features."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clf = best_pipe.named_steps["clf"]
    pre_steps = [(n, s) for n, s in best_pipe.steps if n != "clf"]
    pre_pipe = SkPipeline(pre_steps)

    X_tr_trans = pre_pipe.transform(X_train_raw.iloc[:120])
    X_te_trans = pre_pipe.transform(X_test_raw.iloc[:80])

    if "dim_red" in pre_pipe.named_steps:
        feat_names = [f"component_{i+1}" for i in range(X_te_trans.shape[1])]
    else:
        feat_names = list(feature_cols)

    clf_name = clf.__class__.__name__.lower()
    top_ranking: List[Dict[str, Any]] = []

    try:
        if any(k in clf_name for k in ["lgbm", "xgb", "randomforest"]):
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_te_trans)
            if isinstance(sv, list):
                # Average absolute SHAP across 5 classes
                mean_abs = np.mean([np.mean(np.abs(s), axis=0) for s in sv], axis=0)
                sv_plot = sv[1]  # MI class for beeswarm
            elif sv.ndim == 3:
                mean_abs = np.mean(np.abs(sv), axis=(0, 2))
                sv_plot = sv[:, :, 1]
            else:
                mean_abs = np.mean(np.abs(sv), axis=0)
                sv_plot = sv

            plt.figure(figsize=(10, 6))
            shap.summary_plot(sv_plot, X_te_trans, feature_names=feat_names, max_display=18, show=False)
            plt.title("PTB-XL 12-Lead ECG Global SHAP Feature Importance")
            plt.tight_layout()
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
            plt.close()
        else:
            bg = shap.kmeans(X_tr_trans, 12)
            explainer = shap.KernelExplainer(clf.predict_proba, bg)
            sv = explainer.shap_values(X_te_trans[:25], silent=True)
            if isinstance(sv, list):
                mean_abs = np.mean([np.mean(np.abs(s), axis=0) for s in sv], axis=0)
            elif sv.ndim == 3:
                mean_abs = np.mean(np.abs(sv), axis=(0, 2))
            else:
                mean_abs = np.mean(np.abs(sv), axis=0)

            top_idx = np.argsort(mean_abs)[::-1][:18]
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.barh([feat_names[i] for i in reversed(top_idx)], [mean_abs[i] for i in reversed(top_idx)], color="crimson")
            ax.set_xlabel("Mean |SHAP Value| Across 5 ECG Diseases")
            ax.set_title("PTB-XL 12-Lead ECG Global SHAP Feature Importance (Top 18)")
            fig.tight_layout()
            fig.savefig(output_path, dpi=150)
            plt.close(fig)

        for fname, val in zip(feat_names, mean_abs):
            top_ranking.append({"feature": str(fname), "mean_abs_shap": round(float(val), 5)})
        top_ranking.sort(key=lambda d: d["mean_abs_shap"], reverse=True)
    except Exception:
        # Fallback feature importance bar chart
        if hasattr(clf, "feature_importances_"):
            imp = np.asarray(clf.feature_importances_, dtype=float)
        else:
            imp = np.var(X_te_trans, axis=0)
        top_idx = np.argsort(imp)[::-1][:18]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh([feat_names[i] for i in reversed(top_idx)], [imp[i] for i in reversed(top_idx)], color="steelblue")
        ax.set_title("PTB-XL 12-Lead ECG Top Feature Importances")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        top_ranking = [{"feature": str(feat_names[i]), "mean_abs_shap": round(float(imp[i]), 5)} for i in top_idx]

    return top_ranking[:15]


def run_ptbxl_training_and_benchmark() -> Dict[str, Any]:
    """
    Execute Track 2 end-to-end:
    - Load PTB-XL 12-lead ECG feature dataset (Folds 1-8 Train, Fold 9 Val, Fold 10 Test).
    - Run dimensionality reduction (PCA, TruncatedSVD, LDA 4D).
    - Train & evaluate all 7+ model families across Raw Scaled, PCA (95%), and LDA (4D):
      1. SoftmaxRegressionScratch (pure NumPy with softmax_stable)
      2. LogisticRegression (multinomial Softmax)
      3. k-NN (odd k=11, distance-weighted)
      4. GaussianNB
      5. Multi-class SVM (RBF + Platt probability calibration)
      6. MLPClassifier (2 hidden layers 128x64, ReLU, early stopping)
      7. LightGBM (SOTA gradient boosting)
      8. XGBoost (SOTA gradient boosting)
    - Save best_ptbxl_pipeline.joblib, ptbxl_metrics_summary.json, confusion matrix & SHAP plots.
    """
    df_feat, feature_cols, audit_report = build_or_load_ptbxl_feature_dataset()
    dim_report = run_ptbxl_dimensionality_reduction(df_feat, feature_cols)

    (X_train, y_train, train_df), (X_val, y_val, val_df), (X_test, y_test, test_df) = get_ptbxl_splits(
        df_feat, feature_cols
    )

    def _build_models() -> List[Tuple[str, Any]]:
        return [
            (
                "SoftmaxRegressionScratch",
                SoftmaxRegressionScratch(
                    learning_rate=0.06,
                    epochs=700,
                    l2_lambda=0.008,
                    batch_size=64,
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "LogisticRegression_Softmax",
                LogisticRegression(
                    C=0.5,
                    max_iter=800,
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "k-NN",
                KNeighborsClassifier(
                    n_neighbors=11,
                    weights="distance",
                    metric="manhattan",
                    n_jobs=-1,
                ),
            ),
            (
                "GaussianNB",
                GaussianNB(var_smoothing=1e-5),
            ),
            (
                "SVM_RBF_Calibrated",
                CalibratedClassifierCV(
                    estimator=SVC(C=2.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=RANDOM_STATE),
                    method="sigmoid",
                    cv=3,
                ),
            ),
            (
                "MLP_128x64",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    alpha=1e-2,
                    early_stopping=True,
                    max_iter=400,
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "LightGBM",
                LGBMClassifier(
                    n_estimators=180,
                    max_depth=6,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=RANDOM_STATE,
                    verbose=-1,
                    n_jobs=1,
                ),
            ),
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=180,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                ),
            ),
        ]

    representations = ["raw_scaled", "pca_95", "lda_4d"]
    benchmark_matrix: List[Dict[str, Any]] = []
    scratch_loss_check: Dict[str, Any] = {}

    best_val_score = -1.0
    best_pipe: Optional[SkPipeline] = None
    best_entry: Optional[Dict[str, Any]] = None

    for rep_name in representations:
        for model_name, estimator in _build_models():
            pipe = _build_ptbxl_pipeline(rep_name, estimator)

            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            fit_sec = time.perf_counter() - t0

            if model_name == "SoftmaxRegressionScratch" and rep_name == "raw_scaled":
                clf_s = pipe.named_steps["clf"]
                scratch_loss_check = {
                    "initial_loss": round(float(clf_s.loss_history_[0]), 5),
                    "final_loss": round(float(clf_s.loss_history_[-1]), 5),
                    "converged": bool(clf_s.loss_history_[-1] < clf_s.loss_history_[0]),
                }

            val_pred = pipe.predict(X_val)
            val_prob = pipe.predict_proba(X_val)

            t1 = time.perf_counter()
            test_prob = pipe.predict_proba(X_test)
            test_pred = np.argmax(test_prob, axis=1)
            pred_ms = (time.perf_counter() - t1) * 1000.0

            val_metrics = compute_ptbxl_5class_metrics(y_val, val_pred, val_prob, fit_sec, pred_ms)
            test_metrics = compute_ptbxl_5class_metrics(y_test, test_pred, test_prob, fit_sec, pred_ms)

            entry = {
                "model_family": model_name,
                "representation": rep_name,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
            }
            benchmark_matrix.append(entry)

            # Prioritize raw_scaled models with highest Validation Macro-F1 + Micro-F1 + OvR ROC-AUC
            val_composite = (
                0.45 * val_metrics["f1_macro"]
                + 0.35 * val_metrics["f1_micro"]
                + 0.20 * val_metrics["roc_auc_ovr_macro"]
                + (0.04 if rep_name == "raw_scaled" else 0.0)
            )
            if val_composite > best_val_score:
                best_val_score = val_composite
                best_pipe = pipe
                best_entry = entry

    assert best_pipe is not None and best_entry is not None

    # Save 5x5 Confusion Matrix plot & SHAP plot for best PTB-XL model
    save_ptbxl_confusion_matrix_plot(
        best_entry["test_metrics"]["confusion_matrix_5x5"],
        model_label=f"{best_entry['model_family']} ({best_entry['representation']})",
    )
    top_shap_features = save_ptbxl_shap_summary_plot(best_pipe, X_train, X_test, feature_cols)

    # Cache 25 representative Test Fold 10 samples (5 per disease class) for instant live demo in API & Streamlit UI
    demo_samples: Dict[str, Any] = {}
    for sc_name in PTBXL_SUPERCLASSES:
        sub_te = test_df[test_df["superclass"] == sc_name].head(5)
        for _, r in sub_te.iterrows():
            eid = int(r["ecg_id"])
            demo_samples[str(eid)] = {
                "ecg_id": eid,
                "patient_id": int(r["patient_id"]),
                "strat_fold": int(r["strat_fold"]),
                "true_superclass": str(r["superclass"]),
                "true_disease_vi": PTBXL_SUPERCLASS_VIETNAMESE[str(r["superclass"])],
                "filename_lr": str(r["filename_lr"]),
                "features": {c: float(r[c]) if pd.notna(r[c]) else 0.0 for c in feature_cols},
            }

    ptbxl_bundle = {
        "pipeline": best_pipe,
        "model_family": best_entry["model_family"],
        "representation": best_entry["representation"],
        "feature_cols": feature_cols,
        "class_names": PTBXL_SUPERCLASSES,
        "class_labels_vi": PTBXL_SUPERCLASS_VIETNAMESE,
        "val_metrics": best_entry["val_metrics"],
        "test_metrics": best_entry["test_metrics"],
        "top_shap_features": top_shap_features,
        "demo_test_fold10_samples": demo_samples,
    }
    joblib.dump(ptbxl_bundle, BEST_PTBXL_PIPELINE_PATH)

    summary_payload = {
        "audit_report": audit_report,
        "dimensionality_reduction": dim_report,
        "scratch_softmax_verification": scratch_loss_check,
        "best_ptbxl_model": {
            "model_family": best_entry["model_family"],
            "representation": best_entry["representation"],
            "val_metrics": best_entry["val_metrics"],
            "test_metrics": best_entry["test_metrics"],
        },
        "top_shap_features": top_shap_features,
        "benchmark_matrix": benchmark_matrix,
    }
    with open(PTBXL_METRICS_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # Also enrich artifacts/metrics_summary.json with explicit UCI 5x5 best multiclass info & PTB-XL summary
    if METRICS_SUMMARY_PATH.exists():
        with open(METRICS_SUMMARY_PATH, "r", encoding="utf-8") as f:
            main_metrics = json.load(f)
        if main_metrics.get("multiclass_benchmark_matrix"):
            best_uci_multi = max(
                main_metrics["multiclass_benchmark_matrix"],
                key=lambda x: x["val_metrics"]["f1_macro"] + 0.5 * x["val_metrics"]["f1_micro"],
            )
            main_metrics["best_uci_multiclass_model"] = best_uci_multi
        main_metrics["ptbxl_5disease_summary"] = summary_payload["best_ptbxl_model"]
        with open(METRICS_SUMMARY_PATH, "w", encoding="utf-8") as f:
            json.dump(main_metrics, f, indent=2)

    return summary_payload


if __name__ == "__main__":
    res = run_ptbxl_training_and_benchmark()
    print("Best PTB-XL 5-Disease Model:", json.dumps(res["best_ptbxl_model"], indent=2))
