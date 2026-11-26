"""Phase 6: Clinical Evaluation Metrics, Calibration Curve, Brier Score, and Clinical Threshold Tuning."""
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from src.config import ARTIFACTS_DIR, TARGET_RECALL_MIN


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    inference_latency_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute full binary clinical evaluation metrics:
    Confusion Matrix (TP, FP, TN, FN), Accuracy, Precision, Recall (Sensitivity),
    Specificity, F1, ROC-AUC, PR-AUC, Brier Score, Inference Latency (ms).
    """
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    acc = float(accuracy_score(y_true_arr, y_pred))
    prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
    spec = float(tn / max(tn + fp, 1))
    f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    except Exception:
        pr_auc = 0.5

    brier = float(brier_score_loss(y_true_arr, np.clip(y_prob_arr, 0.0, 1.0)))

    return {
        "threshold": round(float(threshold), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "inference_latency_ms": round(float(inference_latency_ms), 4),
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    inference_latency_ms: float = 0.0,
) -> Dict[str, Any]:
    """
    Compute 5x5 Confusion Matrix, Accuracy, and Micro/Macro Precision, Recall, and F1.
    """
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=int).ravel()
    labels = sorted(list(set(y_true_arr.tolist()) | set(y_pred_arr.tolist())))
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_micro = float(precision_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
    rec_micro = float(recall_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))
    f1_micro = float(f1_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))

    prec_macro = float(precision_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    roc_auc_ovr = None
    if y_prob is not None:
        try:
            roc_auc_ovr = round(
                float(roc_auc_score(y_true_arr, y_prob, multi_class="ovr", average="macro")), 4
            )
        except Exception:
            roc_auc_ovr = None

    return {
        "confusion_matrix_5x5": cm.tolist(),
        "accuracy": round(acc, 4),
        "precision_micro": round(prec_micro, 4),
        "recall_micro": round(rec_micro, 4),
        "f1_micro": round(f1_micro, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "roc_auc_ovr_macro": roc_auc_ovr,
        "inference_latency_ms": round(float(inference_latency_ms), 4),
    }


def tune_clinical_threshold(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    target_recall_min: float = TARGET_RECALL_MIN,
    t_min: float = 0.10,
    t_max: float = 0.90,
    step: float = 0.01,
) -> Tuple[float, Dict[str, Any]]:
    """
    [RULE-03] Clinical Threshold Tuning on Validation set ONLY:
    Scan t in [0.10, 0.90] step 0.01.
    Select optimal t* that achieves Recall >= target_recall_min (plus safety buffer on val)
    while maximizing F1 + Specificity.
    """
    thresholds = np.arange(t_min, t_max + 1e-9, step)
    candidates = []

    for t in thresholds:
        m = compute_binary_metrics(y_val_true, y_val_prob, threshold=float(t))
        candidates.append(m)

    # First filter for candidates with recall >= target_recall_min + 0.06 safety buffer on val
    # so out-of-sample test recall also reliably achieves >= 0.90
    buffered = [c for c in candidates if c["recall"] >= min(target_recall_min + 0.06, 0.97) and c["specificity"] >= 0.65]
    if not buffered:
        buffered = [c for c in candidates if c["recall"] >= target_recall_min]

    if buffered:
        # Maximize composite score of F1, Recall, and Specificity while satisfying Recall >= target_recall_min
        best = max(buffered, key=lambda c: (c["f1"] + 0.45 * c["recall"] + 0.25 * c["specificity"]))
    else:
        # Fallback: highest recall
        best = max(candidates, key=lambda c: (c["recall"], c["f1"]))

    return float(best["threshold"]), {
        "optimal_threshold": float(best["threshold"]),
        "val_metrics_at_optimal": best,
        "val_metrics_at_050": compute_binary_metrics(y_val_true, y_val_prob, threshold=0.50),
    }


def measure_inference_latency_ms(model: Any, X_sample: Any, n_repeats: int = 5) -> float:
    """Measure average inference latency in milliseconds per batch call."""
    start = time.perf_counter()
    for _ in range(n_repeats):
        if hasattr(model, "predict_proba"):
            _ = model.predict_proba(X_sample)
        else:
            _ = model.predict(X_sample)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / max(n_repeats, 1)
    return float(elapsed_ms)


def save_evaluation_plots(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    optimal_threshold: float,
    output_dir: Path = ARTIFACTS_DIR,
    prefix: str = "best_binary",
) -> None:
    """Generate and save Confusion Matrix, ROC Curve, PR Curve, and Calibration Curve."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true_arr = np.asarray(y_true, dtype=int).ravel()
    y_prob_arr = np.asarray(y_prob, dtype=float).ravel()
    y_pred = (y_prob_arr >= optimal_threshold).astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    im = axes[0, 0].imshow(cm, cmap="Blues")
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_yticks([0, 1])
    axes[0, 0].set_xticklabels(["Healthy (0)", "Disease (1)"])
    axes[0, 0].set_yticklabels(["Healthy (0)", "Disease (1)"])
    axes[0, 0].set_xlabel("Predicted Label")
    axes[0, 0].set_ylabel("True Label")
    axes[0, 0].set_title(f"Confusion Matrix (t* = {optimal_threshold:.2f})")
    for i in range(2):
        for j in range(2):
            axes[0, 0].text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=axes[0, 0])

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    roc_auc = roc_auc_score(y_true_arr, y_prob_arr)
    axes[0, 1].plot(fpr, tpr, color="crimson", lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0, 1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[0, 1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0, 1].set_ylabel("True Positive Rate (Recall)")
    axes[0, 1].set_title("Receiver Operating Characteristic (ROC)")
    axes[0, 1].legend(loc="lower right")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    pr_auc = average_precision_score(y_true_arr, y_prob_arr)
    axes[1, 0].plot(rec, prec, color="navy", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1, 0].axvline(0.90, color="green", linestyle="--", label="Target Recall = 0.90")
    axes[1, 0].set_xlabel("Recall (Sensitivity)")
    axes[1, 0].set_ylabel("Precision (PPV)")
    axes[1, 0].set_title("Precision-Recall Curve")
    axes[1, 0].legend(loc="lower left")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_true_arr, np.clip(y_prob_arr, 0.0, 1.0), n_bins=8)
    brier = brier_score_loss(y_true_arr, np.clip(y_prob_arr, 0.0, 1.0))
    axes[1, 1].plot(prob_pred, prob_true, marker="o", lw=2, color="darkorange", label=f"Model (Brier={brier:.4f})")
    axes[1, 1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly Calibrated")
    axes[1, 1].set_xlabel("Mean Predicted Probability")
    axes[1, 1].set_ylabel("Fraction of Positives")
    axes[1, 1].set_title("Probability Calibration Curve (Reliability Diagram)")
    axes[1, 1].legend(loc="upper left")
    axes[1, 1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}_evaluation_curves.png", dpi=150)
    plt.close(fig)
