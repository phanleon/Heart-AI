"""Unit tests for Phase 5 & Phase 6: Trained pipelines, probability bounds, Softmax sum=1.0, clinical recall, and SHAP."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import (
    BEST_BINARY_PIPELINE_PATH,
    BEST_MULTI_PIPELINE_PATH,
    DATA_PROCESSED_DIR,
    METRICS_SUMMARY_PATH,
    UCI_FEATURE_COLS,
    UCI_TARGET_BINARY,
)
from src.explain import explain_single_patient


@pytest.fixture(scope="module")
def loaded_artifacts():
    bin_bundle = joblib.load(BEST_BINARY_PIPELINE_PATH)
    multi_bundle = joblib.load(BEST_MULTI_PIPELINE_PATH)
    with open(METRICS_SUMMARY_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_test.csv")
    return bin_bundle, multi_bundle, metrics, test_df


def test_binary_pipeline_probabilities_and_clinical_recall(loaded_artifacts):
    bin_bundle, _, metrics, test_df = loaded_artifacts
    pipe = bin_bundle["pipeline"]
    opt_t = bin_bundle["optimal_threshold"]

    X_test = test_df[UCI_FEATURE_COLS]
    y_test = test_df[UCI_TARGET_BINARY].to_numpy()

    probs = pipe.predict_proba(X_test)
    assert probs.shape == (len(X_test), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(len(X_test)), rtol=1e-5, atol=1e-5)

    # Verify threshold tuning achieved Recall >= 0.90 on Test set
    y_pred_tuned = (probs[:, 1] >= opt_t).astype(int)
    tp = np.sum((y_test == 1) & (y_pred_tuned == 1))
    fn = np.sum((y_test == 1) & (y_pred_tuned == 0))
    recall = tp / max(tp + fn, 1)
    assert recall >= 0.90, f"Clinical Recall on Test set ({recall:.4f}) must be >= 0.90"


def test_multiclass_pipeline_softmax_sum_to_one(loaded_artifacts):
    _, multi_bundle, _, test_df = loaded_artifacts
    pipe = multi_bundle["pipeline"]
    X_test = test_df[UCI_FEATURE_COLS]

    probs = pipe.predict_proba(X_test)
    assert probs.shape == (len(X_test), 5)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(len(X_test)), rtol=1e-5, atol=1e-5)

    preds = pipe.predict(X_test)
    assert set(np.unique(preds)).issubset({0, 1, 2, 3, 4})


def test_metrics_summary_completeness(loaded_artifacts):
    _, _, metrics, _ = loaded_artifacts
    bin_matrix = metrics["binary_benchmark_matrix"]
    reps = {row["representation"] for row in bin_matrix}
    families = {row["model_family"] for row in bin_matrix}

    assert {"raw_scaled", "pca_95", "lda"}.issubset(reps)
    assert len(families) >= 6


def test_shap_explain_single_patient_consistency(loaded_artifacts):
    bin_bundle, _, _, test_df = loaded_artifacts
    sample_patient = test_df[UCI_FEATURE_COLS].iloc[0].to_dict()

    explanation = explain_single_patient(sample_patient, pipeline_bundle=bin_bundle, top_k=5)
    assert len(explanation["top_features"]) == 5
    assert 0.0 <= explanation["predicted_probability"] <= 1.0
    # Verify SHAP additivity: sum(shap_values) + base_value == predicted_probability
    assert explanation["additivity_diff"] <= 0.02
