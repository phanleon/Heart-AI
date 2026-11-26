"""Unit & integration tests for Track 2: PTB-XL 100Hz 12-Lead ECG 5-Disease Pipeline & API."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import (
    BEST_PTBXL_PIPELINE_PATH,
    PTBXL_AUDIT_REPORT_PATH,
    PTBXL_FEATURES_PARQUET_PATH,
    PTBXL_METRICS_SUMMARY_PATH,
    PTBXL_SUPERCLASSES,
)
from src.dim_reduction import SafeLDATransformer
from src.ptbxl_pipeline import build_or_load_ptbxl_feature_dataset, get_ptbxl_splits

client = TestClient(app)


@pytest.fixture(scope="module")
def ptbxl_data_and_bundle():
    df_feat, feature_cols, audit = build_or_load_ptbxl_feature_dataset()
    bundle = joblib.load(BEST_PTBXL_PIPELINE_PATH)
    with open(PTBXL_METRICS_SUMMARY_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return df_feat, feature_cols, audit, bundle, metrics


def test_ptbxl_strat_fold_zero_patient_leakage(ptbxl_data_and_bundle):
    df_feat, feature_cols, audit, _, _ = ptbxl_data_and_bundle
    assert PTBXL_FEATURES_PARQUET_PATH.exists()
    assert PTBXL_AUDIT_REPORT_PATH.exists()
    assert len(feature_cols) >= 180

    train_df = df_feat[df_feat["strat_fold"].isin(range(1, 9))]
    val_df = df_feat[df_feat["strat_fold"] == 9]
    test_df = df_feat[df_feat["strat_fold"] == 10]

    train_p = set(train_df["patient_id"].unique())
    val_p = set(val_df["patient_id"].unique())
    test_p = set(test_df["patient_id"].unique())

    assert len(train_p & val_p) == 0, "Train and Val folds must have zero patient overlap"
    assert len(train_p & test_p) == 0, "Train and Test Fold 10 must have zero patient overlap"
    assert len(val_p & test_p) == 0, "Val Fold 9 and Test Fold 10 must have zero patient overlap"
    assert audit["patient_overlap_check"]["train_test_overlap"] == 0


def test_ptbxl_preprocessing_and_lda_4d_constraints(ptbxl_data_and_bundle):
    df_feat, feature_cols, _, bundle, _ = ptbxl_data_and_bundle
    (X_train, y_train, _), _, (X_test, y_test, _) = get_ptbxl_splits(df_feat, feature_cols)

    pipe = bundle["pipeline"]
    imputer = pipe.named_steps["imputer"]
    scaler = pipe.named_steps["scaler"]

    X_tr_s = scaler.transform(imputer.transform(X_train))
    X_te_s = scaler.transform(imputer.transform(X_test))

    assert not np.isnan(X_tr_s).any() and not np.isinf(X_tr_s).any()
    assert not np.isnan(X_te_s).any() and not np.isinf(X_te_s).any()

    lda = SafeLDATransformer(max_components=4)
    Z_tr_lda = lda.fit_transform(X_tr_s, y_train)
    Z_te_lda = lda.transform(X_te_s)
    assert Z_tr_lda.shape[1] == 4 and Z_te_lda.shape[1] == 4


def test_ptbxl_5class_probabilities_and_metrics(ptbxl_data_and_bundle):
    df_feat, feature_cols, _, bundle, metrics = ptbxl_data_and_bundle
    _, _, (X_test, y_test, _) = get_ptbxl_splits(df_feat, feature_cols)

    pipe = bundle["pipeline"]
    probs = pipe.predict_proba(X_test)
    assert probs.shape == (len(X_test), 5)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(len(X_test)), rtol=1e-5, atol=1e-5)

    # Check benchmark matrix covers raw_scaled, pca_95, lda_4d and SoftmaxRegressionScratch converged
    assert metrics["scratch_softmax_verification"]["converged"] is True
    reps = {row["representation"] for row in metrics["benchmark_matrix"]}
    assert {"raw_scaled", "pca_95", "lda_4d"}.issubset(reps)

    best_tm = metrics["best_ptbxl_model"]["test_metrics"]
    assert len(best_tm["confusion_matrix_5x5"]) == 5
    for sc in PTBXL_SUPERCLASSES:
        assert sc in best_tm["per_class"]


def test_api_predict_ecg_endpoint_200(ptbxl_data_and_bundle):
    _, _, _, bundle, _ = ptbxl_data_and_bundle
    demo_samples = bundle["demo_test_fold10_samples"]
    sample_id = int(next(iter(demo_samples.keys())))

    resp = client.post("/predict/ecg", json={"ecg_id": sample_id})
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_superclass"] in PTBXL_SUPERCLASSES
    assert len(data["probability_list"]) == 5
    assert np.isclose(sum(data["probability_list"]), 1.0, atol=1e-4)
    assert len(data["top_contributing_features"]) > 0
    assert "KHUYẾN CÁO Y KHOA" in data["disclaimer"]
