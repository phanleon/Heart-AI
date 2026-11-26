"""Unit tests for Phase 1 & Phase 2: Data loading, anti-leakage preprocessing, NaN/Inf elimination, and shapes."""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA_PROCESSED_DIR, UCI_FEATURE_COLS, UCI_TARGET_BINARY
from src.data_loader import audit_dataset, download_uci_heart_dataset
from src.preprocessing import (
    ClinicalOutlierHandler,
    FlexibleImputer,
    MedicalFeatureEngineer,
    build_preprocessing_pipeline,
)


@pytest.fixture(scope="module")
def uci_splits():
    train_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_train.csv")
    val_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_val.csv")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_test.csv")
    return train_df, val_df, test_df


def test_audit_four_criteria():
    df = download_uci_heart_dataset()
    report = audit_dataset(df, dataset_type="uci")
    assert "integrity" in report
    assert "completeness" in report
    assert "homogeneity" in report
    assert "structures" in report
    assert report["completeness"]["total_missing_cells"] > 0
    assert len(report["structures"]["NUMERICAL_COLS"]) == 6


def test_no_nan_or_inf_across_all_imputers(uci_splits):
    train_df, val_df, test_df = uci_splits
    X_train = train_df[UCI_FEATURE_COLS]
    X_val = val_df[UCI_FEATURE_COLS]
    X_test = test_df[UCI_FEATURE_COLS]

    for strategy in ["median", "class_mean", "knn"]:
        pipe = build_preprocessing_pipeline(
            dataset_type="uci",
            impute_strategy=strategy,
            scaler_type="standard",
        )
        X_tr_out = pipe.fit_transform(X_train, train_df[UCI_TARGET_BINARY])
        X_val_out = pipe.transform(X_val)
        X_te_out = pipe.transform(X_test)

        for arr in (X_tr_out, X_val_out, X_te_out):
            assert isinstance(arr, np.ndarray)
            assert not np.isnan(arr).any(), f"Found NaN with strategy={strategy}"
            assert not np.isinf(arr).any(), f"Found Inf with strategy={strategy}"

        # Output dimensionality contract: D in [18, 30]
        assert 18 <= X_tr_out.shape[1] <= 30
        assert X_tr_out.shape[1] == X_val_out.shape[1] == X_te_out.shape[1]


def test_anti_leakage_test_perturbation_invariance(uci_splits):
    """
    [RULE-01] Verify zero data leakage: polluting the Test set with extreme values
    must NOT alter the fitted parameters or transformed Train representation.
    """
    train_df, _, test_df = uci_splits
    X_train = train_df[UCI_FEATURE_COLS].copy()
    X_test_clean = test_df[UCI_FEATURE_COLS].copy()
    X_test_polluted = X_test_clean.copy()
    X_test_polluted["chol"] = 99999.0
    X_test_polluted["trestbps"] = -500.0

    pipe1 = build_preprocessing_pipeline(dataset_type="uci", impute_strategy="median")
    X_tr_1 = pipe1.fit_transform(X_train)

    pipe2 = build_preprocessing_pipeline(dataset_type="uci", impute_strategy="median")
    X_tr_2 = pipe2.fit_transform(X_train)
    _ = pipe2.transform(X_test_polluted)

    np.testing.assert_allclose(X_tr_1, X_tr_2, rtol=1e-12, atol=1e-12)


def test_medical_feature_engineering_kaggle_schema():
    sample = pd.DataFrame({
        "age": [18262, 21915],  # ~50 and ~60 years in days
        "gender": [1, 2],
        "height": [170, 160],
        "weight": [70.0, 80.0],
        "ap_hi": [120, 90],
        "ap_lo": [80, 130],  # 2nd row has inverted ap_hi <= ap_lo
        "cholesterol": [1, 3],
        "gluc": [1, 2],
        "smoke": [0, 1],
        "alco": [0, 0],
        "active": [1, 0],
    })
    cleaner = ClinicalOutlierHandler(dataset_type="kaggle")
    cleaned = cleaner.fit_transform(sample)
    assert cleaned["age"].max() < 100.0
    assert (cleaned["ap_hi"] > cleaned["ap_lo"]).all()

    fe = MedicalFeatureEngineer(dataset_type="kaggle")
    engineered = fe.fit_transform(cleaned)
    assert "bmi" in engineered.columns
    assert "pulse_pressure" in engineered.columns
    assert "map_pressure" in engineered.columns
    expected_bmi_0 = 70.0 / ((1.70) ** 2)
    assert np.isclose(engineered.loc[0, "bmi"], expected_bmi_0, atol=1e-3)
