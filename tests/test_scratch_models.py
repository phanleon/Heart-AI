"""Unit tests for Phase 4: From-scratch NumPy models verification against scikit-learn."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

from src.config import DATA_PROCESSED_DIR, RANDOM_STATE, UCI_FEATURE_COLS, UCI_TARGET_BINARY, UCI_TARGET_MULTICLASS
from src.models.scratch_models import (
    LogisticRegressionScratch,
    MLPScratch,
    PerceptronScratch,
    SoftmaxRegressionScratch,
    softmax_stable,
)
from src.preprocessing import build_preprocessing_pipeline


@pytest.fixture(scope="module")
def uci_scaled_data():
    train_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_train.csv")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_test.csv")

    pipe = build_preprocessing_pipeline(dataset_type="uci", impute_strategy="median", scaler_type="standard")
    X_train = pipe.fit_transform(train_df[UCI_FEATURE_COLS])
    X_test = pipe.transform(test_df[UCI_FEATURE_COLS])

    y_train_bin = train_df[UCI_TARGET_BINARY].to_numpy()
    y_test_bin = test_df[UCI_TARGET_BINARY].to_numpy()

    y_train_multi = train_df[UCI_TARGET_MULTICLASS].to_numpy()
    y_test_multi = test_df[UCI_TARGET_MULTICLASS].to_numpy()

    return X_train, X_test, y_train_bin, y_test_bin, y_train_multi, y_test_multi


def test_softmax_stable_overflow_immunity():
    extreme_Z = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1002.0]])
    probs = softmax_stable(extreme_Z)
    assert not np.isnan(probs).any()
    assert not np.isinf(probs).any()
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(2), rtol=1e-6, atol=1e-6)


def test_logistic_regression_scratch_vs_sklearn(uci_scaled_data):
    X_train, X_test, y_train_bin, y_test_bin, _, _ = uci_scaled_data

    scratch = LogisticRegressionScratch(learning_rate=0.05, epochs=800, l2_lambda=0.01, random_state=RANDOM_STATE)
    scratch.fit(X_train, y_train_bin)

    # Verify loss decreases monotonically on full-batch GD
    assert scratch.loss_history_[-1] < scratch.loss_history_[0]
    diffs = np.diff(scratch.loss_history_)
    assert np.all(diffs <= 1e-9), "Full-batch GD loss must decrease monotonically"

    sk_model = LogisticRegression(C=1.0 / (0.01 * len(X_train)), max_iter=1000, random_state=RANDOM_STATE)
    sk_model.fit(X_train, y_train_bin)

    acc_scratch = accuracy_score(y_test_bin, scratch.predict(X_test))
    acc_sklearn = accuracy_score(y_test_bin, sk_model.predict(X_test))
    assert abs(acc_scratch - acc_sklearn) <= 0.03, f"Scratch={acc_scratch:.4f} vs Sklearn={acc_sklearn:.4f}"


def test_softmax_regression_scratch_vs_sklearn(uci_scaled_data):
    X_train, X_test, _, _, y_train_multi, y_test_multi = uci_scaled_data

    l2_lambda = 0.05
    scratch = SoftmaxRegressionScratch(
        learning_rate=0.1, epochs=1200, l2_lambda=l2_lambda, batch_size=None, random_state=RANDOM_STATE
    )
    scratch.fit(X_train, y_train_multi)

    assert scratch.loss_history_[-1] < scratch.loss_history_[0]
    probs = scratch.predict_proba(X_test)
    np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(len(X_test)), rtol=1e-6, atol=1e-6)

    # Match sklearn's unnormalized L2 penalty: C = 1 / (l2_lambda * N)
    sk_multi = LogisticRegression(
        C=1.0 / (l2_lambda * len(X_train)), max_iter=1200, random_state=RANDOM_STATE
    )
    sk_multi.fit(X_train, y_train_multi)

    acc_scratch = accuracy_score(y_test_multi, scratch.predict(X_test))
    acc_sklearn = accuracy_score(y_test_multi, sk_multi.predict(X_test))
    assert abs(acc_scratch - acc_sklearn) <= 0.03, f"Softmax Scratch={acc_scratch:.4f} vs Sklearn={acc_sklearn:.4f}"


def test_perceptron_and_mlp_scratch_vs_sklearn(uci_scaled_data):
    X_train, X_test, y_train_bin, y_test_bin, _, _ = uci_scaled_data

    perc = PerceptronScratch(learning_rate=0.05, epochs=500, mode="delta", l2_lambda=0.01, random_state=RANDOM_STATE)
    perc.fit(X_train, y_train_bin)
    assert perc.loss_history_[-1] < perc.loss_history_[0]
    acc_perc = accuracy_score(y_test_bin, perc.predict(X_test))
    assert acc_perc >= 0.75

    mlp_scratch = MLPScratch(hidden_dim=32, learning_rate=0.1, epochs=1000, l2_lambda=0.01, random_state=RANDOM_STATE)
    mlp_scratch.fit(X_train, y_train_bin)
    assert mlp_scratch.loss_history_[-1] < mlp_scratch.loss_history_[0]
    diffs = np.diff(mlp_scratch.loss_history_)
    assert np.all(diffs <= 1e-7)

    sk_mlp = MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="logistic",
        solver="lbfgs",
        alpha=0.01 * len(X_train),
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    sk_mlp.fit(X_train, y_train_bin)

    acc_mlp_scratch = accuracy_score(y_test_bin, mlp_scratch.predict(X_test))
    acc_mlp_sklearn = accuracy_score(y_test_bin, sk_mlp.predict(X_test))
    assert abs(acc_mlp_scratch - acc_mlp_sklearn) <= 0.03, (
        f"MLP Scratch={acc_mlp_scratch:.4f} vs Sklearn={acc_mlp_sklearn:.4f}"
    )
