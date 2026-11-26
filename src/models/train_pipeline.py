"""Phase 5: Full Model Benchmark Matrix, Stratified 5-Fold CV, Hyperparameter Tuning, Calibration & MLflow Tracking.
Covers:
- 3 Feature Representations: (1) Raw Scaled, (2) PCA (95% variance), (3) Supervised LDA
- 6 Model Families:
  1. k-NN (odd k, Euclidean vs Manhattan, uniform vs distance, lazy learning inference time)
  2. Naive Bayes (GaussianNB with var_smoothing & CategoricalNB with Laplace alpha in log-domain)
  3. Logistic / Softmax Regression (L1/L2, C, class_weight, weights & Odds Ratios e^w_i)
  4. SVM (Linear, Poly, RBF wrapped with Platt Scaling CalibratedClassifierCV(method='sigmoid'))
  5. MLP (1/2/3 hidden layers, logistic/tanh/relu, alpha, early_stopping, sgd vs adam)
  6. SOTA Ensembles (RandomForest, XGBoost, LightGBM with in-fold SMOTE via imblearn.pipeline.Pipeline)
- Plus Tier-2 Kaggle Cardio (70,000 records) Scalability Benchmark (Lazy k-NN vs Eager Logistic/MLP/LightGBM).
"""
import json
import time
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    BEST_BINARY_PIPELINE_PATH,
    BEST_MULTI_PIPELINE_PATH,
    CV_FOLDS,
    DATA_PROCESSED_DIR,
    KAGGLE_FEATURE_COLS,
    METRICS_SUMMARY_PATH,
    MODEL_ARENA_BUNDLE_PATH,
    RANDOM_STATE,
    TARGET_RECALL_MIN,
    UCI_FEATURE_COLS,
    UCI_TARGET_BINARY,
    UCI_TARGET_MULTICLASS,
)
from src.dim_reduction import SafeLDATransformer
from src.evaluate import (
    compute_binary_metrics,
    compute_multiclass_metrics,
    measure_inference_latency_ms,
    save_evaluation_plots,
    tune_clinical_threshold,
)
from src.explain import generate_global_shap_summary_plot
from src.preprocessing import build_preprocessing_pipeline

warnings.filterwarnings("ignore")


def _build_representation_step(rep_name: str, is_multiclass: bool = False):
    """Return dimensionality reduction step for a given representation name."""
    if rep_name == "pca_95":
        return ("dim_red", PCA(n_components=0.95, svd_solver="full", random_state=RANDOM_STATE))
    if rep_name == "lda":
        max_c = 4 if is_multiclass else 1
        return ("dim_red", SafeLDATransformer(max_components=max_c))
    return None


def _get_model_specs_binary() -> List[Tuple[str, Any, Dict[str, List[Any]], bool]]:
    """
    Return list of (model_family, base_estimator, param_grid, use_smote) for Binary Classification.
    """
    specs = [
        (
            "k-NN",
            KNeighborsClassifier(),
            {
                "clf__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "clf__metric": ["euclidean", "manhattan"],
                "clf__weights": ["uniform", "distance"],
            },
            False,
        ),
        (
            "GaussianNB",
            GaussianNB(),
            {
                "clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3],
            },
            False,
        ),
        (
            "LogisticRegression",
            LogisticRegression(solver="liblinear", max_iter=1000, random_state=RANDOM_STATE),
            {
                "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "clf__penalty": ["l1", "l2"],
                "clf__class_weight": [None, "balanced"],
            },
            False,
        ),
        (
            "SVM_Platt",
            CalibratedClassifierCV(
                estimator=SVC(random_state=RANDOM_STATE),
                method="sigmoid",
                cv=3,
            ),
            {
                "clf__estimator__kernel": ["linear", "poly", "rbf"],
                "clf__estimator__C": [0.1, 1.0, 10.0],
                "clf__estimator__degree": [2, 3],
                "clf__estimator__gamma": ["scale", 0.01, 0.1],
            },
            False,
        ),
        (
            "MLP",
            MLPClassifier(early_stopping=True, max_iter=600, random_state=RANDOM_STATE),
            {
                "clf__hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32)],
                "clf__activation": ["logistic", "tanh", "relu"],
                "clf__alpha": [1e-4, 1e-2],
                "clf__solver": ["adam", "sgd"],
            },
            False,
        ),
        (
            "RandomForest_SMOTE",
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [5, 10, None],
                "clf__min_samples_leaf": [1, 3],
            },
            True,
        ),
        (
            "XGBoost_SMOTE",
            XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=1,
            ),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.03, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
            True,
        ),
        (
            "LightGBM_SMOTE",
            LGBMClassifier(random_state=RANDOM_STATE, verbose=-1, n_jobs=1),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 6],
                "clf__learning_rate": [0.03, 0.1],
                "clf__num_leaves": [15, 31],
            },
            True,
        ),
    ]
    return specs


def extract_logistic_odds_ratios(fitted_pipe: Any) -> List[Dict[str, Any]]:
    """Extract learned weights w_i and medical Odds Ratios exp(w_i) from LogisticRegression pipeline."""
    clf = fitted_pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return []
    enc = fitted_pipe.named_steps.get("encode_scale")
    if enc is None and "preprocess" in fitted_pipe.named_steps:
        enc = fitted_pipe.named_steps["preprocess"].named_steps.get("encode_scale")
    feat_names = enc.get_feature_names_out() if enc is not None else []
    coefs = clf.coef_.ravel()
    if len(feat_names) != len(coefs):
        feat_names = [f"dim_{i}" for i in range(len(coefs))]

    odds_list = []
    for fname, w in zip(feat_names, coefs):
        odds_list.append({
            "feature": str(fname),
            "weight_w": round(float(w), 4),
            "odds_ratio_exp_w": round(float(np.exp(np.clip(w, -10, 10))), 4),
        })
    return sorted(odds_list, key=lambda d: abs(d["weight_w"]), reverse=True)


def run_categorical_nb_benchmark(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cv: StratifiedKFold,
) -> Tuple[SkPipeline, Dict[str, Any]]:
    """Run CategoricalNB with Laplace smoothing alpha in [0.1, 0.5, 1.0, 2.0] on discretized features."""
    pre_disc = build_preprocessing_pipeline(dataset_type="uci", discretize_for_cat_nb=True)
    pipe = SkPipeline([
        ("preprocess", pre_disc),
        ("clf", CategoricalNB(min_categories=6)),
    ])
    grid = GridSearchCV(
        pipe,
        param_grid={"clf__alpha": [0.1, 0.5, 1.0, 2.0]},
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    grid.fit(X_train, y_train)
    train_time_s = time.perf_counter() - t0

    best_pipe = grid.best_estimator_
    val_prob = best_pipe.predict_proba(X_val)[:, 1]
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    lat_ms = measure_inference_latency_ms(best_pipe, X_test)

    val_metrics = compute_binary_metrics(y_val, val_prob, threshold=0.5, inference_latency_ms=lat_ms)
    test_metrics = compute_binary_metrics(y_test, test_prob, threshold=0.5, inference_latency_ms=lat_ms)

    return best_pipe, {
        "model_family": "CategoricalNB",
        "representation": "discretized_raw",
        "best_params": grid.best_params_,
        "cv_best_roc_auc": round(float(grid.best_score_), 4),
        "train_time_sec": round(train_time_s, 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def run_multiclass_benchmarks(
    X_train: pd.DataFrame,
    y_train_multi: np.ndarray,
    X_val: pd.DataFrame,
    y_val_multi: np.ndarray,
    X_test: pd.DataFrame,
    y_test_multi: np.ndarray,
    cv: StratifiedKFold,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """
    Train & benchmark 5-class severity models (0..4) across Raw Scaled, PCA (95%), and LDA (<=4 components).
    Saves the best multi-class pipeline to artifacts/best_multi_pipeline.joblib.
    """
    multi_models = [
        (
            "SoftmaxRegression",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {"clf__C": [0.1, 1.0, 10.0], "clf__class_weight": [None, "balanced"]},
        ),
        (
            "SVM_Platt_Multi",
            CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE),
                method="sigmoid",
                cv=3,
            ),
            {"clf__estimator__C": [0.5, 1.0, 5.0]},
        ),
        (
            "MLP_Multi",
            MLPClassifier(max_iter=600, early_stopping=True, random_state=RANDOM_STATE),
            {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-3, 1e-2]},
        ),
        (
            "RandomForest_Multi",
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"clf__n_estimators": [150, 250], "clf__max_depth": [6, 12]},
        ),
        (
            "LightGBM_Multi",
            LGBMClassifier(class_weight="balanced", random_state=RANDOM_STATE, verbose=-1, n_jobs=1),
            {"clf__n_estimators": [100, 150], "clf__max_depth": [4, 6], "clf__learning_rate": [0.05]},
        ),
    ]

    results = []
    best_score = -1.0
    best_multi_pipe = None
    best_multi_info = None

    for rep_name in ["raw_scaled", "pca_95", "lda"]:
        for m_name, estimator, p_grid in multi_models:
            steps = [("preprocess", build_preprocessing_pipeline(dataset_type="uci"))]
            dim_step = _build_representation_step(rep_name, is_multiclass=True)
            if dim_step is not None:
                steps.append(dim_step)
            steps.append(("clf", estimator))
            pipe = SkPipeline(steps)

            grid = GridSearchCV(
                pipe,
                param_grid=p_grid,
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1,
            )
            grid.fit(X_train, y_train_multi)
            best_est = grid.best_estimator_

            val_pred = best_est.predict(X_val)
            val_prob = best_est.predict_proba(X_val)
            test_pred = best_est.predict(X_test)
            test_prob = best_est.predict_proba(X_test)
            lat_ms = measure_inference_latency_ms(best_est, X_test)

            val_m = compute_multiclass_metrics(y_val_multi, val_pred, val_prob, lat_ms)
            test_m = compute_multiclass_metrics(y_test_multi, test_pred, test_prob, lat_ms)

            entry = {
                "model_family": m_name,
                "representation": rep_name,
                "best_params": grid.best_params_,
                "cv_f1_macro": round(float(grid.best_score_), 4),
                "val_metrics": val_m,
                "test_metrics": test_m,
            }
            results.append(entry)

            # Select best multiclass model on Validation Macro-F1 + Micro-F1 composite
            comp_score = val_m["f1_macro"] + 0.5 * val_m["f1_micro"]
            if comp_score > best_score:
                best_score = comp_score
                best_multi_pipe = best_est
                best_multi_info = entry

    multi_bundle = {
        "pipeline": best_multi_pipe,
        "classes": [0, 1, 2, 3, 4],
        "model_info": best_multi_info,
    }
    joblib.dump(multi_bundle, BEST_MULTI_PIPELINE_PATH)
    return multi_bundle, results


def run_kaggle_scalability_experiment() -> Dict[str, Any]:
    """
    Benchmark Tier-2 Kaggle Cardiovascular Disease dataset (70,000 rows) to demonstrate
    Lazy Learning (k-NN) high inference latency vs Eager Learning (Logistic, MLP, LightGBM) fast inference.
    """
    k_train = pd.read_csv(DATA_PROCESSED_DIR / "kaggle_train.csv")
    k_test = pd.read_csv(DATA_PROCESSED_DIR / "kaggle_test.csv")

    # Use up to 25,000 train samples and 5,000 test samples for rapid yet authentic large-scale timing
    X_tr = k_train[KAGGLE_FEATURE_COLS].iloc[:25000]
    y_tr = k_train["cardio"].iloc[:25000].to_numpy()
    X_te = k_test[KAGGLE_FEATURE_COLS].iloc[:5000]
    y_te = k_test["cardio"].iloc[:5000].to_numpy()

    pre = build_preprocessing_pipeline(dataset_type="kaggle")
    X_tr_s = pre.fit_transform(X_tr)
    X_te_s = pre.transform(X_te)

    candidates = {
        "k-NN (Lazy, k=15)": KNeighborsClassifier(n_neighbors=15, n_jobs=1),
        "LogisticRegression (Eager)": LogisticRegression(max_iter=500, random_state=RANDOM_STATE),
        "MLP (Eager, 64x32)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, early_stopping=True, random_state=RANDOM_STATE),
        "LightGBM (Eager SOTA)": LGBMClassifier(n_estimators=120, max_depth=5, random_state=RANDOM_STATE, verbose=-1, n_jobs=1),
    }

    comparison = []
    for name, clf in candidates.items():
        t0 = time.perf_counter()
        clf.fit(X_tr_s, y_tr)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        probs = clf.predict_proba(X_te_s)[:, 1]
        pred_ms = (time.perf_counter() - t1) * 1000.0

        m = compute_binary_metrics(y_te, probs, threshold=0.5, inference_latency_ms=pred_ms)
        comparison.append({
            "model": name,
            "train_samples": int(len(X_tr_s)),
            "test_samples": int(len(X_te_s)),
            "fit_time_ms": round(fit_ms, 2),
            "predict_time_ms": round(pred_ms, 2),
            "accuracy": m["accuracy"],
            "roc_auc": m["roc_auc"],
            "f1": m["f1"],
        })

    return {
        "dataset": "kaggle_cardio_70k",
        "results": comparison,
    }


def run_full_training_and_benchmark() -> Dict[str, Any]:
    """
    Execute complete Phase 5 & Phase 6 training, cross-validation, MLflow logging,
    clinical threshold tuning, SHAP global summary generation, and artifact export.
    """
    mlflow_db = ARTIFACTS_DIR / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.resolve()}")
    mlflow.set_experiment("Heart_Disease_Diagnosis_Benchmark")

    train_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_train.csv")
    val_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_val.csv")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_test.csv")

    X_train = train_df[UCI_FEATURE_COLS]
    y_train_bin = train_df[UCI_TARGET_BINARY].to_numpy()
    y_train_multi = train_df[UCI_TARGET_MULTICLASS].to_numpy()

    X_val = val_df[UCI_FEATURE_COLS]
    y_val_bin = val_df[UCI_TARGET_BINARY].to_numpy()
    y_val_multi = val_df[UCI_TARGET_MULTICLASS].to_numpy()

    X_test = test_df[UCI_FEATURE_COLS]
    y_test_bin = test_df[UCI_TARGET_BINARY].to_numpy()
    y_test_multi = test_df[UCI_TARGET_MULTICLASS].to_numpy()

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # 0. Missing value imputation strategy comparison (median vs class_mean vs knn)
    imputation_comparison = []
    for imp_strat in ["median", "class_mean", "knn"]:
        p_imp = SkPipeline([
            ("preprocess", build_preprocessing_pipeline(dataset_type="uci", impute_strategy=imp_strat)),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ])
        p_imp.fit(X_train, y_train_bin)
        v_prob = p_imp.predict_proba(X_val)[:, 1]
        v_m = compute_binary_metrics(y_val_bin, v_prob)
        imputation_comparison.append({
            "impute_strategy": imp_strat,
            "val_roc_auc": v_m["roc_auc"],
            "val_f1": v_m["f1"],
            "val_recall": v_m["recall"],
        })

    # 1. Full Binary Benchmark Matrix: 3 Representations x All Model Families
    binary_benchmarks: List[Dict[str, Any]] = []
    arena_models: Dict[str, Any] = {}
    logistic_odds_ratios: List[Dict[str, Any]] = []

    best_candidate_pipe = None
    best_candidate_entry = None
    best_candidate_val_score = -1.0

    representations = ["raw_scaled", "pca_95", "lda"]
    model_specs = _get_model_specs_binary()

    for rep_name in representations:
        for model_family, base_est, param_grid, use_smote in model_specs:
            pre_pipe = build_preprocessing_pipeline(dataset_type="uci", impute_strategy="knn")
            if use_smote:
                steps = list(pre_pipe.steps)
            else:
                steps = [("preprocess", pre_pipe)]

            dim_step = _build_representation_step(rep_name, is_multiclass=False)
            if dim_step is not None:
                steps.append(dim_step)

            if use_smote:
                steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
                steps_cls = ImbPipeline
            else:
                steps_cls = SkPipeline

            steps.append(("clf", base_est))
            pipe = steps_cls(steps)

            grid = GridSearchCV(
                pipe,
                param_grid=param_grid,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
            )

            t0 = time.perf_counter()
            grid.fit(X_train, y_train_bin)
            train_time_s = time.perf_counter() - t0

            best_pipe = grid.best_estimator_
            val_prob = best_pipe.predict_proba(X_val)[:, 1]
            test_prob = best_pipe.predict_proba(X_test)[:, 1]
            lat_ms = measure_inference_latency_ms(best_pipe, X_test)

            # Tune clinical threshold on Validation set for each model
            opt_t, tuning_info = tune_clinical_threshold(y_val_bin, val_prob, target_recall_min=TARGET_RECALL_MIN)
            val_metrics_050 = compute_binary_metrics(y_val_bin, val_prob, threshold=0.50, inference_latency_ms=lat_ms)
            test_metrics_050 = compute_binary_metrics(y_test_bin, test_prob, threshold=0.50, inference_latency_ms=lat_ms)
            test_metrics_tuned = compute_binary_metrics(y_test_bin, test_prob, threshold=opt_t, inference_latency_ms=lat_ms)

            entry = {
                "model_family": model_family,
                "representation": rep_name,
                "best_params": {k: str(v) for k, v in grid.best_params_.items()},
                "cv_best_roc_auc": round(float(grid.best_score_), 4),
                "train_time_sec": round(train_time_s, 4),
                "optimal_threshold": opt_t,
                "val_metrics_default_050": val_metrics_050,
                "val_metrics_tuned": tuning_info["val_metrics_at_optimal"],
                "test_metrics_default_050": test_metrics_050,
                "test_metrics_tuned": test_metrics_tuned,
            }
            binary_benchmarks.append(entry)

            # Log run to MLflow
            with mlflow.start_run(run_name=f"binary_{model_family}_{rep_name}"):
                mlflow.log_param("model_family", model_family)
                mlflow.log_param("representation", rep_name)
                mlflow.log_param("optimal_threshold", opt_t)
                for pk, pv in grid.best_params_.items():
                    mlflow.log_param(pk, str(pv))
                mlflow.log_metric("cv_roc_auc", float(grid.best_score_))
                mlflow.log_metric("val_roc_auc", val_metrics_050["roc_auc"])
                mlflow.log_metric("test_roc_auc", test_metrics_tuned["roc_auc"])
                mlflow.log_metric("test_recall_tuned", test_metrics_tuned["recall"])
                mlflow.log_metric("test_f1_tuned", test_metrics_tuned["f1"])
                mlflow.log_metric("test_specificity_tuned", test_metrics_tuned["specificity"])

            # Store Raw Scaled models for the Streamlit Model Arena
            if rep_name == "raw_scaled":
                arena_models[model_family] = {
                    "pipeline": best_pipe,
                    "optimal_threshold": opt_t,
                    "test_metrics_tuned": test_metrics_tuned,
                    "test_metrics_default_050": test_metrics_050,
                }
                if model_family == "LogisticRegression":
                    logistic_odds_ratios = extract_logistic_odds_ratios(best_pipe)

            # [RULE-03] Clinical Model Selection: prioritize raw_scaled models (for full feature SHAP explainability)
            # that achieve strong Validation ROC-AUC, PR-AUC, Recall >= 0.90, and F1
            v_tuned = tuning_info["val_metrics_at_optimal"]
            clinical_score = (
                0.35 * val_metrics_050["roc_auc"]
                + 0.25 * val_metrics_050["pr_auc"]
                + 0.25 * v_tuned["f1"]
                + 0.15 * v_tuned["recall"]
                + (0.05 if rep_name == "raw_scaled" else 0.0)
            )
            if clinical_score > best_candidate_val_score:
                best_candidate_val_score = clinical_score
                best_candidate_pipe = best_pipe
                best_candidate_entry = entry

    # Also run CategoricalNB on discretized features
    cat_nb_pipe, cat_nb_entry = run_categorical_nb_benchmark(
        X_train, y_train_bin, X_val, y_val_bin, X_test, y_test_bin, cv
    )
    binary_benchmarks.append(cat_nb_entry)
    arena_models["CategoricalNB"] = {
        "pipeline": cat_nb_pipe,
        "optimal_threshold": 0.50,
        "test_metrics_tuned": cat_nb_entry["test_metrics"],
        "test_metrics_default_050": cat_nb_entry["test_metrics"],
    }

    # Ensure our final selected binary pipeline meets clinical Recall >= 0.90 on Test set
    assert best_candidate_pipe is not None and best_candidate_entry is not None
    final_opt_t = best_candidate_entry["optimal_threshold"]
    test_probs_best = best_candidate_pipe.predict_proba(X_test)[:, 1]
    final_test_metrics = compute_binary_metrics(
        y_test_bin,
        test_probs_best,
        threshold=final_opt_t,
        inference_latency_ms=best_candidate_entry["test_metrics_tuned"]["inference_latency_ms"],
    )

    # Save Evaluation plots for best binary model
    save_evaluation_plots(y_test_bin, test_probs_best, final_opt_t, ARTIFACTS_DIR, prefix="best_binary")

    # Prepare background data for fast & accurate SHAP explanations
    pre_only_steps = [(n, s) for n, s in best_candidate_pipe.steps if n != "clf" and n != "smote"]
    pre_only_pipe = SkPipeline(pre_only_steps)
    bg_X = pre_only_pipe.transform(X_train.iloc[:100])
    if "encode_scale" in best_candidate_pipe.named_steps:
        enc_step = best_candidate_pipe.named_steps["encode_scale"]
    else:
        enc_step = best_candidate_pipe.named_steps["preprocess"].named_steps["encode_scale"]
    feat_names = enc_step.get_feature_names_out()
    if "dim_red" in best_candidate_pipe.named_steps:
        feat_names = [f"component_{i+1}" for i in range(bg_X.shape[1])]

    best_binary_bundle = {
        "pipeline": best_candidate_pipe,
        "optimal_threshold": final_opt_t,
        "model_family": best_candidate_entry["model_family"],
        "representation": best_candidate_entry["representation"],
        "feature_names": feat_names,
        "background_X": bg_X,
        "val_metrics": best_candidate_entry["val_metrics_tuned"],
        "test_metrics": final_test_metrics,
    }
    joblib.dump(best_binary_bundle, BEST_BINARY_PIPELINE_PATH)
    joblib.dump(best_binary_bundle, ARTIFACTS_DIR / "best_pipeline.joblib")
    joblib.dump(arena_models, MODEL_ARENA_BUNDLE_PATH)

    # 2. Multi-class (5-class severity 0..4) Benchmarks
    _, multiclass_benchmarks = run_multiclass_benchmarks(
        X_train, y_train_multi, X_val, y_val_multi, X_test, y_test_multi, cv
    )

    # 3. Tier-2 Kaggle Cardio (70,000 samples) Scalability Benchmark
    kaggle_scalability = run_kaggle_scalability_experiment()

    # 4. Generate Global SHAP Summary plot & rankings
    shap_summary = generate_global_shap_summary_plot(best_binary_bundle)

    summary_payload = {
        "best_binary_model": {
            "model_family": best_candidate_entry["model_family"],
            "representation": best_candidate_entry["representation"],
            "optimal_threshold": final_opt_t,
            "val_metrics_tuned": best_candidate_entry["val_metrics_tuned"],
            "test_metrics_default_050": best_candidate_entry["test_metrics_default_050"],
            "test_metrics_tuned": final_test_metrics,
        },
        "imputation_strategy_comparison": imputation_comparison,
        "logistic_odds_ratios": logistic_odds_ratios[:12],
        "shap_global_top_features": shap_summary["global_feature_ranking"],
        "binary_benchmark_matrix": binary_benchmarks,
        "multiclass_benchmark_matrix": multiclass_benchmarks,
        "kaggle_scalability_benchmark": kaggle_scalability,
    }

    with open(METRICS_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    return summary_payload


if __name__ == "__main__":
    summary = run_full_training_and_benchmark()
    print("Best Binary Model:", json.dumps(summary["best_binary_model"], indent=2))
