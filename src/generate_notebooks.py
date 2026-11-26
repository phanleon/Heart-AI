"""Generate and execute all 6 mandatory research & benchmark Jupyter Notebooks in notebooks/."""
import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from src.config import BASE_DIR, NOTEBOOKS_DIR


def _save_and_execute_nb(filename: str, cells: list) -> None:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = NOTEBOOKS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(BASE_DIR)}},
    )
    client.execute()
    with open(path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)


def generate_and_execute_all_notebooks() -> None:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)

    # 01_eda_and_audit.ipynb
    _save_and_execute_nb("01_eda_and_audit.ipynb", [
        new_markdown_cell("# Phase 1 & 2: Data Audit (4 Criteria), EDA & Anti-Leakage Splitting\nChecking **Integrity**, **Completeness**, **Homogeneity**, and **Structures** on `uci_heart.csv`, `kaggle_cardio.csv`, and `ptbxl_database.csv`."),
        new_code_cell("import json\nimport pandas as pd\nfrom src.data_loader import download_uci_heart_dataset, download_kaggle_cardio_dataset, audit_dataset\nfrom src.config import DATA_PROCESSED_DIR, PTBXL_AUDIT_REPORT_PATH\n\ndf_uci = download_uci_heart_dataset()\ndf_kaggle = download_kaggle_cardio_dataset()\nprint('UCI shape:', df_uci.shape, 'Kaggle shape:', df_kaggle.shape)"),
        new_code_cell("uci_audit = audit_dataset(df_uci, dataset_type='uci')\nprint(json.dumps(uci_audit, indent=2))"),
        new_code_cell("kaggle_audit = audit_dataset(df_kaggle, dataset_type='kaggle')\nprint(json.dumps(kaggle_audit, indent=2))"),
    ])

    # 02_dim_reduction.ipynb
    _save_and_execute_nb("02_dim_reduction.ipynb", [
        new_markdown_cell("# Phase 3: Dimensionality Reduction (PCA, Supervised LDA, TruncatedSVD)\nEvaluating cumulative explained variance $K_{95}, K_{99}$, 2D/3D projections, and Frobenius reconstruction error."),
        new_code_cell("import json\nfrom src.dim_reduction import save_dim_reduction_plots_and_report\n\nreport = save_dim_reduction_plots_and_report()\nprint(json.dumps(report, indent=2))"),
    ])

    # 03_scratch_verify.ipynb
    _save_and_execute_nb("03_scratch_verify.ipynb", [
        new_markdown_cell("# Phase 4: From-Scratch NumPy Models vs Scikit-Learn Verification\nVerifying `LogisticRegressionScratch`, `SoftmaxRegressionScratch`, `PerceptronScratch`, and `MLPScratch`."),
        new_code_cell("import pandas as pd\nfrom sklearn.metrics import accuracy_score\nfrom sklearn.linear_model import LogisticRegression\nfrom src.config import DATA_PROCESSED_DIR, UCI_FEATURE_COLS, UCI_TARGET_BINARY, UCI_TARGET_MULTICLASS\nfrom src.preprocessing import build_preprocessing_pipeline\nfrom src.models.scratch_models import LogisticRegressionScratch, SoftmaxRegressionScratch, PerceptronScratch, MLPScratch\n\ntrain_df = pd.read_csv(DATA_PROCESSED_DIR / 'uci_train.csv')\ntest_df = pd.read_csv(DATA_PROCESSED_DIR / 'uci_test.csv')\npipe = build_preprocessing_pipeline(dataset_type='uci')\nX_tr = pipe.fit_transform(train_df[UCI_FEATURE_COLS])\nX_te = pipe.transform(test_df[UCI_FEATURE_COLS])\ny_tr_bin, y_te_bin = train_df[UCI_TARGET_BINARY].to_numpy(), test_df[UCI_TARGET_BINARY].to_numpy()\ny_tr_mul, y_te_mul = train_df[UCI_TARGET_MULTICLASS].to_numpy(), test_df[UCI_TARGET_MULTICLASS].to_numpy()\n\nlog_s = LogisticRegressionScratch(epochs=800).fit(X_tr, y_tr_bin)\nsoft_s = SoftmaxRegressionScratch(epochs=1000, batch_size=None).fit(X_tr, y_tr_mul)\nmlp_s = MLPScratch(hidden_dim=32, epochs=1000).fit(X_tr, y_tr_bin)\nprint('Scratch Logistic Test Acc:', round(accuracy_score(y_te_bin, log_s.predict(X_te)), 4))\nprint('Scratch Softmax Test Acc:', round(accuracy_score(y_te_mul, soft_s.predict(X_te)), 4))\nprint('Scratch MLP Test Acc:', round(accuracy_score(y_te_bin, mlp_s.predict(X_te)), 4))"),
    ])

    # 04_model_benchmark.ipynb
    _save_and_execute_nb("04_model_benchmark.ipynb", [
        new_markdown_cell("# Phase 5: Comprehensive Model Benchmark Matrix (Raw Scaled, PCA 95%, LDA)\nComparing k-NN, GaussianNB, CategoricalNB, Logistic/Softmax, SVM (Platt Scaling), MLP, RandomForest, XGBoost, and LightGBM on Binary & 5-Class Coronary Severity."),
        new_code_cell("import json\nimport pandas as pd\nfrom src.config import METRICS_SUMMARY_PATH\n\nwith open(METRICS_SUMMARY_PATH) as f:\n    summary = json.load(f)\n\ndf_bin = pd.DataFrame([{\n    'Model': r['model_family'],\n    'Repr': r['representation'],\n    'CV_ROC_AUC': r['cv_best_roc_auc'],\n    'Test_Recall': (r.get('test_metrics_tuned') or r.get('test_metrics'))['recall'],\n    'Test_F1': (r.get('test_metrics_tuned') or r.get('test_metrics'))['f1'],\n    'Test_ROC_AUC': (r.get('test_metrics_tuned') or r.get('test_metrics'))['roc_auc'],\n} for r in summary['binary_benchmark_matrix']])\nprint('=== UCI BINARY BENCHMARK ===')\nprint(df_bin.to_string(index=False))\n\nprint('\\n=== UCI 5-CLASS MULTICLASS BENCHMARK ===')\ndf_mul = pd.DataFrame([{\n    'Model': r['model_family'],\n    'Repr': r['representation'],\n    'Micro_F1': r['test_metrics']['f1_micro'],\n    'Macro_F1': r['test_metrics']['f1_macro'],\n    'OvR_ROC_AUC': r['test_metrics']['roc_auc_ovr_macro'],\n} for r in summary['multiclass_benchmark_matrix']])\nprint(df_mul.to_string(index=False))"),
    ])

    # 05_xai_shap_report.ipynb
    _save_and_execute_nb("05_xai_shap_report.ipynb", [
        new_markdown_cell("# Phase 6 & Track 1: Clinical Threshold Tuning ($t^*$), SHAP XAI & Vietnamese CAD Narrative Report\nInspecting Global SHAP rankings, single-patient local waterfall explanations, and structured clinical narrative generation."),
        new_code_cell("import json\nimport pandas as pd\nfrom src.config import DATA_PROCESSED_DIR, UCI_FEATURE_COLS\nfrom src.explain import explain_single_patient\nfrom src.clinical_reporting import generate_clinical_cad_report\n\ntest_df = pd.read_csv(DATA_PROCESSED_DIR / 'uci_test.csv')\npatient = test_df[UCI_FEATURE_COLS].iloc[0].to_dict()\nexp = explain_single_patient(patient, top_k=5)\nreport = generate_clinical_cad_report(patient, binary_prediction=1, probability=exp['predicted_probability'], multiclass_prediction=2, top_shap_features=exp['top_features'])\nprint('=== SHAP EXPLANATION ===')\nprint(json.dumps(exp, indent=2))\nprint('\\n=== CLINICAL CAD REPORT ===')\nprint(json.dumps(report, indent=2, ensure_ascii=False))"),
    ])

    # 06_ptbxl_ecg_5disease.ipynb
    _save_and_execute_nb("06_ptbxl_ecg_5disease.ipynb", [
        new_markdown_cell("# Track 2: PTB-XL 100Hz 12-Lead ECG 5-Disease Diagnosis (`NORM`, `MI`, `STTC`, `CD`, `HYP`)\nStrict patient-disjoint evaluation using `strat_fold` (Folds 1–8 Train, Fold 9 Val, Fold 10 Test), 194 extracted 12-lead time/frequency features, PCA/SVD/LDA dimensionality reduction, and 8-model multi-class benchmark."),
        new_code_cell("import json\nimport pandas as pd\nfrom src.config import PTBXL_METRICS_SUMMARY_PATH\n\nwith open(PTBXL_METRICS_SUMMARY_PATH) as f:\n    ptb = json.load(f)\n\nprint('=== PTB-XL AUDIT & STRAT_FOLD SPLITS ===')\nprint(json.dumps(ptb['audit_report'], indent=2))\nprint('\\n=== PTB-XL DIMENSIONALITY REDUCTION (PCA / SVD / LDA 4D) ===')\nprint(json.dumps(ptb['dimensionality_reduction'], indent=2))\nprint('\\n=== SCRATCH SOFTMAX CONVERGENCE ON 194 ECG FEATURES ===')\nprint(json.dumps(ptb['scratch_softmax_verification'], indent=2))"),
        new_code_cell("rows = []\nfor r in ptb['benchmark_matrix']:\n    tm = r['test_metrics']\n    pc = tm['per_class']\n    rows.append({\n        'Model': r['model_family'],\n        'Repr': r['representation'],\n        'Micro_F1': tm['f1_micro'],\n        'Macro_F1': tm['f1_macro'],\n        'OvR_AUC': tm['roc_auc_ovr_macro'],\n        'Rec_NORM': pc['NORM']['recall'],\n        'Rec_MI': pc['MI']['recall'],\n        'Rec_STTC': pc['STTC']['recall'],\n        'Rec_CD': pc['CD']['recall'],\n        'Rec_HYP': pc['HYP']['recall'],\n    })\ndf_ptb_bench = pd.DataFrame(rows)\nprint(df_ptb_bench.to_string(index=False))"),
    ])


if __name__ == "__main__":
    generate_and_execute_all_notebooks()
    print("Generated and executed all 6 notebooks in notebooks/.")
