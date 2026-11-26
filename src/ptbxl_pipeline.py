"""Track 2: PTB-XL 100Hz 12-Lead ECG Data Loader, 194-Feature Extractor, Anti-Leakage strat_fold Splitter, and Dim Reduction."""
import ast
import concurrent.futures
import json
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import wfdb

from src.config import (
    ARTIFACTS_DIR,
    DATA_PROCESSED_DIR,
    PTBXL_AUDIT_REPORT_PATH,
    PTBXL_CLASS_TO_IDX,
    PTBXL_FEATURES_PARQUET_PATH,
    PTBXL_LEAD_NAMES,
    PTBXL_RAW_DIR,
    PTBXL_SUPERCLASSES,
    RANDOM_STATE,
)

PHYSIONET_PTBXL_S3_BASE = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"


def ensure_ptbxl_metadata(raw_dir: Path = PTBXL_RAW_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download official ptbxl_database.csv and scp_statements.csv from PhysioNet if missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    db_path = raw_dir / "ptbxl_database.csv"
    scp_path = raw_dir / "scp_statements.csv"

    if not db_path.exists() or db_path.stat().st_size < 10000:
        urllib.request.urlretrieve(PHYSIONET_PTBXL_S3_BASE + "ptbxl_database.csv", db_path)
    if not scp_path.exists() or scp_path.stat().st_size < 1000:
        urllib.request.urlretrieve(PHYSIONET_PTBXL_S3_BASE + "scp_statements.csv", scp_path)

    df_db = pd.read_csv(db_path, index_col="ecg_id")
    df_scp = pd.read_csv(scp_path, index_col=0)
    return df_db, df_scp


def map_scp_to_single_superclass(
    df_db: pd.DataFrame,
    df_scp: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Map scp_codes to the 5 official diagnostic superclasses (NORM, MI, STTC, CD, HYP).
    Filter to single-superclass records for mutually exclusive Softmax multi-class diagnosis.
    Returns filtered DataFrame and full audit metadata.
    """
    diag_scp = df_scp[df_scp["diagnostic"] == 1].copy()

    def _extract_superclasses(scp_str: str) -> List[str]:
        codes = ast.literal_eval(scp_str)
        classes = set()
        for code, likelihood in codes.items():
            if likelihood > 0 and code in diag_scp.index:
                c = diag_scp.loc[code, "diagnostic_class"]
                if pd.notna(c) and str(c) in PTBXL_SUPERCLASSES:
                    classes.add(str(c))
        return sorted(list(classes))

    df = df_db.copy()
    df["superclasses"] = df["scp_codes"].apply(_extract_superclasses)
    df["num_superclasses"] = df["superclasses"].apply(len)

    raw_total = len(df)
    multi_label_count = int((df["num_superclasses"] > 1).sum())
    unlabeled_count = int((df["num_superclasses"] == 0).sum())

    df_single = df[df["num_superclasses"] == 1].copy()
    df_single["superclass"] = df_single["superclasses"].apply(lambda x: x[0])
    df_single["target"] = df_single["superclass"].map(PTBXL_CLASS_TO_IDX).astype(int)

    full_single_dist = df_single["superclass"].value_counts().to_dict()

    audit_info = {
        "raw_total_records": raw_total,
        "single_superclass_records_total": int(len(df_single)),
        "multi_superclass_excluded_records": multi_label_count,
        "no_diagnostic_superclass_excluded_records": unlabeled_count,
        "full_single_superclass_distribution": {k: int(v) for k, v in full_single_dist.items()},
    }
    return df_single, audit_info


def select_stratified_cohort_for_waveform_download(
    df_single: pd.DataFrame,
    max_per_class_train: int = 320,
    max_per_class_val: int = 75,
    max_per_class_test: int = 75,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Select a patient-disjoint cohort across Folds 1-8 (Train), Fold 9 (Val), and Fold 10 (Test)
    preserving all 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP) and zero patient overlap.
    """
    rng = np.random.default_rng(random_state)
    train_pool = df_single[df_single["strat_fold"].isin(range(1, 9))]
    val_pool = df_single[df_single["strat_fold"] == 9]
    test_pool = df_single[df_single["strat_fold"] == 10]

    parts = []
    for pool, limit in [
        (train_pool, max_per_class_train),
        (val_pool, max_per_class_val),
        (test_pool, max_per_class_test),
    ]:
        for sc in PTBXL_SUPERCLASSES:
            sub = pool[pool["superclass"] == sc]
            if len(sub) > limit:
                chosen_idx = rng.choice(sub.index.to_numpy(), size=limit, replace=False)
                parts.append(sub.loc[np.sort(chosen_idx)])
            else:
                parts.append(sub)

    cohort = pd.concat(parts, axis=0)
    return cohort


def download_ptbxl_100hz_records(
    filenames_lr: List[str],
    raw_dir: Path = PTBXL_RAW_DIR,
    max_workers: int = 32,
) -> None:
    """Download .hea and .dat 100Hz waveform files from PhysioNet S3 concurrently."""
    tasks = []
    for rel_base in filenames_lr:
        for ext in ("hea", "dat"):
            rel_path = f"{rel_base}.{ext}"
            local_path = raw_dir / rel_path
            if not local_path.exists() or local_path.stat().st_size == 0:
                tasks.append((rel_path, local_path))

    if not tasks:
        return

    def _download_one(item: Tuple[str, Path]) -> bool:
        rel_p, loc_p = item
        loc_p.parent.mkdir(parents=True, exist_ok=True)
        url = PHYSIONET_PTBXL_S3_BASE + rel_p
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, loc_p)
                return True
            except Exception:
                if attempt == 2:
                    raise
        return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(_download_one, tasks))


def extract_12lead_signal_features(
    signal: np.ndarray,
    fs: float = 100.0,
    age: Optional[float] = None,
    sex: Optional[float] = None,
) -> Dict[str, float]:
    """
    Extract 194 high-dimensional time-domain, morphological, and frequency-domain FFT features
    across all 12 leads (16 features x 12 leads = 192 signal features + 2 demographic features = 194).
    Input signal shape: (T, 12) where T=1000 samples at 100Hz (10 seconds).
    """
    arr = np.asarray(signal, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 12:
        raise ValueError(f"Expected 12-lead ECG array of shape (T, 12), got {arr.shape}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    T = arr.shape[0]
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)
    fft_mag_sq = (np.abs(np.fft.rfft(arr, axis=0)) ** 2) / max(T, 1)

    band_low = (freqs >= 0.5) & (freqs < 5.0)
    band_mid = (freqs >= 5.0) & (freqs < 15.0)
    band_high = (freqs >= 15.0) & (freqs <= 40.0)

    feats: Dict[str, float] = {}
    for lead_idx, lead_name in enumerate(PTBXL_LEAD_NAMES):
        x = arr[:, lead_idx]
        p_spec = fft_mag_sq[:, lead_idx]

        mean_v = float(np.mean(x))
        std_v = float(np.std(x))
        min_v = float(np.min(x))
        max_v = float(np.max(x))
        med_v = float(np.median(x))
        q25, q75 = np.percentile(x, [25.0, 75.0])
        iqr_v = float(q75 - q25)
        ptp_v = float(max_v - min_v)
        rms_v = float(np.sqrt(np.mean(x ** 2)))
        mad_v = float(np.mean(np.abs(x - mean_v)))

        if std_v > 1e-8:
            skew_v = float(skew(x, bias=False))
            kurt_v = float(kurtosis(x, bias=False))
        else:
            skew_v = 0.0
            kurt_v = 0.0

        # Zero-crossing rate around baseline median
        x_centered = x - med_v
        zcr_v = float(np.mean(np.diff(np.signbit(x_centered)) != 0))

        # First-difference RMS (high-frequency QRS slope indicator)
        diff_rms_v = float(np.sqrt(np.mean(np.diff(x) ** 2)))

        # FFT Spectral band power ratios & total energy
        total_p = float(np.sum(p_spec)) + 1e-12
        p_low_ratio = float(np.sum(p_spec[band_low])) / total_p
        p_mid_ratio = float(np.sum(p_spec[band_mid])) / total_p
        p_high_ratio = float(np.sum(p_spec[band_high])) / total_p

        prefix = f"lead_{lead_name}"
        feats[f"{prefix}_mean"] = mean_v
        feats[f"{prefix}_std"] = std_v
        feats[f"{prefix}_min"] = min_v
        feats[f"{prefix}_max"] = max_v
        feats[f"{prefix}_median"] = med_v
        feats[f"{prefix}_iqr"] = iqr_v
        feats[f"{prefix}_ptp"] = ptp_v
        feats[f"{prefix}_rms"] = rms_v
        feats[f"{prefix}_mad"] = mad_v
        feats[f"{prefix}_skew"] = skew_v
        feats[f"{prefix}_kurtosis"] = kurt_v
        feats[f"{prefix}_zcr"] = zcr_v
        feats[f"{prefix}_diff_rms"] = diff_rms_v
        feats[f"{prefix}_fft_low_05_5hz"] = p_low_ratio
        feats[f"{prefix}_fft_mid_5_15hz"] = p_mid_ratio
        feats[f"{prefix}_fft_high_15_40hz"] = p_high_ratio

    feats["demo_age"] = float(age) if (age is not None and pd.notna(age) and age < 120) else np.nan
    feats["demo_sex"] = float(sex) if (sex is not None and pd.notna(sex)) else np.nan
    return feats


def load_single_ecg_waveform(filename_lr: str, raw_dir: Path = PTBXL_RAW_DIR) -> np.ndarray:
    """Read a 100Hz 12-lead ECG waveform (1000, 12) using wfdb."""
    record_path = raw_dir / filename_lr
    if not (raw_dir / f"{filename_lr}.hea").exists():
        download_ptbxl_100hz_records([filename_lr], raw_dir=raw_dir, max_workers=2)
    sig, _ = wfdb.rdsamp(str(record_path))
    return np.asarray(sig, dtype=float)


def build_or_load_ptbxl_feature_dataset(
    force_rebuild: bool = False,
    parquet_path: Path = PTBXL_FEATURES_PARQUET_PATH,
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """
    Download real PTB-XL 100Hz records, extract 194 tabular features across all 12 leads,
    cache to data/processed/ptbxl_features.parquet, and save data/processed/ptbxl_audit_report.json.
    Strictly preserves strat_fold (1-8 Train, 9 Val, 10 Test) with zero patient overlap.
    """
    if parquet_path.exists() and not force_rebuild and PTBXL_AUDIT_REPORT_PATH.exists():
        df_cached = pd.read_parquet(parquet_path)
        meta_cols = {"ecg_id", "patient_id", "strat_fold", "superclass", "target", "filename_lr", "scp_codes"}
        feature_cols = [c for c in df_cached.columns if c not in meta_cols]
        with open(PTBXL_AUDIT_REPORT_PATH, "r", encoding="utf-8") as f:
            audit_report = json.load(f)
        return df_cached, feature_cols, audit_report

    df_db, df_scp = ensure_ptbxl_metadata()
    df_single, base_audit = map_scp_to_single_superclass(df_db, df_scp)

    cohort = select_stratified_cohort_for_waveform_download(df_single)
    download_ptbxl_100hz_records(cohort["filename_lr"].tolist(), raw_dir=PTBXL_RAW_DIR)

    records_list = []
    for ecg_id, row in cohort.iterrows():
        sig = load_single_ecg_waveform(row["filename_lr"], raw_dir=PTBXL_RAW_DIR)
        f_dict = extract_12lead_signal_features(
            sig,
            fs=100.0,
            age=row.get("age"),
            sex=row.get("sex"),
        )
        f_dict["ecg_id"] = int(ecg_id)
        f_dict["patient_id"] = float(row["patient_id"])
        f_dict["strat_fold"] = int(row["strat_fold"])
        f_dict["superclass"] = str(row["superclass"])
        f_dict["target"] = int(row["target"])
        f_dict["filename_lr"] = str(row["filename_lr"])
        f_dict["scp_codes"] = str(row["scp_codes"])
        records_list.append(f_dict)

    df_feat = pd.DataFrame(records_list)
    meta_cols = {"ecg_id", "patient_id", "strat_fold", "superclass", "target", "filename_lr", "scp_codes"}
    feature_cols = [c for c in df_feat.columns if c not in meta_cols]

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df_feat.to_parquet(parquet_path, index=False)

    # Verify strict patient isolation across Train (1-8), Val (9), and Test (10)
    train_sub = df_feat[df_feat["strat_fold"].isin(range(1, 9))]
    val_sub = df_feat[df_feat["strat_fold"] == 9]
    test_sub = df_feat[df_feat["strat_fold"] == 10]

    train_patients = set(train_sub["patient_id"].unique())
    val_patients = set(val_sub["patient_id"].unique())
    test_patients = set(test_sub["patient_id"].unique())

    audit_report = {
        **base_audit,
        "extracted_cohort_total": int(len(df_feat)),
        "num_extracted_features": int(len(feature_cols)),
        "splits": {
            "train_folds_1_8": int(len(train_sub)),
            "val_fold_9": int(len(val_sub)),
            "test_fold_10": int(len(test_sub)),
        },
        "class_distribution_by_split": {
            "train": {k: int(v) for k, v in train_sub["superclass"].value_counts().to_dict().items()},
            "val": {k: int(v) for k, v in val_sub["superclass"].value_counts().to_dict().items()},
            "test": {k: int(v) for k, v in test_sub["superclass"].value_counts().to_dict().items()},
        },
        "patient_overlap_check": {
            "train_val_overlap": int(len(train_patients & val_patients)),
            "train_test_overlap": int(len(train_patients & test_patients)),
            "val_test_overlap": int(len(val_patients & test_patients)),
        },
    }

    with open(PTBXL_AUDIT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    return df_feat, feature_cols, audit_report


def get_ptbxl_splits(df_feat: pd.DataFrame, feature_cols: List[str]):
    """Split PTB-XL features strictly using strat_fold: Train (1-8), Val (9), Test (10)."""
    train_df = df_feat[df_feat["strat_fold"].isin(range(1, 9))].reset_index(drop=True)
    val_df = df_feat[df_feat["strat_fold"] == 9].reset_index(drop=True)
    test_df = df_feat[df_feat["strat_fold"] == 10].reset_index(drop=True)

    X_train = train_df[feature_cols]
    y_train = train_df["target"].to_numpy()
    X_val = val_df[feature_cols]
    y_val = val_df["target"].to_numpy()
    X_test = test_df[feature_cols]
    y_test = test_df["target"].to_numpy()

    return (X_train, y_train, train_df), (X_val, y_val, val_df), (X_test, y_test, test_df)


def run_ptbxl_dimensionality_reduction(
    df_feat: Optional[pd.DataFrame] = None,
    feature_cols: Optional[List[str]] = None,
    output_dir: Path = ARTIFACTS_DIR,
) -> Dict[str, Any]:
    """
    Fit SimpleImputer + StandardScaler ONLY on PTB-XL Train (Folds 1-8).
    Run PCA (K_95, K_99), TruncatedSVD (Frobenius reconstruction error), and LDA (K=4 <= C-1).
    Save artifacts/ptbxl_pca_scree.png and artifacts/ptbxl_lda_vs_pca_5class.png.
    """
    if df_feat is None or feature_cols is None:
        df_feat, feature_cols, _ = build_or_load_ptbxl_feature_dataset()

    (X_train_raw, y_train, _), (X_val_raw, y_val, _), (X_test_raw, y_test, _) = get_ptbxl_splits(df_feat, feature_cols)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_train_raw))
    X_val = scaler.transform(imputer.transform(X_val_raw))
    X_test = scaler.transform(imputer.transform(X_test_raw))

    # 1. PCA
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_train)
    evr = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(evr)
    k_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    k_99 = int(np.searchsorted(cum_var, 0.99) + 1)

    Z_pca_train = pca_full.transform(X_train)[:, :3]

    # Save Scree Plot
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    comps = np.arange(1, len(cum_var) + 1)
    ax.bar(comps[:60], evr[:60], alpha=0.6, color="steelblue", label="Individual Variance (Top 60)")
    ax.plot(comps, cum_var, color="crimson", lw=2, label="Cumulative Variance Ratio")
    ax.axhline(0.95, color="green", linestyle="--", label=f"95% Variance (K_95 = {k_95})")
    ax.axhline(0.99, color="navy", linestyle=":", label=f"99% Variance (K_99 = {k_99})")
    ax.set_xlabel("Number of Principal Components (K)")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title(f"PTB-XL 12-Lead ECG PCA Scree Plot (D = {X_train.shape[1]} Features)")
    ax.legend(loc="center right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "ptbxl_pca_scree.png", dpi=150)
    plt.close(fig)

    # 2. TruncatedSVD
    orig_norm = float(np.linalg.norm(X_train, ord="fro"))
    svd_evals = []
    for k in [10, 25, 50, k_95, k_99]:
        eff_k = min(k, X_train.shape[1] - 1)
        svd = TruncatedSVD(n_components=eff_k, random_state=RANDOM_STATE)
        Z_s = svd.fit_transform(X_train)
        X_rec = svd.inverse_transform(Z_s)
        f_err = float(np.linalg.norm(X_train - X_rec, ord="fro"))
        svd_evals.append({
            "k": int(eff_k),
            "explained_variance_sum": round(float(np.sum(svd.explained_variance_ratio_)), 4),
            "frobenius_error": round(f_err, 4),
            "relative_frobenius_error": round(f_err / max(orig_norm, 1e-12), 4),
        })

    # 3. Supervised LDA (K = 4 <= C - 1 for 5 classes)
    lda = LinearDiscriminantAnalysis(n_components=4)
    Z_lda_train = lda.fit_transform(X_train, y_train)
    Z_lda_test = lda.transform(X_test)
    assert Z_lda_train.shape[1] == 4 and Z_lda_test.shape[1] == 4

    # Save LDA vs PCA 5-Class scatter plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    colors = ["#2b8cbe", "#e34a33", "#fd8d3c", "#756bb1", "#31a354"]
    for idx, sc_name in enumerate(PTBXL_SUPERCLASSES):
        mask = y_train == idx
        axes[0].scatter(
            Z_pca_train[mask, 0], Z_pca_train[mask, 1],
            label=sc_name, alpha=0.65, s=22, color=colors[idx]
        )
        axes[1].scatter(
            Z_lda_train[mask, 0], Z_lda_train[mask, 1],
            label=sc_name, alpha=0.65, s=22, color=colors[idx]
        )

    axes[0].set_title("Unsupervised PCA 2D (PC1 vs PC2) — PTB-XL 5 Superclasses")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Supervised LDA 2D (LD1 vs LD2) — PTB-XL 5 Superclasses")
    axes[1].set_xlabel("LD1")
    axes[1].set_ylabel("LD2")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "ptbxl_lda_vs_pca_5class.png", dpi=150)
    plt.close(fig)

    return {
        "input_dim_D": int(X_train.shape[1]),
        "pca_k_95": k_95,
        "pca_k_99": k_99,
        "lda_n_components": int(Z_lda_train.shape[1]),
        "lda_explained_variance_ratio": [round(float(x), 4) for x in lda.explained_variance_ratio_],
        "truncated_svd": svd_evals,
    }


if __name__ == "__main__":
    df_f, f_cols, audit = build_or_load_ptbxl_feature_dataset()
    dim_rep = run_ptbxl_dimensionality_reduction(df_f, f_cols)
    print("PTB-XL Audit:", json.dumps(audit, indent=2))
    print("PTB-XL Dim Reduction:", json.dumps(dim_rep, indent=2))
