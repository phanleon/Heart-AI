"""Phase 3: Dimensionality Reduction (PCA, LDA, TruncatedSVD) wrappers, analysis, and visualizations."""
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from src.config import ARTIFACTS_DIR, DATA_PROCESSED_DIR, RANDOM_STATE, UCI_FEATURE_COLS, UCI_TARGET_BINARY, UCI_TARGET_MULTICLASS
from src.preprocessing import build_preprocessing_pipeline


class SafeLDATransformer(BaseEstimator, TransformerMixin):
    """
    Supervised LDA wrapper that automatically caps n_components <= min(n_features, n_classes - 1).
    Works seamlessly inside a scikit-learn Pipeline for both binary (K=1) and multi-class (K <= C-1).
    """

    def __init__(self, max_components: Optional[int] = None):
        self.max_components = max_components

    def fit(self, X: np.ndarray, y: np.ndarray):
        classes = np.unique(y)
        max_allowed = min(X.shape[1], len(classes) - 1)
        if self.max_components is not None:
            n_comp = min(self.max_components, max_allowed)
        else:
            n_comp = max_allowed
        self.n_components_ = max(1, n_comp)
        self.lda_ = LinearDiscriminantAnalysis(n_components=self.n_components_)
        self.lda_.fit(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.lda_.transform(X)


def analyze_pca(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    X_test: Optional[np.ndarray] = None,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Fit PCA on standardized X_train, compute cumulative variance ratio r_K,
    determine K_95 (r_K >= 0.95) and K_99 (r_K >= 0.99).
    """
    pca_full = PCA(random_state=random_state)
    pca_full.fit(X_train)

    evr = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(evr)

    k_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    k_99 = int(np.searchsorted(cum_var, 0.99) + 1)
    k_95 = min(k_95, X_train.shape[1])
    k_99 = min(k_99, X_train.shape[1])

    pca_95 = PCA(n_components=k_95, random_state=random_state).fit(X_train)
    pca_3d = PCA(n_components=min(3, X_train.shape[1]), random_state=random_state).fit(X_train)

    return {
        "pca_full": pca_full,
        "pca_95": pca_95,
        "pca_3d": pca_3d,
        "explained_variance_ratio": evr.tolist(),
        "cumulative_variance": cum_var.tolist(),
        "k_95": k_95,
        "k_99": k_99,
        "Z_train_3d": pca_3d.transform(X_train),
        "Z_val_3d": pca_3d.transform(X_val) if X_val is not None else None,
        "Z_test_3d": pca_3d.transform(X_test) if X_test is not None else None,
    }


def analyze_lda(
    X_train: np.ndarray,
    y_train_binary: np.ndarray,
    y_train_multi: np.ndarray,
    X_test: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fit Supervised LDA:
    - Binary (C=2 => K=1): Project onto LD1.
    - Multi-class (C=5 => K <= 4): Project onto LD1..LD4.
    """
    lda_bin = LinearDiscriminantAnalysis(n_components=1)
    Z_train_bin = lda_bin.fit_transform(X_train, y_train_binary)
    Z_test_bin = lda_bin.transform(X_test) if X_test is not None else None

    n_classes = len(np.unique(y_train_multi))
    k_multi = min(4, n_classes - 1, X_train.shape[1])
    lda_multi = LinearDiscriminantAnalysis(n_components=k_multi)
    Z_train_multi = lda_multi.fit_transform(X_train, y_train_multi)
    Z_test_multi = lda_multi.transform(X_test) if X_test is not None else None

    return {
        "lda_binary": lda_bin,
        "lda_multiclass": lda_multi,
        "Z_train_binary_1d": Z_train_bin,
        "Z_test_binary_1d": Z_test_bin,
        "Z_train_multi": Z_train_multi,
        "Z_test_multi": Z_test_multi,
        "multiclass_explained_variance_ratio": getattr(lda_multi, "explained_variance_ratio_", np.array([])).tolist(),
    }


def analyze_truncated_svd(
    X_train: np.ndarray,
    k_values: Tuple[int, ...] = (2, 5, 10, 15),
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """
    Apply TruncatedSVD across various k components and compute Frobenius reconstruction error
    ||A - inverse_transform(Z)||_F and relative Frobenius error.
    """
    norm_orig = float(np.linalg.norm(X_train, ord="fro"))
    results = []
    max_k = X_train.shape[1] - 1

    for k in k_values:
        eff_k = min(k, max_k)
        if eff_k < 1:
            continue
        svd = TruncatedSVD(n_components=eff_k, random_state=random_state)
        Z = svd.fit_transform(X_train)
        X_rec = svd.inverse_transform(Z)
        frob_err = float(np.linalg.norm(X_train - X_rec, ord="fro"))
        rel_err = frob_err / max(norm_orig, 1e-12)
        results.append({
            "k": eff_k,
            "explained_variance_sum": round(float(np.sum(svd.explained_variance_ratio_)), 4),
            "frobenius_error": round(frob_err, 4),
            "relative_frobenius_error": round(rel_err, 4),
        })

    return {
        "original_frobenius_norm": round(norm_orig, 4),
        "svd_evaluations": results,
    }


def save_dim_reduction_plots_and_report(output_dir: Path = ARTIFACTS_DIR) -> Dict[str, Any]:
    """
    Run full Phase 3 analysis on UCI Train/Val/Test splits, save plots (Scree plot,
    PCA 2D/3D, LDA 1D density & Multi-class 2D comparison) and JSON report to artifacts/.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_train.csv")
    val_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_val.csv")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "uci_test.csv")

    pipe = build_preprocessing_pipeline(dataset_type="uci", impute_strategy="median", scaler_type="standard")
    X_train = pipe.fit_transform(train_df[UCI_FEATURE_COLS])
    X_val = pipe.transform(val_df[UCI_FEATURE_COLS])
    X_test = pipe.transform(test_df[UCI_FEATURE_COLS])

    y_train_bin = train_df[UCI_TARGET_BINARY].to_numpy()
    y_train_multi = train_df[UCI_TARGET_MULTICLASS].to_numpy()

    pca_res = analyze_pca(X_train, X_val, X_test)
    lda_res = analyze_lda(X_train, y_train_bin, y_train_multi, X_test)
    svd_res = analyze_truncated_svd(X_train)

    # 1. Scree Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    comps = np.arange(1, len(pca_res["cumulative_variance"]) + 1)
    ax.bar(comps, pca_res["explained_variance_ratio"], alpha=0.6, label="Individual Explained Variance")
    ax.step(comps, pca_res["cumulative_variance"], where="mid", color="crimson", lw=2, label="Cumulative Variance")
    ax.axhline(0.95, color="green", linestyle="--", label=f"95% Threshold (K={pca_res['k_95']})")
    ax.axhline(0.99, color="navy", linestyle=":", label=f"99% Threshold (K={pca_res['k_99']})")
    ax.set_xlabel("Principal Component Index (K)")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("PCA Scree Plot & Cumulative Explained Variance (UCI Heart)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "pca_scree_plot.png", dpi=150)
    plt.close(fig)

    # 2. PCA 2D & 3D Scatter Plots
    Z_pca = pca_res["Z_train_3d"]
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    scatter1 = ax1.scatter(Z_pca[:, 0], Z_pca[:, 1], c=y_train_bin, cmap="coolwarm", alpha=0.75, edgecolors="k", s=35)
    ax1.set_xlabel("PC1")
    ax1.set_ylabel("PC2")
    ax1.set_title("PCA 2D Projection (Binary Target)")
    plt.colorbar(scatter1, ax=ax1, label="Disease (0/1)")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.scatter(Z_pca[:, 0], Z_pca[:, 1], Z_pca[:, 2], c=y_train_bin, cmap="coolwarm", alpha=0.75, s=30)
    ax2.set_xlabel("PC1")
    ax2.set_ylabel("PC2")
    ax2.set_zlabel("PC3")
    ax2.set_title("PCA 3D Projection (PC1, PC2, PC3)")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_2d_3d_scatter.png", dpi=150)
    plt.close(fig)

    # 3. LDA Binary 1D Density & Multi-class 2D Comparison vs PCA
    Z_lda_1d = lda_res["Z_train_binary_1d"].ravel()
    Z_lda_multi = lda_res["Z_train_multi"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.kdeplot(x=Z_lda_1d[y_train_bin == 0], fill=True, label="Healthy (0)", ax=axes[0], color="steelblue")
    sns.kdeplot(x=Z_lda_1d[y_train_bin == 1], fill=True, label="Heart Disease (1)", ax=axes[0], color="crimson")
    axes[0].set_title("LDA Binary 1D Projection (LD1 Density)")
    axes[0].set_xlabel("LD1")
    axes[0].legend()

    sc_lda = axes[1].scatter(
        Z_lda_multi[:, 0], Z_lda_multi[:, 1], c=y_train_multi, cmap="viridis", alpha=0.8, edgecolors="k", s=35
    )
    axes[1].set_title("Supervised LDA 2D (5-Class Severity 0..4)")
    axes[1].set_xlabel("LD1")
    axes[1].set_ylabel("LD2")
    plt.colorbar(sc_lda, ax=axes[1], label="Severity Class")

    sc_pca = axes[2].scatter(
        Z_pca[:, 0], Z_pca[:, 1], c=y_train_multi, cmap="viridis", alpha=0.8, edgecolors="k", s=35
    )
    axes[2].set_title("Unsupervised PCA 2D (5-Class Severity 0..4)")
    axes[2].set_xlabel("PC1")
    axes[2].set_ylabel("PC2")
    plt.colorbar(sc_pca, ax=axes[2], label="Severity Class")

    fig.tight_layout()
    fig.savefig(output_dir / "lda_vs_pca_comparison.png", dpi=150)
    plt.close(fig)

    report = {
        "input_dim_D": int(X_train.shape[1]),
        "pca_k_95": pca_res["k_95"],
        "pca_k_99": pca_res["k_99"],
        "pca_cumulative_variance": [round(x, 4) for x in pca_res["cumulative_variance"]],
        "lda_multiclass_explained_variance_ratio": [round(x, 4) for x in lda_res["multiclass_explained_variance_ratio"]],
        "truncated_svd": svd_res,
    }
    with open(output_dir / "dim_reduction_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = save_dim_reduction_plots_and_report()
    print(json.dumps(rep, indent=2))
