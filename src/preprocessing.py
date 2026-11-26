"""Custom scikit-learn transformers for Phase 2: Noise removal, imputation, feature engineering, encoding & scaling."""
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.config import (
    KAGGLE_CLINICAL_BOUNDS,
    KAGGLE_FEATURE_COLS,
    UCI_CATEGORICAL_NOMINAL_COLS,
    UCI_CATEGORICAL_ORDINAL_COLS,
    UCI_CLINICAL_BOUNDS,
    UCI_FEATURE_COLS,
    UCI_NUMERICAL_COLS,
)


class ClinicalOutlierHandler(BaseEstimator, TransformerMixin):
    """
    Step 2A.1: Clinical Outlier & Noise Handler.
    - Normalizes units (e.g., age in days -> years if age > 200, gender {1, 2} -> {0, 1}).
    - Converts clear data-entry artifacts (e.g., chol <= 0, trestbps <= 0) to NaN so they are properly imputed.
    - Clips values outside clinical bounds merged with Train-set IQR fences (preserving real severe pathology).
    - Fixes or clips ap_hi <= ap_lo inversions.
    """

    def __init__(
        self,
        dataset_type: str = "uci",
        iqr_multiplier: float = 3.0,
    ):
        self.dataset_type = dataset_type
        self.iqr_multiplier = iqr_multiplier

    def _to_df(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        cols = UCI_FEATURE_COLS if self.dataset_type == "uci" else KAGGLE_FEATURE_COLS
        return pd.DataFrame(X, columns=cols[: X.shape[1]])

    def _standardize_homogeneity(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in df.columns:
            if c != "source":
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

        # Homogeneity: age in days -> years
        if "age" in df.columns:
            # Check row-wise if age > 250 (days)
            mask_days = df["age"] > 250
            if mask_days.any():
                df.loc[mask_days, "age"] = df.loc[mask_days, "age"] / 365.25

        # Homogeneity: gender {1, 2} -> {0, 1}
        if "gender" in df.columns:
            mask_12 = df["gender"].isin([1, 2])
            if mask_12.all() and (df["gender"] == 2).any():
                df["gender"] = df["gender"] - 1

        # In UCI dataset, chol == 0 or trestbps == 0 are missing value codes
        if "chol" in df.columns:
            df.loc[df["chol"] <= 0, "chol"] = np.nan
        if "trestbps" in df.columns:
            df.loc[df["trestbps"] <= 0, "trestbps"] = np.nan

        return df

    def fit(self, X: Union[pd.DataFrame, np.ndarray], y: Optional[np.ndarray] = None):
        df = self._standardize_homogeneity(self._to_df(X))
        clinical_bounds = UCI_CLINICAL_BOUNDS if self.dataset_type == "uci" else KAGGLE_CLINICAL_BOUNDS

        self.effective_bounds_: Dict[str, Tuple[float, float]] = {}
        self.feature_names_in_ = [c for c in df.columns if c not in ("num", "target", "cardio", "source")]

        for col, (c_low, c_high) in clinical_bounds.items():
            if col in df.columns:
                s = df[col].dropna()
                s_valid = s[(s >= c_low) & (s <= c_high)]
                if len(s_valid) > 10:
                    q25 = float(np.percentile(s_valid, 25))
                    q75 = float(np.percentile(s_valid, 75))
                    iqr = max(q75 - q25, 1e-3)
                    iqr_low = q25 - self.iqr_multiplier * iqr
                    iqr_high = q75 + self.iqr_multiplier * iqr
                    # Combine clinical bounds with generous IQR fence so severe cases stay within clinical bounds
                    eff_low = max(c_low, iqr_low)
                    eff_high = min(c_high, iqr_high)
                    self.effective_bounds_[col] = (eff_low, eff_high)
                else:
                    self.effective_bounds_[col] = (c_low, c_high)
        return self

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        df = self._standardize_homogeneity(self._to_df(X))
        cols = [c for c in self.feature_names_in_ if c in df.columns]
        df = df[cols].copy()

        for col, (low, high) in self.effective_bounds_.items():
            if col in df.columns:
                df[col] = df[col].clip(lower=low, upper=high)

        # Ensure systolic > diastolic if ap_hi and ap_lo are present
        if "ap_hi" in df.columns and "ap_lo" in df.columns:
            inv_mask = (df["ap_hi"] <= df["ap_lo"]) & df["ap_hi"].notna() & df["ap_lo"].notna()
            if inv_mask.any():
                # Swap inverted readings or enforce minimum pulse pressure of 15 mmHg
                hi_vals = np.maximum(df.loc[inv_mask, "ap_hi"], df.loc[inv_mask, "ap_lo"])
                lo_vals = np.minimum(df.loc[inv_mask, "ap_hi"], df.loc[inv_mask, "ap_lo"])
                df.loc[inv_mask, "ap_hi"] = np.maximum(hi_vals, lo_vals + 15.0)
                df.loc[inv_mask, "ap_lo"] = lo_vals

        return df


class FlexibleImputer(BaseEstimator, TransformerMixin):
    """
    Step 2A.2: Missing value imputer supporting 3 strategies:
    - 'median': Median for numerical, most_frequent (mode) for categorical.
    - 'class_mean': Mean/mode stratified by age & sex subgroup learned on Train (inference-safe) or global mean.
    - 'knn': KNNImputer(n_neighbors=5) for numerical + mode for categorical.
    """

    def __init__(
        self,
        strategy: str = "median",
        dataset_type: str = "uci",
        n_neighbors: int = 5,
    ):
        self.strategy = strategy
        self.dataset_type = dataset_type
        self.n_neighbors = n_neighbors

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.columns_ = list(df.columns)

        if self.dataset_type == "uci":
            self.num_cols_ = [c for c in UCI_NUMERICAL_COLS if c in self.columns_]
        else:
            self.num_cols_ = [c for c in ["age", "height", "weight", "ap_hi", "ap_lo"] if c in self.columns_]
        self.cat_cols_ = [c for c in self.columns_ if c not in self.num_cols_]

        # Mode values for categorical columns
        self.cat_modes_: Dict[str, float] = {}
        for c in self.cat_cols_:
            s = df[c].dropna()
            self.cat_modes_[c] = float(s.mode().iloc[0]) if len(s) > 0 else 0.0

        # Global medians/means fallback for numerical columns
        self.num_fill_: Dict[str, float] = {}
        for c in self.num_cols_:
            s = df[c].dropna()
            if self.strategy == "class_mean":
                self.num_fill_[c] = float(s.mean()) if len(s) > 0 else 0.0
            else:
                self.num_fill_[c] = float(s.median()) if len(s) > 0 else 0.0

        # If strategy == 'class_mean', also compute sex-stratified means on Train
        self.group_means_: Dict[Tuple[float, str], float] = {}
        sex_col = "sex" if "sex" in df.columns else ("gender" if "gender" in df.columns else None)
        self.sex_col_ = sex_col
        if self.strategy == "class_mean" and sex_col is not None:
            for sex_val, grp in df.groupby(sex_col):
                for c in self.num_cols_:
                    s = grp[c].dropna()
                    if len(s) > 0:
                        self.group_means_[(float(sex_val), c)] = float(s.mean())

        if self.strategy == "knn" and len(self.num_cols_) > 0:
            self.knn_imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
            self.knn_imputer_.fit(df[self.num_cols_])

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.columns_)
        df = df[self.columns_].copy()

        # Impute categorical columns first with mode
        for c in self.cat_cols_:
            df[c] = df[c].fillna(self.cat_modes_[c])
            # Round categorical columns to integer codes
            df[c] = np.round(df[c])

        if self.strategy == "knn" and len(self.num_cols_) > 0:
            imputed_num = self.knn_imputer_.transform(df[self.num_cols_])
            df[self.num_cols_] = imputed_num
        elif self.strategy == "class_mean" and self.sex_col_ is not None:
            for c in self.num_cols_:
                if df[c].isna().any():
                    for sex_val in df[self.sex_col_].unique():
                        mask = df[c].isna() & (df[self.sex_col_] == sex_val)
                        fill_val = self.group_means_.get((float(sex_val), c), self.num_fill_[c])
                        df.loc[mask, c] = fill_val
                    df[c] = df[c].fillna(self.num_fill_[c])
        else:
            for c in self.num_cols_:
                df[c] = df[c].fillna(self.num_fill_[c])

        # Round discrete numerical features like 'ca'
        if "ca" in df.columns:
            df["ca"] = np.clip(np.round(df["ca"]), 0.0, 4.0)

        return df


class MedicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Step 2B.1 & 2B.2: Medical Feature Creation & Discretization.
    Creates:
    - If height & weight exist:
        * bmi = weight / ((height / 100) ** 2)
    - If ap_hi & ap_lo exist:
        * pulse_pressure = ap_hi - ap_lo
        * map_pressure = ap_lo + (pulse_pressure / 3.0)
    - If trestbps exists (UCI):
        * est_diastolic = trestbps * 0.65
        * pulse_pressure = trestbps - est_diastolic
        * map_pressure = est_diastolic + (pulse_pressure / 3.0)
        * chol_age_ratio = chol / (age + 1.0)
        * hr_reserve_ratio = thalach / (220.0 - age + 1.0)
    - Discretization mode (when discretize_only=True, for CategoricalNB):
        * Discretizes all continuous features into clinically meaningful ordinal bins (0, 1, 2, 3...).
    """

    def __init__(
        self,
        dataset_type: str = "uci",
        discretize_only: bool = False,
    ):
        self.dataset_type = dataset_type
        self.discretize_only = discretize_only

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None):
        df = self._create_features(X)
        self.feature_names_out_ = list(df.columns)
        return self

    def _create_features(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

        if "weight" in df.columns and "height" in df.columns:
            h_m = np.maximum(df["height"] / 100.0, 0.5)
            df["bmi"] = df["weight"] / (h_m ** 2)

        if "ap_hi" in df.columns and "ap_lo" in df.columns:
            df["pulse_pressure"] = df["ap_hi"] - df["ap_lo"]
            df["map_pressure"] = df["ap_lo"] + (df["pulse_pressure"] / 3.0)
        elif "trestbps" in df.columns:
            est_diastolic = df["trestbps"] * 0.65
            df["pulse_pressure"] = df["trestbps"] - est_diastolic
            df["map_pressure"] = est_diastolic + (df["pulse_pressure"] / 3.0)

        if "chol" in df.columns and "age" in df.columns:
            df["chol_age_ratio"] = df["chol"] / np.maximum(df["age"], 18.0)

        if "thalach" in df.columns and "age" in df.columns:
            max_pred_hr = np.maximum(220.0 - df["age"], 60.0)
            df["hr_reserve_ratio"] = df["thalach"] / max_pred_hr

        # Add clinical age group & BP stage bins
        if "age" in df.columns:
            df["age_group"] = pd.cut(
                df["age"],
                bins=[-np.inf, 40, 55, 65, np.inf],
                labels=[0, 1, 2, 3],
            ).astype(float)

        bp_col = "ap_hi" if "ap_hi" in df.columns else ("trestbps" if "trestbps" in df.columns else None)
        if bp_col is not None:
            df["bp_stage"] = pd.cut(
                df[bp_col],
                bins=[-np.inf, 120, 130, 140, 180, np.inf],
                labels=[0, 1, 2, 3, 4],
            ).astype(float)

        if self.discretize_only:
            return self._discretize_dataframe(df)

        return df

    def _discretize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        disc = pd.DataFrame(index=df.index)
        disc["age_group"] = df["age_group"].fillna(1).astype(int)
        if "bp_stage" in df.columns:
            disc["bp_stage"] = df["bp_stage"].fillna(1).astype(int)

        if "chol" in df.columns:
            disc["chol_bin"] = pd.cut(
                df["chol"],
                bins=[-np.inf, 200, 240, np.inf],
                labels=[0, 1, 2],
            ).fillna(1).astype(int)

        if "thalach" in df.columns:
            disc["thalach_bin"] = pd.cut(
                df["thalach"],
                bins=[-np.inf, 120, 150, np.inf],
                labels=[0, 1, 2],
            ).fillna(1).astype(int)

        if "oldpeak" in df.columns:
            disc["oldpeak_bin"] = pd.cut(
                df["oldpeak"],
                bins=[-np.inf, 0.5, 1.5, 2.5, np.inf],
                labels=[0, 1, 2, 3],
            ).fillna(0).astype(int)

        if "bmi" in df.columns:
            disc["bmi_bin"] = pd.cut(
                df["bmi"],
                bins=[-np.inf, 18.5, 25.0, 30.0, np.inf],
                labels=[0, 1, 2, 3],
            ).fillna(1).astype(int)

        for cat_c in ["sex", "gender", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal", "cholesterol", "gluc", "smoke", "alco", "active"]:
            if cat_c in df.columns:
                vals = np.maximum(np.round(df[cat_c]).astype(int), 0)
                disc[cat_c] = vals

        return disc

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._create_features(X)
        return df


class TabularEncoderScaler(BaseEstimator, TransformerMixin):
    """
    Step 2B.3 & 2B.4: One-Hot Encoding for nominal features + StandardScaler / MinMaxScaler for numerical features.
    Produces clean matrix X in R^(N x D) with 0 NaN and 0 Inf, preserving feature_names_out_.
    """

    def __init__(
        self,
        dataset_type: str = "uci",
        scaler_type: str = "standard",
        nominal_cols: Optional[List[str]] = None,
    ):
        self.dataset_type = dataset_type
        self.scaler_type = scaler_type
        self.nominal_cols = nominal_cols

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if self.nominal_cols is not None:
            self.nom_cols_ = [c for c in self.nominal_cols if c in df.columns]
        elif self.dataset_type == "uci":
            self.nom_cols_ = [c for c in ["cp", "restecg", "thal", "slope"] if c in df.columns]
        else:
            self.nom_cols_ = [c for c in ["cholesterol", "gluc"] if c in df.columns]

        self.num_and_ord_cols_ = [c for c in df.columns if c not in self.nom_cols_]

        if len(self.nom_cols_) > 0:
            self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.ohe_.fit(df[self.nom_cols_].astype(str))
            ohe_names = list(self.ohe_.get_feature_names_out(self.nom_cols_))
        else:
            self.ohe_ = None
            ohe_names = []

        if self.scaler_type == "minmax":
            self.scaler_ = MinMaxScaler()
        elif self.scaler_type == "none":
            self.scaler_ = None
        else:
            self.scaler_ = StandardScaler()

        if self.scaler_ is not None and len(self.num_and_ord_cols_) > 0:
            self.scaler_.fit(df[self.num_and_ord_cols_])

        self.feature_names_out_ = self.num_and_ord_cols_ + ohe_names
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        parts = []

        if len(self.num_and_ord_cols_) > 0:
            num_arr = df[self.num_and_ord_cols_].to_numpy(dtype=float)
            if self.scaler_ is not None:
                num_arr = self.scaler_.transform(df[self.num_and_ord_cols_])
            parts.append(num_arr)

        if self.ohe_ is not None and len(self.nom_cols_) > 0:
            ohe_arr = self.ohe_.transform(df[self.nom_cols_].astype(str))
            parts.append(ohe_arr)

        out = np.hstack(parts) if len(parts) > 1 else parts[0]
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out

    def get_feature_names_out(self, input_features=None) -> List[str]:
        return list(self.feature_names_out_)


def build_preprocessing_pipeline(
    dataset_type: str = "uci",
    impute_strategy: str = "median",
    scaler_type: str = "standard",
    discretize_for_cat_nb: bool = False,
) -> Pipeline:
    """
    Construct complete anti-leakage Layer-1 Preprocessing Pipeline.
    When discretize_for_cat_nb=True, returns non-negative integer categories suitable for CategoricalNB.
    """
    if discretize_for_cat_nb:
        return Pipeline([
            ("outlier", ClinicalOutlierHandler(dataset_type=dataset_type)),
            ("imputer", FlexibleImputer(strategy=impute_strategy, dataset_type=dataset_type)),
            ("feature_eng", MedicalFeatureEngineer(dataset_type=dataset_type, discretize_only=True)),
        ])

    return Pipeline([
        ("outlier", ClinicalOutlierHandler(dataset_type=dataset_type)),
        ("imputer", FlexibleImputer(strategy=impute_strategy, dataset_type=dataset_type)),
        ("feature_eng", MedicalFeatureEngineer(dataset_type=dataset_type, discretize_only=False)),
        ("encode_scale", TabularEncoderScaler(dataset_type=dataset_type, scaler_type=scaler_type)),
    ])
