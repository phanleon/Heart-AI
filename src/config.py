"""Global configuration, clinical boundaries, and feature schemas."""
from pathlib import Path
from typing import Dict, List, Tuple

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Ensure directories exist
for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, ARTIFACTS_DIR, NOTEBOOKS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Global Constants
RANDOM_STATE: int = 42
CV_FOLDS: int = 5
TARGET_RECALL_MIN: float = 0.90

# Split Ratios (70% Train, 15% Val, 15% Test)
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15

# File paths
UCI_RAW_PATH = DATA_RAW_DIR / "uci_heart.csv"
KAGGLE_RAW_PATH = DATA_RAW_DIR / "kaggle_cardio.csv"

BEST_BINARY_PIPELINE_PATH = ARTIFACTS_DIR / "best_binary_pipeline.joblib"
BEST_MULTI_PIPELINE_PATH = ARTIFACTS_DIR / "best_multi_pipeline.joblib"
METRICS_SUMMARY_PATH = ARTIFACTS_DIR / "metrics_summary.json"
MODEL_ARENA_BUNDLE_PATH = ARTIFACTS_DIR / "model_arena_bundle.joblib"

# =====================================================================
# Tier 3 / Track 2: PTB-XL 100Hz 12-Lead ECG 5-Disease Diagnosis
# =====================================================================
PTBXL_RAW_DIR = DATA_RAW_DIR / "ptbxl"
PTBXL_FEATURES_PARQUET_PATH = DATA_PROCESSED_DIR / "ptbxl_features.parquet"
PTBXL_AUDIT_REPORT_PATH = DATA_PROCESSED_DIR / "ptbxl_audit_report.json"
BEST_PTBXL_PIPELINE_PATH = ARTIFACTS_DIR / "best_ptbxl_pipeline.joblib"
PTBXL_METRICS_SUMMARY_PATH = ARTIFACTS_DIR / "ptbxl_metrics_summary.json"

PTBXL_SUPERCLASSES: List[str] = ["NORM", "MI", "STTC", "CD", "HYP"]
PTBXL_CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(PTBXL_SUPERCLASSES)}
PTBXL_IDX_TO_CLASS: Dict[int, str] = {i: c for i, c in enumerate(PTBXL_SUPERCLASSES)}
PTBXL_LEAD_NAMES: List[str] = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# =====================================================================
# Tier 1: UCI Heart Disease Schema (13 inputs + target 'num' 0..4)
# =====================================================================
UCI_FEATURE_COLS: List[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

UCI_NUMERICAL_COLS: List[str] = [
    "age", "trestbps", "chol", "thalach", "oldpeak", "ca"
]

UCI_CATEGORICAL_NOMINAL_COLS: List[str] = [
    "cp", "restecg", "thal"
]

UCI_CATEGORICAL_ORDINAL_COLS: List[str] = [
    "sex", "fbs", "exang", "slope"
]

UCI_TARGET_MULTICLASS: str = "num"
UCI_TARGET_BINARY: str = "target"

# Clinical plausible bounds for UCI dataset: (min, max)
UCI_CLINICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age": (18.0, 110.0),
    "trestbps": (60.0, 250.0),
    "chol": (80.0, 650.0),
    "thalach": (50.0, 240.0),
    "oldpeak": (0.0, 10.0),
    "ca": (0.0, 4.0),
}

# =====================================================================
# Tier 2: Kaggle Cardiovascular Disease Schema (11 inputs + target 'cardio')
# =====================================================================
KAGGLE_FEATURE_COLS: List[str] = [
    "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active"
]

KAGGLE_NUMERICAL_COLS: List[str] = [
    "age", "height", "weight", "ap_hi", "ap_lo"
]

KAGGLE_CATEGORICAL_NOMINAL_COLS: List[str] = []

KAGGLE_CATEGORICAL_ORDINAL_COLS: List[str] = [
    "gender", "cholesterol", "gluc", "smoke", "alco", "active"
]

KAGGLE_TARGET_COL: str = "cardio"

# Clinical plausible bounds for Kaggle Cardio dataset: (min, max)
KAGGLE_CLINICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age": (18.0, 110.0),       # after converting days -> years
    "height": (120.0, 220.0),   # cm
    "weight": (30.0, 250.0),    # kg
    "ap_hi": (60.0, 250.0),     # mmHg systolic
    "ap_lo": (30.0, 180.0),     # mmHg diastolic
}
