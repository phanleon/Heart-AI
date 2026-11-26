"""Phase 7 (Upgraded): Pydantic schemas with strict clinical range validators [RULE-05], Track 1 CAD Report & Track 2 PTB-XL ECG."""
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class PatientRecordInput(BaseModel):
    """
    Clinical input schema for a patient cardiovascular record.
    Supports all 13 UCI clinical attributes plus optional Kaggle physical attributes
    (height, weight, ap_hi, ap_lo) with strict biological range validation.
    """
    age: float = Field(..., ge=18.0, le=110.0, description="Patient age in years [18, 110]")
    sex: int = Field(..., ge=0, le=1, description="Biological sex (0=Female, 1=Male)")
    cp: int = Field(default=4, ge=1, le=4, description="Chest pain type (1=Typical angina, 2=Atypical, 3=Non-anginal, 4=Asymptomatic)")
    trestbps: float = Field(default=130.0, ge=60.0, le=250.0, description="Resting systolic blood pressure in mmHg [60, 250]")
    chol: float = Field(default=220.0, ge=80.0, le=650.0, description="Serum cholesterol in mg/dl [80, 650]")
    fbs: int = Field(default=0, ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (0=False, 1=True)")
    restecg: int = Field(default=0, ge=0, le=2, description="Resting ECG results (0=Normal, 1=ST-T abnormality, 2=LV hypertrophy)")
    thalach: float = Field(default=150.0, ge=50.0, le=240.0, description="Maximum heart rate achieved in bpm [50, 240]")
    exang: int = Field(default=0, ge=0, le=1, description="Exercise-induced angina (0=No, 1=Yes)")
    oldpeak: float = Field(default=1.0, ge=0.0, le=10.0, description="ST depression induced by exercise relative to rest [0.0, 10.0]")
    slope: int = Field(default=2, ge=1, le=3, description="Slope of peak exercise ST segment (1=Upsloping, 2=Flat, 3=Downsloping)")
    ca: float = Field(default=0.0, ge=0.0, le=4.0, description="Number of major vessels (0-4) colored by fluoroscopy")
    thal: int = Field(default=3, ge=3, le=7, description="Thalassemia (3=Normal, 6=Fixed defect, 7=Reversible defect)")

    # Optional blood pressure & anthropometric fields for ap_hi > ap_lo clinical rule verification
    ap_hi: Optional[float] = Field(default=None, ge=60.0, le=250.0, description="Optional Systolic BP (mmHg)")
    ap_lo: Optional[float] = Field(default=None, ge=30.0, le=180.0, description="Optional Diastolic BP (mmHg)")
    height: Optional[float] = Field(default=None, ge=120.0, le=220.0, description="Optional Height in cm")
    weight: Optional[float] = Field(default=None, ge=30.0, le=250.0, description="Optional Weight in kg")

    @model_validator(mode="after")
    def validate_blood_pressure_physiology(self) -> "PatientRecordInput":
        """[RULE-05] Enforce physiological invariant: systolic BP (ap_hi) must strictly exceed diastolic BP (ap_lo)."""
        if self.ap_hi is not None and self.ap_lo is not None:
            if self.ap_hi <= self.ap_lo:
                raise ValueError(
                    f"Physiological violation: Systolic BP ap_hi ({self.ap_hi}) must be strictly greater than Diastolic BP ap_lo ({self.ap_lo})."
                )
        if self.ap_lo is not None and self.trestbps <= self.ap_lo:
            raise ValueError(
                f"Physiological violation: Resting Systolic BP trestbps ({self.trestbps}) must be strictly greater than Diastolic BP ap_lo ({self.ap_lo})."
            )
        return self


class BinaryPredictionResponse(BaseModel):
    prediction: int = Field(..., description="0 (No Heart Disease) or 1 (Heart Disease Detected)")
    probability: float = Field(..., ge=0.0, le=1.0, description="Calibrated probability of cardiovascular disease")
    risk_level: Literal["Low", "Medium", "High"]
    threshold_used: float
    model_family: str
    disease_name: str
    severity_label: str
    clinical_findings: List[str]
    recommendations: List[str]
    disclaimer: str


class MulticlassPredictionResponse(BaseModel):
    prediction: int = Field(..., ge=0, le=4, description="Predicted coronary severity level (0..4)")
    probabilities: List[float] = Field(..., description="5-class probability distribution summing to 1.0")
    severity_label: str
    disease_name: str
    clinical_findings: List[str]
    recommendations: List[str]
    disclaimer: str


class ShapFeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    impact_direction: str


class ExplainResponse(BaseModel):
    base_value: float
    predicted_probability: float
    shap_sum_plus_base: float
    top_features: List[ShapFeatureContribution]
    disease_name: str
    severity_label: str
    clinical_findings: List[str]
    recommendations: List[str]
    disclaimer: str


class ECGPredictionRequest(BaseModel):
    """
    Input schema for POST /predict/ecg:
    Accepts either:
    - ecg_id: A PTB-XL Test Fold 10 record ID (e.g., from held-out test samples), OR
    - features: A dict of extracted 12-lead ECG tabular features, OR
    - signal_12lead: Raw 12-lead waveform matrix of shape (T, 12) at 100Hz.
    """
    ecg_id: Optional[int] = Field(default=None, description="PTB-XL Test Fold 10 record ID for live clinical demo")
    features: Optional[Dict[str, float]] = Field(default=None, description="Extracted 12-lead ECG feature dictionary")
    signal_12lead: Optional[List[List[float]]] = Field(default=None, description="Optional raw (T, 12) 100Hz ECG signal array")
    age: Optional[float] = Field(default=60.0, ge=1.0, le=120.0)
    sex: Optional[int] = Field(default=1, ge=0, le=1)


class ECGPredictionResponse(BaseModel):
    predicted_class_index: int = Field(..., ge=0, le=4)
    predicted_superclass: Literal["NORM", "MI", "STTC", "CD", "HYP"]
    disease_name_vi: str
    probabilities: Dict[str, float]
    probability_list: List[float]
    top_contributing_features: List[Dict[str, float | str]]
    model_family: str
    disclaimer: str
