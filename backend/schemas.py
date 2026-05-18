"""Pydantic request and response models."""

from pydantic import AliasChoices, BaseModel, Field, model_validator


class PredictRequest(BaseModel):
    age: float = Field(..., ge=18, le=100, description="Age in years")
    height: float = Field(..., ge=120, le=220, description="Height in cm")
    weight: float = Field(..., ge=30, le=250, description="Weight in kg")
    ap_hi: int = Field(
        ...,
        ge=70,
        le=250,
        description="Systolic blood pressure (mmHg)",
        validation_alias=AliasChoices("ap_hi", "systolic_bp"),
    )
    ap_lo: int = Field(
        ...,
        ge=40,
        le=180,
        description="Diastolic blood pressure (mmHg)",
        validation_alias=AliasChoices("ap_lo", "diastolic_bp"),
    )
    gender: int = Field(..., ge=1, le=2, description="1=Female, 2=Male")
    cholesterol: int = Field(..., ge=1, le=3, description="1=Normal, 2=Above, 3=Well above")
    gluc: int = Field(..., ge=1, le=3, description="Glucose level encoding")
    smoke: int = Field(..., ge=0, le=1, description="0=No, 1=Yes")
    alco: int = Field(..., ge=0, le=1, description="0=No, 1=Yes")
    active: int = Field(..., ge=0, le=1, description="0=Not active, 1=Active")

    @model_validator(mode="after")
    def validate_blood_pressure(self) -> "PredictRequest":
        if self.ap_hi <= self.ap_lo:
            raise ValueError("Systolic blood pressure must be greater than diastolic")
        return self

    def to_feature_dict(self) -> dict:
        return {
            "age": self.age,
            "height": self.height,
            "weight": self.weight,
            "ap_hi": self.ap_hi,
            "ap_lo": self.ap_lo,
            "gender": self.gender,
            "cholesterol": self.cholesterol,
            "gluc": self.gluc,
            "smoke": self.smoke,
            "alco": self.alco,
            "active": self.active,
        }


class PredictResponse(BaseModel):
    risk_prediction: int = Field(
        ...,
        description="Model risk indicator (0=lower, 1=elevated). Not a diagnosis.",
    )
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence for elevated risk class (0-1)",
    )
    confidence_percent: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Confidence expressed as percentage",
    )
    risk_category: str = Field(..., description="Low Risk, Moderate Risk, or High Risk")
    assessment_message: str = Field(
        ...,
        description="Human-readable, medically cautious risk assessment summary",
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
