"""Backend configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Map model probability to risk categories
RISK_THRESHOLDS = {
    "low_max": 0.35,
    "moderate_max": 0.65,
}

RISK_CATEGORIES = {
    "low": "Low Risk",
    "moderate": "Moderate Risk",
    "high": "High Risk",
}

ASSESSMENT_MESSAGES = {
    "low": (
        "Based on the provided information, the estimated cardiovascular "
        "risk appears lower at this time."
    ),
    "moderate": (
        "Based on the provided information, there is a moderate estimated "
        "likelihood of cardiovascular risk. Consider discussing lifestyle "
        "factors with a healthcare professional."
    ),
    "high": (
        "Based on the provided information, there is a higher estimated "
        "likelihood of cardiovascular risk. This is a risk assessment, not "
        "a medical diagnosis. Please consult a qualified healthcare "
        "professional for proper evaluation."
    ),
}
