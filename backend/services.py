"""Prediction and risk categorization logic."""

from __future__ import annotations

from backend.config import ASSESSMENT_MESSAGES, RISK_CATEGORIES, RISK_THRESHOLDS
from ml.artifacts import ArtifactBundle
from ml.inference import predict


def categorize_risk(probability: float) -> str:
    if probability < RISK_THRESHOLDS["low_max"]:
        return RISK_CATEGORIES["low"]
    if probability <= RISK_THRESHOLDS["moderate_max"]:
        return RISK_CATEGORIES["moderate"]
    return RISK_CATEGORIES["high"]


def _message_key(risk_category: str) -> str:
    if risk_category == RISK_CATEGORIES["low"]:
        return "low"
    if risk_category == RISK_CATEGORIES["moderate"]:
        return "moderate"
    return "high"


def build_prediction_response(
    features: dict,
    bundle: ArtifactBundle,
) -> dict:
    result = predict(features, bundle)
    probability = result["probability"]
    risk_category = categorize_risk(probability)
    message_key = _message_key(risk_category)

    return {
        "risk_prediction": result["prediction"],
        "confidence_score": round(probability, 4),
        "confidence_percent": round(probability * 100, 1),
        "risk_category": risk_category,
        "assessment_message": ASSESSMENT_MESSAGES[message_key],
    }
