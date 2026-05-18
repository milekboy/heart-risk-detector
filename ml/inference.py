"""Reproducible inference using saved artifacts."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ml.artifacts import ArtifactBundle, load_artifacts
from ml.config import FEATURE_ORDER, NUMERICAL_FEATURES


def calculate_bmi(height_cm: float, weight_kg: float) -> float:
    height_m = height_cm / 100.0
    return round(weight_kg / (height_m**2), 2)


def build_feature_row(features: dict[str, Any]) -> pd.DataFrame:
    """
    Build a single-row DataFrame in canonical feature order.

    Accepts ap_hi/ap_lo or systolic_bp/diastolic_bp aliases for API flexibility.
    BMI is calculated from height and weight when omitted.
    """
    row = dict(features)

    if "ap_hi" not in row and "systolic_bp" in row:
        row["ap_hi"] = row.pop("systolic_bp")
    if "ap_lo" not in row and "diastolic_bp" in row:
        row["ap_lo"] = row.pop("diastolic_bp")

    if "bmi" not in row:
        if "height" not in row or "weight" not in row:
            raise ValueError("Provide bmi or both height and weight")
        row["bmi"] = calculate_bmi(float(row["height"]), float(row["weight"]))

    missing = [name for name in FEATURE_ORDER if name not in row]
    if missing:
        raise ValueError(f"Missing required features: {missing}")

    data = {name: [row[name]] for name in FEATURE_ORDER}
    return pd.DataFrame(data)


def prepare_scaled_features(
    features: dict[str, Any], bundle: ArtifactBundle
) -> pd.DataFrame:
    """Build feature row and apply the saved scaler to numerical columns."""
    frame = build_feature_row(features)
    scaled = frame.copy()
    scaled[NUMERICAL_FEATURES] = bundle.scaler.transform(frame[NUMERICAL_FEATURES])
    return scaled[bundle.feature_order]


def predict(
    features: dict[str, Any],
    bundle: ArtifactBundle | None = None,
) -> dict[str, Any]:
    """
    Run inference on a single feature dict.

    Returns class label (0/1) and positive-class probability.
    """
    artifacts = bundle or load_artifacts()
    scaled = prepare_scaled_features(features, artifacts)

    label = int(artifacts.model.predict(scaled)[0])
    probability = float(artifacts.model.predict_proba(scaled)[0, 1])

    return {
        "prediction": label,
        "probability": probability,
    }


def predict_batch(
    rows: list[dict[str, Any]],
    bundle: ArtifactBundle | None = None,
) -> list[dict[str, Any]]:
    """Run inference on multiple rows; order and outputs are deterministic."""
    artifacts = bundle or load_artifacts()
    return [predict(row, artifacts) for row in rows]
