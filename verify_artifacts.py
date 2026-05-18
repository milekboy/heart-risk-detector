"""
Verify saved model artifacts load correctly and produce reproducible predictions.

Usage:
    python verify_artifacts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.artifacts import load_artifacts, validate_artifact_files
from ml.config import FEATURE_ORDER, MODELS_DIR
from ml.inference import predict, predict_batch


# Fixed sample inputs for reproducibility checks (not from training set)
SAMPLE_INPUTS = [
    {
        "age": 55,
        "height": 170,
        "weight": 75,
        "ap_hi": 120,
        "ap_lo": 80,
        "gender": 2,
        "cholesterol": 2,
        "gluc": 1,
        "smoke": 0,
        "alco": 0,
        "active": 1,
    },
    {
        "age": 42,
        "height": 165,
        "weight": 90,
        "ap_hi": 150,
        "ap_lo": 95,
        "gender": 1,
        "cholesterol": 3,
        "gluc": 2,
        "smoke": 1,
        "alco": 0,
        "active": 0,
    },
]

# Expected outputs from the current trained model (updated when model is retrained)
EXPECTED_OUTPUTS = [
    {"prediction": 0, "probability": 0.4144120216369629},
    {"prediction": 1, "probability": 0.8807565569877625},
]


def _assert_close(actual: float, expected: float, label: str) -> None:
    if abs(actual - expected) > 1e-6:
        raise AssertionError(
            f"{label}: expected {expected}, got {actual}"
        )


def verify_files_exist() -> None:
    directory = validate_artifact_files()
    print(f"  All artifact files present in {directory}")


def verify_load() -> None:
    bundle = load_artifacts()
    print(f"  Model type: {type(bundle.model).__name__}")
    print(f"  Scaler type: {type(bundle.scaler).__name__}")
    print(f"  Features: {len(bundle.feature_order)} ({', '.join(FEATURE_ORDER)})")
    assert bundle.feature_order == FEATURE_ORDER


def verify_reproducible_predictions() -> None:
    bundle = load_artifacts()

    for sample in SAMPLE_INPUTS:
        first = predict(sample, bundle)
        second = predict(sample, bundle)
        if first != second:
            raise AssertionError(
                f"Non-reproducible prediction for sample: {first} vs {second}"
            )

    batch = predict_batch(SAMPLE_INPUTS, bundle)
    for row, single in zip(batch, SAMPLE_INPUTS):
        if row != predict(single, bundle):
            raise AssertionError("Batch prediction differs from single prediction")

    print("  Repeated predictions are identical")


def verify_expected_outputs() -> None:
    bundle = load_artifacts()

    for sample, expected in zip(SAMPLE_INPUTS, EXPECTED_OUTPUTS):
        result = predict(sample, bundle)
        if result["prediction"] != expected["prediction"]:
            raise AssertionError(
                f"Prediction mismatch: expected {expected['prediction']}, "
                f"got {result['prediction']}"
            )
        _assert_close(result["probability"], expected["probability"], "probability")

    print("  Sample predictions match stored reference values")


def main() -> None:
    print("\n" + "=" * 50)
    print("Artifact Verification")
    print("=" * 50)

    print("\n[1] Artifact files")
    verify_files_exist()

    print("\n[2] Load artifacts")
    verify_load()

    print("\n[3] Reproducibility")
    verify_reproducible_predictions()

    print("\n[4] Reference predictions")
    verify_expected_outputs()

    metrics = load_artifacts().metadata.get("evaluation_metrics", {})
    if metrics:
        print("\n[5] Training metrics (from features.json)")
        for name, value in metrics.items():
            print(f"  {name}: {value:.4f}")

    print("\nAll verification checks passed.\n")


if __name__ == "__main__":
    main()
