"""Load and validate trained model artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.config import FEATURE_ORDER, MODELS_DIR, NUMERICAL_FEATURES


@dataclass(frozen=True)
class ArtifactBundle:
    model: XGBClassifier
    scaler: StandardScaler
    metadata: dict[str, Any]
    models_dir: Path

    @property
    def feature_order(self) -> list[str]:
        return list(self.metadata["feature_order"])

    @property
    def numerical_features(self) -> list[str]:
        return list(self.metadata["numerical_features"])


def _artifact_paths(models_dir: Path) -> dict[str, Path]:
    return {
        "model": models_dir / "model.pkl",
        "scaler": models_dir / "scaler.pkl",
        "features": models_dir / "features.json",
    }


def validate_artifact_files(models_dir: Path | None = None) -> Path:
    """Ensure all required artifact files exist."""
    directory = models_dir or MODELS_DIR
    paths = _artifact_paths(directory)
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing artifacts in {directory}: {', '.join(missing)}. "
            "Run `python train.py` first."
        )
    return directory


def validate_feature_metadata(metadata: dict[str, Any]) -> None:
    """Ensure features.json matches the canonical training configuration."""
    required_keys = (
        "feature_order",
        "numerical_features",
        "categorical_features",
        "target",
        "encodings",
    )
    for key in required_keys:
        if key not in metadata:
            raise ValueError(f"features.json is missing required key: {key}")

    if metadata["feature_order"] != FEATURE_ORDER:
        raise ValueError(
            "feature_order in features.json does not match ml.config.FEATURE_ORDER"
        )

    if metadata["numerical_features"] != NUMERICAL_FEATURES:
        raise ValueError(
            "numerical_features in features.json does not match ml.config.NUMERICAL_FEATURES"
        )


def load_artifacts(models_dir: Path | None = None) -> ArtifactBundle:
    """Load model, scaler, and metadata from disk."""
    directory = validate_artifact_files(models_dir)
    paths = _artifact_paths(directory)

    model = joblib.load(paths["model"])
    scaler = joblib.load(paths["scaler"])

    with open(paths["features"], encoding="utf-8") as f:
        metadata = json.load(f)

    validate_feature_metadata(metadata)

    if not isinstance(model, XGBClassifier):
        raise TypeError(f"Expected XGBClassifier, got {type(model).__name__}")
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Expected StandardScaler, got {type(scaler).__name__}")

    return ArtifactBundle(
        model=model,
        scaler=scaler,
        metadata=metadata,
        models_dir=directory,
    )
