"""Model training, evaluation, and artifact persistence."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import joblib
import sklearn
import xgboost
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ml.config import (
    CATEGORICAL_FEATURES,
    FEATURE_ENCODINGS,
    FEATURE_ORDER,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    XGBOOST_PARAMS,
)


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train[NUMERICAL_FEATURES])
    return scaler


def scale_features(
    X: pd.DataFrame, scaler: StandardScaler, fit: bool = False
) -> pd.DataFrame:
    """Scale numerical columns; categoricals unchanged."""
    result = X.copy()
    if fit:
        result[NUMERICAL_FEATURES] = scaler.fit_transform(X[NUMERICAL_FEATURES])
    else:
        result[NUMERICAL_FEATURES] = scaler.transform(X[NUMERICAL_FEATURES])
    return result


def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series) -> XGBClassifier:
    model = XGBClassifier(**XGBOOST_PARAMS)
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: XGBClassifier, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }


def build_reproducibility_metadata() -> dict:
    return {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
    }


def build_features_metadata() -> dict:
    return {
        "feature_order": FEATURE_ORDER,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET_COLUMN,
        "encodings": FEATURE_ENCODINGS,
        "reproducibility": build_reproducibility_metadata(),
        "notes": {
            "age": "Years (converted from days in raw dataset)",
            "bmi": "kg/m^2, calculated from height (cm) and weight (kg)",
            "ap_hi": "Systolic blood pressure (mmHg)",
            "ap_lo": "Diastolic blood pressure (mmHg)",
        },
    }


def save_artifacts(
    model: XGBClassifier,
    scaler: StandardScaler,
    metrics: dict[str, float],
    cleaning_stats: dict[str, int],
    output_dir: Path | None = None,
) -> Path:
    out = output_dir or MODELS_DIR
    out.mkdir(parents=True, exist_ok=True)

    metadata = build_features_metadata()
    metadata["evaluation_metrics"] = metrics
    metadata["cleaning_stats"] = cleaning_stats

    joblib.dump(model, out / "model.pkl")
    joblib.dump(scaler, out / "scaler.pkl")

    with open(out / "features.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return out


def run_training_pipeline(
    X: pd.DataFrame, y: pd.Series, cleaning_stats: dict[str, int]
) -> tuple[XGBClassifier, StandardScaler, dict[str, float]]:
    X_train, X_test, y_train, y_test = split_data(X, y)

    scaler = fit_scaler(X_train)
    X_train_scaled = scale_features(X_train, scaler)
    X_test_scaled = scale_features(X_test, scaler)

    model = train_xgboost(X_train_scaled, y_train)
    metrics = evaluate_model(model, X_test_scaled, y_test)

    save_artifacts(model, scaler, metrics, cleaning_stats)
    return model, scaler, metrics
