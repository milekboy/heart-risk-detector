"""Dataset loading, cleaning, and feature engineering."""

from __future__ import annotations

import pandas as pd

from ml.config import (
    AGE_YEARS_MAX,
    AGE_YEARS_MIN,
    BMI_MAX,
    BMI_MIN,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DIASTOLIC_BP_MAX,
    DIASTOLIC_BP_MIN,
    FEATURE_ORDER,
    HEIGHT_MAX_CM,
    HEIGHT_MIN_CM,
    NUMERICAL_FEATURES,
    SYSTOLIC_BP_MAX,
    SYSTOLIC_BP_MIN,
    TARGET_COLUMN,
    VALID_BINARY,
    VALID_CHOLESTEROL,
    VALID_GENDER,
    VALID_GLUCOSE,
    WEIGHT_MAX_KG,
    WEIGHT_MIN_KG,
)


def load_raw_dataset(path: str | None = None) -> pd.DataFrame:
    """Load the Kaggle cardiovascular dataset."""
    csv_path = path or str(DATA_PATH)
    df = pd.read_csv(csv_path, sep=";")
    return df


def _days_to_years(age_days: pd.Series) -> pd.Series:
    return (age_days / 365.25).round(1)


def _calculate_bmi(height_cm: pd.Series, weight_kg: pd.Series) -> pd.Series:
    height_m = height_cm / 100.0
    return (weight_kg / (height_m**2)).round(2)


def _fix_swapped_blood_pressure(df: pd.DataFrame) -> pd.DataFrame:
    """Swap ap_hi/ap_lo when systolic is lower than diastolic (common data error)."""
    swapped = df["ap_hi"] < df["ap_lo"]
    if swapped.any():
        hi = df.loc[swapped, "ap_hi"].copy()
        lo = df.loc[swapped, "ap_lo"].copy()
        df.loc[swapped, "ap_hi"] = lo.values
        df.loc[swapped, "ap_lo"] = hi.values
    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Clean and engineer features. Returns cleaned frame and removal stats.
    """
    stats: dict[str, int] = {"initial_rows": len(df)}
    work = df.copy()

    work["age"] = _days_to_years(work["age"])
    work["bmi"] = _calculate_bmi(work["height"], work["weight"])
    work = _fix_swapped_blood_pressure(work)

    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

    # Drop duplicate patient profiles (ignore id)
    dup_mask = work.duplicated(subset=feature_cols + [TARGET_COLUMN], keep="first")
    stats["duplicate_rows_removed"] = int(dup_mask.sum())
    work = work.loc[~dup_mask].copy()

    valid_mask = (
        work["age"].between(AGE_YEARS_MIN, AGE_YEARS_MAX)
        & work["height"].between(HEIGHT_MIN_CM, HEIGHT_MAX_CM)
        & work["weight"].between(WEIGHT_MIN_KG, WEIGHT_MAX_KG)
        & work["bmi"].between(BMI_MIN, BMI_MAX)
        & work["ap_hi"].between(SYSTOLIC_BP_MIN, SYSTOLIC_BP_MAX)
        & work["ap_lo"].between(DIASTOLIC_BP_MIN, DIASTOLIC_BP_MAX)
        & (work["ap_hi"] > work["ap_lo"])
        & work["gender"].isin(VALID_GENDER)
        & work["cholesterol"].isin(VALID_CHOLESTEROL)
        & work["gluc"].isin(VALID_GLUCOSE)
        & work["smoke"].isin(VALID_BINARY)
        & work["alco"].isin(VALID_BINARY)
        & work["active"].isin(VALID_BINARY)
        & work[TARGET_COLUMN].isin(VALID_BINARY)
    )

    stats["outlier_rows_removed"] = int((~valid_mask).sum())
    work = work.loc[valid_mask].copy()

    stats["final_rows"] = len(work)
    stats["rows_removed_total"] = stats["initial_rows"] - stats["final_rows"]

    return work, stats


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract model features (X) and target (y)."""
    X = df[FEATURE_ORDER].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def preprocess_pipeline(path: str | None = None) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Full preprocessing: load, clean, return X and y."""
    raw = load_raw_dataset(path)
    cleaned, stats = clean_dataset(raw)
    X, y = build_feature_matrix(cleaned)
    return X, y, stats
