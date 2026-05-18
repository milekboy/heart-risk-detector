"""Configuration for the heart risk training pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "cardio_train.csv"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Raw CSV column names (semicolon-separated Kaggle export)
RAW_COLUMNS = {
    "id": "id",
    "age": "age",
    "gender": "gender",
    "height": "height",
    "weight": "weight",
    "ap_hi": "ap_hi",
    "ap_lo": "ap_lo",
    "cholesterol": "cholesterol",
    "gluc": "gluc",
    "smoke": "smoke",
    "alco": "alco",
    "active": "active",
    "cardio": "cardio",
}

TARGET_COLUMN = "cardio"

NUMERICAL_FEATURES = [
    "age",
    "height",
    "weight",
    "bmi",
    "ap_hi",
    "ap_lo",
]

CATEGORICAL_FEATURES = [
    "gender",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
]

FEATURE_ORDER = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Clinical / app-aligned bounds for outlier removal
AGE_YEARS_MIN = 18
AGE_YEARS_MAX = 100
HEIGHT_MIN_CM = 120
HEIGHT_MAX_CM = 220
WEIGHT_MIN_KG = 30
WEIGHT_MAX_KG = 250
SYSTOLIC_BP_MIN = 70
SYSTOLIC_BP_MAX = 250
DIASTOLIC_BP_MIN = 40
DIASTOLIC_BP_MAX = 180
BMI_MIN = 12.0
BMI_MAX = 60.0

VALID_GENDER = {1, 2}
VALID_CHOLESTEROL = {1, 2, 3}
VALID_GLUCOSE = {1, 2, 3}
VALID_BINARY = {0, 1}

FEATURE_ENCODINGS = {
    "gender": {"Female": 1, "Male": 2},
    "cholesterol": {
        "Normal": 1,
        "Above Normal": 2,
        "Well Above Normal": 3,
    },
    "gluc": {
        "Normal": 1,
        "Above Normal": 2,
        "Well Above Normal": 3,
    },
    "smoke": {"No": 0, "Yes": 1},
    "alco": {"No": 0, "Yes": 1},
    "active": {"Not Active": 0, "Active": 1},
}

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "eval_metric": "logloss",
    "n_jobs": -1,
}
