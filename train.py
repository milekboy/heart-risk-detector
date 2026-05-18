"""
Train the cardiovascular risk XGBoost classifier.

Usage:
    python train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.config import DATA_PATH, MODELS_DIR
from ml.preprocessing import preprocess_pipeline
from ml.training import run_training_pipeline


def print_section(title: str) -> None:
    print(f"\n{'=' * 50}")
    print(title)
    print("=" * 50)


def main() -> None:
    print_section("Heart Risk Model — Training Pipeline")
    print(f"Dataset: {DATA_PATH}")

    X, y, cleaning_stats = preprocess_pipeline()

    print_section("Data Cleaning Summary")
    for key, value in cleaning_stats.items():
        print(f"  {key}: {value:,}")

    print_section("Training XGBoost")
    print(f"  Samples: {len(X):,}")
    print(f"  Features: {len(X.columns)}")
    print(f"  Positive class rate: {y.mean():.2%}")

    _, _, metrics = run_training_pipeline(X, y, cleaning_stats)

    print_section("Evaluation Metrics (held-out test set)")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

    print_section("Artifacts Saved")
    for name in ("model.pkl", "scaler.pkl", "features.json"):
        path = MODELS_DIR / name
        print(f"  {path}")

    print("\nRun `python verify_artifacts.py` to validate artifacts.\n")
    print("Training complete.\n")


if __name__ == "__main__":
    main()
