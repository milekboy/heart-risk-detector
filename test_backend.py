"""
Step 4 — Local backend verification.

Run from project root:
    python test_backend.py

Optional (live server must be running on port 8000):
    python test_backend.py --live
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
from fastapi.testclient import TestClient

from backend.main import app

VALID_PAYLOAD = {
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
}

HIGH_RISK_PAYLOAD = {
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
}


def run_inprocess_tests() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    with TestClient(app) as client:
        # /health
        r = client.get("/health")
        ok = r.status_code == 200 and r.json().get("model_loaded") is True
        results.append(("/health", ok, str(r.json())))

        # Swagger /docs available
        r = client.get("/docs")
        results.append(("/docs (Swagger UI)", r.status_code == 200, f"status {r.status_code}"))

        # OpenAPI schema
        r = client.get("/openapi.json")
        paths = r.json().get("paths", {}) if r.status_code == 200 else {}
        has_predict = "/predict" in paths
        has_health = "/health" in paths
        results.append(
            (
                "/openapi.json",
                r.status_code == 200 and has_predict and has_health,
                f"paths: {list(paths.keys())}",
            )
        )

        # Sample prediction — moderate/low boundary sample
        r = client.post("/predict", json=VALID_PAYLOAD)
        body = r.json() if r.status_code == 200 else {}
        ok = (
            r.status_code == 200
            and "risk_category" in body
            and "confidence_score" in body
            and "assessment_message" in body
        )
        results.append(
            (
                "POST /predict (sample)",
                ok,
                f"{body.get('risk_category')} @ {body.get('confidence_percent')}%",
            )
        )

        # High risk sample
        r = client.post("/predict", json=HIGH_RISK_PAYLOAD)
        body = r.json() if r.status_code == 200 else {}
        ok = r.status_code == 200 and body.get("risk_category") == "High Risk"
        results.append(
            (
                "POST /predict (high risk)",
                ok,
                f"{body.get('risk_category')} | prediction={body.get('risk_prediction')}",
            )
        )

        # Aliases systolic_bp / diastolic_bp
        alias_payload = {**VALID_PAYLOAD}
        del alias_payload["ap_hi"]
        del alias_payload["ap_lo"]
        alias_payload["systolic_bp"] = 120
        alias_payload["diastolic_bp"] = 80
        r = client.post("/predict", json=alias_payload)
        results.append(
            ("POST /predict (BP aliases)", r.status_code == 200, f"status {r.status_code}")
        )

        # Invalid: systolic <= diastolic
        bad_bp = {**VALID_PAYLOAD, "ap_hi": 80, "ap_lo": 120}
        r = client.post("/predict", json=bad_bp)
        results.append(
            ("Invalid BP order (expect 422)", r.status_code == 422, str(r.json().get("detail", r.json())))
        )

        # Invalid: age out of range
        bad_age = {**VALID_PAYLOAD, "age": 10}
        r = client.post("/predict", json=bad_age)
        results.append(("Invalid age (expect 422)", r.status_code == 422, f"status {r.status_code}"))

        # Invalid: missing field
        incomplete = {"age": 55, "height": 170}
        r = client.post("/predict", json=incomplete)
        results.append(("Missing fields (expect 422)", r.status_code == 422, f"status {r.status_code}"))

    return results


def run_live_tests(base_url: str = "http://127.0.0.1:8000") -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    try:
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            r = client.get("/health")
            ok = r.status_code == 200 and r.json().get("model_loaded") is True
            results.append(("LIVE /health", ok, str(r.json())))

            r = client.get("/docs")
            results.append(("LIVE /docs", r.status_code == 200, f"status {r.status_code}"))

            r = client.post("/predict", json=VALID_PAYLOAD)
            body = r.json() if r.status_code == 200 else r.text
            results.append(
                (
                    "LIVE POST /predict",
                    r.status_code == 200,
                    str(body)[:120],
                )
            )
    except httpx.ConnectError:
        results.append(
            (
                "LIVE server",
                False,
                f"Could not connect to {base_url}. Start with: python -m uvicorn backend.main:app --reload",
            )
        )

    return results


def print_results(results: list[tuple[str, bool, str]]) -> int:
    passed = 0
    print("\n" + "=" * 60)
    print("Backend Test Results (Step 4)")
    print("=" * 60)
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"  [{status}] {name}")
        print(f"         {detail}")
    print("=" * 60)
    print(f"  {passed}/{len(results)} passed")
    print("=" * 60 + "\n")
    return 0 if passed == len(results) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also test a running uvicorn server at http://127.0.0.1:8000",
    )
    args = parser.parse_args()

    results = run_inprocess_tests()
    if args.live:
        results.extend(run_live_tests())

    sys.exit(print_results(results))


if __name__ == "__main__":
    main()
