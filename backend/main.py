"""
Heart Risk Assessment API.

Run from project root:
    uvicorn backend.main:app --reload
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import MODELS_DIR
from backend.schemas import HealthResponse, PredictRequest, PredictResponse
from backend.services import build_prediction_response
from ml.artifacts import ArtifactBundle, load_artifacts, validate_artifact_files

ARTIFACTS: ArtifactBundle | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ARTIFACTS
    validate_artifact_files(MODELS_DIR)
    ARTIFACTS = load_artifacts(MODELS_DIR)
    yield
    ARTIFACTS = None


app = FastAPI(
    title="Heart Risk Assessment API",
    description=(
        "Cardiovascular risk assessment service. "
        "Predictions are for educational risk estimation only—not medical diagnosis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = exc.errors()
    messages = []
    for err in errors:
        loc = " → ".join(str(part) for part in err.get("loc", []) if part != "body")
        messages.append(f"{loc}: {err.get('msg', 'Invalid value')}" if loc else err.get("msg", "Invalid value"))
    return JSONResponse(
        status_code=422,
        content={"detail": "Validation failed", "errors": messages},
    )


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=ARTIFACTS is not None,
    )


@app.get("/", include_in_schema=False)
def read_root():
    """Redirect to Swagger UI documentation."""
    return RedirectResponse(url="/docs")


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_risk(payload: PredictRequest) -> PredictResponse:
    if ARTIFACTS is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    try:
        features = payload.to_feature_dict()
        result = build_prediction_response(features, ARTIFACTS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictResponse(
        risk_prediction=result["risk_prediction"],
        confidence_score=result["confidence_score"],
        confidence_percent=result["confidence_percent"],
        risk_category=result["risk_category"],
        assessment_message=result["assessment_message"],
    )
