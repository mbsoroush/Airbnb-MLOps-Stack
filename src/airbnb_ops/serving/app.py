"""The FastAPI application. Thin wiring: behaviour lives in service, predictor and contract."""
import logging
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .contract import summarize_validation_errors
from .predictor import predict_rows
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ErrorResponse,
    HealthResponse,
    ListingFeatures,
    ModelInfoResponse,
    PredictionResponse,
)
from .service import ModelService
from .settings import ServingSettings

logger = logging.getLogger("airbnb_ops.serving")

APP_TITLE = "Airbnb Listing Availability API"
DESCRIPTION = (
    "Predicts `high_demand_proxy` (a low-availability proxy: booked or blocked by the host, "
    "not confirmed demand) for one listing or a batch. Open `/docs` to try it. Audit, "
    "label-window and target fields are rejected as leakage."
)

_NOT_LOADED = {503: {"description": "The model is not loaded"}}
_INVALID = {422: {"model": ErrorResponse, "description": "Invalid or forbidden input"}}


def _app_version() -> str:
    try:
        return version("airbnb-ops")
    except PackageNotFoundError:
        return "0.0.0"


def create_app(service: ModelService | None = None) -> FastAPI:
    """Build the app. Tests pass a ModelService with a fake model; uvicorn uses the default."""
    service = service or ModelService(ServingSettings.from_env())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.load()  # never raises: a failure is stored and reported by /health
        yield

    app = FastAPI(title=APP_TITLE, version=_app_version(), description=DESCRIPTION,
                  lifespan=lifespan)
    app.state.model_service = service

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        body = summarize_validation_errors(errors)
        body["detail"] = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in errors
        ]
        return JSONResponse(status_code=422, content=jsonable_encoder(body))

    def run_prediction(records: list[ListingFeatures]) -> list[PredictionResponse]:
        try:
            bundle = service.require_model()
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail={"message": "The model is not loaded.", "reason": str(exc)},
            ) from exc
        try:
            results = predict_rows(
                bundle.pipeline,
                [record.model_dump() for record in records],
                service.columns,
                service.state.threshold,
            )
        except Exception as exc:
            logger.exception("prediction failed")
            raise HTTPException(
                status_code=500,
                detail={"message": "The model failed to produce a prediction.",
                        "error": type(exc).__name__},
            ) from exc
        return [PredictionResponse(**result) for result in results]

    @app.get("/", tags=["service"])
    def root() -> dict:
        return {
            "message": APP_TITLE,
            "docs": "/docs",
            "health": "/health",
            "model_info": "/model-info",
        }

    @app.get("/health", response_model=HealthResponse, responses=_NOT_LOADED, tags=["service"])
    def health():
        """200 when the model is loaded, 503 (with the reason) when it is not."""
        report = service.health()
        return JSONResponse(status_code=200 if report["model_loaded"] else 503, content=report)

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
    def model_info() -> ModelInfoResponse:
        """Which run is served, its dataset and threshold, and its scikit-learn versions."""
        return ModelInfoResponse(**service.info())

    @app.post("/predict", response_model=PredictionResponse,
              responses={**_INVALID, **_NOT_LOADED}, tags=["prediction"])
    def predict(payload: ListingFeatures) -> PredictionResponse:
        """Predict for one listing."""
        return run_prediction([payload])[0]

    @app.post("/predict/batch", response_model=BatchPredictionResponse,
              responses={**_INVALID, **_NOT_LOADED}, tags=["prediction"],
              summary="Predict Batch (alias of /predict-batch)",
              operation_id="predict_batch_alias")
    @app.post("/predict-batch", response_model=BatchPredictionResponse,
              responses={**_INVALID, **_NOT_LOADED}, tags=["prediction"])
    def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        """Predict for 1 to 100 listings. Results keep the order of the request."""
        predictions = run_prediction(payload.records)
        return BatchPredictionResponse(count=len(predictions), predictions=predictions)

    return app


app = create_app()
