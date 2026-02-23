"""
main.py - FastAPI application factory and route definitions for the prediction API.

Why this module exists:
    Defines the REST API endpoints for the prediction service. The API is
    separate from the web UI so it can be consumed by other systems
    (dashboards, automated pipelines, etc.) independently.

Design decisions:
    - We use FastAPI's lifespan context manager (not deprecated startup events)
      to load model artifacts once at startup and clean up on shutdown.
    - All routes return typed Pydantic response models so the OpenAPI docs
      are accurate and clients get schema validation.
    - Request logging uses a middleware that assigns a run_id to every request
      for end-to-end traceability.
    - CORS is enabled for localhost origins only to allow the web UI (running
      on a different port) to call the API during development.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..config import load_app_config, load_train_config, PROJECT_ROOT
from ..logging_utils import setup_logging
from ..utils import generate_run_id, utc_now_iso
from .rate_limit import init_rate_limiter, rate_limit_dependency
from .schemas import ErrorResponse, HealthResponse, PredictionRequest, PredictionResponse
from .service import inference_service

logger = logging.getLogger(__name__)


# ── Application lifespan ──────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan context manager.

    Code before 'yield' runs at startup; code after runs at shutdown.
    We load model artifacts here so they are available for all requests
    without being reloaded on every call.
    """
    # ── Startup ───────────────────────────────────────────────────────────────
    setup_logging()
    logger.info("Program Risk AI API starting up...")

    app_config = load_app_config()
    train_config = load_train_config()

    # Initialize rate limiter.
    init_rate_limiter(
        max_requests=app_config.rate_limit.max_requests,
        window_seconds=app_config.rate_limit.window_seconds,
    )
    logger.info(
        "Rate limiter initialized: %d req/%ds",
        app_config.rate_limit.max_requests,
        app_config.rate_limit.window_seconds,
    )

    # Load model artifacts.
    artifacts_dir = app_config.artifacts_dir
    if artifacts_dir.exists() and (artifacts_dir / "clf_model.pkl").exists():
        try:
            inference_service.load(artifacts_dir, train_config)
            logger.info("Model artifacts loaded successfully.")
        except Exception as e:
            logger.error("Failed to load model artifacts: %s", e)
            logger.warning(
                "API will start but predictions will fail until models are trained. "
                "Run: python -m program_risk_ai.cli train"
            )
    else:
        logger.warning(
            "Model artifacts not found at %s. "
            "Run 'python -m program_risk_ai.cli train' to train models.",
            artifacts_dir,
        )

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("Program Risk AI API shutting down.")


# ── Application factory ───────────────────────────────────────────────────────

def create_api_app() -> FastAPI:
    """
    Create and configure the FastAPI application.

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="Program Risk AI - Prediction API",
        description=(
            "REST API for predicting cost overrun probability and schedule slip days "
            "on DoD-style acquisition programs using EVM metrics and risk signals."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS middleware ───────────────────────────────────────────────────────
    # Allow the web UI (on port 8080) to call the API (on port 8000).
    # In production, replace with specific allowed origins.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ── Request logging middleware ────────────────────────────────────────────
    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any) -> Any:
        """
        Log every request with timing and a unique request ID.

        This middleware assigns a request_id to every incoming request
        and logs the method, path, status code, and duration.
        """
        request_id = generate_run_id()
        request.state.request_id = request_id
        start_time = time.monotonic()

        response = await call_next(request)

        duration_ms = (time.monotonic() - start_time) * 1000
        logger.info(
            "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )

        # Add request ID to response headers for client-side tracing.
        response.headers["X-Request-ID"] = request_id
        return response

    # ── Exception handlers ────────────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """
        Catch-all exception handler that returns a structured error response.
        Prevents internal error details from leaking to clients.
        """
        request_id = getattr(request.state, "request_id", "unknown")
        logger.error(
            "Unhandled exception: request_id=%s error=%s",
            request_id, str(exc), exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "detail": "An unexpected error occurred. Check server logs.",
                "run_id": request_id,
            },
        )

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Health check",
        tags=["System"],
    )
    async def health_check() -> HealthResponse:
        """
        Check API health and model load status.

        Returns 200 if the API is running. The model_loaded field indicates
        whether predictions are available.
        """
        return HealthResponse(
            status="ok",
            model_loaded=inference_service.is_loaded,
            version="1.0.0",
        )

    @app.post(
        "/api/predict",
        response_model=PredictionResponse,
        summary="Predict program risk",
        tags=["Prediction"],
        dependencies=[Depends(rate_limit_dependency)],
    )
    async def predict(
        request_body: PredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        """
        Predict cost overrun probability and schedule slip days for a program.

        Accepts a JSON payload of EVM metrics, risk register signals, staffing
        indicators, and qualitative sentiment scores for one reporting period.

        Returns:
            - cost_overrun_probability: 0.0 to 1.0
            - cost_overrun_label: 0 or 1
            - schedule_slip_days_pred: projected days of schedule slip
            - risk_level: LOW, MEDIUM, HIGH, or CRITICAL
            - top_features_clf: SHAP-based explanation for cost overrun prediction
            - top_features_reg: SHAP-based explanation for schedule slip prediction
        """
        if not inference_service.is_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": "model_not_loaded",
                    "message": (
                        "Model artifacts not loaded. "
                        "Run 'python -m program_risk_ai.cli train' first."
                    ),
                },
            )

        try:
            result = inference_service.predict(request_body)
            return result
        except RuntimeError as e:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"error": "prediction_failed", "message": str(e)},
            ) from e

    @app.get(
        "/api/metrics",
        summary="Get model evaluation metrics",
        tags=["Metrics"],
    )
    async def get_metrics() -> dict[str, Any]:
        """
        Return the latest model evaluation metrics from the artifacts directory.

        Returns the contents of metrics.json generated by the evaluation pipeline.
        """
        app_config = load_app_config()
        metrics_path = app_config.artifacts_dir / "metrics.json"

        if not metrics_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": "metrics_not_found",
                    "message": (
                        "Metrics file not found. "
                        "Run 'python -m program_risk_ai.cli evaluate' first."
                    ),
                },
            )

        from ..utils import load_json
        return load_json(metrics_path)

    @app.get(
        "/api/drift",
        summary="Get drift report results",
        tags=["Drift"],
    )
    async def get_drift() -> dict[str, Any]:
        """
        Return the latest drift detection results.
        """
        app_config = load_app_config()
        drift_path = app_config.runs_dir / "drift" / "drift_results.json"

        if not drift_path.exists():
            # Also check the artifacts dir.
            drift_path = app_config.artifacts_dir / "drift_results.json"

        if not drift_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": "drift_results_not_found",
                    "message": (
                        "Drift results not found. "
                        "Run 'python -m program_risk_ai.cli drift-report' first."
                    ),
                },
            )

        from ..utils import load_json
        return load_json(drift_path)

    @app.get(
        "/api/projects",
        summary="List projects from the dataset",
        tags=["Data"],
    )
    async def list_projects(
        limit: int = 50,
        offset: int = 0,
        program_type: str | None = None,
        contractor_size: str | None = None,
    ) -> dict[str, Any]:
        """
        Return a paginated list of projects from the processed dataset.

        Supports filtering by program_type and contractor_size.
        """
        app_config = load_app_config()
        data_path = PROJECT_ROOT / "data" / "processed" / "features.parquet"

        if not data_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={
                    "error": "data_not_found",
                    "message": (
                        "Dataset not found. "
                        "Run 'python -m program_risk_ai.cli generate-data' first."
                    ),
                },
            )

        import pandas as pd
        df = pd.read_parquet(data_path)

        # Get one row per project (the latest week).
        latest = (
            df.sort_values("week_number")
            .groupby("project_id")
            .last()
            .reset_index()
        )

        # Apply filters.
        if program_type:
            latest = latest[latest["program_type"] == program_type]
        if contractor_size:
            latest = latest[latest["contractor_size"] == contractor_size]

        total = len(latest)
        page = latest.iloc[offset : offset + limit]

        # Select summary columns.
        summary_cols = [
            "project_id", "program_type", "contractor_size", "bac_millions",
            "cpi", "spi", "avg_risk_score", "cost_overrun_label",
            "schedule_slip_days", "week_number",
        ]
        summary_cols = [c for c in summary_cols if c in page.columns]

        return {
            "total": total,
            "offset": offset,
            "limit": limit,
            "projects": page[summary_cols].to_dict(orient="records"),
        }

    @app.get(
        "/api/projects/{project_id}",
        summary="Get project time series data",
        tags=["Data"],
    )
    async def get_project(project_id: str) -> dict[str, Any]:
        """
        Return all weekly rows for a specific project.
        """
        data_path = PROJECT_ROOT / "data" / "processed" / "features.parquet"

        if not data_path.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": "data_not_found", "message": "Dataset not found."},
            )

        import pandas as pd
        df = pd.read_parquet(data_path)
        project_df = df[df["project_id"] == project_id].sort_values("week_number")

        if len(project_df) == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail={"error": "project_not_found", "message": f"Project {project_id} not found."},
            )

        # Select columns for the time series view.
        ts_cols = [
            "week_number", "report_date", "cpi", "spi", "cv", "sv",
            "avg_risk_score", "open_risks_count", "scope_change_index",
            "fte_utilization_ratio", "sentiment_score",
            "cost_overrun_label", "schedule_slip_days",
        ]
        ts_cols = [c for c in ts_cols if c in project_df.columns]

        meta_cols = ["project_id", "program_type", "contractor_size", "bac_millions"]
        meta_cols = [c for c in meta_cols if c in project_df.columns]
        meta = project_df[meta_cols].iloc[0].to_dict()

        return {
            "project_id": project_id,
            "metadata": meta,
            "timeseries": project_df[ts_cols].to_dict(orient="records"),
            "n_weeks": len(project_df),
        }

    @app.get(
        "/api/runs",
        summary="List experiment runs",
        tags=["Registry"],
    )
    async def list_runs(limit: int = 20) -> dict[str, Any]:
        """
        Return a list of recent experiment runs from the registry.
        """
        app_config = load_app_config()
        from ..models.registry import ExperimentRegistry
        registry = ExperimentRegistry(app_config.runs_dir)
        runs = registry.list_runs(limit=limit)
        return {"runs": runs, "total": len(runs)}

    return app


# Module-level app instance for uvicorn.
app = create_api_app()
