"""FastAPI application entrypoint for ClimaQuest AI backend."""

from collections import defaultdict, deque
from contextlib import asynccontextmanager
import time

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import settings
from app.core.exceptions import ClimaQuestError
from app.core.logging_config import setup_logging
from app.db.init_db import init_database
from app.utils.time_utils import utc_now

logger = setup_logging(debug=settings.DEBUG)
_request_windows: dict[str, deque[float]] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database schema and provider registry on startup."""
    logger.info("Starting %s v%s (%s)", settings.APP_NAME, settings.APP_VERSION, settings.ENVIRONMENT)
    init_database()
    yield
    logger.info("Shutting down %s", settings.APP_NAME)


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "ClimaQuest AI — Global Weather Intelligence, Predictive Hazard Analysis & Early-Warning Platform. "
        "Understand. Analyze. Prepare for a Safer Tomorrow."
    ),
    openapi_url=f"{settings.API_V1_PREFIX}/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    """Enforce payload size limit and lightweight per-client rate limiting."""
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > settings.MAX_REQUEST_SIZE_BYTES:
        return JSONResponse(
            status_code=413,
            content={
                "error_code": "payload_too_large",
                "message": f"Request body exceeds maximum allowed size ({settings.MAX_REQUEST_SIZE_BYTES} bytes).",
                "details": None,
                "timestamp_utc": utc_now().isoformat(),
            },
        )

    client_host = request.client.host if request.client else "unknown"
    if client_host != "testclient" and settings.RATE_LIMIT_PER_MINUTE > 0:
        now = time.monotonic()
        dq = _request_windows[client_host]
        while dq and now - dq[0] > 60.0:
            dq.popleft()
        if len(dq) >= settings.RATE_LIMIT_PER_MINUTE:
            return JSONResponse(
                status_code=429,
                content={
                    "error_code": "rate_limit_exceeded",
                    "message": "Too many requests. Please retry shortly.",
                    "details": {"limit_per_minute": settings.RATE_LIMIT_PER_MINUTE},
                    "timestamp_utc": utc_now().isoformat(),
                },
            )
        dq.append(now)

    return await call_next(request)


@app.exception_handler(ClimaQuestError)
async def climaquest_error_handler(request: Request, exc: ClimaQuestError) -> JSONResponse:
    """Return consistent JSON error envelopes for domain and provider errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error_code": exc.error_code,
            "message": exc.message,
            "details": exc.details,
            "timestamp_utc": utc_now().isoformat(),
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return consistent JSON error envelopes for FastAPI request validation errors."""
    return JSONResponse(
        status_code=422,
        content={
            "error_code": "request_validation_error",
            "message": "Invalid request parameters or payload.",
            "details": exc.errors(),
            "timestamp_utc": utc_now().isoformat(),
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch unexpected server failures cleanly without leaking stack traces."""
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error_code": "internal_server_error",
            "message": "An unexpected internal server error occurred.",
            "details": None,
            "timestamp_utc": utc_now().isoformat(),
        },
    )


app.include_router(api_router, prefix=settings.API_V1_PREFIX)


@app.get("/", tags=["Root"])
def read_root() -> dict:
    """Root metadata endpoint."""
    return {
        "service": settings.APP_NAME,
        "tagline": "Understand. Analyze. Prepare for a Safer Tomorrow.",
        "version": settings.APP_VERSION,
        "docs_url": "/docs",
        "redoc_url": "/redoc",
        "health_url": f"{settings.API_V1_PREFIX}/health",
    }
