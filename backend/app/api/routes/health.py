"""Health-check endpoint verifying server and database connectivity."""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.models.provider import ProviderStatus
from app.utils.time_utils import utc_now

router = APIRouter()


@router.get("/health", tags=["Health"])
def health_check(db: Session = Depends(get_db)) -> dict:
    """Verify API availability and SQLite/PostgreSQL connectivity."""
    db_status = "connected"
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = f"error: {exc}"

    return {
        "status": "ok" if db_status == "connected" else "degraded",
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "environment": settings.ENVIRONMENT,
        "database": db_status,
        "timestamp_utc": utc_now().isoformat(),
    }


@router.get("/health/ready", tags=["Health"])
def readiness_check(db: Session = Depends(get_db)) -> dict:
    """Detailed readiness check separating app, database, providers, and optional integrations."""
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    providers = db.query(ProviderStatus).all() if db_ok else []
    provider_summary = {
        p.provider_key: {
            "status": p.status,
            "requires_credentials": p.requires_credentials,
            "credentials_configured": p.credentials_configured,
        }
        for p in providers
    }
    return {
        "status": "ready" if db_ok else "not_ready",
        "application": "up",
        "database": "connected" if db_ok else "unavailable",
        "providers": provider_summary,
        "optional_integrations": {
            "cv_detection_api": "integration_ready_pending_member2_model",
            "aiml_external_models": "integration_ready_pending_member3_models",
        },
        "timestamp_utc": utc_now().isoformat(),
    }
