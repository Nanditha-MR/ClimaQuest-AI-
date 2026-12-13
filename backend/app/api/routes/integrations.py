"""Computer Vision (Member 2), AI/ML Bridge (Member 3), and Dashboard Overview routes."""

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.intelligence import AIMLModelOutputIn, CVDetectionIn, CVDetectionOut
from app.services.aiml_bridge import AIMLBridgeService
from app.services.cv_service import CVIntegrationService
from app.services.dashboard_service import DashboardService

router = APIRouter(tags=["Team Integrations & Dashboard"])
_cv_service = CVIntegrationService()
_aiml_service = AIMLBridgeService()
_dashboard_service = DashboardService()


@router.post("/cv/detections", response_model=CVDetectionOut, status_code=status.HTTP_201_CREATED)
def submit_cv_detection(payload: CVDetectionIn, db: Session = Depends(get_db)) -> CVDetectionOut:
    """Ingest storm-region detections from Member 2's Computer Vision pipeline."""
    return _cv_service.ingest_detection(db, payload)


@router.get("/cv/detections", response_model=list[CVDetectionOut])
def list_cv_detections(
    event_uid: str | None = Query(default=None),
    location_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[CVDetectionOut]:
    """Retrieve stored Computer Vision storm detections."""
    return _cv_service.list_detections(db, event_uid=event_uid, location_id=location_id)


@router.get("/aiml/status")
def get_aiml_integration_status() -> dict:
    """Report implemented backend analytics vs pending Member 3 external models."""
    return _aiml_service.get_integration_status()


@router.get("/aiml/features/{location_id}")
def export_clean_features_for_aiml(
    location_id: int,
    limit: int = Query(default=240, ge=1, le=2000),
    db: Session = Depends(get_db),
) -> dict:
    """Export normalized and feature-engineered time-series data for Member 3."""
    return _aiml_service.export_clean_features(db, location_id=location_id, limit=limit)


@router.post("/aiml/outputs", status_code=status.HTTP_201_CREATED)
def submit_aiml_model_output(
    payload: AIMLModelOutputIn,
    db: Session = Depends(get_db),
) -> dict:
    """Accept anomaly/uncertainty results from Member 3's AI/ML module."""
    return _aiml_service.register_model_output(db, payload)


@router.get("/dashboard/overview")
def get_global_dashboard_overview(db: Session = Depends(get_db)) -> dict:
    """Global platform summary for Member 1's React dashboard."""
    return _dashboard_service.get_global_overview(db)
