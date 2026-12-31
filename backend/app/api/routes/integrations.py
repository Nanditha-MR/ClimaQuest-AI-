"""Computer Vision (Member 2), AI/ML Bridge (Member 3), and Dashboard Overview routes."""

from datetime import datetime

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.core.exceptions import ValidationError
from app.cv.artifacts import get_cv_model_status
from app.cv.inference import StormCVAnalyzer
from app.db.session import get_db
from app.schemas.intelligence import AIMLModelOutputIn, CVDetectionIn, CVDetectionOut
from app.services.aiml_bridge import AIMLBridgeService
from app.services.cv_service import CVIntegrationService
from app.services.dashboard_service import DashboardService

router = APIRouter(tags=["Team Integrations & Dashboard"])
_cv_service = CVIntegrationService()
_cv_analyzer = StormCVAnalyzer(cv_integration=_cv_service)
_aiml_service = AIMLBridgeService()
_dashboard_service = DashboardService()


@router.get("/cv/status")
def get_cv_status() -> dict:
    """Return honest availability, artifact metadata, and proxy-supervision caveats for CV inference."""
    return get_cv_model_status()


@router.post("/cv/analyze")
async def analyze_cv_satellite_image(
    file: UploadFile = File(..., description="Satellite frame file (.npz, .npy, or .png)."),
    location_id: int | None = Form(default=None, description="Optional saved location ID."),
    event_uid: str | None = Form(default=None, description="Optional Storm DNA event UID."),
    timestamp_utc: str | None = Form(default=None, description="Optional ISO-8601 UTC timestamp (e.g. 2026-12-30T12:00:00Z)."),
    min_lat: float | None = Form(default=None, description="Optional southern latitude bound."),
    min_lon: float | None = Form(default=None, description="Optional western longitude bound."),
    max_lat: float | None = Form(default=None, description="Optional northern latitude bound."),
    max_lon: float | None = Form(default=None, description="Optional eastern longitude bound."),
    db: Session = Depends(get_db),
) -> dict:
    """Run CPU storm-region U-Net segmentation on an uploaded satellite frame (.npz, .npy, .png)."""
    file_bytes = await file.read()
    filename = file.filename or "upload.png"

    parsed_ts: datetime | None = None
    if timestamp_utc is not None and timestamp_utc.strip():
        try:
            parsed_ts = datetime.fromisoformat(timestamp_utc.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValidationError(f"Invalid timestamp_utc: {timestamp_utc!r}") from exc

    normalized_event_uid = event_uid.strip() if event_uid and event_uid.strip() else None

    geo_bounds = None
    if all(v is not None for v in (min_lat, min_lon, max_lat, max_lon)):
        geo_bounds = {
            "min_lat": float(min_lat),
            "min_lon": float(min_lon),
            "max_lat": float(max_lat),
            "max_lon": float(max_lon),
        }

    return _cv_analyzer.analyze_upload(
        db=db,
        filename=filename,
        content=file_bytes,
        location_id=location_id,
        event_uid=normalized_event_uid,
        timestamp_utc=parsed_ts,
        geo_bounds=geo_bounds,
    )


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
