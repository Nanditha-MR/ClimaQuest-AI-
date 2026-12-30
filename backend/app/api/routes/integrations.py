"""Computer Vision (Member 2), AI/ML Bridge (Member 3), and Dashboard Overview routes."""

from datetime import datetime
from email.parser import BytesParser
from email.policy import default

from fastapi import APIRouter, Depends, Query, Request, status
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


def _parse_optional_int(val: str | None) -> int | None:
    if val is None or not val.strip():
        return None
    try:
        return int(val.strip())
    except ValueError as exc:
        raise ValidationError(f"Invalid integer form field: {val!r}") from exc


def _parse_optional_float(val: str | None) -> float | None:
    if val is None or not val.strip():
        return None
    try:
        return float(val.strip())
    except ValueError as exc:
        raise ValidationError(f"Invalid float form field: {val!r}") from exc


@router.post("/cv/analyze")
async def analyze_cv_satellite_image(
    request: Request,
    db: Session = Depends(get_db),
) -> dict:
    """Run CPU storm-region U-Net segmentation on an uploaded satellite frame (.npz, .npy, .png)."""
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        raise ValidationError("Expected multipart/form-data upload with a 'file' field.")

    raw_body = await request.body()
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    message = BytesParser(policy=default).parsebytes(header_block + raw_body)

    filename = "upload.png"
    file_bytes: bytes | None = None
    fields: dict[str, str] = {}

    for part in message.iter_parts():
        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            continue
        payload = part.get_payload(decode=True) or b""
        part_filename = part.get_filename()
        if field_name == "file" or part_filename:
            filename = part_filename or filename
            file_bytes = payload
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")

    if file_bytes is None:
        raise ValidationError("Missing 'file' field in multipart/form-data upload.")

    location_id = _parse_optional_int(fields.get("location_id"))
    event_uid = fields.get("event_uid") or None
    ts_raw = fields.get("timestamp_utc")
    timestamp_utc: datetime | None = None
    if ts_raw and ts_raw.strip():
        try:
            timestamp_utc = datetime.fromisoformat(ts_raw.strip().replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValidationError(f"Invalid timestamp_utc: {ts_raw!r}") from exc

    min_lat = _parse_optional_float(fields.get("min_lat"))
    min_lon = _parse_optional_float(fields.get("min_lon"))
    max_lat = _parse_optional_float(fields.get("max_lat"))
    max_lon = _parse_optional_float(fields.get("max_lon"))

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
        event_uid=event_uid,
        timestamp_utc=timestamp_utc,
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
