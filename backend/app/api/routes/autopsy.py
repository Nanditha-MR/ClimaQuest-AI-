"""Forecast Autopsy Lab and Analytical Alert Center routes."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.intelligence import AlertRecord
from app.schemas.intelligence import AlertOut, AutopsyRequest, AutopsyResponse
from app.services.alert_service import AlertService
from app.services.autopsy_service import AutopsyService
from app.services.location_service import LocationService

router = APIRouter(tags=["Forecast Autopsy & Alerts"])
_location_service = LocationService()
_autopsy_service = AutopsyService()
_alert_service = AlertService()


def _serialize_alert(a: AlertRecord) -> AlertOut:
    return AlertOut(
        alert_uid=a.alert_uid,
        location_id=a.location_id,
        source_type=a.source_type,
        severity=a.severity,
        category=a.category,
        title=a.title,
        message=a.message,
        evidence=a.evidence_json,
        threshold_used=a.threshold_used,
        is_official_warning=a.is_official_warning,
        triggered_at_utc=a.triggered_at_utc,
        acknowledged=a.acknowledged,
    )


@router.post("/autopsy/run", response_model=AutopsyResponse)
def run_forecast_autopsy(payload: AutopsyRequest, db: Session = Depends(get_db)) -> dict:
    """Compare past forecasts against matching valid-time observations (MAE, RMSE, bias, MAPE)."""
    loc = _location_service.get_location(db, payload.location_id)
    return _autopsy_service.run_autopsy(
        db=db,
        location=loc,
        variable=payload.variable,
        past_days=payload.past_days,
        lead_day=payload.lead_day,
    )


@router.get("/autopsy/multi-lead/{location_id}")
def get_multi_lead_comparison(
    location_id: int,
    variable: str = Query(
        default="temperature_c",
        pattern="^(temperature_c|precipitation_mm|wind_speed_kmh)$",
    ),
    past_days: int = Query(default=7, ge=1, le=30),
    db: Session = Depends(get_db),
) -> dict:
    """Compare 24h, 48h, and 72h forecast leads side-by-side plus local lead-bucket breakdown."""
    loc = _location_service.get_location(db, location_id)
    return _autopsy_service.run_multi_lead_comparison(
        db=db,
        location=loc,
        variable=variable,
        past_days=past_days,
    )


@router.get("/autopsy/history")
def list_autopsy_verifications(
    location_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict]:
    """Retrieve stored Forecast Autopsy verification summaries."""
    records = _autopsy_service.list_verifications(db, location_id=location_id)
    return [
        {
            "id": r.id,
            "location_id": r.location_id,
            "variable": r.variable,
            "source_provider": r.source_provider,
            "model_name": r.model_name,
            "lead_time_hours": r.lead_time_hours,
            "sample_count": r.sample_count,
            "mae": r.mae,
            "rmse": r.rmse,
            "bias": r.bias,
            "verified_at_utc": r.verified_at_utc,
        }
        for r in records
    ]


@router.get("/alerts", response_model=list[AlertOut])
def list_alerts(
    location_id: int | None = Query(default=None),
    active_only: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> list[AlertOut]:
    """List ClimaQuest AI analytical alerts (clearly distinct from official warnings)."""
    return [_serialize_alert(a) for a in _alert_service.list_alerts(db, location_id=location_id, active_only=active_only)]


@router.patch("/alerts/{alert_uid}/acknowledge", response_model=AlertOut)
def acknowledge_alert(alert_uid: str, db: Session = Depends(get_db)) -> AlertOut:
    """Mark an analytical alert as acknowledged."""
    return _serialize_alert(_alert_service.acknowledge_alert(db, alert_uid))
