"""Global warning registry, forecast uncertainty, data-quality, and event evolution routes."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.session import get_db
from app.models.intelligence import AlertRecord, AnomalyEvent, HazardAssessment, StormDNAProfile
from app.models.weather import WeatherRecord
from app.providers.warnings import fetch_combined_advisories, get_warning_registry
from app.services.location_service import LocationService
from app.services.storm_dna_service import StormDNAService
from app.services.uncertainty_service import UncertaintyService
from app.utils.geo import validate_coordinates
from app.utils.time_utils import ensure_utc
from app.utils.units import CANONICAL_UNITS

router = APIRouter(tags=["Warnings, Uncertainty, Data Quality & Evolution"])
_location_service = LocationService()
_uncertainty_service = UncertaintyService()
_storm_dna_service = StormDNAService()


@router.get("/warnings/sources")
def list_warning_sources() -> list[dict]:
    """Return the global warning-source coverage registry and integration status."""
    return get_warning_registry()


@router.get("/warnings/advisories")
def get_combined_warning_advisories(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    db: Session = Depends(get_db),
) -> dict:
    """Fetch official national advisories (where covered) plus supplementary GDACS events."""
    lat, lon = validate_coordinates(latitude, longitude)
    return fetch_combined_advisories(lat, lon, db=db)


@router.get("/locations/{location_id}/uncertainty")
def get_forecast_uncertainty(
    location_id: int,
    variable: str = Query(
        default="temperature_c",
        pattern="^(temperature_c|precipitation_mm|wind_speed_kmh|pressure_hpa)$",
    ),
    fetch_independent: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict:
    """Compute genuine multi-run/multi-model forecast spread and calibrated uncertainty intervals."""
    loc = _location_service.get_location(db, location_id)
    if fetch_independent:
        _uncertainty_service.sync_independent_models(db, loc)
    return _uncertainty_service.analyze_location_uncertainty(db, loc, variable=variable)


@router.get("/data-quality/{location_id}")
def get_location_data_quality(
    location_id: int,
    db: Session = Depends(get_db),
) -> dict:
    """Summarize stored weather record completeness, missing/invalid counts, and provenance."""
    loc = _location_service.get_location(db, location_id)
    records = (
        db.query(WeatherRecord)
        .filter(WeatherRecord.location_id == loc.id)
        .order_by(WeatherRecord.timestamp_utc.asc())
        .all()
    )
    total = len(records)
    if total == 0:
        return {
            "location_id": loc.id,
            "location_name": loc.name,
            "total_records": 0,
            "missing_counts": {},
            "invalid_or_suspect_records": 0,
            "completeness_ratio": {},
            "providers": [],
            "data_categories": [],
            "period_start_utc": None,
            "period_end_utc": None,
            "units": CANONICAL_UNITS,
        }

    vars_check = ["temperature_c", "humidity_pct", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"]
    missing = {v: sum(1 for r in records if getattr(r, v) is None) for v in vars_check}
    completeness = {v: round((total - missing[v]) / total, 4) for v in vars_check}
    suspect_count = sum(1 for r in records if r.quality_flag == "suspect_values_nulled")

    return {
        "location_id": loc.id,
        "location_name": loc.name,
        "total_records": total,
        "missing_counts": missing,
        "invalid_or_suspect_records": suspect_count,
        "completeness_ratio": completeness,
        "providers": sorted({r.source_provider for r in records}),
        "data_categories": sorted({r.data_category for r in records}),
        "period_start_utc": ensure_utc(records[0].timestamp_utc).isoformat(),
        "period_end_utc": ensure_utc(records[-1].timestamp_utc).isoformat(),
        "units": CANONICAL_UNITS,
    }


@router.get("/events/evolution")
def list_events_evolution(
    location_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict]:
    """List evolving anomaly events with linked Storm DNA, trend, and duration."""
    q = db.query(StormDNAProfile)
    if location_id is not None:
        q = q.filter(StormDNAProfile.location_id == location_id)
    profiles = q.order_by(StormDNAProfile.latest_time_utc.desc()).limit(100).all()
    out = []
    for p in profiles:
        anm_uid = None
        if p.anomaly_event_id is not None:
            anm = db.query(AnomalyEvent.event_uid).filter(AnomalyEvent.id == p.anomaly_event_id).first()
            anm_uid = anm[0] if anm else None
        out.append(
            {
                "storm_dna_uid": p.event_uid,
                "anomaly_event_uid": anm_uid,
                "location_id": p.location_id,
                "event_type": p.event_type,
                "trend_status": p.trend_status,
                "intensity_peak": p.intensity_peak,
                "duration_hours": p.duration_hours,
                "start_time_utc": p.start_time_utc,
                "latest_time_utc": p.latest_time_utc,
                "timeline_steps": len(p.timeline_json or []),
            }
        )
    return out


@router.get("/events/{event_uid}/evolution")
def get_event_evolution(event_uid: str, db: Session = Depends(get_db)) -> dict:
    """Return full lifecycle evolution for an anomaly/Storm DNA event (accepts ANM or DNA UID)."""
    profile, detections = _storm_dna_service.get_profile(db, event_uid)
    formatted = _storm_dna_service.format_profile(profile, detections, db=db)

    hazards = (
        db.query(HazardAssessment)
        .filter(HazardAssessment.location_id == profile.location_id)
        .order_by(HazardAssessment.assessed_at_utc.desc())
        .limit(8)
        .all()
    )
    alerts = (
        db.query(AlertRecord)
        .filter(AlertRecord.location_id == profile.location_id)
        .order_by(AlertRecord.triggered_at_utc.desc())
        .limit(10)
        .all()
    )
    if not formatted["linked_anomaly_uid"] and not profile:
        raise NotFoundError(f"Event '{event_uid}' not found.")

    return {
        "storm_dna": formatted,
        "related_hazards": [
            {
                "id": h.id,
                "category": h.category,
                "risk_level": h.risk_level,
                "risk_score": h.risk_score,
                "assessed_at_utc": h.assessed_at_utc,
            }
            for h in hazards
        ],
        "related_alerts": [
            {
                "alert_uid": a.alert_uid,
                "severity": a.severity,
                "title": a.title,
                "acknowledged": a.acknowledged,
                "triggered_at_utc": a.triggered_at_utc,
            }
            for a in alerts
        ],
    }
