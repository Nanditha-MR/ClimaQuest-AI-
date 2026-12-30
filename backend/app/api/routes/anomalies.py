"""Anomaly Detection and Storm DNA / Anomaly Genome API routes."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.session import get_db
from app.models.intelligence import AnomalyEvent, StormDNAProfile
from app.schemas.intelligence import AnomalyOut, StormDNAOut
from app.services.anomaly_service import AnomalyService
from app.services.location_service import LocationService
from app.services.storm_dna_service import StormDNAService

router = APIRouter(tags=["Anomalies & Storm DNA"])
_location_service = LocationService()
_anomaly_service = AnomalyService()
_storm_dna_service = StormDNAService()


def _serialize_anomaly(event: AnomalyEvent, storm_dna_uid: str | None = None) -> AnomalyOut:
    ctx = event.historical_context_json or {}
    return AnomalyOut(
        event_uid=event.event_uid,
        storm_dna_uid=storm_dna_uid,
        location_id=event.location_id,
        anomaly_type=event.anomaly_type,
        detected_at_utc=event.detected_at_utc,
        start_time_utc=event.start_time_utc,
        end_time_utc=event.end_time_utc,
        intensity_score=event.intensity_score,
        deviation_value=event.deviation_value,
        variables=event.variables_json,
        historical_context=ctx,
        top_contributing_features=ctx.get("top_contributing_features"),
        anomaly_strength=ctx.get("anomaly_strength", event.confidence),
        score_type=ctx.get("score_type"),
        detection_method=event.detection_method,
        confidence=event.confidence,
        explanation=event.explanation,
        status=event.status,
    )


def _dna_uid_map(db: Session, events: list[AnomalyEvent]) -> dict[int, str]:
    ids = [e.id for e in events]
    if not ids:
        return {}
    rows = (
        db.query(StormDNAProfile.anomaly_event_id, StormDNAProfile.event_uid)
        .filter(StormDNAProfile.anomaly_event_id.in_(ids))
        .all()
    )
    return {anm_id: dna_uid for anm_id, dna_uid in rows if anm_id is not None}


@router.post("/anomalies/detect/{location_id}", response_model=list[AnomalyOut])
def run_anomaly_detection(
    location_id: int,
    baseline_days: int = Query(default=30, ge=7, le=180),
    db: Session = Depends(get_db),
) -> list[AnomalyOut]:
    """Run statistical + Isolation Forest anomaly detection relative to local historical context."""
    loc = _location_service.get_location(db, location_id)
    events = _anomaly_service.detect_anomalies(db, loc, baseline_days=baseline_days)
    uid_map = _dna_uid_map(db, events)
    return [_serialize_anomaly(e, storm_dna_uid=uid_map.get(e.id)) for e in events]


@router.get("/anomalies", response_model=list[AnomalyOut])
def list_anomalies(
    location_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[AnomalyOut]:
    """List detected weather anomalies."""
    events = _anomaly_service.list_anomalies(db, location_id=location_id)
    uid_map = _dna_uid_map(db, events)
    return [_serialize_anomaly(e, storm_dna_uid=uid_map.get(e.id)) for e in events]


@router.get("/anomalies/{event_uid}", response_model=AnomalyOut)
def get_anomaly(event_uid: str, db: Session = Depends(get_db)) -> AnomalyOut:
    """Retrieve details for a specific anomaly event."""
    event = _anomaly_service.get_anomaly_by_uid(db, event_uid)
    if event is None:
        raise NotFoundError(f"Anomaly event '{event_uid}' not found.")
    uid_map = _dna_uid_map(db, [event])
    return _serialize_anomaly(event, storm_dna_uid=uid_map.get(event.id))


@router.get("/storm-dna", response_model=list[StormDNAOut])
def list_storm_dna_profiles(
    location_id: int | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict]:
    """List structured Storm DNA / Anomaly Genome profiles."""
    profiles = _storm_dna_service.list_profiles(db, location_id=location_id)
    results = []
    for p in profiles:
        _, detections = _storm_dna_service.get_profile(db, p.event_uid)
        results.append(_storm_dna_service.format_profile(p, detections, db=db))
    return results


@router.get("/storm-dna/{event_uid}", response_model=StormDNAOut)
def get_storm_dna_profile(event_uid: str, db: Session = Depends(get_db)) -> dict:
    """Retrieve a Storm DNA profile by DNA UID or linked anomaly UID (ANM-...)."""
    profile, detections = _storm_dna_service.get_profile(db, event_uid)
    return _storm_dna_service.format_profile(profile, detections, db=db)


@router.get("/storm-dna/{event_uid}/compare")
def compare_storm_dna_events(event_uid: str, db: Session = Depends(get_db)) -> dict:
    """Compare a Storm DNA profile (by DNA or ANM UID) with previously stored events of the same type."""
    return _storm_dna_service.compare_with_historical_events(db, event_uid)
