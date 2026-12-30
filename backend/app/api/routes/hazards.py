"""Hazard Intelligence and Scenario Explorer routes."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.intelligence import HazardAssessment
from app.schemas.intelligence import HazardAssessmentOut, HazardDashboardOut
from app.schemas.weather import ScenarioRequest, ScenarioResponse
from app.services.alert_service import AlertService
from app.services.hazard_service import HazardService
from app.services.location_service import LocationService
from app.services.scenario_service import ScenarioService

router = APIRouter(tags=["Hazard Intelligence & Scenarios"])
_location_service = LocationService()
_hazard_service = HazardService()
_alert_service = AlertService()
_scenario_service = ScenarioService()


@router.post("/hazards/assess/{location_id}", response_model=HazardDashboardOut)
def assess_location_hazards(location_id: int, db: Session = Depends(get_db)) -> dict:
    """Evaluate rainfall/flood, cyclone/storm, heatwave, and wind hazard indicators + official advisories."""
    loc = _location_service.get_location(db, location_id)
    report = _hazard_service.assess_location(db, loc)
    _alert_service.evaluate_and_store(db, loc, report["analytical_assessments"])
    return report


@router.get("/hazards", response_model=list[HazardAssessmentOut])
def list_hazard_assessments(
    location_id: int | None = Query(default=None),
    category: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> list[HazardAssessmentOut]:
    """List stored analytical hazard assessments."""
    q = db.query(HazardAssessment)
    if location_id is not None:
        q = q.filter(HazardAssessment.location_id == location_id)
    if category is not None:
        q = q.filter(HazardAssessment.category == category)
    rows = q.order_by(HazardAssessment.assessed_at_utc.desc()).limit(100).all()
    return [
        HazardAssessmentOut(
            id=r.id,
            location_id=r.location_id,
            category=r.category,
            risk_level=r.risk_level,
            risk_score=r.risk_score,
            evidence=r.evidence_json,
            variables_involved=r.variables_json,
            period_start_utc=r.period_start_utc,
            period_end_utc=r.period_end_utc,
            explanation=r.explanation,
            limitations=r.limitations,
            is_official_warning=r.is_official_warning,
            assessed_at_utc=r.assessed_at_utc,
        )
        for r in rows
    ]


@router.get("/hazards/backtest/{location_id}")
def backtest_location_hazards(
    location_id: int,
    window_hours: int = Query(default=72, ge=24, le=168),
    max_windows: int = Query(default=12, ge=1, le=24),
    db: Session = Depends(get_db),
) -> dict:
    """Replay chronological historical reanalysis hazard scores with strict preceding baselines."""
    loc = _location_service.get_location(db, location_id)
    return _hazard_service.backtest_historical_window(
        db=db,
        location=loc,
        window_hours=window_hours,
        max_windows=max_windows,
    )


@router.post("/scenarios/run", response_model=ScenarioResponse)
def run_scenario_explorer(
    payload: ScenarioRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Run a clearly labeled hypothetical scenario simulation (is_simulated=True)."""
    loc = _location_service.get_location(db, payload.location_id)
    return _scenario_service.run_scenario(db, loc, payload)
