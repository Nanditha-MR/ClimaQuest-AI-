"""Historical Explorer, Live Monitor, and Forecast Explorer API routes."""

from datetime import date, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.weather import (
    ForecastExplorerResponse,
    HistoricalExplorerResponse,
    HistoricalPeriodCompareResponse,
    LiveMonitorResponse,
)
from app.services.location_service import LocationService
from app.services.weather_service import WeatherService
from app.utils.time_utils import utc_now

router = APIRouter(prefix="/locations", tags=["Weather Modes"])
_location_service = LocationService()
_weather_service = WeatherService()


@router.get("/{location_id}/historical", response_model=HistoricalExplorerResponse)
def historical_explorer(
    location_id: int,
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Historical Explorer: normalized time series, statistics, rolling features, and seasonal patterns."""
    loc = _location_service.get_location(db, location_id)
    today = utc_now().date()
    end_d = end_date or (today - timedelta(days=2))
    start_d = start_date or (end_d - timedelta(days=30))
    return _weather_service.get_historical_explorer(db, loc, start_d, end_d)


@router.get("/{location_id}/historical/compare", response_model=HistoricalPeriodCompareResponse)
def compare_historical_periods(
    location_id: int,
    start_a: date = Query(...),
    end_a: date = Query(...),
    start_b: date = Query(...),
    end_b: date = Query(...),
    db: Session = Depends(get_db),
) -> dict:
    """Compare two historical date ranges for the same global location."""
    loc = _location_service.get_location(db, location_id)
    return _weather_service.compare_historical_periods(db, loc, start_a, end_a, start_b, end_b)


@router.get("/{location_id}/live", response_model=LiveMonitorResponse)
def live_monitor(location_id: int, db: Session = Depends(get_db)) -> dict:
    """Live Monitor: latest provider conditions with explicit observation vs model labeling."""
    loc = _location_service.get_location(db, location_id)
    return _weather_service.get_live_monitor(db, loc)


@router.get("/{location_id}/forecast", response_model=ForecastExplorerResponse)
def forecast_explorer(
    location_id: int,
    forecast_days: int = Query(default=7, ge=1, le=16),
    db: Session = Depends(get_db),
) -> dict:
    """Forecast Explorer: hourly/daily forecast timelines with archived issue_time_utc."""
    loc = _location_service.get_location(db, location_id)
    return _weather_service.get_forecast_explorer(db, loc, forecast_days=forecast_days)
