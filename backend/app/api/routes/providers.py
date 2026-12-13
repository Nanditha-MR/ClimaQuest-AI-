"""Provider status and additional scientific provider endpoints (NOAA, NASA, ERA5)."""

from datetime import date, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.provider import ProviderStatus
from app.providers.era5 import ERA5Provider
from app.providers.nasa import NASAEarthdataProvider, NASAPowerProvider
from app.providers.noaa import NOAANWSProvider
from app.schemas.common import ProviderStatusOut
from app.utils.geo import validate_coordinates
from app.utils.time_utils import utc_now, validate_date_range

router = APIRouter(prefix="/providers", tags=["Data Providers"])


@router.get("", response_model=list[ProviderStatusOut])
def list_providers(db: Session = Depends(get_db)) -> list[ProviderStatus]:
    """Return status, credential readiness, and health metadata for all data providers."""
    return db.query(ProviderStatus).order_by(ProviderStatus.provider_key.asc()).all()


@router.get("/noaa/advisories")
def get_noaa_advisories(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    db: Session = Depends(get_db),
) -> dict:
    """Retrieve official NOAA NWS active advisories for a US coordinate."""
    lat, lon = validate_coordinates(latitude, longitude)
    return NOAANWSProvider().fetch_active_advisories(lat, lon, db=db)


@router.get("/nasa-power/daily")
def get_nasa_power_daily(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict:
    """Fetch open global daily meteorology from NASA POWER."""
    lat, lon = validate_coordinates(latitude, longitude)
    today = utc_now().date()
    end_d = end_date or (today - timedelta(days=3))
    start_d = start_date or (end_d - timedelta(days=14))
    validate_date_range(start_d, end_d, max_days=366)
    return NASAPowerProvider().fetch_daily_meteorology(lat, lon, start_d, end_d, db=db)


@router.get("/nasa-earthdata/granules")
def search_nasa_earthdata_granules(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    short_name: str = Query(default="GPM_3IMERGHH"),
    db: Session = Depends(get_db),
) -> dict:
    """Query NASA CMR satellite granule metadata and report download credential status."""
    lat, lon = validate_coordinates(latitude, longitude)
    return NASAEarthdataProvider().search_satellite_granules(lat, lon, short_name=short_name, db=db)


@router.get("/era5/status")
def get_era5_status(
    latitude: float = Query(default=0.0, ge=-90.0, le=90.0),
    longitude: float = Query(default=0.0, ge=-180.0, le=180.0),
) -> dict:
    """Report Copernicus CDS ERA5 credential readiness and sample request specification."""
    lat, lon = validate_coordinates(latitude, longitude)
    today = utc_now().date()
    return ERA5Provider().build_cds_request_spec(
        lat, lon, today - timedelta(days=7), today - timedelta(days=5)
    )
