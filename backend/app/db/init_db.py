"""Database table creation and provider registry seeding."""

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.base import Base
from app.db.migrations import run_non_destructive_migrations
from app.db.session import SessionLocal, engine
import app.models  # noqa: F401  # Ensures all ORM tables are registered with Base
from app.models.location import Location
from app.models.provider import ProviderStatus


DEFAULT_PROVIDERS = [
    {
        "provider_key": "open-meteo",
        "name": "Open-Meteo Weather & Geocoding",
        "category": "geocoding_forecast_historical",
        "base_url": "https://api.open-meteo.com",
        "requires_credentials": False,
        "credential_env_vars": None,
        "credentials_configured": True,
        "status": "ready",
        "notes": "Primary global provider for geocoding, forecast, historical archive, and previous runs.",
    },
    {
        "provider_key": "noaa-nws",
        "name": "NOAA National Weather Service Alerts",
        "category": "official_advisories",
        "base_url": "https://api.weather.gov",
        "requires_credentials": False,
        "credential_env_vars": None,
        "credentials_configured": True,
        "status": "ready",
        "notes": "Official meteorological advisories for US coordinates; non-US coordinates return empty advisory list.",
    },
    {
        "provider_key": "noaa-cdo",
        "name": "NOAA Climate Data Online (CDO)",
        "category": "station_observations",
        "base_url": "https://www.ncei.noaa.gov/cdo-web/api/v2",
        "requires_credentials": True,
        "credential_env_vars": "NOAA_CDO_TOKEN",
        "credentials_configured": bool(settings.NOAA_CDO_TOKEN),
        "status": "ready" if settings.NOAA_CDO_TOKEN else "credentials_required",
        "notes": "Requires NOAA_CDO_TOKEN in .env for historical station observations.",
    },
    {
        "provider_key": "nasa-power",
        "name": "NASA POWER Global Meteorology",
        "category": "satellite_solar_climate",
        "base_url": "https://power.larc.nasa.gov/api/temporal/daily/point",
        "requires_credentials": False,
        "credential_env_vars": None,
        "credentials_configured": True,
        "status": "ready",
        "notes": "Open global daily satellite/reanalysis climate variables without API key.",
    },
    {
        "provider_key": "nasa-earthdata",
        "name": "NASA Earthdata Satellite Granules",
        "category": "satellite_imagery",
        "base_url": "https://cmr.earthdata.nasa.gov/search",
        "requires_credentials": True,
        "credential_env_vars": "NASA_EARTHDATA_TOKEN",
        "credentials_configured": bool(settings.NASA_EARTHDATA_TOKEN),
        "status": "ready" if settings.NASA_EARTHDATA_TOKEN else "credentials_required",
        "notes": "Requires NASA_EARTHDATA_TOKEN in .env for authenticated Earthdata downloads.",
    },
    {
        "provider_key": "gdacs",
        "name": "GDACS Global Disaster Event Monitor",
        "category": "supplementary_global_monitoring",
        "base_url": "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH",
        "requires_credentials": False,
        "credential_env_vars": None,
        "credentials_configured": True,
        "status": "ready",
        "notes": "Supplementary global monitoring feed; does not replace official national meteorological warnings.",
    },
    {
        "provider_key": "era5-cds",
        "name": "Copernicus ERA5 Reanalysis (CDS)",
        "category": "atmospheric_reanalysis",
        "base_url": "https://cds.climate.copernicus.eu/api",
        "requires_credentials": True,
        "credential_env_vars": "CDSAPI_URL,CDSAPI_KEY",
        "credentials_configured": bool(settings.CDSAPI_URL and settings.CDSAPI_KEY),
        "status": "ready" if (settings.CDSAPI_URL and settings.CDSAPI_KEY) else "credentials_required",
        "notes": "Requires CDSAPI_URL and CDSAPI_KEY in .env (plus cdsapi client) for raw ERA5 GRIB/NetCDF requests.",
    },
]


def seed_providers(db: Session) -> None:
    """Idempotently populate or refresh provider registry records."""
    for entry in DEFAULT_PROVIDERS:
        existing = (
            db.query(ProviderStatus)
            .filter(ProviderStatus.provider_key == entry["provider_key"])
            .first()
        )
        if existing is None:
            db.add(ProviderStatus(**entry))
        else:
            existing.credentials_configured = entry["credentials_configured"]
            if not entry["credentials_configured"] and existing.requires_credentials:
                existing.status = "credentials_required"
            elif existing.status == "credentials_required" and entry["credentials_configured"]:
                existing.status = "ready"
    db.commit()


DEFAULT_GLOBAL_LOCATIONS = [
    {"name": "Bengaluru", "country": "India", "admin1": "Karnataka", "latitude": 12.97194, "longitude": 77.59369, "timezone": "Asia/Kolkata", "elevation_m": 920.0},
]


def seed_default_locations(db: Session) -> None:
    """Ensure at least one starter location exists if the database is empty."""
    if db.query(Location).count() > 0:
        return
    for loc in DEFAULT_GLOBAL_LOCATIONS:
        db.add(
            Location(
                name=loc["name"],
                country=loc["country"],
                admin1=loc["admin1"],
                latitude=loc["latitude"],
                longitude=loc["longitude"],
                timezone=loc["timezone"],
                elevation_m=loc["elevation_m"],
                source_provider="curated-seed",
                is_saved=True,
            )
        )
    db.commit()


def init_database(bind_engine=engine) -> None:
    """Create missing database tables, apply non-destructive migrations, and seed providers."""
    Base.metadata.create_all(bind=bind_engine)
    run_non_destructive_migrations(bind_engine)
    db = SessionLocal() if bind_engine is engine else Session(bind=bind_engine)
    try:
        seed_providers(db)
        seed_default_locations(db)
    finally:
        db.close()
