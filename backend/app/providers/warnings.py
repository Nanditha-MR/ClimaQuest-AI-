"""Global warning-source coverage registry and supplementary GDACS disaster event monitor."""

from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import ProviderUnavailableError
from app.providers.base import BaseWeatherProvider
from app.providers.noaa import NOAANWSProvider
from app.utils.time_utils import utc_now


WARNING_SOURCE_REGISTRY: list[dict[str, Any]] = [
    {
        "source_key": "noaa-nws",
        "name": "NOAA National Weather Service (NWS) Alerts",
        "coverage": "United States & US territories",
        "official_classification": "official_national_warning",
        "api_url": "https://api.weather.gov/alerts/active",
        "integrated": True,
        "requires_credentials": False,
        "notes": "Returns real active CAP/GeoJSON warnings for US points; non-US points return coverage notice.",
    },
    {
        "source_key": "gdacs",
        "name": "Global Disaster Alert and Coordination System (GDACS)",
        "coverage": "Global (supplementary disaster monitoring)",
        "official_classification": "supplementary_global_monitoring",
        "api_url": "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH",
        "integrated": True,
        "requires_credentials": False,
        "notes": "Supplementary global cyclone/flood/drought/wildfire event feed. Not a replacement for national meteorological warnings.",
    },
    {
        "source_key": "meteoalarm",
        "name": "EUMETNET MeteoAlarm",
        "coverage": "Participating European national meteorological services",
        "official_classification": "official_regional_warning",
        "api_url": "https://feeds.meteoalarm.org",
        "integrated": False,
        "requires_credentials": False,
        "notes": "Registry entry documented; CAP/Atom feed parser pending regional integration.",
    },
    {
        "source_key": "wmo-cap",
        "name": "WMO Alert Hub / National CAP Feeds",
        "coverage": "Global (participating WMO member states)",
        "official_classification": "official_national_warning",
        "api_url": "https://severeweather.wmo.int",
        "integrated": False,
        "requires_credentials": False,
        "notes": "Registry entry documented; individual national meteorological agency feeds vary by country.",
    },
]


class GDACSProvider(BaseWeatherProvider):
    """Supplementary global disaster event feed from GDACS (not an official national warning)."""

    provider_key = "gdacs"
    SEARCH_URL = "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH"

    def fetch_recent_events(
        self,
        latitude: float,
        longitude: float,
        db: Session | None = None,
        radius_deg: float = 8.0,
    ) -> dict[str, Any]:
        """Fetch recent global GDACS events near the requested coordinate."""
        retrieved_at = utc_now().isoformat()
        try:
            payload = self.get_json(
                self.SEARCH_URL,
                params={"eventlist": "TC;FL;EQ;WF;DR", "alertlevel": "Green;Orange;Red"},
                db=db,
                use_cache=True,
                cache_ttl_seconds=1800,
            )
        except ProviderUnavailableError as exc:
            return {
                "available": False,
                "provider": self.provider_key,
                "retrieved_at_utc": retrieved_at,
                "coverage_note": f"GDACS feed unreachable: {exc.message}",
                "events": [],
            }

        features = payload.get("features", []) or []
        nearby: list[dict[str, Any]] = []
        for feat in features:
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") or []
            if len(coords) < 2:
                continue
            ev_lon, ev_lat = float(coords[0]), float(coords[1])
            if abs(ev_lat - latitude) <= radius_deg and abs(ev_lon - longitude) <= radius_deg:
                props = feat.get("properties") or {}
                nearby.append(
                    {
                        "issuing_authority": "GDACS (JRC / UN OCHA)",
                        "country_or_region": props.get("country"),
                        "event_type": props.get("eventtype"),
                        "severity": props.get("alertlevel"),
                        "headline": props.get("name") or props.get("description"),
                        "issued_time": props.get("fromdate"),
                        "effective_time": props.get("fromdate"),
                        "expiry_time": props.get("todate"),
                        "geographic_coverage": {"latitude": ev_lat, "longitude": ev_lon},
                        "source_url": (props.get("url") or {}).get("report") if isinstance(props.get("url"), dict) else props.get("url"),
                        "provider": self.provider_key,
                        "retrieved_at_utc": retrieved_at,
                        "is_official_warning": False,
                        "classification": "supplementary_global_monitoring",
                    }
                )

        return {
            "available": True,
            "provider": self.provider_key,
            "retrieved_at_utc": retrieved_at,
            "coverage_note": (
                "Supplementary global monitoring only; does NOT replace official national meteorological warnings."
            ),
            "events": nearby,
        }


def get_warning_registry() -> list[dict[str, Any]]:
    """Return the transparent global warning-source coverage registry."""
    return list(WARNING_SOURCE_REGISTRY)


def fetch_combined_advisories(
    latitude: float,
    longitude: float,
    db: Session | None = None,
) -> dict[str, Any]:
    """Query NOAA NWS (official US) and GDACS (supplementary global) with honest coverage notes."""
    retrieved_at = utc_now().isoformat()
    nws = NOAANWSProvider().fetch_active_advisories(latitude, longitude, db=db)
    gdacs = GDACSProvider().fetch_recent_events(latitude, longitude, db=db)
    return {
        "retrieved_at_utc": retrieved_at,
        "official_national_warnings": nws,
        "supplementary_global_events": gdacs,
        "coverage_disclaimer": (
            "Official warnings are only available where an integrated national authority covers the location "
            "(currently NOAA NWS for US territories). GDACS is supplementary global event monitoring only."
        ),
    }
