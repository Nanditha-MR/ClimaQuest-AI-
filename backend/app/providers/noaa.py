"""NOAA providers: NWS official US advisories and token-gated NOAA CDO station data."""

from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import ProviderUnavailableError
from app.providers.base import BaseWeatherProvider


class NOAANWSProvider(BaseWeatherProvider):
    """Fetches official active meteorological warnings from NOAA NWS (US coverage)."""

    provider_key = "noaa-nws"
    ALERTS_URL = "https://api.weather.gov/alerts/active"
    HEADERS = {
        "User-Agent": "ClimaQuest-AI/0.1 (student-engineering-project)",
        "Accept": "application/geo+json",
    }

    def fetch_active_advisories(
        self,
        latitude: float,
        longitude: float,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Return official NOAA NWS alerts for US coordinates or an honest coverage notice."""
        try:
            payload = self.get_json(
                self.ALERTS_URL,
                params={"point": f"{latitude:.4f},{longitude:.4f}"},
                headers=self.HEADERS,
                db=db,
                cache_ttl_seconds=300,
            )
        except ProviderUnavailableError as exc:
            # api.weather.gov returns HTTP 400/404 for points outside US marine/land forecast zones.
            if "400" in exc.message or "404" in exc.message:
                return {
                    "available": False,
                    "provider": self.provider_key,
                    "coverage_note": "Outside NOAA NWS US territory coverage.",
                    "alerts": [],
                }
            return {
                "available": False,
                "provider": self.provider_key,
                "coverage_note": f"NOAA NWS temporarily unreachable: {exc.message}",
                "alerts": [],
            }

        features = payload.get("features", []) or []
        parsed = []
        for feat in features:
            props = feat.get("properties", {}) or {}
            parsed.append(
                {
                    "id": props.get("id") or feat.get("id"),
                    "event": props.get("event"),
                    "severity": props.get("severity"),
                    "urgency": props.get("urgency"),
                    "certainty": props.get("certainty"),
                    "headline": props.get("headline"),
                    "description": props.get("description"),
                    "effective": props.get("effective"),
                    "expires": props.get("expires"),
                    "sender_name": props.get("senderName"),
                    "is_official_warning": True,
                }
            )
        return {
            "available": True,
            "provider": self.provider_key,
            "coverage_note": "Official NOAA National Weather Service active alerts.",
            "alerts": parsed,
        }


class NOAACDOProvider(BaseWeatherProvider):
    """NOAA Climate Data Online (CDO v2) station observation client (requires NOAA_CDO_TOKEN)."""

    provider_key = "noaa-cdo"
    BASE_URL = "https://www.ncei.noaa.gov/cdo-web/api/v2/data"

    def fetch_daily_observations(
        self,
        station_id: str,
        start_date: date,
        end_date: date,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Fetch GHCND station observations if NOAA_CDO_TOKEN is configured."""
        if not settings.NOAA_CDO_TOKEN:
            return {
                "available": False,
                "provider": self.provider_key,
                "reason": "NOAA_CDO_TOKEN is not configured in .env.",
                "records": [],
            }
        payload = self.get_json(
            self.BASE_URL,
            params={
                "datasetid": "GHCND",
                "stationid": station_id,
                "startdate": start_date.isoformat(),
                "enddate": end_date.isoformat(),
                "units": "metric",
                "limit": 1000,
            },
            headers={"token": settings.NOAA_CDO_TOKEN},
            db=db,
            cache_ttl_seconds=3600,
        )
        return {
            "available": True,
            "provider": self.provider_key,
            "records": payload.get("results", []) or [],
        }
