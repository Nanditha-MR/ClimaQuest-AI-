"""Open-Meteo provider for geocoding, forecasts, historical weather, and previous forecast runs."""

from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from app.providers.base import BaseWeatherProvider


class OpenMeteoProvider(BaseWeatherProvider):
    """Client for Open-Meteo global APIs (no API key required)."""

    provider_key = "open-meteo"

    GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
    PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

    HOURLY_VARS = (
        "temperature_2m,relative_humidity_2m,apparent_temperature,"
        "precipitation,pressure_msl,cloud_cover,wind_speed_10m,"
        "wind_direction_10m,wind_gusts_10m,shortwave_radiation"
    )
    DAILY_VARS = (
        "temperature_2m_max,temperature_2m_min,precipitation_sum,"
        "wind_speed_10m_max,wind_gusts_10m_max"
    )
    CURRENT_VARS = (
        "temperature_2m,relative_humidity_2m,apparent_temperature,"
        "precipitation,pressure_msl,cloud_cover,wind_speed_10m,"
        "wind_direction_10m,wind_gusts_10m"
    )

    def search_locations(
        self,
        query: str,
        count: int = 10,
        db: Session | None = None,
    ) -> list[dict[str, Any]]:
        """Search global locations by name via Open-Meteo Geocoding API."""
        payload = self.get_json(
            self.GEOCODING_URL,
            params={"name": query, "count": count, "language": "en", "format": "json"},
            db=db,
            cache_ttl_seconds=3600,
        )
        return payload.get("results", []) or []

    def resolve_point_metadata(
        self,
        latitude: float,
        longitude: float,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Resolve real IANA timezone and elevation for any global coordinate via Open-Meteo."""
        payload = self.get_json(
            self.FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m",
                "forecast_days": 1,
                "timezone": "auto",
            },
            db=db,
            cache_ttl_seconds=86400,
        )
        return {
            "timezone": payload.get("timezone") or "UTC",
            "elevation_m": payload.get("elevation"),
        }

    def fetch_forecast_and_current(
        self,
        latitude: float,
        longitude: float,
        forecast_days: int = 7,
        past_days: int = 1,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Fetch latest conditions and hourly/daily forecast in UTC."""
        return self.get_json(
            self.FORECAST_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": self.CURRENT_VARS,
                "hourly": self.HOURLY_VARS,
                "daily": self.DAILY_VARS,
                "forecast_days": forecast_days,
                "past_days": past_days,
                "timezone": "UTC",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
                "temperature_unit": "celsius",
            },
            db=db,
            cache_ttl_seconds=600,
        )

    def fetch_historical(
        self,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Fetch historical ERA5-backed archive weather from Open-Meteo in UTC."""
        return self.get_json(
            self.ARCHIVE_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "hourly": self.HOURLY_VARS,
                "daily": self.DAILY_VARS,
                "timezone": "UTC",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
                "temperature_unit": "celsius",
            },
            db=db,
            cache_ttl_seconds=3600,
        )

    def fetch_previous_runs(
        self,
        latitude: float,
        longitude: float,
        past_days: int = 7,
        forecast_days: int = 1,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Fetch previous forecast runs (day-1, day-2, and day-3 lead forecasts vs day-0 reference)."""
        return self.get_json(
            self.PREVIOUS_RUNS_URL,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "hourly": (
                    "temperature_2m,temperature_2m_previous_day1,temperature_2m_previous_day2,temperature_2m_previous_day3,"
                    "precipitation,precipitation_previous_day1,precipitation_previous_day2,precipitation_previous_day3,"
                    "wind_speed_10m,wind_speed_10m_previous_day1,wind_speed_10m_previous_day2,wind_speed_10m_previous_day3"
                ),
                "past_days": past_days,
                "forecast_days": forecast_days,
                "timezone": "UTC",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
                "temperature_unit": "celsius",
            },
            db=db,
            cache_ttl_seconds=1800,
        )

    def fetch_multi_model_forecast(
        self,
        latitude: float,
        longitude: float,
        forecast_days: int = 3,
        models: tuple[str, ...] = ("ecmwf_ifs025", "gfs_seamless", "icon_seamless"),
        db: Session | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Fetch independent global NWP models via Open-Meteo's models endpoint parameter."""
        results: dict[str, dict[str, Any]] = {}
        for model_name in models:
            try:
                results[model_name] = self.get_json(
                    self.FORECAST_URL,
                    params={
                        "latitude": latitude,
                        "longitude": longitude,
                        "hourly": "temperature_2m,precipitation,wind_speed_10m,pressure_msl",
                        "forecast_days": forecast_days,
                        "models": model_name,
                        "timezone": "UTC",
                        "wind_speed_unit": "kmh",
                        "precipitation_unit": "mm",
                        "temperature_unit": "celsius",
                    },
                    db=db,
                    cache_ttl_seconds=900,
                )
            except Exception:
                continue
        return results
