"""NASA POWER global meteorology API and Earthdata CMR metadata adapter."""

from datetime import date
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings
from app.providers.base import BaseWeatherProvider


class NASAPowerProvider(BaseWeatherProvider):
    """Open NASA POWER daily global meteorology client (no API key required)."""

    provider_key = "nasa-power"
    DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

    @staticmethod
    def _clean_fill(val: float | None) -> float | None:
        if val is None or val <= -900.0:
            return None
        return float(val)

    def fetch_daily_meteorology(
        self,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Fetch daily T2M, PRECTOTCORR, WS10M, RH2M, PS from NASA POWER."""
        payload = self.get_json(
            self.DAILY_URL,
            params={
                "parameters": "T2M,PRECTOTCORR,WS10M,RH2M,PS",
                "community": "RE",
                "longitude": longitude,
                "latitude": latitude,
                "start": start_date.strftime("%Y%m%d"),
                "end": end_date.strftime("%Y%m%d"),
                "format": "JSON",
            },
            db=db,
            cache_ttl_seconds=3600,
        )
        params_block = payload.get("properties", {}).get("parameter", {})
        dates = sorted(params_block.get("T2M", {}).keys())
        records = []
        for day_key in dates:
            ws_ms = self._clean_fill(params_block.get("WS10M", {}).get(day_key))
            ps_kpa = self._clean_fill(params_block.get("PS", {}).get(day_key))
            records.append(
                {
                    "date": f"{day_key[:4]}-{day_key[4:6]}-{day_key[6:8]}",
                    "temperature_c": self._clean_fill(params_block.get("T2M", {}).get(day_key)),
                    "precipitation_mm": self._clean_fill(params_block.get("PRECTOTCORR", {}).get(day_key)),
                    "wind_speed_kmh": round(ws_ms * 3.6, 3) if ws_ms is not None else None,
                    "humidity_pct": self._clean_fill(params_block.get("RH2M", {}).get(day_key)),
                    "pressure_hpa": round(ps_kpa * 10.0, 2) if ps_kpa is not None else None,
                }
            )
        return {
            "available": True,
            "provider": self.provider_key,
            "records": records,
        }


class NASAEarthdataProvider(BaseWeatherProvider):
    """NASA Earthdata CMR search & authenticated granule status adapter."""

    provider_key = "nasa-earthdata"
    CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"

    def search_satellite_granules(
        self,
        latitude: float,
        longitude: float,
        short_name: str = "GPM_3IMERGHH",
        page_size: int = 5,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Query public NASA CMR metadata; report token status for actual granule downloads."""
        headers = {}
        if settings.NASA_EARTHDATA_TOKEN:
            headers["Authorization"] = f"Bearer {settings.NASA_EARTHDATA_TOKEN}"
        payload = self.get_json(
            self.CMR_URL,
            params={
                "short_name": short_name,
                "point": f"{longitude:.4f},{latitude:.4f}",
                "page_size": page_size,
            },
            headers=headers,
            db=db,
            cache_ttl_seconds=1800,
        )
        entries = payload.get("feed", {}).get("entry", []) or []
        return {
            "available": True,
            "provider": self.provider_key,
            "download_authenticated": bool(settings.NASA_EARTHDATA_TOKEN),
            "credential_note": (
                "NASA_EARTHDATA_TOKEN configured."
                if settings.NASA_EARTHDATA_TOKEN
                else "CMR metadata search is open; set NASA_EARTHDATA_TOKEN in .env for binary granule downloads."
            ),
            "granules": [
                {
                    "id": e.get("id"),
                    "title": e.get("title"),
                    "time_start": e.get("time_start"),
                    "time_end": e.get("time_end"),
                }
                for e in entries
            ],
        }
