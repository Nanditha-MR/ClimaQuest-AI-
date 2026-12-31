"""MET Norway Locationforecast 2.0 global fallback provider (no API key required)."""

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.providers.base import BaseWeatherProvider


class METNoProvider(BaseWeatherProvider):
    """Official MET Norway global forecast & nowcast client (ECMWF/MEPS)."""

    provider_key = "met-no"
    FORECAST_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
    USER_AGENT = "ClimaQuest-AI/1.0 (https://clima-quest-ai-eb6l.vercel.app)"

    def fetch_forecast_as_open_meteo(
        self,
        latitude: float,
        longitude: float,
        forecast_days: int = 7,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Fetch global hourly/daily forecast from MET Norway and shape it like Open-Meteo."""
        payload = self.get_json(
            self.FORECAST_URL,
            params={"lat": round(latitude, 4), "lon": round(longitude, 4)},
            headers={"User-Agent": self.USER_AGENT},
            db=db,
            cache_ttl_seconds=900,
        )
        timeseries = payload.get("properties", {}).get("timeseries", []) or []
        max_hours = max(24, forecast_days * 24)

        times: list[str] = []
        temps: list[float | None] = []
        rhs: list[float | None] = []
        apparent: list[float | None] = []
        precips: list[float | None] = []
        pressures: list[float | None] = []
        clouds: list[float | None] = []
        winds_kmh: list[float | None] = []
        wind_dirs: list[float | None] = []
        gusts_kmh: list[float | None] = []
        solar: list[float | None] = []

        daily_buckets: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {"temps": [], "precips": [], "winds": []}
        )

        for entry in timeseries[:max_hours]:
            ts_str = entry.get("time")
            if not ts_str:
                continue
            dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).astimezone(timezone.utc)
            iso_hour = dt.strftime("%Y-%m-%dT%H:%M")
            day_key = dt.strftime("%Y-%m-%d")

            data_block = entry.get("data", {})
            inst = data_block.get("instant", {}).get("details", {}) or {}
            next1 = data_block.get("next_1_hours", {}).get("details", {}) or {}
            next6 = data_block.get("next_6_hours", {}).get("details", {}) or {}

            t_c = inst.get("air_temperature")
            rh = inst.get("relative_humidity")
            p_hpa = inst.get("air_pressure_at_sea_level")
            cld = inst.get("cloud_area_fraction")
            w_ms = inst.get("wind_speed")
            w_kmh = round(float(w_ms) * 3.6, 2) if w_ms is not None else None
            w_dir = inst.get("wind_from_direction")
            precip = next1.get("precipitation_amount")
            if precip is None and next6.get("precipitation_amount") is not None:
                precip = round(float(next6["precipitation_amount"]) / 6.0, 2)

            times.append(iso_hour)
            temps.append(float(t_c) if t_c is not None else None)
            rhs.append(float(rh) if rh is not None else None)
            apparent.append(float(t_c) if t_c is not None else None)
            precips.append(float(precip) if precip is not None else 0.0)
            pressures.append(float(p_hpa) if p_hpa is not None else None)
            clouds.append(float(cld) if cld is not None else None)
            winds_kmh.append(w_kmh)
            wind_dirs.append(float(w_dir) if w_dir is not None else None)
            gusts_kmh.append(None)
            solar.append(None)

            if t_c is not None:
                daily_buckets[day_key]["temps"].append(float(t_c))
            if precip is not None:
                daily_buckets[day_key]["precips"].append(float(precip))
            if w_kmh is not None:
                daily_buckets[day_key]["winds"].append(w_kmh)

        current_block: dict[str, Any] = {}
        if times:
            current_block = {
                "time": times[0],
                "temperature_2m": temps[0],
                "relative_humidity_2m": rhs[0],
                "apparent_temperature": apparent[0],
                "precipitation": precips[0],
                "pressure_msl": pressures[0],
                "cloud_cover": clouds[0],
                "wind_speed_10m": winds_kmh[0],
                "wind_direction_10m": wind_dirs[0],
                "wind_gusts_10m": gusts_kmh[0],
            }

        daily_dates = sorted(daily_buckets.keys())[:forecast_days]
        return {
            "_provider": self.provider_key,
            "current": current_block,
            "hourly": {
                "time": times,
                "temperature_2m": temps,
                "relative_humidity_2m": rhs,
                "apparent_temperature": apparent,
                "precipitation": precips,
                "pressure_msl": pressures,
                "cloud_cover": clouds,
                "wind_speed_10m": winds_kmh,
                "wind_direction_10m": wind_dirs,
                "wind_gusts_10m": gusts_kmh,
                "shortwave_radiation": solar,
            },
            "daily": {
                "time": daily_dates,
                "temperature_2m_max": [
                    max(daily_buckets[d]["temps"]) if daily_buckets[d]["temps"] else None
                    for d in daily_dates
                ],
                "temperature_2m_min": [
                    min(daily_buckets[d]["temps"]) if daily_buckets[d]["temps"] else None
                    for d in daily_dates
                ],
                "precipitation_sum": [
                    round(sum(daily_buckets[d]["precips"]), 2) if daily_buckets[d]["precips"] else 0.0
                    for d in daily_dates
                ],
                "wind_speed_10m_max": [
                    max(daily_buckets[d]["winds"]) if daily_buckets[d]["winds"] else None
                    for d in daily_dates
                ],
            },
        }
