"""Cleaning, missing-value auditing, and canonical normalization of provider payloads."""

from typing import Any

from app.pipeline.validation import validate_weather_row
from app.utils.time_utils import parse_iso_utc
from app.utils.units import to_celsius, to_hpa, to_kmh, to_mm


def normalize_open_meteo_hourly(
    payload: dict[str, Any],
    source_provider: str = "open-meteo",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Normalize Open-Meteo hourly arrays into canonical UTC weather records.

    Missing values stay None; we compute missing-data statistics honestly.
    """
    hourly = payload.get("hourly", {}) or {}
    units = payload.get("hourly_units", {}) or {}
    times = hourly.get("time", []) or []

    temp_unit = units.get("temperature_2m", "°C")
    app_unit = units.get("apparent_temperature", "°C")
    precip_unit = units.get("precipitation", "mm")
    wind_unit = units.get("wind_speed_10m", "km/h")
    gust_unit = units.get("wind_gusts_10m", "km/h")
    press_unit = units.get("pressure_msl", "hPa")

    rows: list[dict[str, Any]] = []
    missing_counts: dict[str, int] = {
        "temperature_c": 0,
        "humidity_pct": 0,
        "precipitation_mm": 0,
        "wind_speed_kmh": 0,
        "pressure_hpa": 0,
    }
    rejected_notes: list[str] = []

    def _at(arr: list[Any] | None, idx: int) -> Any:
        if not arr or idx >= len(arr):
            return None
        return arr[idx]

    for idx, ts_str in enumerate(times):
        ts_utc = parse_iso_utc(ts_str, source_tz="UTC")
        raw_row = {
            "timestamp_utc": ts_utc,
            "source_provider": source_provider,
            "temperature_c": to_celsius(_at(hourly.get("temperature_2m"), idx), temp_unit),
            "apparent_temperature_c": to_celsius(
                _at(hourly.get("apparent_temperature"), idx), app_unit
            ),
            "humidity_pct": _at(hourly.get("relative_humidity_2m"), idx),
            "precipitation_mm": to_mm(_at(hourly.get("precipitation"), idx), precip_unit),
            "wind_speed_kmh": to_kmh(_at(hourly.get("wind_speed_10m"), idx), wind_unit),
            "wind_gusts_kmh": to_kmh(_at(hourly.get("wind_gusts_10m"), idx), gust_unit),
            "wind_direction_deg": _at(hourly.get("wind_direction_10m"), idx),
            "pressure_hpa": to_hpa(_at(hourly.get("pressure_msl"), idx), press_unit),
            "cloud_cover_pct": _at(hourly.get("cloud_cover"), idx),
            "solar_radiation_wm2": _at(hourly.get("shortwave_radiation"), idx),
        }

        cleaned, flag, notes = validate_weather_row(raw_row)
        cleaned["quality_flag"] = flag
        cleaned["quality_notes"] = "; ".join(notes) if notes else None
        if notes:
            rejected_notes.extend(notes)

        for key in missing_counts:
            if cleaned.get(key) is None:
                missing_counts[key] += 1

        rows.append(cleaned)

    total = len(rows)
    completeness = {}
    for key, miss in missing_counts.items():
        completeness[key] = round((total - miss) / total, 4) if total > 0 else 0.0

    quality_summary = {
        "total_records": total,
        "missing_counts": missing_counts,
        "completeness_ratio": completeness,
        "rejected_value_count": len(rejected_notes),
    }
    return rows, quality_summary


def normalize_open_meteo_current(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize Open-Meteo `current` block into a single canonical dict."""
    current = payload.get("current")
    if not current or not current.get("time"):
        return None
    units = payload.get("current_units", {}) or {}
    ts_utc = parse_iso_utc(current["time"], source_tz="UTC")
    raw_row = {
        "timestamp_utc": ts_utc,
        "temperature_c": to_celsius(current.get("temperature_2m"), units.get("temperature_2m", "°C")),
        "apparent_temperature_c": to_celsius(
            current.get("apparent_temperature"), units.get("apparent_temperature", "°C")
        ),
        "humidity_pct": current.get("relative_humidity_2m"),
        "precipitation_mm": to_mm(current.get("precipitation"), units.get("precipitation", "mm")),
        "wind_speed_kmh": to_kmh(current.get("wind_speed_10m"), units.get("wind_speed_10m", "km/h")),
        "wind_gusts_kmh": to_kmh(current.get("wind_gusts_10m"), units.get("wind_gusts_10m", "km/h")),
        "wind_direction_deg": current.get("wind_direction_10m"),
        "pressure_hpa": to_hpa(current.get("pressure_msl"), units.get("pressure_msl", "hPa")),
        "cloud_cover_pct": current.get("cloud_cover"),
    }
    cleaned, flag, notes = validate_weather_row(raw_row)
    cleaned["quality_flag"] = flag
    cleaned["quality_notes"] = "; ".join(notes) if notes else None
    return cleaned
