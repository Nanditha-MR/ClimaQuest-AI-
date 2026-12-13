"""Physical range validation for incoming weather measurements."""

from typing import Any

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature_c": (-95.0, 65.0),
    "apparent_temperature_c": (-110.0, 75.0),
    "humidity_pct": (0.0, 100.0),
    "precipitation_mm": (0.0, 1000.0),
    "wind_speed_kmh": (0.0, 420.0),
    "wind_gusts_kmh": (0.0, 450.0),
    "wind_direction_deg": (0.0, 360.0),
    "pressure_hpa": (800.0, 1100.0),
    "cloud_cover_pct": (0.0, 100.0),
    "solar_radiation_wm2": (0.0, 1500.0),
}


def validate_weather_row(row: dict[str, Any]) -> tuple[dict[str, Any], str, list[str]]:
    """
    Validate weather row fields against physical meteorological limits.

    Invalid out-of-range numbers are replaced with None (never fabricated)
    and logged in notes so downstream analytics know data was rejected.
    """
    cleaned = dict(row)
    notes: list[str] = []
    missing_count = 0
    checked_count = 0

    for field, (low, high) in PHYSICAL_BOUNDS.items():
        if field not in cleaned:
            continue
        checked_count += 1
        val = cleaned[field]
        if val is None:
            missing_count += 1
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            cleaned[field] = None
            missing_count += 1
            notes.append(f"{field}: non-numeric value rejected")
            continue

        if not (low <= num <= high):
            cleaned[field] = None
            missing_count += 1
            notes.append(f"{field}: {num} outside physical range [{low}, {high}]")
        else:
            cleaned[field] = round(num, 3)

    if notes:
        flag = "suspect_values_nulled"
    elif checked_count > 0 and missing_count == checked_count:
        flag = "all_missing"
    elif missing_count > 0:
        flag = "partial_missing"
    else:
        flag = "valid"

    return cleaned, flag, notes
