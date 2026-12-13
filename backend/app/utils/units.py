"""Unit normalization helpers converting incoming weather metrics to canonical units."""

from typing import Optional

CANONICAL_UNITS = {
    "temperature_c": "°C",
    "apparent_temperature_c": "°C",
    "humidity_pct": "%",
    "precipitation_mm": "mm",
    "wind_speed_kmh": "km/h",
    "wind_gusts_kmh": "km/h",
    "wind_direction_deg": "°",
    "pressure_hpa": "hPa",
    "cloud_cover_pct": "%",
    "solar_radiation_wm2": "W/m²",
}


def to_celsius(value: Optional[float], unit: str = "°C") -> Optional[float]:
    """Convert temperature from K, °F, or °C to °C; preserve None."""
    if value is None:
        return None
    u = unit.strip().lower()
    if u in {"c", "°c", "celsius"}:
        return round(float(value), 3)
    if u in {"k", "kelvin"}:
        return round(float(value) - 273.15, 3)
    if u in {"f", "°f", "fahrenheit"}:
        return round((float(value) - 32.0) * 5.0 / 9.0, 3)
    raise ValueError(f"Unsupported temperature unit: {unit}")


def to_kmh(value: Optional[float], unit: str = "km/h") -> Optional[float]:
    """Convert wind speed from m/s, mph, knots, or km/h to km/h; preserve None."""
    if value is None:
        return None
    u = unit.strip().lower()
    if u in {"km/h", "kmh", "kph"}:
        return round(float(value), 3)
    if u in {"m/s", "ms", "mps"}:
        return round(float(value) * 3.6, 3)
    if u in {"mph", "mi/h"}:
        return round(float(value) * 1.60934, 3)
    if u in {"kn", "kt", "kts", "knots"}:
        return round(float(value) * 1.852, 3)
    raise ValueError(f"Unsupported wind speed unit: {unit}")


def to_mm(value: Optional[float], unit: str = "mm") -> Optional[float]:
    """Convert precipitation from inches, cm, m, or mm to mm; preserve None."""
    if value is None:
        return None
    u = unit.strip().lower()
    if u in {"mm", "millimeter", "millimeters"}:
        return round(float(value), 3)
    if u in {"m", "meter", "meters"}:
        return round(float(value) * 1000.0, 3)
    if u in {"cm"}:
        return round(float(value) * 10.0, 3)
    if u in {"in", "inch", "inches"}:
        return round(float(value) * 25.4, 3)
    raise ValueError(f"Unsupported precipitation unit: {unit}")


def to_hpa(value: Optional[float], unit: str = "hPa") -> Optional[float]:
    """Convert pressure from Pa, kPa, or hPa/mb to hPa; preserve None."""
    if value is None:
        return None
    u = unit.strip().lower()
    if u in {"hpa", "mb", "mbar"}:
        return round(float(value), 3)
    if u in {"pa"}:
        return round(float(value) / 100.0, 3)
    if u in {"kpa"}:
        return round(float(value) * 10.0, 3)
    raise ValueError(f"Unsupported pressure unit: {unit}")
