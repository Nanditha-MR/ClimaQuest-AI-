"""Geospatial validation and kinematic helper functions."""

import math

from app.core.exceptions import ValidationError


def validate_coordinates(latitude: float, longitude: float) -> tuple[float, float]:
    """Validate global latitude [-90, 90] and longitude [-180, 180]."""
    if not (-90.0 <= latitude <= 90.0):
        raise ValidationError(
            f"Latitude {latitude} is out of valid global range [-90, 90].",
            details={"field": "latitude", "value": latitude},
        )
    if not (-180.0 <= longitude <= 180.0):
        raise ValidationError(
            f"Longitude {longitude} is out of valid global range [-180, 180].",
            details={"field": "longitude", "value": longitude},
        )
    return round(float(latitude), 6), round(float(longitude), 6)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two coordinates in kilometers."""
    earth_radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * earth_radius_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate initial compass bearing in degrees [0, 360) from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def compass_direction(deg: float | None) -> str | None:
    """Convert bearing degrees into a 16-point compass label."""
    if deg is None:
        return None
    directions = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]
    index = int((deg + 11.25) // 22.5) % 16
    return directions[index]
