"""Pydantic schemas for global location search, coordinates, saving, and comparison."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class GeocodingResult(BaseModel):
    """Global location candidate returned from Open-Meteo Geocoding."""

    external_id: str | None = None
    name: str
    country: str | None = None
    admin1: str | None = None
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    timezone: str = "UTC"
    elevation_m: float | None = None


class LocationCreate(BaseModel):
    """Payload to register or save a global location by coordinates or search result."""

    name: str = Field(..., min_length=1, max_length=160)
    country: str | None = None
    admin1: str | None = None
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    timezone: str = "UTC"
    elevation_m: float | None = None
    external_id: str | None = None
    is_saved: bool = True


class LocationOut(BaseModel):
    """Persisted global location record."""

    id: int
    name: str
    country: str | None
    admin1: str | None
    latitude: float
    longitude: float
    timezone: str
    elevation_m: float | None
    external_id: str | None
    source_provider: str
    is_saved: bool
    created_at_utc: datetime

    model_config = {"from_attributes": True}


class LocationUpdate(BaseModel):
    """Payload to update a saved location's label or bookmark state."""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    is_saved: bool | None = None


class LocationCompareRequest(BaseModel):
    """Request to compare weather conditions across multiple saved or coordinate locations."""

    location_ids: list[int] = Field(..., min_length=2, max_length=10)


class LocationComparisonItem(BaseModel):
    """Latest snapshot and metrics for one compared location."""

    location: LocationOut
    latest_conditions: dict[str, Any] | None
    provider_status: str
    error: str | None = None


class LocationCompareResponse(BaseModel):
    """Comparison response across multiple global locations."""

    locations_compared: int
    compared_at_utc: datetime
    items: list[LocationComparisonItem]
