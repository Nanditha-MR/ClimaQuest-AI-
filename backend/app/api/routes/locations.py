"""Global location search, coordinate registration, bookmarking, and comparison routes."""

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.location import (
    GeocodingResult,
    LocationCompareRequest,
    LocationCompareResponse,
    LocationCreate,
    LocationOut,
    LocationUpdate,
)
from app.services.location_service import LocationService

router = APIRouter(prefix="/locations", tags=["Global Locations"])
_service = LocationService()


@router.get("/search", response_model=list[GeocodingResult])
def search_global_locations(
    q: str = Query(..., min_length=2, max_length=120, description="City, region, or place name worldwide"),
    count: int = Query(default=10, ge=1, le=25),
    db: Session = Depends(get_db),
) -> list[GeocodingResult]:
    """Search global locations via Open-Meteo Geocoding."""
    return _service.search_global(query=q, count=count, db=db)


@router.post("", response_model=LocationOut, status_code=status.HTTP_201_CREATED)
def create_or_save_location(
    payload: LocationCreate,
    db: Session = Depends(get_db),
) -> LocationOut:
    """Register or save a global location."""
    return _service.create_or_get_location(db, payload)


@router.post("/by-coordinates", response_model=LocationOut, status_code=status.HTTP_201_CREATED)
def register_location_by_coordinates(
    latitude: float = Query(..., ge=-90.0, le=90.0),
    longitude: float = Query(..., ge=-180.0, le=180.0),
    name: str | None = Query(default=None, max_length=160),
    is_saved: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> LocationOut:
    """Create or retrieve a global location directly from latitude and longitude."""
    return _service.register_by_coordinates(
        db, latitude=latitude, longitude=longitude, name=name, is_saved=is_saved
    )


@router.get("", response_model=list[LocationOut])
def list_locations(
    saved_only: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> list[LocationOut]:
    """List registered or bookmarked global locations."""
    return _service.list_locations(db, saved_only=saved_only)


@router.get("/{location_id}", response_model=LocationOut)
def get_location(location_id: int, db: Session = Depends(get_db)) -> LocationOut:
    """Get details for a registered global location."""
    return _service.get_location(db, location_id)


@router.patch("/{location_id}", response_model=LocationOut)
def update_location(
    location_id: int,
    payload: LocationUpdate,
    db: Session = Depends(get_db),
) -> LocationOut:
    """Update a location's display name or bookmark state."""
    return _service.update_location(db, location_id, payload)


@router.patch("/{location_id}/save", response_model=LocationOut)
def update_saved_status(
    location_id: int,
    is_saved: bool = Query(...),
    db: Session = Depends(get_db),
) -> LocationOut:
    """Bookmark or unbookmark a location."""
    return _service.set_saved_status(db, location_id, is_saved=is_saved)


@router.delete("/{location_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_location(location_id: int, db: Session = Depends(get_db)) -> None:
    """Delete a registered global location and its cascaded records."""
    _service.delete_location(db, location_id)


@router.post("/compare", response_model=LocationCompareResponse)
def compare_locations(
    payload: LocationCompareRequest,
    db: Session = Depends(get_db),
) -> dict:
    """Compare latest weather conditions across multiple global locations."""
    return _service.compare_locations(db, payload.location_ids)
