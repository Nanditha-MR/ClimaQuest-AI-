"""Global location search, coordinate registration, saving, and comparison service."""

from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, ProviderUnavailableError
from app.models.location import Location
from app.pipeline.cleaning import normalize_open_meteo_current
from app.providers.met_no import METNoProvider
from app.providers.open_meteo import OpenMeteoProvider
from app.schemas.location import GeocodingResult, LocationCreate, LocationUpdate
from app.utils.geo import haversine_km, validate_coordinates
from app.utils.time_utils import utc_now


class LocationService:
    """Manages global location discovery, metadata enrichment, and database persistence."""

    def __init__(self, open_meteo: OpenMeteoProvider | None = None) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()

    def search_global(self, query: str, count: int = 10, db: Session | None = None) -> list[GeocodingResult]:
        """Search global locations via Open-Meteo Geocoding API with Nominatim fallback."""
        try:
            raw_results = self.open_meteo.search_locations(query=query, count=count, db=db)
            results: list[GeocodingResult] = []
            for item in raw_results:
                lat, lon = validate_coordinates(item["latitude"], item["longitude"])
                results.append(
                    GeocodingResult(
                        external_id=str(item.get("id")) if item.get("id") is not None else None,
                        name=item["name"],
                        country=item.get("country"),
                        admin1=item.get("admin1"),
                        latitude=lat,
                        longitude=lon,
                        timezone=item.get("timezone") or "UTC",
                        elevation_m=item.get("elevation"),
                    )
                )
            return results
        except ProviderUnavailableError:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(
                    "https://nominatim.openstreetmap.org/search",
                    params={"q": query, "format": "json", "addressdetails": 1, "limit": count},
                    headers={"User-Agent": "ClimaQuest-AI/1.0 (global-weather-platform)"},
                )
                resp.raise_for_status()
                nom_items = resp.json() or []
            results = []
            for item in nom_items:
                lat, lon = validate_coordinates(float(item["lat"]), float(item["lon"]))
                addr = item.get("address") or {}
                name = (
                    addr.get("city")
                    or addr.get("town")
                    or addr.get("village")
                    or addr.get("state")
                    or str(item.get("display_name", query)).split(",")[0].strip()
                )
                results.append(
                    GeocodingResult(
                        external_id=f"nom-{item.get('place_id')}",
                        name=name,
                        country=addr.get("country"),
                        admin1=addr.get("state"),
                        latitude=lat,
                        longitude=lon,
                        timezone="UTC",
                        elevation_m=None,
                    )
                )
            return results

    def enrich_metadata(
        self,
        latitude: float,
        longitude: float,
        name: str | None = None,
        country: str | None = None,
        admin1: str | None = None,
        timezone: str | None = None,
        elevation_m: float | None = None,
        external_id: str | None = None,
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Enrich missing country, admin1, timezone, and elevation via Open-Meteo."""
        meta = {
            "country": country,
            "admin1": admin1,
            "timezone": timezone or "UTC",
            "elevation_m": elevation_m,
            "external_id": external_id,
        }

        needs_geo = (
            meta["country"] is None
            or meta["admin1"] is None
            or meta["elevation_m"] is None
            or meta["timezone"] == "UTC"
        )
        if not needs_geo:
            return meta

        if name and not name.startswith("Point (") and (meta["country"] is None or meta["admin1"] is None):
            try:
                candidates = self.open_meteo.search_locations(query=name, count=5, db=db)
                best = None
                best_dist = 999999.0
                for c in candidates:
                    c_lat = c.get("latitude")
                    c_lon = c.get("longitude")
                    if c_lat is None or c_lon is None:
                        continue
                    dist = haversine_km(latitude, longitude, float(c_lat), float(c_lon))
                    if dist < best_dist and dist <= 50.0:
                        best_dist = dist
                        best = c
                if best is not None:
                    meta["country"] = meta["country"] or best.get("country")
                    meta["admin1"] = meta["admin1"] or best.get("admin1")
                    if meta["timezone"] == "UTC" and best.get("timezone"):
                        meta["timezone"] = best["timezone"]
                    if meta["elevation_m"] is None and best.get("elevation") is not None:
                        meta["elevation_m"] = best["elevation"]
                    meta["external_id"] = meta["external_id"] or (
                        str(best.get("id")) if best.get("id") is not None else None
                    )
            except ProviderUnavailableError:
                pass

        if meta["timezone"] == "UTC" or meta["elevation_m"] is None:
            try:
                point_meta = self.open_meteo.resolve_point_metadata(latitude, longitude, db=db)
                if meta["timezone"] == "UTC" and point_meta.get("timezone"):
                    meta["timezone"] = point_meta["timezone"]
                if meta["elevation_m"] is None and point_meta.get("elevation_m") is not None:
                    meta["elevation_m"] = point_meta["elevation_m"]
            except ProviderUnavailableError:
                pass

        return meta

    def create_or_get_location(self, db: Session, payload: LocationCreate) -> Location:
        """Validate coordinates, enrich metadata, and return existing or newly created record."""
        lat, lon = validate_coordinates(payload.latitude, payload.longitude)
        meta = self.enrich_metadata(
            latitude=lat,
            longitude=lon,
            name=payload.name.strip(),
            country=payload.country,
            admin1=payload.admin1,
            timezone=payload.timezone,
            elevation_m=payload.elevation_m,
            external_id=payload.external_id,
            db=db,
        )

        existing = (
            db.query(Location)
            .filter(
                Location.latitude.between(lat - 0.005, lat + 0.005),
                Location.longitude.between(lon - 0.005, lon + 0.005),
                Location.name == payload.name.strip(),
            )
            .first()
        )
        if existing is not None:
            changed = False
            if payload.is_saved and not existing.is_saved:
                existing.is_saved = True
                changed = True
            for field in ("country", "admin1", "elevation_m", "external_id"):
                if getattr(existing, field) is None and meta.get(field) is not None:
                    setattr(existing, field, meta[field])
                    changed = True
            if existing.timezone == "UTC" and meta.get("timezone") and meta["timezone"] != "UTC":
                existing.timezone = meta["timezone"]
                changed = True
            if changed:
                db.commit()
                db.refresh(existing)
            return existing

        loc = Location(
            name=payload.name.strip(),
            country=meta["country"],
            admin1=meta["admin1"],
            latitude=lat,
            longitude=lon,
            timezone=meta["timezone"] or "UTC",
            elevation_m=meta["elevation_m"],
            external_id=meta["external_id"],
            source_provider="open-meteo" if meta["external_id"] else "user-coordinates",
            is_saved=payload.is_saved,
        )
        db.add(loc)
        db.commit()
        db.refresh(loc)
        return loc

    def register_by_coordinates(
        self,
        db: Session,
        latitude: float,
        longitude: float,
        name: str | None = None,
        is_saved: bool = False,
    ) -> Location:
        """Create or retrieve a location directly from validated lat/lon with metadata enrichment."""
        lat, lon = validate_coordinates(latitude, longitude)
        label = name.strip() if name else f"Point ({lat:.3f}, {lon:.3f})"
        return self.create_or_get_location(
            db,
            LocationCreate(
                name=label,
                latitude=lat,
                longitude=lon,
                timezone="UTC",
                is_saved=is_saved,
            ),
        )

    def get_location(self, db: Session, location_id: int) -> Location:
        """Retrieve a persisted location by ID or raise 404."""
        loc = db.query(Location).filter(Location.id == location_id).first()
        if loc is None:
            raise NotFoundError(f"Location {location_id} not found.", details={"location_id": location_id})
        return loc

    def list_locations(self, db: Session, saved_only: bool = False) -> list[Location]:
        """List registered or saved global locations."""
        query = db.query(Location)
        if saved_only:
            query = query.filter(Location.is_saved.is_(True))
        return query.order_by(Location.is_saved.desc(), Location.created_at_utc.desc()).all()

    def set_saved_status(self, db: Session, location_id: int, is_saved: bool) -> Location:
        """Bookmark or unbookmark a location."""
        loc = self.get_location(db, location_id)
        loc.is_saved = is_saved
        db.commit()
        db.refresh(loc)
        return loc

    def update_location(self, db: Session, location_id: int, payload: LocationUpdate) -> Location:
        """Update a location's display name or bookmark state."""
        loc = self.get_location(db, location_id)
        if payload.name is not None:
            loc.name = payload.name.strip()
        if payload.is_saved is not None:
            loc.is_saved = payload.is_saved
        db.commit()
        db.refresh(loc)
        return loc

    def delete_location(self, db: Session, location_id: int) -> None:
        """Delete a location and cascade-remove its dependent records."""
        loc = self.get_location(db, location_id)
        db.delete(loc)
        db.commit()

    def compare_locations(self, db: Session, location_ids: list[int]) -> dict[str, Any]:
        """Fetch latest provider conditions across multiple global locations for comparison."""
        items = []
        for loc_id in location_ids:
            loc = self.get_location(db, loc_id)
            try:
                payload = self.open_meteo.fetch_forecast_and_current(
                    latitude=loc.latitude,
                    longitude=loc.longitude,
                    forecast_days=1,
                    past_days=0,
                    db=db,
                )
                current = normalize_open_meteo_current(payload)
                items.append(
                    {
                        "location": loc,
                        "latest_conditions": current,
                        "provider_status": "online",
                        "error": None,
                    }
                )
            except ProviderUnavailableError:
                try:
                    payload = METNoProvider().fetch_forecast_as_open_meteo(
                        latitude=loc.latitude,
                        longitude=loc.longitude,
                        forecast_days=1,
                        db=db,
                    )
                    current = normalize_open_meteo_current(payload)
                    items.append(
                        {
                            "location": loc,
                            "latest_conditions": current,
                            "provider_status": "fallback_met_no",
                            "error": None,
                        }
                    )
                except ProviderUnavailableError as exc:
                    items.append(
                        {
                            "location": loc,
                            "latest_conditions": None,
                            "provider_status": "unavailable",
                            "error": exc.message,
                        }
                    )
        return {
            "locations_compared": len(items),
            "compared_at_utc": utc_now(),
            "items": items,
        }
