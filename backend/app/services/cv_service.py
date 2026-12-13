"""Computer Vision (Member 2) storm-region detection ingestion and Storm DNA linkage."""

import uuid

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, ValidationError
from app.models.intelligence import CVDetection, StormDNAProfile
from app.models.location import Location
from app.schemas.intelligence import CVDetectionIn
from app.services.storm_dna_service import StormDNAService
from app.utils.geo import validate_coordinates
from app.utils.time_utils import ensure_utc


class CVIntegrationService:
    """Validates and stores CV storm detections and feeds Storm DNA evolution tracking."""

    def __init__(self, storm_dna_service: StormDNAService | None = None) -> None:
        self.storm_dna_service = storm_dna_service or StormDNAService()

    @staticmethod
    def _validate_geojson(geojson: dict | None) -> None:
        if geojson is None:
            return
        g_type = geojson.get("type")
        if g_type not in {"Polygon", "MultiPolygon", "Feature"}:
            raise ValidationError(
                "region_geojson must be a GeoJSON Polygon, MultiPolygon, or Feature.",
                details={"received_type": g_type},
            )

    def ingest_detection(self, db: Session, payload: CVDetectionIn) -> CVDetection:
        """Validate, store, and link a CV storm-region detection to Storm DNA."""
        lat, lon = validate_coordinates(payload.latitude, payload.longitude)
        self._validate_geojson(payload.region_geojson)
        ts_utc = ensure_utc(payload.timestamp_utc)

        if payload.location_id is not None:
            loc = db.query(Location).filter(Location.id == payload.location_id).first()
            if loc is None:
                raise NotFoundError(f"Location {payload.location_id} not found.")
        else:
            loc = Location(
                name=f"CV Storm Region ({lat:.2f}, {lon:.2f})",
                latitude=lat,
                longitude=lon,
                timezone="UTC",
                source_provider="cv-detection",
                is_saved=False,
            )
            db.add(loc)
            db.flush()

        profile: StormDNAProfile | None = None
        if payload.event_uid:
            profile = (
                db.query(StormDNAProfile)
                .filter(StormDNAProfile.event_uid == payload.event_uid)
                .first()
            )
            if profile is None:
                raise NotFoundError(f"Storm DNA profile '{payload.event_uid}' not found.")
        else:
            profile = StormDNAProfile(
                event_uid=f"DNA-CV-{loc.id}-{uuid.uuid4().hex[:8].upper()}",
                location_id=loc.id,
                event_type="cv_detected_storm_cluster",
                region_label=loc.name,
                start_time_utc=ts_utc,
                latest_time_utc=ts_utc,
                intensity_peak=payload.intensity_estimate or 0.5,
                duration_hours=0.0,
                trend_status="stable",
                affected_area_sqkm=payload.area_sqkm,
                variables_json=["satellite_or_radar_imagery"],
                historical_context_json={"source": payload.source_label},
                detection_confidence=payload.confidence,
                timeline_json=[],
                summary="Storm DNA profile initialized from Computer Vision storm-region detection.",
            )
            db.add(profile)
            db.flush()

        detection = CVDetection(
            storm_dna_id=profile.id,
            location_id=loc.id,
            external_event_ref=profile.event_uid,
            timestamp_utc=ts_utc,
            latitude=lat,
            longitude=lon,
            region_geojson=payload.region_geojson,
            area_sqkm=payload.area_sqkm,
            intensity_estimate=payload.intensity_estimate,
            confidence=payload.confidence,
            image_reference=payload.image_reference,
            source_label=payload.source_label,
        )
        db.add(detection)
        db.commit()
        db.refresh(detection)

        self.storm_dna_service.update_from_cv_detection(db, profile, detection)
        return detection

    def list_detections(
        self,
        db: Session,
        event_uid: str | None = None,
        location_id: int | None = None,
    ) -> list[CVDetection]:
        """Retrieve stored CV detections filtered by event_uid or location_id."""
        q = db.query(CVDetection)
        if event_uid is not None:
            q = q.filter(CVDetection.external_event_ref == event_uid)
        if location_id is not None:
            q = q.filter(CVDetection.location_id == location_id)
        return q.order_by(CVDetection.timestamp_utc.asc()).limit(200).all()
