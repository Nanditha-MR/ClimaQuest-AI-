"""Storm DNA / Anomaly Genome structured representation and evolution tracking service."""

from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.models.intelligence import AnomalyEvent, CVDetection, StormDNAProfile
from app.utils.geo import bearing_deg, compass_direction, haversine_km
from app.utils.time_utils import ensure_utc


class StormDNAService:
    """Manages Storm DNA profiles, evolution updates, CV linkage, and historical comparisons."""

    def list_profiles(self, db: Session, location_id: int | None = None) -> list[StormDNAProfile]:
        """List Storm DNA profiles ordered by latest detection time."""
        q = db.query(StormDNAProfile)
        if location_id is not None:
            q = q.filter(StormDNAProfile.location_id == location_id)
        return q.order_by(StormDNAProfile.latest_time_utc.desc()).limit(100).all()

    def get_profile(self, db: Session, event_uid: str) -> tuple[StormDNAProfile, list[CVDetection]]:
        """Retrieve a Storm DNA profile by DNA UID or linked anomaly event UID (ANM-...)."""
        profile = db.query(StormDNAProfile).filter(StormDNAProfile.event_uid == event_uid).first()
        if profile is None:
            anomaly = db.query(AnomalyEvent).filter(AnomalyEvent.event_uid == event_uid).first()
            if anomaly is not None:
                profile = (
                    db.query(StormDNAProfile)
                    .filter(StormDNAProfile.anomaly_event_id == anomaly.id)
                    .first()
                )
        if profile is None:
            raise NotFoundError(f"Storm DNA profile '{event_uid}' not found.")
        detections = (
            db.query(CVDetection)
            .filter(CVDetection.storm_dna_id == profile.id)
            .order_by(CVDetection.timestamp_utc.asc())
            .all()
        )
        return profile, detections

    def format_profile(
        self,
        profile: StormDNAProfile,
        detections: list[CVDetection],
        db: Session | None = None,
    ) -> dict[str, Any]:
        """Serialize StormDNAProfile with linked anomaly UID, compass direction, and CV detections."""
        linked_anomaly_uid: str | None = None
        if db is not None and profile.anomaly_event_id is not None:
            anm = (
                db.query(AnomalyEvent.event_uid)
                .filter(AnomalyEvent.id == profile.anomaly_event_id)
                .first()
            )
            if anm is not None:
                linked_anomaly_uid = anm[0]

        spatial_available = bool(detections) or (
            profile.movement_speed_kmh is not None and profile.affected_area_sqkm is not None
        )
        return {
            "event_uid": profile.event_uid,
            "anomaly_event_id": profile.anomaly_event_id,
            "linked_anomaly_uid": linked_anomaly_uid,
            "location_id": profile.location_id,
            "event_type": profile.event_type,
            "region_label": profile.region_label,
            "start_time_utc": profile.start_time_utc,
            "latest_time_utc": profile.latest_time_utc,
            "intensity_peak": profile.intensity_peak,
            "duration_hours": profile.duration_hours,
            "trend_status": profile.trend_status,
            "movement_speed_kmh": profile.movement_speed_kmh,
            "movement_direction_deg": profile.movement_direction_deg,
            "movement_compass": compass_direction(profile.movement_direction_deg),
            "affected_area_sqkm": profile.affected_area_sqkm,
            "spatial_data_available": spatial_available,
            "spatial_data_note": (
                "Spatial movement/area derived from linked CV detections."
                if spatial_available
                else "Single-point atmospheric data only; movement trajectory and affected area are unavailable."
            ),
            "variables_involved": profile.variables_json,
            "historical_context": profile.historical_context_json,
            "detection_confidence": profile.detection_confidence,
            "timeline": profile.timeline_json,
            "linked_cv_detections": [
                {
                    "id": d.id,
                    "timestamp_utc": d.timestamp_utc,
                    "latitude": d.latitude,
                    "longitude": d.longitude,
                    "area_sqkm": d.area_sqkm,
                    "intensity_estimate": d.intensity_estimate,
                    "confidence": d.confidence,
                    "region_geojson": d.region_geojson,
                    "image_reference": d.image_reference,
                }
                for d in detections
            ],
            "summary": profile.summary,
        }

    def update_from_cv_detection(self, db: Session, profile: StormDNAProfile, new_detection: CVDetection) -> None:
        """Recalculate Storm DNA kinematics, area, trend, and timeline from CV sequence."""
        detections = (
            db.query(CVDetection)
            .filter(CVDetection.storm_dna_id == profile.id)
            .order_by(CVDetection.timestamp_utc.asc())
            .all()
        )
        if not detections:
            return

        first_ts = ensure_utc(detections[0].timestamp_utc)
        last_ts = ensure_utc(detections[-1].timestamp_utc)
        if first_ts < ensure_utc(profile.start_time_utc):
            profile.start_time_utc = first_ts
        if last_ts > ensure_utc(profile.latest_time_utc):
            profile.latest_time_utc = last_ts

        profile.duration_hours = round(
            max(0.0, (ensure_utc(profile.latest_time_utc) - ensure_utc(profile.start_time_utc)).total_seconds() / 3600.0),
            2,
        )

        if new_detection.area_sqkm is not None:
            profile.affected_area_sqkm = new_detection.area_sqkm
        if new_detection.intensity_estimate is not None:
            prev_peak = profile.intensity_peak
            if new_detection.intensity_estimate > prev_peak:
                profile.intensity_peak = new_detection.intensity_estimate
                profile.trend_status = "growing"
            elif new_detection.intensity_estimate < prev_peak * 0.85:
                profile.trend_status = "weakening"
            else:
                profile.trend_status = "stable"

        if len(detections) >= 2:
            prev_det = detections[-2]
            curr_det = detections[-1]
            dt_hours = (ensure_utc(curr_det.timestamp_utc) - ensure_utc(prev_det.timestamp_utc)).total_seconds() / 3600.0
            if dt_hours > 0:
                dist_km = haversine_km(
                    prev_det.latitude, prev_det.longitude, curr_det.latitude, curr_det.longitude
                )
                profile.movement_speed_kmh = round(dist_km / dt_hours, 2)
                profile.movement_direction_deg = round(
                    bearing_deg(prev_det.latitude, prev_det.longitude, curr_det.latitude, curr_det.longitude),
                    1,
                )

        timeline = list(profile.timeline_json or [])
        timeline.append(
            {
                "timestamp_utc": ensure_utc(new_detection.timestamp_utc).isoformat(),
                "stage": "cv_detection",
                "intensity": new_detection.intensity_estimate,
                "area_sqkm": new_detection.area_sqkm,
                "movement_speed_kmh": profile.movement_speed_kmh,
                "note": f"CV detection linked (confidence={new_detection.confidence:.2f}).",
            }
        )
        profile.timeline_json = timeline
        db.commit()
        db.refresh(profile)

    def compare_with_historical_events(self, db: Session, event_uid: str) -> dict[str, Any]:
        """Compare a Storm DNA profile against other stored profiles of the same event_type."""
        profile, _ = self.get_profile(db, event_uid)
        peers = (
            db.query(StormDNAProfile)
            .filter(
                StormDNAProfile.event_type == profile.event_type,
                StormDNAProfile.event_uid != profile.event_uid,
            )
            .order_by(StormDNAProfile.intensity_peak.desc())
            .limit(5)
            .all()
        )
        return {
            "target_event_uid": profile.event_uid,
            "event_type": profile.event_type,
            "target_intensity_peak": profile.intensity_peak,
            "target_duration_hours": profile.duration_hours,
            "comparable_events": [
                {
                    "event_uid": p.event_uid,
                    "region_label": p.region_label,
                    "intensity_peak": p.intensity_peak,
                    "duration_hours": p.duration_hours,
                    "trend_status": p.trend_status,
                }
                for p in peers
            ],
        }
