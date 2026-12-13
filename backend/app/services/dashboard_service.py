"""Dashboard aggregation service for global overview and provider status."""

from typing import Any

from sqlalchemy.orm import Session

from app.models.intelligence import AlertRecord, AnomalyEvent, HazardAssessment, StormDNAProfile
from app.models.location import Location
from app.models.provider import ProviderStatus
from app.models.weather import ForecastRun, WeatherRecord
from app.utils.time_utils import utc_now


class DashboardService:
    """Aggregates platform-wide metrics for Member 1's React dashboard."""

    def get_global_overview(self, db: Session) -> dict[str, Any]:
        """Return high-level counts and recent activity across all ClimaQuest AI modules."""
        saved_locations = db.query(Location).filter(Location.is_saved.is_(True)).all()
        recent_anomalies = (
            db.query(AnomalyEvent)
            .order_by(AnomalyEvent.detected_at_utc.desc())
            .limit(10)
            .all()
        )
        active_alerts = (
            db.query(AlertRecord)
            .filter(AlertRecord.acknowledged.is_(False))
            .order_by(AlertRecord.triggered_at_utc.desc())
            .limit(10)
            .all()
        )
        providers = db.query(ProviderStatus).order_by(ProviderStatus.provider_key.asc()).all()

        return {
            "generated_at_utc": utc_now(),
            "counts": {
                "total_locations": db.query(Location).count(),
                "saved_locations": len(saved_locations),
                "weather_records": db.query(WeatherRecord).count(),
                "forecast_runs": db.query(ForecastRun).count(),
                "anomalies_detected": db.query(AnomalyEvent).count(),
                "storm_dna_profiles": db.query(StormDNAProfile).count(),
                "hazard_assessments": db.query(HazardAssessment).count(),
                "active_analytical_alerts": db.query(AlertRecord)
                .filter(AlertRecord.acknowledged.is_(False))
                .count(),
            },
            "saved_locations": [
                {
                    "id": loc.id,
                    "name": loc.name,
                    "country": loc.country,
                    "latitude": loc.latitude,
                    "longitude": loc.longitude,
                    "timezone": loc.timezone,
                }
                for loc in saved_locations
            ],
            "recent_anomalies": [
                {
                    "event_uid": a.event_uid,
                    "location_id": a.location_id,
                    "anomaly_type": a.anomaly_type,
                    "intensity_score": a.intensity_score,
                    "detected_at_utc": a.detected_at_utc,
                }
                for a in recent_anomalies
            ],
            "active_alerts": [
                {
                    "alert_uid": al.alert_uid,
                    "location_id": al.location_id,
                    "severity": al.severity,
                    "title": al.title,
                    "is_official_warning": al.is_official_warning,
                    "triggered_at_utc": al.triggered_at_utc,
                }
                for al in active_alerts
            ],
            "provider_summary": [
                {
                    "provider_key": p.provider_key,
                    "status": p.status,
                    "credentials_configured": p.credentials_configured,
                }
                for p in providers
            ],
        }
