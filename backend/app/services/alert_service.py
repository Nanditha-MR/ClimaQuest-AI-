"""Deduplicated analytical alert engine with configurable thresholds and audit history."""

from datetime import timedelta
from typing import Any
import uuid

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import NotFoundError
from app.models.intelligence import AlertRecord
from app.models.location import Location
from app.utils.time_utils import ensure_utc, utc_now


class AlertService:
    """Generates, deduplicates, stores, and manages analytical alerts."""

    def evaluate_and_store(
        self,
        db: Session,
        location: Location,
        hazards: list[dict[str, Any]],
        latest_conditions: dict[str, Any] | None = None,
    ) -> list[AlertRecord]:
        """Create deduplicated alerts when thresholds or elevated/high hazards are triggered."""
        candidates: list[dict[str, Any]] = []

        for h in hazards:
            if h["risk_level"] in {"elevated", "high"}:
                candidates.append(
                    {
                        "dedup_key": f"hazard:{h['category']}:{h['risk_level']}",
                        "severity": h["risk_level"],
                        "category": h["category"],
                        "title": f"{h['category'].replace('_', ' ').title()} ({h['risk_level'].upper()})",
                        "message": h["explanation"],
                        "evidence": h["evidence"],
                        "threshold_used": f"risk_score={h['risk_score']} ({h['risk_level']})",
                    }
                )

        if latest_conditions:
            temp = latest_conditions.get("temperature_c")
            precip = latest_conditions.get("precipitation_mm")
            wind = latest_conditions.get("wind_speed_kmh")

            if temp is not None and temp >= settings.ALERT_TEMP_HIGH_C:
                candidates.append(
                    {
                        "dedup_key": "threshold:temperature_high",
                        "severity": "elevated",
                        "category": "heatwave_extreme_temp",
                        "title": f"High Temperature Threshold Exceeded ({temp:.1f}°C)",
                        "message": f"Observed/provider temperature {temp:.1f}°C >= configured threshold {settings.ALERT_TEMP_HIGH_C}°C.",
                        "evidence": {"temperature_c": temp},
                        "threshold_used": f"ALERT_TEMP_HIGH_C >= {settings.ALERT_TEMP_HIGH_C}",
                    }
                )
            if precip is not None and precip >= settings.ALERT_PRECIP_HEAVY_MM_H:
                candidates.append(
                    {
                        "dedup_key": "threshold:precip_heavy",
                        "severity": "high",
                        "category": "heavy_rainfall_flood",
                        "title": f"Heavy Hourly Rainfall ({precip:.1f} mm)",
                        "message": f"Precipitation {precip:.1f} mm >= configured threshold {settings.ALERT_PRECIP_HEAVY_MM_H} mm.",
                        "evidence": {"precipitation_mm": precip},
                        "threshold_used": f"ALERT_PRECIP_HEAVY_MM_H >= {settings.ALERT_PRECIP_HEAVY_MM_H}",
                    }
                )
            if wind is not None and wind >= settings.ALERT_WIND_SEVERE_KMH:
                candidates.append(
                    {
                        "dedup_key": "threshold:wind_severe",
                        "severity": "elevated",
                        "category": "severe_wind",
                        "title": f"Strong Wind Threshold Exceeded ({wind:.1f} km/h)",
                        "message": f"Wind speed {wind:.1f} km/h >= configured threshold {settings.ALERT_WIND_SEVERE_KMH} km/h.",
                        "evidence": {"wind_speed_kmh": wind},
                        "threshold_used": f"ALERT_WIND_SEVERE_KMH >= {settings.ALERT_WIND_SEVERE_KMH}",
                    }
                )

        cutoff = utc_now() - timedelta(hours=6)
        created: list[AlertRecord] = []
        for cand in candidates:
            existing = (
                db.query(AlertRecord)
                .filter(
                    AlertRecord.location_id == location.id,
                    AlertRecord.dedup_key == cand["dedup_key"],
                    AlertRecord.acknowledged.is_(False),
                )
                .order_by(AlertRecord.triggered_at_utc.desc())
                .first()
            )
            if existing is not None and ensure_utc(existing.triggered_at_utc) >= cutoff:
                continue

            alert = AlertRecord(
                alert_uid=f"ALT-{location.id}-{uuid.uuid4().hex[:8].upper()}",
                location_id=location.id,
                dedup_key=cand["dedup_key"],
                source_type="climaquest_analytical",
                severity=cand["severity"],
                category=cand["category"],
                title=cand["title"],
                message=cand["message"],
                evidence_json=cand["evidence"],
                threshold_used=cand["threshold_used"],
                is_official_warning=False,
            )
            db.add(alert)
            created.append(alert)

        if created:
            db.commit()
            for a in created:
                db.refresh(a)
        return created

    def list_alerts(self, db: Session, location_id: int | None = None, active_only: bool = False) -> list[AlertRecord]:
        """List stored analytical alerts."""
        q = db.query(AlertRecord)
        if location_id is not None:
            q = q.filter(AlertRecord.location_id == location_id)
        if active_only:
            q = q.filter(AlertRecord.acknowledged.is_(False))
        return q.order_by(AlertRecord.triggered_at_utc.desc()).limit(100).all()

    def acknowledge_alert(self, db: Session, alert_uid: str) -> AlertRecord:
        """Mark an alert as acknowledged."""
        alert = db.query(AlertRecord).filter(AlertRecord.alert_uid == alert_uid).first()
        if alert is None:
            raise NotFoundError(f"Alert '{alert_uid}' not found.")
        alert.acknowledged = True
        db.commit()
        db.refresh(alert)
        return alert
