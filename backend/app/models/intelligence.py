"""Database models for anomalies, Storm DNA, CV detections, hazards, verification, and alerts."""

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.utils.time_utils import utc_now


class AnomalyEvent(Base):
    """Detected unusual weather patterns relative to historical baselines."""

    __tablename__ = "anomaly_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    anomaly_type: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    detected_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    start_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    end_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    intensity_score: Mapped[float] = mapped_column(Float, nullable=False)
    deviation_value: Mapped[float] = mapped_column(Float, nullable=False)
    variables_json: Mapped[list] = mapped_column(JSON, nullable=False)
    historical_context_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    detection_method: Mapped[str] = mapped_column(String(120), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="active")


class StormDNAProfile(Base):
    """Structured Storm DNA / Anomaly Genome profile tracking evolution over time."""

    __tablename__ = "storm_dna_profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    event_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    anomaly_event_id: Mapped[int | None] = mapped_column(
        ForeignKey("anomaly_events.id", ondelete="SET NULL"), nullable=True
    )
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    event_type: Mapped[str] = mapped_column(String(80), nullable=False)
    region_label: Mapped[str] = mapped_column(String(160), nullable=False)
    start_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    latest_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    intensity_peak: Mapped[float] = mapped_column(Float, nullable=False)
    duration_hours: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    trend_status: Mapped[str] = mapped_column(String(40), nullable=False, default="stable")
    movement_speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    movement_direction_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    affected_area_sqkm: Mapped[float | None] = mapped_column(Float, nullable=True)
    variables_json: Mapped[list] = mapped_column(JSON, nullable=False)
    historical_context_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    detection_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    timeline_json: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    summary: Mapped[str] = mapped_column(Text, nullable=False)


class CVDetection(Base):
    """Computer Vision storm-region detection results submitted by Member 2."""

    __tablename__ = "cv_detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    storm_dna_id: Mapped[int | None] = mapped_column(
        ForeignKey("storm_dna_profiles.id", ondelete="SET NULL"), nullable=True, index=True
    )
    location_id: Mapped[int | None] = mapped_column(
        ForeignKey("locations.id", ondelete="SET NULL"), nullable=True, index=True
    )
    external_event_ref: Mapped[str | None] = mapped_column(String(80), nullable=True, index=True)
    timestamp_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    region_geojson: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    area_sqkm: Mapped[float | None] = mapped_column(Float, nullable=True)
    intensity_estimate: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    image_reference: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source_label: Mapped[str] = mapped_column(String(80), nullable=False, default="cv_module")
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class HazardAssessment(Base):
    """Evidence-based hazard risk assessments clearly distinguished from official warnings."""

    __tablename__ = "hazard_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    category: Mapped[str] = mapped_column(String(60), nullable=False, index=True)
    risk_level: Mapped[str] = mapped_column(String(30), nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    evidence_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    variables_json: Mapped[list] = mapped_column(JSON, nullable=False)
    period_start_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    period_end_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    limitations: Mapped[str] = mapped_column(Text, nullable=False)
    is_official_warning: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    assessed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ForecastVerification(Base):
    """Stored Forecast Autopsy Lab error metrics (MAE, RMSE, bias)."""

    __tablename__ = "forecast_verifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    variable: Mapped[str] = mapped_column(String(60), nullable=False)
    source_provider: Mapped[str] = mapped_column(String(60), nullable=False)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False)
    lead_time_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    bias: Mapped[float] = mapped_column(Float, nullable=False)
    details_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    verified_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AlertRecord(Base):
    """Deduplicated analytical alerts with configurable thresholds and evidence."""

    __tablename__ = "alert_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    alert_uid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    dedup_key: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    source_type: Mapped[str] = mapped_column(String(60), nullable=False, default="climaquest_analytical")
    severity: Mapped[str] = mapped_column(String(30), nullable=False)
    category: Mapped[str] = mapped_column(String(60), nullable=False)
    title: Mapped[str] = mapped_column(String(180), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    threshold_used: Mapped[str] = mapped_column(String(160), nullable=False)
    is_official_warning: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    triggered_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        Index("ix_alert_loc_dedup", "location_id", "dedup_key"),
    )
