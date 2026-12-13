"""Database models for normalized weather records, forecast runs, and API cache."""

from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.utils.time_utils import utc_now


class WeatherRecord(Base):
    """Normalized hourly/daily weather observations or historical reanalysis records."""

    __tablename__ = "weather_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    source_provider: Mapped[str] = mapped_column(String(60), nullable=False)
    data_category: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    resolution: Mapped[str] = mapped_column(String(20), nullable=False, default="hourly")
    timestamp_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)

    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    apparent_temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    humidity_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_gusts_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_direction_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    pressure_hpa: Mapped[float | None] = mapped_column(Float, nullable=True)
    cloud_cover_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    solar_radiation_wm2: Mapped[float | None] = mapped_column(Float, nullable=True)

    quality_flag: Mapped[str] = mapped_column(String(40), nullable=False, default="valid")
    quality_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    fetched_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "source_provider",
            "data_category",
            "resolution",
            "timestamp_utc",
            name="uq_weather_record_point",
        ),
        Index("ix_weather_loc_time", "location_id", "timestamp_utc"),
    )


class ForecastRun(Base):
    """Forecast data keeping issue_time_utc strictly separate from valid_time_utc."""

    __tablename__ = "forecast_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id", ondelete="CASCADE"), index=True)
    source_provider: Mapped[str] = mapped_column(String(60), nullable=False)
    model_name: Mapped[str] = mapped_column(String(80), nullable=False, default="open-meteo-best-match")
    issue_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    valid_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    lead_time_hours: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    precipitation_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_speed_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    wind_gusts_kmh: Mapped[float | None] = mapped_column(Float, nullable=True)
    pressure_hpa: Mapped[float | None] = mapped_column(Float, nullable=True)
    humidity_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    uncertainty_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    fetched_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "source_provider",
            "model_name",
            "issue_time_utc",
            "valid_time_utc",
            name="uq_forecast_issue_valid",
        ),
        Index("ix_forecast_loc_valid", "location_id", "valid_time_utc"),
    )


class ApiCache(Base):
    """Simple database cache for external HTTP provider responses."""

    __tablename__ = "api_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    cache_key: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    payload_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    expires_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
