"""Database model for global locations and user-saved locations."""

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.utils.time_utils import utc_now


class Location(Base):
    """Stores searched and saved global locations."""

    __tablename__ = "locations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    country: Mapped[str | None] = mapped_column(String(120), nullable=True)
    admin1: Mapped[str | None] = mapped_column(String(120), nullable=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    timezone: Mapped[str] = mapped_column(String(80), nullable=False, default="UTC")
    elevation_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    external_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    source_provider: Mapped[str] = mapped_column(String(60), nullable=False, default="open-meteo")
    is_saved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        Index("ix_location_coords", "latitude", "longitude"),
    )
