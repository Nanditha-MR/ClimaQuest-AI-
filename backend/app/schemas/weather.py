"""Pydantic schemas for Historical Explorer, Live Monitor, Forecast Explorer, and Scenarios."""

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import SourceAttribution
from app.schemas.location import LocationOut


class WeatherPointOut(BaseModel):
    """Single canonical UTC weather measurement or forecast step."""

    timestamp_utc: datetime
    temperature_c: float | None = None
    apparent_temperature_c: float | None = None
    humidity_pct: float | None = None
    precipitation_mm: float | None = None
    wind_speed_kmh: float | None = None
    wind_gusts_kmh: float | None = None
    wind_direction_deg: float | None = None
    pressure_hpa: float | None = None
    cloud_cover_pct: float | None = None
    solar_radiation_wm2: float | None = None
    quality_flag: str = "valid"
    quality_notes: str | None = None


class HistoricalExplorerResponse(BaseModel):
    """Historical weather time series, statistics, seasonal patterns, and rolling features."""

    mode: str = "historical_explorer"
    location: LocationOut
    start_date: date
    end_date: date
    attribution: SourceAttribution
    quality_summary: dict[str, Any]
    statistics: dict[str, Any]
    seasonal_patterns: list[dict[str, Any]]
    hourly_series: list[dict[str, Any]]
    daily_series: list[dict[str, Any]]


class HistoricalPeriodCompareResponse(BaseModel):
    """Side-by-side comparison of two historical date ranges for a location."""

    location: LocationOut
    period_a: dict[str, Any]
    period_b: dict[str, Any]
    delta_summary: dict[str, float | None]


class LiveMonitorResponse(BaseModel):
    """Latest available weather conditions with strict observation vs model distinction."""

    mode: str = "live_monitor"
    data_status: str | None = None
    degraded_reason: str | None = None
    location: LocationOut
    latest_provider_conditions: dict[str, Any] | None
    attribution: SourceAttribution
    recent_24h_series: list[WeatherPointOut]
    secondary_daily_series: list[dict[str, Any]] | None = None
    observation_distinction_note: str


class ForecastExplorerResponse(BaseModel):
    """Hourly and daily model forecasts with issue_time/valid_time tracking."""

    mode: str = "forecast_explorer"
    data_status: str | None = None
    degraded_reason: str | None = None
    location: LocationOut
    issue_time_utc: datetime
    forecast_days: int
    attribution: SourceAttribution
    hourly_forecast: list[dict[str, Any]]
    daily_forecast: list[dict[str, Any]]
    uncertainty_note: str


class ScenarioRequest(BaseModel):
    """Hypothetical scenario perturbation parameters (clearly simulated)."""

    location_id: int
    baseline_hours: int = Field(default=48, ge=6, le=168)
    temperature_delta_c: float = Field(default=0.0, ge=-20.0, le=20.0)
    precipitation_multiplier: float = Field(default=1.0, ge=0.0, le=5.0)
    wind_delta_kmh: float = Field(default=0.0, ge=-100.0, le=200.0)
    pressure_delta_hpa: float = Field(default=0.0, ge=-80.0, le=50.0)
    scenario_name: str = Field(default="Custom Stress Scenario", min_length=1, max_length=120)


class ScenarioResponse(BaseModel):
    """Hypothetical simulation output strictly separated from real forecasts."""

    mode: str = "scenario_explorer"
    is_simulated: bool = True
    simulation_disclaimer: str
    scenario_name: str
    location: LocationOut
    parameters: dict[str, Any]
    baseline_summary: dict[str, Any]
    simulated_summary: dict[str, Any]
    simulated_hazards: list[dict[str, Any]]
    simulated_series: list[dict[str, Any]]
