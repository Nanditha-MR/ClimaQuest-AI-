"""Pydantic schemas for Anomaly Detection, Storm DNA, Hazards, Autopsy, Alerts, CV, and AI/ML."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AnomalyOut(BaseModel):
    """Detected unusual weather condition with evidence and explanation."""

    event_uid: str
    storm_dna_uid: str | None = None
    location_id: int
    anomaly_type: str
    detected_at_utc: datetime
    start_time_utc: datetime
    end_time_utc: datetime
    intensity_score: float
    deviation_value: float
    variables: list[str]
    historical_context: dict[str, Any]
    top_contributing_features: list[dict[str, Any]] | None = None
    anomaly_strength: float | None = None
    score_type: str | None = None
    detection_method: str
    confidence: float
    explanation: str
    status: str
    non_disaster_disclaimer: str = (
        "An anomaly indicates statistical deviation from local historical baselines, "
        "not an automatic disaster or official warning."
    )


class StormDNAOut(BaseModel):
    """Structured Storm DNA / Anomaly Genome profile."""

    event_uid: str
    anomaly_event_id: int | None = None
    linked_anomaly_uid: str | None = None
    location_id: int
    event_type: str
    region_label: str
    start_time_utc: datetime
    latest_time_utc: datetime
    intensity_peak: float
    duration_hours: float
    trend_status: str
    movement_speed_kmh: float | None
    movement_direction_deg: float | None
    movement_compass: str | None = None
    affected_area_sqkm: float | None
    spatial_data_available: bool = False
    spatial_data_note: str = (
        "Single-point atmospheric data only; movement trajectory and affected area are unavailable."
    )
    variables_involved: list[str]
    historical_context: dict[str, Any]
    detection_confidence: float
    timeline: list[dict[str, Any]]
    linked_cv_detections: list[dict[str, Any]] = Field(default_factory=list)
    summary: str
    representation_note: str = (
        "Storm DNA is ClimaQuest AI's internal structured representation, "
        "not an official WMO/meteorological standard."
    )


class HazardAssessmentOut(BaseModel):
    """Evidence-based hazard risk assessment clearly separated from official warnings."""

    id: int | None = None
    location_id: int
    category: str
    risk_level: str
    risk_score: float
    evidence: dict[str, Any]
    variables_involved: list[str]
    period_start_utc: datetime
    period_end_utc: datetime
    explanation: str
    limitations: str
    is_official_warning: bool = False
    assessed_at_utc: datetime


class HazardDashboardOut(BaseModel):
    """Combined analytical hazard risk estimates + official advisories where available."""

    location_id: int
    location_name: str
    assessed_at_utc: datetime
    analytical_assessments: list[HazardAssessmentOut]
    observed_assessments: list[HazardAssessmentOut] = Field(default_factory=list)
    forecast_assessments: list[HazardAssessmentOut] = Field(default_factory=list)
    window_separation: dict[str, Any] | None = None
    official_advisories: dict[str, Any]
    ml_hazard_predictions: dict[str, Any] | None = None
    distinction_notice: str


class AutopsyRequest(BaseModel):
    """Request to verify past forecast runs against observed/reference weather."""

    location_id: int
    variable: str = Field(
        default="temperature_c",
        pattern="^(temperature_c|precipitation_mm|wind_speed_kmh)$",
    )
    past_days: int = Field(default=5, ge=1, le=30)
    lead_day: int = Field(default=1, ge=1, le=3)


class AutopsyResponse(BaseModel):
    """Forecast Autopsy Lab error verification metrics and aligned time series."""

    location_id: int
    variable: str
    unit: str
    source_provider: str
    model_name: str
    reference_data_category: str | None = None
    lead_time_hours: float
    sample_count: int
    pending_future_count: int = 0
    unavailable_count: int = 0
    mae: float
    rmse: float
    bias: float
    mape: float | None = None
    mape_note: str | None = None
    lead_time_breakdown: dict[str, Any] | None = None
    explanation: str
    limitations: str
    aligned_series: list[dict[str, Any]]


class AlertOut(BaseModel):
    """Analytical alert generated from configurable thresholds."""

    alert_uid: str
    location_id: int
    source_type: str
    severity: str
    category: str
    title: str
    message: str
    evidence: dict[str, Any]
    threshold_used: str
    is_official_warning: bool
    triggered_at_utc: datetime
    acknowledged: bool


class CVDetectionIn(BaseModel):
    """Contract for Member 2 (Computer Vision) storm-region detection ingestion."""

    event_uid: str | None = Field(
        default=None,
        description="Optional existing Storm DNA event_uid to link this detection to.",
    )
    location_id: int | None = None
    timestamp_utc: datetime
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    region_geojson: dict[str, Any] | None = Field(
        default=None,
        description="Optional GeoJSON Polygon/MultiPolygon representing detected storm boundary.",
    )
    area_sqkm: float | None = Field(default=None, ge=0.0)
    intensity_estimate: float | None = Field(default=None, ge=0.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    image_reference: str | None = None
    source_label: str = "cv_module"


class CVDetectionOut(BaseModel):
    """Persisted CV detection response."""

    id: int
    storm_dna_id: int | None
    location_id: int | None
    external_event_ref: str | None
    timestamp_utc: datetime
    latitude: float
    longitude: float
    region_geojson: dict[str, Any] | None
    area_sqkm: float | None
    intensity_estimate: float | None
    confidence: float
    image_reference: str | None
    source_label: str
    created_at_utc: datetime

    model_config = {"from_attributes": True}


class AIMLModelOutputIn(BaseModel):
    """Contract for Member 3 (AI/ML) to submit model anomaly/uncertainty outputs."""

    location_id: int
    model_name: str = Field(..., min_length=1, max_length=100)
    model_version: str = Field(default="pending-validation", max_length=40)
    is_evaluated_model: bool = False
    timestamp_utc: datetime
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    is_anomaly: bool
    variables: list[str] = Field(default_factory=list)
    uncertainty_interval: dict[str, float] | None = None
    explanation: str = Field(..., min_length=3)
