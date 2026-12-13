"""Common metadata, error, and provider attribution schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class SourceAttribution(BaseModel):
    """Transparent metadata explaining data provenance and limitations."""

    provider: str
    data_category: str = Field(
        ...,
        description=(
            "Explicit distinction: 'actual_observation', 'historical_reanalysis', "
            "'latest_provider_data', 'model_forecast', or 'simulated_scenario'."
        ),
    )
    fetched_at_utc: datetime
    units: dict[str, str]
    is_simulated: bool = False
    is_official_warning: bool = False
    notes: str | None = None


class ErrorDetail(BaseModel):
    """Consistent error envelope returned for validation, domain, or provider failures."""

    error_code: str
    message: str
    details: Any = None
    timestamp_utc: datetime


class ProviderStatusOut(BaseModel):
    """Public view of an external data provider's readiness and latest health."""

    provider_key: str
    name: str
    category: str
    base_url: str
    requires_credentials: bool
    credential_env_vars: str | None
    credentials_configured: bool
    status: str
    last_checked_at_utc: datetime | None
    last_success_at_utc: datetime | None
    last_error: str | None
    notes: str | None

    model_config = {"from_attributes": True}
