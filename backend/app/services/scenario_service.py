"""Scenario Explorer service for hypothetical what-if simulations (strictly non-real)."""

from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.exceptions import InsufficientDataError, ProviderUnavailableError
from app.models.location import Location
from app.pipeline.cleaning import normalize_open_meteo_hourly
from app.pipeline.features import compute_variable_stats, records_to_dataframe
from app.providers.met_no import METNoProvider
from app.providers.open_meteo import OpenMeteoProvider
from app.schemas.weather import ScenarioRequest
from app.services.hazard_service import HazardService


class ScenarioService:
    """Runs hypothetical weather perturbations without mixing outputs with real data."""

    def __init__(
        self,
        open_meteo: OpenMeteoProvider | None = None,
        hazard_service: HazardService | None = None,
    ) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()
        self.hazard_service = hazard_service or HazardService(open_meteo=self.open_meteo)

    def run_scenario(
        self,
        db: Session,
        location: Location,
        request: ScenarioRequest,
        baseline_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Apply hypothetical perturbations to a baseline window and evaluate simulated hazards."""
        if baseline_df is None:
            forecast_days = max(1, (request.baseline_hours + 23) // 24)
            try:
                payload = self.open_meteo.fetch_forecast_and_current(
                    latitude=location.latitude,
                    longitude=location.longitude,
                    forecast_days=min(7, forecast_days),
                    past_days=1,
                    db=db,
                )
                rows, _ = normalize_open_meteo_hourly(payload, source_provider="open-meteo")
            except ProviderUnavailableError:
                payload = METNoProvider().fetch_forecast_as_open_meteo(
                    latitude=location.latitude,
                    longitude=location.longitude,
                    forecast_days=min(7, forecast_days),
                    db=db,
                )
                rows, _ = normalize_open_meteo_hourly(payload, source_provider="met-no")
            baseline_df = records_to_dataframe(rows).head(request.baseline_hours)

        if baseline_df.empty:
            raise InsufficientDataError("No baseline weather data available to run scenario.")

        sim_df = baseline_df.copy()
        if "temperature_c" in sim_df.columns:
            sim_df["temperature_c"] = sim_df["temperature_c"] + request.temperature_delta_c
        if "apparent_temperature_c" in sim_df.columns:
            sim_df["apparent_temperature_c"] = (
                sim_df["apparent_temperature_c"] + request.temperature_delta_c
            )
        if "precipitation_mm" in sim_df.columns:
            sim_df["precipitation_mm"] = (
                sim_df["precipitation_mm"] * request.precipitation_multiplier
            ).clip(lower=0.0)
        if "wind_speed_kmh" in sim_df.columns:
            sim_df["wind_speed_kmh"] = (sim_df["wind_speed_kmh"] + request.wind_delta_kmh).clip(
                lower=0.0
            )
        if "wind_gusts_kmh" in sim_df.columns:
            sim_df["wind_gusts_kmh"] = (sim_df["wind_gusts_kmh"] + request.wind_delta_kmh).clip(
                lower=0.0
            )
        if "pressure_hpa" in sim_df.columns:
            sim_df["pressure_hpa"] = (sim_df["pressure_hpa"] + request.pressure_delta_hpa).clip(
                lower=850.0, upper=1060.0
            )

        baseline_summary = {
            var: compute_variable_stats(baseline_df[var])
            for var in ["temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"]
            if var in baseline_df.columns
        }
        simulated_summary = {
            var: compute_variable_stats(sim_df[var])
            for var in ["temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"]
            if var in sim_df.columns
        }

        simulated_hazards = self.hazard_service.evaluate_dataframe(sim_df, location)
        for h in simulated_hazards:
            h["is_simulated"] = True

        chart_df = sim_df.copy()
        chart_df["timestamp_utc"] = chart_df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        series_out = chart_df.where(chart_df.notna(), None).to_dict(orient="records")

        return {
            "mode": "scenario_explorer",
            "is_simulated": True,
            "simulation_disclaimer": (
                "SIMULATED SCENARIO OUTPUT: Hypothetical perturbation generated for exploration only. "
                "This is NOT a real forecast, observation, or meteorological warning."
            ),
            "scenario_name": request.scenario_name,
            "location": location,
            "parameters": request.model_dump(),
            "baseline_summary": baseline_summary,
            "simulated_summary": simulated_summary,
            "simulated_hazards": simulated_hazards,
            "simulated_series": series_out,
        }
