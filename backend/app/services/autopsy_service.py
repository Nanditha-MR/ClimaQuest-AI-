"""Forecast Autopsy Lab: forecast verification using MAE, RMSE, and bias on aligned valid times."""

from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.core.exceptions import InsufficientDataError
from app.models.intelligence import ForecastVerification
from app.models.location import Location
from app.models.weather import ForecastRun, WeatherRecord
from app.providers.open_meteo import OpenMeteoProvider
from app.utils.time_utils import ensure_utc, parse_iso_utc, utc_now

VAR_MAPPING = {
    "temperature_c": ("temperature_2m", "°C"),
    "precipitation_mm": ("precipitation", "mm"),
    "wind_speed_kmh": ("wind_speed_10m", "km/h"),
}


class AutopsyService:
    """Verifies earlier forecast runs against matching valid-time reference/observed values."""

    def __init__(self, open_meteo: OpenMeteoProvider | None = None) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()

    @staticmethod
    def compute_error_metrics(
        forecasts: list[float],
        observations: list[float],
    ) -> dict[str, float]:
        """Compute MAE, RMSE, and bias (forecast - observed) on aligned arrays."""
        f_arr = np.asarray(forecasts, dtype=float)
        o_arr = np.asarray(observations, dtype=float)
        errors = f_arr - o_arr
        return {
            "mae": round(float(np.mean(np.abs(errors))), 4),
            "rmse": round(float(np.sqrt(np.mean(errors ** 2))), 4),
            "bias": round(float(np.mean(errors)), 4),
        }

    def run_autopsy(
        self,
        db: Session,
        location: Location,
        variable: str = "temperature_c",
        past_days: int = 5,
        lead_day: int = 1,
    ) -> dict[str, Any]:
        """
        Verify past forecasts against matching valid-time observations/reference values.

        First checks locally archived ForecastRun vs WeatherRecord pairs; if unavailable,
        retrieves Open-Meteo Previous Runs (day-1 / day-2 lead forecasts vs day-0 reference).
        """
        om_var, unit = VAR_MAPPING[variable]

        # 1. Try locally persisted ForecastRun matched strictly on exact valid_time_utc
        local_forecasts = (
            db.query(ForecastRun)
            .filter(ForecastRun.location_id == location.id)
            .order_by(ForecastRun.valid_time_utc.asc())
            .all()
        )
        local_obs = (
            db.query(WeatherRecord)
            .filter(WeatherRecord.location_id == location.id)
            .order_by(WeatherRecord.timestamp_utc.asc())
            .all()
        )
        obs_by_ts = {ensure_utc(o.timestamp_utc): o for o in local_obs}

        aligned_local: list[dict[str, Any]] = []
        for fc in local_forecasts:
            v_ts = ensure_utc(fc.valid_time_utc)
            i_ts = ensure_utc(fc.issue_time_utc)
            if i_ts >= v_ts:
                continue
            obs = obs_by_ts.get(v_ts)
            if obs is None:
                continue
            f_val = getattr(fc, variable, None)
            o_val = getattr(obs, variable, None)
            if f_val is None or o_val is None:
                continue
            aligned_local.append(
                {
                    "valid_time_utc": v_ts.isoformat(),
                    "issue_time_utc": i_ts.isoformat(),
                    "lead_time_hours": fc.lead_time_hours,
                    "forecast_value": float(f_val),
                    "observed_value": float(o_val),
                    "error": round(float(f_val) - float(o_val), 4),
                }
            )

        if len(aligned_local) >= 6:
            metrics = self.compute_error_metrics(
                [p["forecast_value"] for p in aligned_local],
                [p["observed_value"] for p in aligned_local],
            )
            avg_lead = round(float(np.mean([p["lead_time_hours"] for p in aligned_local])), 2)
            verification = ForecastVerification(
                location_id=location.id,
                variable=variable,
                source_provider="local-archived-forecasts",
                model_name="open-meteo-best-match",
                lead_time_hours=avg_lead,
                sample_count=len(aligned_local),
                mae=metrics["mae"],
                rmse=metrics["rmse"],
                bias=metrics["bias"],
                details_json={"method": "db_exact_valid_time_match"},
            )
            db.add(verification)
            db.commit()
            return {
                "location_id": location.id,
                "variable": variable,
                "unit": unit,
                "source_provider": "local-archived-forecasts",
                "model_name": "open-meteo-best-match",
                "lead_time_hours": avg_lead,
                "sample_count": len(aligned_local),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "bias": metrics["bias"],
                "explanation": (
                    f"Matched {len(aligned_local)} archived forecast timestamps against stored observations. "
                    f"Mean bias is {metrics['bias']:+.3f} {unit} (positive = forecast ran warmer/higher)."
                ),
                "limitations": "Verification covers only timestamps present in both local forecast archive and observations.",
                "aligned_series": aligned_local,
            }

        # 2. Fallback to Open-Meteo Previous Runs API (real archived forecast runs)
        payload = self.open_meteo.fetch_previous_runs(
            latitude=location.latitude,
            longitude=location.longitude,
            past_days=past_days,
            forecast_days=1,
            db=db,
        )
        hourly = payload.get("hourly", {}) or {}
        times = hourly.get("time", []) or []
        ref_arr = hourly.get(om_var, []) or []
        prev_key = f"{om_var}_previous_day{lead_day}"
        fc_arr = hourly.get(prev_key, []) or []

        now = utc_now()
        aligned_remote: list[dict[str, Any]] = []
        for idx, ts_str in enumerate(times):
            ts_utc = parse_iso_utc(ts_str, source_tz="UTC")
            if ts_utc > now:
                continue
            if idx >= len(ref_arr) or idx >= len(fc_arr):
                continue
            o_val = ref_arr[idx]
            f_val = fc_arr[idx]
            if o_val is None or f_val is None:
                continue
            aligned_remote.append(
                {
                    "valid_time_utc": ts_utc.isoformat(),
                    "lead_time_hours": float(lead_day * 24),
                    "forecast_value": float(f_val),
                    "reference_value": float(o_val),
                    "error": round(float(f_val) - float(o_val), 4),
                }
            )

        if not aligned_remote:
            raise InsufficientDataError(
                f"No matched forecast/reference pairs available for '{variable}' at lead day {lead_day}."
            )

        metrics = self.compute_error_metrics(
            [p["forecast_value"] for p in aligned_remote],
            [p["reference_value"] for p in aligned_remote],
        )
        verification = ForecastVerification(
            location_id=location.id,
            variable=variable,
            source_provider="open-meteo-previous-runs",
            model_name=f"open-meteo-day{lead_day}-lead",
            lead_time_hours=float(lead_day * 24),
            sample_count=len(aligned_remote),
            mae=metrics["mae"],
            rmse=metrics["rmse"],
            bias=metrics["bias"],
            details_json={"method": "open_meteo_previous_runs"},
        )
        db.add(verification)
        db.commit()

        return {
            "location_id": location.id,
            "variable": variable,
            "unit": unit,
            "source_provider": "open-meteo-previous-runs",
            "model_name": f"open-meteo-day{lead_day}-lead",
            "lead_time_hours": float(lead_day * 24),
            "sample_count": len(aligned_remote),
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "bias": metrics["bias"],
            "explanation": (
                f"Evaluated {len(aligned_remote)} valid-time hours comparing {lead_day}-day lead forecasts "
                f"against day-0 analysis reference. MAE={metrics['mae']} {unit}, RMSE={metrics['rmse']} {unit}, "
                f"Bias={metrics['bias']:+.3f} {unit}."
            ),
            "limitations": (
                "Open-Meteo Previous Runs compares archived model forecasts against day-0 analysis reference "
                "when local surface-station observations are not yet stored."
            ),
            "aligned_series": aligned_remote,
        }

    def list_verifications(self, db: Session, location_id: int | None = None) -> list[ForecastVerification]:
        """Return historical Forecast Autopsy Lab verification records."""
        query = db.query(ForecastVerification)
        if location_id is not None:
            query = query.filter(ForecastVerification.location_id == location_id)
        return query.order_by(ForecastVerification.verified_at_utc.desc()).limit(50).all()
