"""Forecast Autopsy Lab: forecast verification using MAE, RMSE, bias, safe MAPE, and lead-time buckets."""

from datetime import datetime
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

LEAD_BUCKETS = [
    ("0-24h", 0.0, 24.0),
    ("24-48h", 24.0, 48.0),
    ("48-72h", 48.0, 72.0),
    ("72h+", 72.0, 10000.0),
]


class AutopsyService:
    """Verifies earlier forecast runs against matching valid-time reference/observed values."""

    def __init__(self, open_meteo: OpenMeteoProvider | None = None) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()

    @staticmethod
    def compute_error_metrics(
        forecasts: list[float],
        observations: list[float],
    ) -> dict[str, Any]:
        """Compute MAE, RMSE, bias (forecast - observed), and safe MAPE (|obs| >= 1.0)."""
        f_arr = np.asarray(forecasts, dtype=float)
        o_arr = np.asarray(observations, dtype=float)
        errors = f_arr - o_arr

        valid_mape_mask = np.abs(o_arr) >= 1.0
        if int(np.sum(valid_mape_mask)) > 0:
            mape_val = round(
                float(np.mean(np.abs(errors[valid_mape_mask]) / np.abs(o_arr[valid_mape_mask])) * 100.0),
                2,
            )
            mape_note = (
                f"Computed on {int(np.sum(valid_mape_mask))}/{len(o_arr)} samples with |observed| >= 1.0."
            )
        else:
            mape_val = None
            mape_note = "MAPE unavailable: all observed reference values have |observed| < 1.0."

        return {
            "mae": round(float(np.mean(np.abs(errors))), 4),
            "rmse": round(float(np.sqrt(np.mean(errors ** 2))), 4),
            "bias": round(float(np.mean(errors)), 4),
            "mape": mape_val,
            "mape_note": mape_note,
        }

    @classmethod
    def _compute_lead_time_breakdown(cls, aligned: list[dict[str, Any]]) -> dict[str, Any]:
        """Stratify MAE, RMSE, bias, and safe MAPE into 0-24h, 24-48h, 48-72h, and 72h+ buckets."""
        breakdown: dict[str, Any] = {}
        for label, low, high in LEAD_BUCKETS:
            bucket_pts = [
                p
                for p in aligned
                if (low < p["lead_time_hours"] <= high) or (low == 0.0 and p["lead_time_hours"] == 0.0)
            ]
            if not bucket_pts:
                breakdown[label] = {"status": "insufficient_data", "sample_count": 0}
                continue
            metrics = cls.compute_error_metrics(
                [p["forecast_value"] for p in bucket_pts],
                [p.get("observed_value", p.get("reference_value")) for p in bucket_pts],
            )
            breakdown[label] = {
                "status": "verified",
                "sample_count": len(bucket_pts),
                **metrics,
            }
        return breakdown

    @staticmethod
    def _persist_verification_dedup(
        db: Session,
        location_id: int,
        variable: str,
        source_provider: str,
        model_name: str,
        lead_time_hours: float,
        sample_count: int,
        metrics: dict[str, Any],
        details: dict[str, Any],
    ) -> ForecastVerification:
        """Persist ForecastVerification only if an identical recent verification does not already exist."""
        existing = (
            db.query(ForecastVerification)
            .filter(
                ForecastVerification.location_id == location_id,
                ForecastVerification.variable == variable,
                ForecastVerification.source_provider == source_provider,
                ForecastVerification.model_name == model_name,
                ForecastVerification.sample_count == sample_count,
                ForecastVerification.mae == metrics["mae"],
                ForecastVerification.rmse == metrics["rmse"],
                ForecastVerification.bias == metrics["bias"],
            )
            .order_by(ForecastVerification.verified_at_utc.desc())
            .first()
        )
        if existing is not None:
            return existing

        verification = ForecastVerification(
            location_id=location_id,
            variable=variable,
            source_provider=source_provider,
            model_name=model_name,
            lead_time_hours=lead_time_hours,
            sample_count=sample_count,
            mae=metrics["mae"],
            rmse=metrics["rmse"],
            bias=metrics["bias"],
            details_json=details,
        )
        db.add(verification)
        db.commit()
        db.refresh(verification)
        return verification

    def _align_local_forecasts(
        self,
        db: Session,
        location: Location,
        variable: str,
        cutoff_utc: datetime,
    ) -> tuple[list[dict[str, Any]], str | None, int, int]:
        """
        Align archived ForecastRun rows strictly on valid_time_utc <= cutoff_utc and
        issue_time_utc < valid_time_utc, preferring historical_reanalysis without mixing categories.
        """
        local_forecasts = (
            db.query(ForecastRun)
            .filter(ForecastRun.location_id == location.id)
            .order_by(ForecastRun.valid_time_utc.asc())
            .all()
        )
        reanalysis_obs = (
            db.query(WeatherRecord)
            .filter(
                WeatherRecord.location_id == location.id,
                WeatherRecord.data_category == "historical_reanalysis",
            )
            .all()
        )
        latest_obs = (
            db.query(WeatherRecord)
            .filter(
                WeatherRecord.location_id == location.id,
                WeatherRecord.data_category == "latest_provider_data",
            )
            .all()
        )

        if reanalysis_obs:
            obs_by_ts = {ensure_utc(o.timestamp_utc): o for o in reanalysis_obs}
            ref_category = "historical_reanalysis"
        elif latest_obs:
            obs_by_ts = {ensure_utc(o.timestamp_utc): o for o in latest_obs}
            ref_category = "latest_provider_data"
        else:
            obs_by_ts = {}
            ref_category = None

        cutoff = ensure_utc(cutoff_utc)
        aligned_local: list[dict[str, Any]] = []
        pending_future_count = 0
        unavailable_count = 0

        for fc in local_forecasts:
            v_ts = ensure_utc(fc.valid_time_utc)
            i_ts = ensure_utc(fc.issue_time_utc)
            if i_ts >= v_ts:
                continue
            if v_ts > cutoff:
                pending_future_count += 1
                continue
            obs = obs_by_ts.get(v_ts)
            if obs is None:
                unavailable_count += 1
                continue
            f_val = getattr(fc, variable, None)
            o_val = getattr(obs, variable, None)
            if f_val is None or o_val is None:
                unavailable_count += 1
                continue
            lead_h = round((v_ts - i_ts).total_seconds() / 3600.0, 2)
            aligned_local.append(
                {
                    "valid_time_utc": v_ts.isoformat(),
                    "issue_time_utc": i_ts.isoformat(),
                    "lead_time_hours": lead_h,
                    "forecast_value": float(f_val),
                    "observed_value": float(o_val),
                    "error": round(float(f_val) - float(o_val), 4),
                }
            )

        return aligned_local, ref_category, pending_future_count, unavailable_count

    def _run_previous_runs_for_lead(
        self,
        db: Session,
        location: Location,
        variable: str,
        past_days: int,
        lead_day: int,
        cutoff_utc: datetime,
    ) -> dict[str, Any]:
        """Evaluate Open-Meteo Previous Runs for lead_day (1=24h, 2=48h, 3=72h)."""
        om_var, unit = VAR_MAPPING[variable]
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
        fc_arr = hourly.get(prev_key)

        if not fc_arr:
            return {
                "status": "insufficient_data",
                "lead_day": lead_day,
                "lead_time_hours": float(lead_day * 24),
                "reason": f"Provider did not return '{prev_key}'.",
                "sample_count": 0,
                "aligned": [],
            }

        cutoff = ensure_utc(cutoff_utc)
        aligned_remote: list[dict[str, Any]] = []
        pending_future = 0
        unavailable = 0

        for idx, ts_str in enumerate(times):
            ts_utc = parse_iso_utc(ts_str, source_tz="UTC")
            if ts_utc > cutoff:
                pending_future += 1
                continue
            if idx >= len(ref_arr) or idx >= len(fc_arr):
                unavailable += 1
                continue
            o_val = ref_arr[idx]
            f_val = fc_arr[idx]
            if o_val is None or f_val is None:
                unavailable += 1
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
            return {
                "status": "insufficient_data",
                "lead_day": lead_day,
                "lead_time_hours": float(lead_day * 24),
                "reason": f"No aligned pairs for '{prev_key}'.",
                "sample_count": 0,
                "pending_future_count": pending_future,
                "unavailable_count": unavailable,
                "aligned": [],
            }

        metrics = self.compute_error_metrics(
            [p["forecast_value"] for p in aligned_remote],
            [p["reference_value"] for p in aligned_remote],
        )
        return {
            "status": "verified",
            "lead_day": lead_day,
            "lead_time_hours": float(lead_day * 24),
            "sample_count": len(aligned_remote),
            "pending_future_count": pending_future,
            "unavailable_count": unavailable,
            "unit": unit,
            "metrics": metrics,
            "aligned": aligned_remote,
        }

    def run_autopsy(
        self,
        db: Session,
        location: Location,
        variable: str = "temperature_c",
        past_days: int = 5,
        lead_day: int = 1,
        cutoff_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Verify past forecasts against matching valid-time observations/reference values."""
        _, unit = VAR_MAPPING[variable]
        cutoff = ensure_utc(cutoff_utc or utc_now())

        aligned_local, ref_category, pending_future, unavailable = self._align_local_forecasts(
            db, location, variable, cutoff
        )

        if len(aligned_local) >= 6:
            metrics = self.compute_error_metrics(
                [p["forecast_value"] for p in aligned_local],
                [p["observed_value"] for p in aligned_local],
            )
            breakdown = self._compute_lead_time_breakdown(aligned_local)
            avg_lead = round(float(np.mean([p["lead_time_hours"] for p in aligned_local])), 2)
            self._persist_verification_dedup(
                db=db,
                location_id=location.id,
                variable=variable,
                source_provider="local-archived-forecasts",
                model_name="open-meteo-best-match",
                lead_time_hours=avg_lead,
                sample_count=len(aligned_local),
                metrics=metrics,
                details={
                    "method": "db_exact_valid_time_match",
                    "reference_data_category": ref_category,
                    "lead_time_breakdown": breakdown,
                },
            )
            return {
                "location_id": location.id,
                "variable": variable,
                "unit": unit,
                "source_provider": "local-archived-forecasts",
                "model_name": "open-meteo-best-match",
                "reference_data_category": ref_category,
                "lead_time_hours": avg_lead,
                "sample_count": len(aligned_local),
                "pending_future_count": pending_future,
                "unavailable_count": unavailable,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "bias": metrics["bias"],
                "mape": metrics["mape"],
                "mape_note": metrics["mape_note"],
                "lead_time_breakdown": breakdown,
                "explanation": (
                    f"Matched {len(aligned_local)} archived forecast timestamps against stored '{ref_category}' "
                    f"records (cutoff {cutoff.isoformat()}). Mean bias is {metrics['bias']:+.3f} {unit}."
                ),
                "limitations": "Verification covers only timestamps present in both local forecast archive and reference records.",
                "aligned_series": aligned_local,
            }

        # Fallback to Open-Meteo Previous Runs API
        remote_res = self._run_previous_runs_for_lead(
            db=db,
            location=location,
            variable=variable,
            past_days=past_days,
            lead_day=lead_day,
            cutoff_utc=cutoff,
        )
        if remote_res["status"] != "verified":
            raise InsufficientDataError(
                remote_res.get("reason")
                or f"No matched forecast/reference pairs available for '{variable}' at lead day {lead_day}."
            )

        metrics = remote_res["metrics"]
        aligned_remote = remote_res["aligned"]
        breakdown = self._compute_lead_time_breakdown(aligned_remote)
        self._persist_verification_dedup(
            db=db,
            location_id=location.id,
            variable=variable,
            source_provider="open-meteo-previous-runs",
            model_name=f"open-meteo-day{lead_day}-lead",
            lead_time_hours=float(lead_day * 24),
            sample_count=len(aligned_remote),
            metrics=metrics,
            details={
                "method": "open_meteo_previous_runs",
                "reference_data_category": "day0_analysis_reference",
                "lead_time_breakdown": breakdown,
            },
        )

        return {
            "location_id": location.id,
            "variable": variable,
            "unit": unit,
            "source_provider": "open-meteo-previous-runs",
            "model_name": f"open-meteo-day{lead_day}-lead",
            "reference_data_category": "day0_analysis_reference",
            "lead_time_hours": float(lead_day * 24),
            "sample_count": len(aligned_remote),
            "pending_future_count": remote_res["pending_future_count"],
            "unavailable_count": remote_res["unavailable_count"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "bias": metrics["bias"],
            "mape": metrics["mape"],
            "mape_note": metrics["mape_note"],
            "lead_time_breakdown": breakdown,
            "explanation": (
                f"Evaluated {len(aligned_remote)} valid-time hours comparing {lead_day}-day ({lead_day * 24}h) "
                f"lead forecasts against day-0 analysis reference. MAE={metrics['mae']} {unit}, "
                f"RMSE={metrics['rmse']} {unit}, Bias={metrics['bias']:+.3f} {unit}."
            ),
            "limitations": (
                "Open-Meteo Previous Runs compares archived model forecasts against day-0 analysis reference "
                "when local surface-station observations are not yet stored."
            ),
            "aligned_series": aligned_remote,
        }

    def run_multi_lead_comparison(
        self,
        db: Session,
        location: Location,
        variable: str = "temperature_c",
        past_days: int = 7,
        cutoff_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Compare 24h, 48h, and 72h forecast leads side-by-side plus local lead-bucket breakdown."""
        _, unit = VAR_MAPPING[variable]
        cutoff = ensure_utc(cutoff_utc or utc_now())

        aligned_local, ref_category, pending_future, unavailable = self._align_local_forecasts(
            db, location, variable, cutoff
        )
        local_breakdown = self._compute_lead_time_breakdown(aligned_local) if aligned_local else {}

        lead_comparisons: dict[str, Any] = {}
        for lead_day in (1, 2, 3):
            label = f"{lead_day * 24}h"
            res = self._run_previous_runs_for_lead(
                db=db,
                location=location,
                variable=variable,
                past_days=past_days,
                lead_day=lead_day,
                cutoff_utc=cutoff,
            )
            if res["status"] == "verified":
                lead_comparisons[label] = {
                    "status": "verified",
                    "lead_time_hours": res["lead_time_hours"],
                    "sample_count": res["sample_count"],
                    "pending_future_count": res["pending_future_count"],
                    "unavailable_count": res["unavailable_count"],
                    "reference_data_category": "day0_analysis_reference",
                    **res["metrics"],
                }
            else:
                lead_comparisons[label] = {
                    "status": "insufficient_data",
                    "lead_time_hours": res["lead_time_hours"],
                    "sample_count": 0,
                    "reason": res.get("reason"),
                }

        return {
            "location_id": location.id,
            "location_name": location.name,
            "variable": variable,
            "unit": unit,
            "cutoff_utc": cutoff.isoformat(),
            "previous_runs_by_lead": lead_comparisons,
            "local_archive_verification": {
                "reference_data_category": ref_category,
                "total_aligned_samples": len(aligned_local),
                "pending_future_count": pending_future,
                "unavailable_count": unavailable,
                "lead_time_breakdown": local_breakdown,
            },
        }

    def list_verifications(self, db: Session, location_id: int | None = None) -> list[ForecastVerification]:
        """Return historical Forecast Autopsy Lab verification records."""
        query = db.query(ForecastVerification)
        if location_id is not None:
            query = query.filter(ForecastVerification.location_id == location_id)
        return query.order_by(ForecastVerification.verified_at_utc.desc()).limit(50).all()
