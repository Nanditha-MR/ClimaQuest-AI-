"""Forecast uncertainty and model disagreement analysis (strictly non-fabricated)."""

from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.models.location import Location
from app.models.weather import ForecastRun
from app.utils.time_utils import ensure_utc, utc_now


SUPPORTED_VARS = ("temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa")


class UncertaintyService:
    """Computes genuine spread and agreement across multiple real forecast runs/models."""

    def analyze_location_uncertainty(
        self,
        db: Session,
        location: Location,
        variable: str = "temperature_c",
    ) -> dict[str, Any]:
        """Compute forecast spread across distinct (source_provider, model_name, issue_time_utc) runs."""
        runs = (
            db.query(ForecastRun)
            .filter(ForecastRun.location_id == location.id)
            .order_by(ForecastRun.valid_time_utc.asc())
            .all()
        )
        distinct_sources = {
            (r.source_provider, r.model_name, ensure_utc(r.issue_time_utc).isoformat())
            for r in runs
        }

        if len(distinct_sources) < 2:
            return {
                "location_id": location.id,
                "variable": variable,
                "analyzed_at_utc": utc_now().isoformat(),
                "distinct_forecast_runs": len(distinct_sources),
                "model_disagreement_available": False,
                "agreement_level": "insufficient_data",
                "reason": (
                    "At least 2 distinct forecast runs or model sources sharing valid times are required "
                    "to compute model disagreement and spread. Only deterministic single-run data is currently stored."
                ),
                "spread_series": [],
                "summary": None,
                "separation_note": (
                    "Forecast uncertainty is tracked independently from anomaly confidence and hazard risk scores."
                ),
            }

        by_valid_time: dict[str, list[float]] = {}
        for r in runs:
            val = getattr(r, variable, None)
            if val is None:
                continue
            v_key = ensure_utc(r.valid_time_utc).isoformat()
            by_valid_time.setdefault(v_key, []).append(float(val))

        spread_series: list[dict[str, Any]] = []
        stds: list[float] = []
        ranges: list[float] = []
        for v_key in sorted(by_valid_time.keys()):
            vals = by_valid_time[v_key]
            if len(vals) < 2:
                continue
            arr = np.asarray(vals, dtype=float)
            std_v = float(np.std(arr, ddof=0))
            rng_v = float(np.max(arr) - np.min(arr))
            stds.append(std_v)
            ranges.append(rng_v)
            spread_series.append(
                {
                    "valid_time_utc": v_key,
                    "member_count": len(vals),
                    "mean": round(float(np.mean(arr)), 3),
                    "min": round(float(np.min(arr)), 3),
                    "max": round(float(np.max(arr)), 3),
                    "range": round(rng_v, 3),
                    "std_dev": round(std_v, 3),
                    "p10": round(float(np.percentile(arr, 10)), 3),
                    "p50": round(float(np.percentile(arr, 50)), 3),
                    "p90": round(float(np.percentile(arr, 90)), 3),
                }
            )

        if not spread_series:
            return {
                "location_id": location.id,
                "variable": variable,
                "analyzed_at_utc": utc_now().isoformat(),
                "distinct_forecast_runs": len(distinct_sources),
                "model_disagreement_available": False,
                "agreement_level": "insufficient_overlap",
                "reason": "Multiple forecast runs exist, but they do not yet share overlapping valid times.",
                "spread_series": [],
                "summary": None,
                "separation_note": (
                    "Forecast uncertainty is tracked independently from anomaly confidence and hazard risk scores."
                ),
            }

        mean_std = float(np.mean(stds))
        if variable == "temperature_c":
            agreement = "high" if mean_std < 1.0 else ("moderate" if mean_std < 2.5 else "low")
        elif variable == "precipitation_mm":
            agreement = "high" if mean_std < 2.0 else ("moderate" if mean_std < 6.0 else "low")
        else:
            agreement = "high" if mean_std < 4.0 else ("moderate" if mean_std < 10.0 else "low")

        return {
            "location_id": location.id,
            "variable": variable,
            "analyzed_at_utc": utc_now().isoformat(),
            "distinct_forecast_runs": len(distinct_sources),
            "model_disagreement_available": True,
            "agreement_level": agreement,
            "reason": None,
            "summary": {
                "overlapping_valid_hours": len(spread_series),
                "mean_std_dev": round(mean_std, 3),
                "max_range": round(float(np.max(ranges)), 3),
            },
            "spread_series": spread_series,
            "separation_note": (
                "Forecast uncertainty is tracked independently from anomaly confidence and hazard risk scores."
            ),
        }
