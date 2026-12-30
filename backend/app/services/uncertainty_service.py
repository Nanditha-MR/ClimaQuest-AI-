"""Forecast uncertainty, independent multi-model disagreement, and run-revision spread."""

from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.models.intelligence import ForecastVerification
from app.models.location import Location
from app.models.weather import ForecastRun
from app.utils.time_utils import ensure_utc, utc_now

SUPPORTED_VARS = ("temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa")
MIN_RECOMMENDED_INDEPENDENT_MODELS = 2


class UncertaintyService:
    """Distinguishes independent multi-model disagreement from same-model run-to-run revision spread."""

    def analyze_location_uncertainty(
        self,
        db: Session,
        location: Location,
        variable: str = "temperature_c",
    ) -> dict[str, Any]:
        """Compute spread across stored ForecastRuns, separating models from issue-time revisions."""
        runs = (
            db.query(ForecastRun)
            .filter(ForecastRun.location_id == location.id)
            .order_by(ForecastRun.valid_time_utc.asc())
            .all()
        )
        independent_models = sorted({(r.source_provider, r.model_name) for r in runs})
        distinct_issue_runs = sorted(
            {(r.source_provider, r.model_name, ensure_utc(r.issue_time_utc).isoformat()) for r in runs}
        )

        independent_model_count = len(independent_models)
        issue_run_count = len(distinct_issue_runs)

        # Optional earlier historical verification context (non-calibrated reference only)
        earlier_verif = (
            db.query(ForecastVerification)
            .filter(
                ForecastVerification.location_id == location.id,
                ForecastVerification.variable == variable,
            )
            .order_by(ForecastVerification.verified_at_utc.desc())
            .first()
        )
        historical_error_context = (
            {
                "source_provider": earlier_verif.source_provider,
                "model_name": earlier_verif.model_name,
                "lead_time_hours": earlier_verif.lead_time_hours,
                "sample_count": earlier_verif.sample_count,
                "historical_mae": earlier_verif.mae,
                "historical_rmse": earlier_verif.rmse,
                "note": "Reference historical error only; empirical spread below is not a calibrated probability interval.",
            }
            if earlier_verif is not None
            else None
        )

        if issue_run_count < 2:
            return {
                "location_id": location.id,
                "variable": variable,
                "analyzed_at_utc": utc_now().isoformat(),
                "independent_model_count": independent_model_count,
                "distinct_forecast_runs": issue_run_count,
                "distinct_issue_runs": issue_run_count,
                "model_disagreement_available": False,
                "run_revision_spread_available": False,
                "uncertainty_type": "insufficient_data",
                "uncertainty_basis": "Fewer than 2 forecast runs stored.",
                "minimum_recommended_members": MIN_RECOMMENDED_INDEPENDENT_MODELS,
                "agreement_level": "insufficient_data",
                "reason": (
                    "At least 2 distinct forecast runs or independent models sharing valid times are required "
                    "to compute spread. Only deterministic single-run data is currently stored."
                ),
                "spread_series": [],
                "summary": None,
                "historical_error_context": historical_error_context,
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

        is_multi_model = independent_model_count >= MIN_RECOMMENDED_INDEPENDENT_MODELS

        if not spread_series:
            return {
                "location_id": location.id,
                "variable": variable,
                "analyzed_at_utc": utc_now().isoformat(),
                "independent_model_count": independent_model_count,
                "distinct_forecast_runs": issue_run_count,
                "distinct_issue_runs": issue_run_count,
                "model_disagreement_available": False,
                "run_revision_spread_available": False,
                "uncertainty_type": "insufficient_overlap",
                "uncertainty_basis": "Stored forecast runs do not share overlapping valid_time_utc timestamps.",
                "minimum_recommended_members": MIN_RECOMMENDED_INDEPENDENT_MODELS,
                "agreement_level": "insufficient_overlap",
                "reason": "Multiple forecast runs exist, but they do not yet share overlapping valid times.",
                "spread_series": [],
                "summary": None,
                "historical_error_context": historical_error_context,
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

        if is_multi_model:
            u_type = "independent_multi_model_disagreement"
            u_basis = (
                f"Computed across {independent_model_count} independent forecast models "
                f"({issue_run_count} total runs). Empirical spread is not a calibrated probability interval."
            )
        else:
            u_type = "run_to_run_revision_spread"
            u_basis = (
                f"Only 1 independent model ({independent_models[0][0]}/{independent_models[0][1]}) is stored; "
                f"spread reflects {issue_run_count} lagged issue-time revisions, NOT independent multi-model disagreement."
            )

        return {
            "location_id": location.id,
            "variable": variable,
            "analyzed_at_utc": utc_now().isoformat(),
            "independent_model_count": independent_model_count,
            "distinct_forecast_runs": issue_run_count,
            "distinct_issue_runs": issue_run_count,
            "model_disagreement_available": is_multi_model,
            "run_revision_spread_available": True,
            "uncertainty_type": u_type,
            "uncertainty_basis": u_basis,
            "minimum_recommended_members": MIN_RECOMMENDED_INDEPENDENT_MODELS,
            "agreement_level": agreement,
            "reason": None,
            "summary": {
                "overlapping_valid_hours": len(spread_series),
                "mean_std_dev": round(mean_std, 3),
                "max_range": round(float(np.max(ranges)), 3),
            },
            "spread_series": spread_series,
            "historical_error_context": historical_error_context,
            "separation_note": (
                "Forecast uncertainty is tracked independently from anomaly confidence and hazard risk scores."
            ),
        }
