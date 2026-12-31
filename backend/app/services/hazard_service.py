"""Extensible Hazard Intelligence assessors with local/seasonal baselines and transparent scoring."""

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.exceptions import InsufficientDataError, ProviderUnavailableError
from app.ml.hazard_classifier import load_hazard_classifier_artifact
from app.models.intelligence import HazardAssessment
from app.models.location import Location
from app.models.weather import WeatherRecord
from app.pipeline.cleaning import normalize_open_meteo_hourly
from app.pipeline.features import engineer_time_series_features, records_to_dataframe
from app.providers.met_no import METNoProvider
from app.providers.noaa import NOAANWSProvider
from app.providers.open_meteo import OpenMeteoProvider
from app.utils.time_utils import ensure_utc, utc_now

MIN_BASELINE_HOURS = 48


def _risk_level_from_score(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.50:
        return "elevated"
    if score >= 0.25:
        return "moderate"
    return "low"


def _max_consecutive_true(mask: pd.Series) -> int:
    """Return longest contiguous run of True values in a boolean Series."""
    if mask.empty:
        return 0
    best = 0
    cur = 0
    for flag in mask.fillna(False).tolist():
        if flag:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _percentile_excess_score(
    observed: float | None,
    pcts: dict[str, float] | None,
    low_tail: bool = False,
) -> float | None:
    """Map an observed value onto [0, 1] relative to local p90/p95/p99 (or p10/p05/p01)."""
    if observed is None or not pcts:
        return None
    if low_tail:
        p10, p05, p01 = pcts.get("p10"), pcts.get("p05"), pcts.get("p01")
        if p10 is None or p05 is None or p01 is None:
            return None
        if observed >= p10:
            return 0.0
        if observed >= p05:
            span = max(p10 - p05, 1e-6)
            return round(0.35 * (p10 - observed) / span, 3)
        if observed >= p01:
            span = max(p05 - p01, 1e-6)
            return round(0.35 + 0.40 * (p05 - observed) / span, 3)
        span = max(p05 - p01, 1.0)
        return round(min(1.0, 0.75 + 0.25 * (p01 - observed) / span), 3)

    p90, p95, p99 = pcts.get("p90"), pcts.get("p95"), pcts.get("p99")
    if p90 is None or p95 is None or p99 is None:
        return None
    if observed <= p90:
        return 0.0
    if observed <= p95:
        span = max(p95 - p90, 1e-6)
        return round(0.35 * (observed - p90) / span, 3)
    if observed <= p99:
        span = max(p99 - p95, 1e-6)
        return round(0.35 + 0.40 * (observed - p95) / span, 3)
    span = max(p99 - p95, 1.0)
    return round(min(1.0, 0.75 + 0.25 * (observed - p99) / span), 3)


def compute_local_hazard_baseline_from_records(
    records: list[WeatherRecord],
    target_start_utc: datetime,
) -> dict[str, Any]:
    """
    Compute local seasonal or annual baseline percentiles strictly from historical_reanalysis
    records preceding target_start_utc (zero future leakage).
    """
    cutoff = ensure_utc(target_start_utc)
    eligible = [
        r
        for r in records
        if r.data_category == "historical_reanalysis" and ensure_utc(r.timestamp_utc) < cutoff
    ]
    if len(eligible) < MIN_BASELINE_HOURS:
        return {
            "calibration_mode": "physical_threshold_only_insufficient_history",
            "baseline_sample_count": len(eligible),
            "baseline_date_range": (
                {
                    "start_utc": ensure_utc(eligible[0].timestamp_utc).isoformat(),
                    "end_utc": ensure_utc(eligible[-1].timestamp_utc).isoformat(),
                }
                if eligible
                else None
            ),
            "percentiles": {},
            "reliability_note": (
                f"Fewer than {MIN_BASELINE_HOURS} preceding historical_reanalysis hours available; "
                "using fixed physical thresholds only."
            ),
        }

    target_month = cutoff.month
    adj_months = {((target_month - 2) % 12) + 1, target_month, (target_month % 12) + 1}
    seasonal = [r for r in eligible if ensure_utc(r.timestamp_utc).month in adj_months]

    if len(seasonal) >= MIN_BASELINE_HOURS:
        chosen = seasonal
        mode = "local_seasonal_baseline"
        note = (
            f"Using {len(chosen)} preceding historical_reanalysis hours from target/adjacent months "
            f"(>= {MIN_BASELINE_HOURS}h eligibility minimum; short archives have wider percentile uncertainty)."
        )
    else:
        chosen = eligible
        mode = "local_annual_baseline"
        note = (
            f"Seasonal subset < {MIN_BASELINE_HOURS}h; using {len(chosen)} preceding "
            "historical_reanalysis hours across available months."
        )

    chosen_sorted = sorted(chosen, key=lambda r: ensure_utc(r.timestamp_utc))
    pcts: dict[str, dict[str, float]] = {}

    for col in ("temperature_c", "precipitation_mm", "wind_speed_kmh", "wind_gusts_kmh"):
        vals = [float(getattr(r, col)) for r in chosen_sorted if getattr(r, col) is not None]
        if len(vals) >= MIN_BASELINE_HOURS:
            arr = np.asarray(vals, dtype=float)
            pcts[col] = {
                "p90": round(float(np.percentile(arr, 90)), 3),
                "p95": round(float(np.percentile(arr, 95)), 3),
                "p99": round(float(np.percentile(arr, 99)), 3),
            }

    p_vals = [float(r.pressure_hpa) for r in chosen_sorted if r.pressure_hpa is not None]
    if len(p_vals) >= MIN_BASELINE_HOURS:
        arr = np.asarray(p_vals, dtype=float)
        pcts["pressure_hpa"] = {
            "p01": round(float(np.percentile(arr, 1)), 3),
            "p05": round(float(np.percentile(arr, 5)), 3),
            "p10": round(float(np.percentile(arr, 10)), 3),
        }

    return {
        "calibration_mode": mode,
        "baseline_sample_count": len(chosen_sorted),
        "baseline_date_range": {
            "start_utc": ensure_utc(chosen_sorted[0].timestamp_utc).isoformat(),
            "end_utc": ensure_utc(chosen_sorted[-1].timestamp_utc).isoformat(),
        },
        "percentiles": pcts,
        "reliability_note": note,
    }


def compute_local_hazard_baseline(
    db: Session,
    location_id: int,
    target_start_utc: datetime,
) -> dict[str, Any]:
    """Query stored historical_reanalysis records preceding target_start_utc and compute baselines."""
    cutoff = ensure_utc(target_start_utc)
    records = (
        db.query(WeatherRecord)
        .filter(
            WeatherRecord.location_id == location_id,
            WeatherRecord.data_category == "historical_reanalysis",
            WeatherRecord.timestamp_utc < cutoff,
        )
        .order_by(WeatherRecord.timestamp_utc.asc())
        .all()
    )
    return compute_local_hazard_baseline_from_records(records, cutoff)


def _build_evidence_envelope(
    raw_metrics: dict[str, Any],
    baseline_ctx: dict[str, Any],
    physical_score: float,
    local_pct_score: float | None,
    persistence_score: float | None,
    final_score: float,
    formula_weights: dict[str, float],
    available_indicators: list[str],
    unavailable_indicators: list[str],
    data_horizon: str,
) -> dict[str, Any]:
    components = {
        "physical_threshold_score": round(physical_score, 3),
        "local_percentile_score": round(local_pct_score, 3) if local_pct_score is not None else None,
        "persistence_score": round(persistence_score, 3) if persistence_score is not None else None,
        "final_score": round(final_score, 3),
        "formula_weights": formula_weights,
    }
    return {
        **raw_metrics,
        "data_horizon": data_horizon,
        "calibration_mode": baseline_ctx.get("calibration_mode", "physical_threshold_only_insufficient_history"),
        "baseline_sample_count": baseline_ctx.get("baseline_sample_count", 0),
        "baseline_date_range": baseline_ctx.get("baseline_date_range"),
        "physical_threshold_score": components["physical_threshold_score"],
        "local_percentile_score": components["local_percentile_score"],
        "persistence_score": components["persistence_score"],
        "final_score": components["final_score"],
        "score_components": components,
        "available_indicators": available_indicators,
        "unavailable_indicators": unavailable_indicators,
    }


class BaseHazardAssessor:
    """Base interface for modular hazard assessment evaluators."""

    category: str = "base"

    def evaluate(
        self,
        df: pd.DataFrame,
        location: Location,
        baseline_ctx: dict[str, Any] | None = None,
        data_horizon: str = "unspecified",
    ) -> dict[str, Any]:
        raise NotImplementedError


class HeavyRainfallFloodAssessor(BaseHazardAssessor):
    """Assesses 1h/3h/24h/48h rainfall accumulation, wet-hour persistence, and local percentiles."""

    category = "heavy_rainfall_flood"

    def evaluate(
        self,
        df: pd.DataFrame,
        location: Location,
        baseline_ctx: dict[str, Any] | None = None,
        data_horizon: str = "unspecified",
    ) -> dict[str, Any]:
        bctx = baseline_ctx or {"calibration_mode": "physical_threshold_only_insufficient_history", "baseline_sample_count": 0, "baseline_date_range": None, "percentiles": {}}
        has_precip = "precipitation_mm" in df and df["precipitation_mm"].notna().any()
        available = ["precipitation_mm"] if has_precip else []
        unavailable = [] if has_precip else ["precipitation_mm"]

        if not has_precip:
            return {
                "category": self.category,
                "risk_level": "insufficient_data",
                "risk_score": 0.0,
                "evidence": _build_evidence_envelope(
                    {"max_hourly_precip_mm": None, "max_3h_rolling_precip_mm": None, "max_24h_rolling_precip_mm": None, "max_48h_rolling_precip_mm": None, "consecutive_wet_hours_ge_2mm": None},
                    bctx, 0.0, None, 0.0, 0.0, {}, available, unavailable, data_horizon,
                ),
                "variables_involved": ["precipitation_mm"],
                "explanation": "Insufficient precipitation data: all precipitation values are missing.",
                "limitations": "Cannot assess rainfall/flood indicators without precipitation measurements.",
            }

        precip = df["precipitation_mm"].dropna()
        max_1h = float(precip.max())
        max_3h = float(df["precip_roll_3h_sum"].dropna().max()) if "precip_roll_3h_sum" in df and df["precip_roll_3h_sum"].notna().any() else max_1h
        max_24h = float(df["precip_roll_24h_sum"].dropna().max()) if "precip_roll_24h_sum" in df and df["precip_roll_24h_sum"].notna().any() else max_3h
        roll_48h = df["precipitation_mm"].rolling(window=48, min_periods=1).sum()
        max_48h = float(roll_48h.dropna().max()) if roll_48h.notna().any() else max_24h
        total_precip = float(precip.sum())
        wet_streak = _max_consecutive_true(df["precipitation_mm"] >= 2.0)

        physical = min(1.0, max(max_1h / 45.0, max_3h / 75.0, max_24h / 120.0, max_48h / 180.0))
        persistence = min(1.0, wet_streak / 12.0)
        rain_pcts = (bctx.get("percentiles") or {}).get("precipitation_mm")
        local_pct = _percentile_excess_score(max_1h, rain_pcts)

        if local_pct is not None:
            weights = {"physical": 0.55, "local_percentile": 0.25, "persistence": 0.20}
            score = round(min(1.0, 0.55 * physical + 0.25 * local_pct + 0.20 * persistence), 3)
        else:
            weights = {"physical": 0.80, "persistence": 0.20}
            score = round(min(1.0, 0.80 * physical + 0.20 * persistence), 3)

        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": _build_evidence_envelope(
                {
                    "max_hourly_precip_mm": round(max_1h, 2),
                    "max_3h_rolling_precip_mm": round(max_3h, 2),
                    "max_24h_rolling_precip_mm": round(max_24h, 2),
                    "max_48h_rolling_precip_mm": round(max_48h, 2),
                    "window_total_precip_mm": round(total_precip, 2),
                    "consecutive_wet_hours_ge_2mm": wet_streak,
                    "local_rain_p95_mm": rain_pcts.get("p95") if rain_pcts else None,
                    "local_rain_p99_mm": rain_pcts.get("p99") if rain_pcts else None,
                },
                bctx, physical, local_pct, persistence, score, weights,
                ["precipitation_mm", "precip_roll_3h_sum", "precip_roll_24h_sum", "precip_roll_48h_sum"],
                [], data_horizon,
            ),
            "variables_involved": ["precipitation_mm", "precip_roll_3h_sum", "precip_roll_24h_sum"],
            "explanation": (
                f"Peak rainfall: {max_1h:.1f} mm/1h, {max_24h:.1f} mm/24h, {max_48h:.1f} mm/48h "
                f"(wet streak {wet_streak}h >= 2 mm/h), yielding a {level} rainfall hazard indicator "
                f"({bctx.get('calibration_mode')})."
            ),
            "limitations": (
                "Atmospheric rainfall metrics alone do not include local river-basin hydrology, "
                "soil saturation, or drainage infrastructure; this does not predict actual flooding."
            ),
        }


class CycloneStormAssessor(BaseHazardAssessor):
    """Assesses pressure deepening, wind, gusts, convective rainfall co-occurrence, and local context."""

    category = "cyclone_storm"

    def evaluate(
        self,
        df: pd.DataFrame,
        location: Location,
        baseline_ctx: dict[str, Any] | None = None,
        data_horizon: str = "unspecified",
    ) -> dict[str, Any]:
        bctx = baseline_ctx or {"calibration_mode": "physical_threshold_only_insufficient_history", "baseline_sample_count": 0, "baseline_date_range": None, "percentiles": {}}
        available: list[str] = []
        unavailable: list[str] = []

        has_press = "pressure_hpa" in df and df["pressure_hpa"].notna().any()
        has_wind = "wind_speed_kmh" in df and df["wind_speed_kmh"].notna().any()
        has_gust = "wind_gusts_kmh" in df and df["wind_gusts_kmh"].notna().any()
        has_rain = "precipitation_mm" in df and df["precipitation_mm"].notna().any()

        for name, flag in [("pressure_hpa", has_press), ("wind_speed_kmh", has_wind), ("wind_gusts_kmh", has_gust), ("precipitation_mm", has_rain)]:
            (available if flag else unavailable).append(name)

        if not (has_press or has_wind or has_gust):
            return {
                "category": self.category,
                "risk_level": "insufficient_data",
                "risk_score": 0.0,
                "evidence": _build_evidence_envelope(
                    {"min_pressure_hpa": None, "max_3h_pressure_drop_hpa": None, "max_sustained_wind_kmh": None, "max_wind_gust_kmh": None},
                    bctx, 0.0, None, 0.0, 0.0, {}, available, unavailable, data_horizon,
                ),
                "variables_involved": ["pressure_hpa", "wind_speed_kmh", "wind_gusts_kmh"],
                "explanation": "Insufficient pressure and wind data for storm assessment.",
                "limitations": "Requires pressure or wind measurements.",
            }

        min_press = float(df["pressure_hpa"].dropna().min()) if has_press else None
        max_drop = float(df["pressure_drop_3h"].dropna().max()) if "pressure_drop_3h" in df and df["pressure_drop_3h"].notna().any() else 0.0
        max_wind = float(df["wind_speed_kmh"].dropna().max()) if has_wind else None
        max_gust = float(df["wind_gusts_kmh"].dropna().max()) if has_gust else None
        max_24h_rain = float(df["precip_roll_24h_sum"].dropna().max()) if "precip_roll_24h_sum" in df and df["precip_roll_24h_sum"].notna().any() else 0.0

        pressure_factor = max(0.0, (1005.0 - min_press) / 40.0) if min_press is not None else 0.0
        drop_factor = max(0.0, max_drop / 12.0)
        gust_factor = max(0.0, max_gust / 120.0) if max_gust is not None else 0.0
        wind_factor = max(0.0, max_wind / 90.0) if max_wind is not None else 0.0
        physical = min(1.0, 0.35 * pressure_factor + 0.25 * drop_factor + 0.25 * gust_factor + 0.15 * wind_factor)

        gust_ratio = round(max_gust / max_wind, 2) if (max_gust is not None and max_wind is not None and max_wind > 1.0) else None
        cooccurrence = min(
            1.0,
            (0.5 if (gust_ratio is not None and gust_ratio >= 1.35 and (max_wind or 0.0) >= 35.0) else 0.0)
            + 0.5 * min(1.0, max_24h_rain / 60.0),
        )

        pcts = bctx.get("percentiles") or {}
        wind_pct = _percentile_excess_score(max_wind, pcts.get("wind_speed_kmh"))
        press_pct = _percentile_excess_score(min_press, pcts.get("pressure_hpa"), low_tail=True)
        local_candidates = [v for v in (wind_pct, press_pct) if v is not None]
        local_pct = max(local_candidates) if local_candidates else None

        if local_pct is not None:
            weights = {"physical": 0.60, "local_percentile": 0.25, "cooccurrence": 0.15}
            score = round(min(1.0, 0.60 * physical + 0.25 * local_pct + 0.15 * cooccurrence), 3)
        else:
            weights = {"physical": 0.80, "cooccurrence": 0.20}
            score = round(min(1.0, 0.80 * physical + 0.20 * cooccurrence), 3)

        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": _build_evidence_envelope(
                {
                    "min_pressure_hpa": round(min_press, 2) if min_press is not None else None,
                    "max_3h_pressure_drop_hpa": round(max_drop, 2),
                    "max_sustained_wind_kmh": round(max_wind, 2) if max_wind is not None else None,
                    "max_wind_gust_kmh": round(max_gust, 2) if max_gust is not None else None,
                    "gust_to_sustained_ratio": gust_ratio,
                    "cooccurring_24h_rain_mm": round(max_24h_rain, 2),
                },
                bctx, physical, local_pct, cooccurrence, score, weights,
                available, unavailable, data_horizon,
            ),
            "variables_involved": available,
            "explanation": (
                f"Min pressure {f'{min_press:.1f} hPa' if min_press is not None else 'N/A'}, "
                f"3h drop {max_drop:.1f} hPa, gusts {f'{max_gust:.1f} km/h' if max_gust is not None else 'N/A'}."
            ),
            "limitations": (
                "Single-point atmospheric indicators cannot confirm tropical cyclone formation, "
                "eyewall structure, or cyclone landfall."
            ),
        }


class HeatwaveExtremeTempAssessor(BaseHazardAssessor):
    """Assesses peak, apparent, nighttime minimum temperature, hot persistence, and local seasonal percentiles."""

    category = "heatwave_extreme_temp"

    def evaluate(
        self,
        df: pd.DataFrame,
        location: Location,
        baseline_ctx: dict[str, Any] | None = None,
        data_horizon: str = "unspecified",
    ) -> dict[str, Any]:
        bctx = baseline_ctx or {"calibration_mode": "physical_threshold_only_insufficient_history", "baseline_sample_count": 0, "baseline_date_range": None, "percentiles": {}}
        has_temp = "temperature_c" in df and df["temperature_c"].notna().any()
        has_app = "apparent_temperature_c" in df and df["apparent_temperature_c"].notna().any()
        available = [k for k, ok in [("temperature_c", has_temp), ("apparent_temperature_c", has_app)] if ok]
        unavailable = [k for k, ok in [("temperature_c", has_temp), ("apparent_temperature_c", has_app)] if not ok]

        if not has_temp:
            return {
                "category": self.category,
                "risk_level": "insufficient_data",
                "risk_score": 0.0,
                "evidence": _build_evidence_envelope(
                    {"max_temperature_c": None, "min_temperature_c": None, "max_apparent_temperature_c": None, "tropical_night_detected": None, "consecutive_hot_hours_ge_32c": None},
                    bctx, 0.0, None, 0.0, 0.0, {}, available, unavailable, data_horizon,
                ),
                "variables_involved": ["temperature_c"],
                "explanation": "Insufficient temperature data: all temperature values are missing.",
                "limitations": "Cannot assess heatwave indicators without temperature measurements.",
            }

        temps = df["temperature_c"].dropna()
        max_temp = float(temps.max())
        min_temp = float(temps.min())
        max_app = float(df["apparent_temperature_c"].dropna().max()) if has_app else None

        tropical_night = min_temp >= 20.0
        hot_hours_35 = int((df["temperature_c"] >= 35.0).sum())
        hot_streak_32 = _max_consecutive_true(df["temperature_c"] >= 32.0)

        temp_part = max(0.0, (max_temp - 28.0) / 18.0)
        app_part = max(0.0, ((max_app if max_app is not None else max_temp) - 30.0) / 18.0)
        night_part = max(0.0, (min_temp - 18.0) / 10.0)
        physical = min(1.0, 0.55 * temp_part + 0.25 * app_part + 0.20 * night_part)
        persistence = min(1.0, hot_streak_32 / 12.0)

        temp_pcts = (bctx.get("percentiles") or {}).get("temperature_c")
        local_pct = _percentile_excess_score(max_temp, temp_pcts)

        if local_pct is not None:
            weights = {"physical": 0.40, "local_percentile": 0.40, "persistence": 0.20}
            score = round(min(1.0, 0.40 * physical + 0.40 * local_pct + 0.20 * persistence), 3)
        else:
            weights = {"physical": 0.75, "persistence": 0.25}
            score = round(min(1.0, 0.75 * physical + 0.25 * persistence), 3)

        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": _build_evidence_envelope(
                {
                    "max_temperature_c": round(max_temp, 2),
                    "min_temperature_c": round(min_temp, 2),
                    "max_apparent_temperature_c": round(max_app, 2) if max_app is not None else None,
                    "tropical_night_detected": tropical_night,
                    "hours_above_35c": hot_hours_35,
                    "consecutive_hot_hours_ge_32c": hot_streak_32,
                    "local_temp_p90_c": temp_pcts.get("p90") if temp_pcts else None,
                    "local_temp_p95_c": temp_pcts.get("p95") if temp_pcts else None,
                },
                bctx, physical, local_pct, persistence, score, weights,
                available, unavailable, data_horizon,
            ),
            "variables_involved": available,
            "explanation": (
                f"Peak {max_temp:.1f}°C (min {min_temp:.1f}°C, "
                f"{'tropical night' if tropical_night else 'no tropical night'}), "
                f"{hot_streak_32}h consecutive >= 32°C ({bctx.get('calibration_mode')})."
            ),
            "limitations": (
                "Heat impact depends on local acclimatization and urban heat island effects; "
                "this is an analytical indicator, not a public health advisory."
            ),
        }


class SevereWindAssessor(BaseHazardAssessor):
    """Assesses sustained wind, gusts, gust ratio, persistence, and local p95/p99 wind context."""

    category = "severe_wind"

    def evaluate(
        self,
        df: pd.DataFrame,
        location: Location,
        baseline_ctx: dict[str, Any] | None = None,
        data_horizon: str = "unspecified",
    ) -> dict[str, Any]:
        bctx = baseline_ctx or {"calibration_mode": "physical_threshold_only_insufficient_history", "baseline_sample_count": 0, "baseline_date_range": None, "percentiles": {}}
        has_wind = "wind_speed_kmh" in df and df["wind_speed_kmh"].notna().any()
        has_gust = "wind_gusts_kmh" in df and df["wind_gusts_kmh"].notna().any()
        available = [k for k, ok in [("wind_speed_kmh", has_wind), ("wind_gusts_kmh", has_gust)] if ok]
        unavailable = [k for k, ok in [("wind_speed_kmh", has_wind), ("wind_gusts_kmh", has_gust)] if not ok]

        if not has_wind and not has_gust:
            return {
                "category": self.category,
                "risk_level": "insufficient_data",
                "risk_score": 0.0,
                "evidence": _build_evidence_envelope(
                    {"max_sustained_wind_kmh": None, "max_wind_gust_kmh": None, "gust_ratio": None, "hours_above_45kmh": None, "consecutive_strong_wind_hours": None},
                    bctx, 0.0, None, 0.0, 0.0, {}, available, unavailable, data_horizon,
                ),
                "variables_involved": ["wind_speed_kmh", "wind_gusts_kmh"],
                "explanation": "Insufficient wind data: sustained wind and gust values are missing.",
                "limitations": "Cannot assess wind hazard without wind measurements.",
            }

        max_wind = float(df["wind_speed_kmh"].dropna().max()) if has_wind else None
        max_gust = float(df["wind_gusts_kmh"].dropna().max()) if has_gust else None
        gust_ratio = round(max_gust / max_wind, 2) if (max_gust is not None and max_wind is not None and max_wind > 1.0) else None

        strong_hours = int((df["wind_speed_kmh"] >= 45.0).sum()) if has_wind else 0
        wind_streak = _max_consecutive_true(df["wind_speed_kmh"] >= 45.0) if has_wind else 0

        physical = min(1.0, max((max_wind or 0.0) / 90.0, (max_gust or 0.0) / 120.0))
        persistence = min(1.0, wind_streak / 8.0)

        wind_pcts = (bctx.get("percentiles") or {}).get("wind_speed_kmh")
        local_pct = _percentile_excess_score(max_wind, wind_pcts)

        if local_pct is not None:
            weights = {"physical": 0.55, "local_percentile": 0.25, "persistence": 0.20}
            score = round(min(1.0, 0.55 * physical + 0.25 * local_pct + 0.20 * persistence), 3)
        else:
            weights = {"physical": 0.80, "persistence": 0.20}
            score = round(min(1.0, 0.80 * physical + 0.20 * persistence), 3)

        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": _build_evidence_envelope(
                {
                    "max_sustained_wind_kmh": round(max_wind, 2) if max_wind is not None else None,
                    "max_wind_gust_kmh": round(max_gust, 2) if max_gust is not None else None,
                    "gust_ratio": gust_ratio,
                    "hours_above_45kmh": strong_hours,
                    "consecutive_strong_wind_hours": wind_streak,
                    "local_wind_p95_kmh": wind_pcts.get("p95") if wind_pcts else None,
                    "local_wind_p99_kmh": wind_pcts.get("p99") if wind_pcts else None,
                },
                bctx, physical, local_pct, persistence, score, weights,
                available, unavailable, data_horizon,
            ),
            "variables_involved": available,
            "explanation": (
                f"Peak sustained winds {f'{max_wind:.1f} km/h' if max_wind is not None else 'N/A'} "
                f"and gusts {f'{max_gust:.1f} km/h' if max_gust is not None else 'N/A'} "
                f"({strong_hours}h >= 45 km/h, max streak {wind_streak}h)."
            ),
            "limitations": (
                "Gridded 10m wind speeds do not capture localized terrain channeling or microbursts."
            ),
        }


class HazardService:
    """Runs all hazard assessors with local/seasonal baselines, separates observed vs forecast, and supports backtesting."""

    def __init__(
        self,
        open_meteo: OpenMeteoProvider | None = None,
        noaa_nws: NOAANWSProvider | None = None,
    ) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()
        self.noaa_nws = noaa_nws or NOAANWSProvider()
        self.assessors: list[BaseHazardAssessor] = [
            HeavyRainfallFloodAssessor(),
            CycloneStormAssessor(),
            HeatwaveExtremeTempAssessor(),
            SevereWindAssessor(),
        ]

    def evaluate_dataframe(
        self,
        df: pd.DataFrame,
        location: Location,
        period_start: datetime | None = None,
        period_end: datetime | None = None,
        baseline_ctx: dict[str, Any] | None = None,
        data_horizon: str = "unspecified",
    ) -> list[dict[str, Any]]:
        """Evaluate all 4 hazard categories on a cleaned weather DataFrame with explicit guards."""
        if df.empty or "timestamp_utc" not in df.columns or df["timestamp_utc"].dropna().empty:
            raise InsufficientDataError("Cannot evaluate hazards: DataFrame has no valid timestamped records.")

        core_cols = [c for c in ("temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa") if c in df.columns]
        if not core_cols or all(df[c].dropna().empty for c in core_cols):
            raise InsufficientDataError("Cannot evaluate hazards: all core weather variables are missing/null.")

        featured = engineer_time_series_features(df)
        p_start = period_start or featured["timestamp_utc"].iloc[0].to_pydatetime()
        p_end = period_end or featured["timestamp_utc"].iloc[-1].to_pydatetime()
        now = utc_now()

        results = []
        for assessor in self.assessors:
            item = assessor.evaluate(featured, location, baseline_ctx=baseline_ctx, data_horizon=data_horizon)
            item.update(
                {
                    "location_id": location.id,
                    "period_start_utc": p_start,
                    "period_end_utc": p_end,
                    "is_official_warning": False,
                    "assessed_at_utc": now,
                }
            )
            results.append(item)
        return results

    def _persist_assessments(self, db: Session, location: Location, assessments_data: list[dict[str, Any]]) -> list[HazardAssessment]:
        stored: list[HazardAssessment] = []
        for item in assessments_data:
            rec = HazardAssessment(
                location_id=location.id,
                category=item["category"],
                risk_level=item["risk_level"],
                risk_score=item["risk_score"],
                evidence_json=item["evidence"],
                variables_json=item["variables_involved"],
                period_start_utc=item["period_start_utc"],
                period_end_utc=item["period_end_utc"],
                explanation=item["explanation"],
                limitations=item["limitations"],
                is_official_warning=False,
                assessed_at_utc=item["assessed_at_utc"],
            )
            db.add(rec)
            stored.append(rec)
        db.commit()
        for rec in stored:
            db.refresh(rec)
        return stored

    @staticmethod
    def _serialize_stored(rec: HazardAssessment) -> dict[str, Any]:
        return {
            "id": rec.id,
            "location_id": rec.location_id,
            "category": rec.category,
            "risk_level": rec.risk_level,
            "risk_score": rec.risk_score,
            "evidence": rec.evidence_json,
            "variables_involved": rec.variables_json,
            "period_start_utc": rec.period_start_utc,
            "period_end_utc": rec.period_end_utc,
            "explanation": rec.explanation,
            "limitations": rec.limitations,
            "is_official_warning": False,
            "assessed_at_utc": rec.assessed_at_utc,
        }

    def assess_location(self, db: Session, location: Location) -> dict[str, Any]:
        """Evaluate recent observed (<= now) and forecast (> now) windows separately with local baselines."""
        try:
            payload = self.open_meteo.fetch_forecast_and_current(
                latitude=location.latitude,
                longitude=location.longitude,
                forecast_days=2,
                past_days=1,
                db=db,
            )
            rows, _ = normalize_open_meteo_hourly(payload, source_provider="open-meteo")
        except ProviderUnavailableError:
            payload = METNoProvider().fetch_forecast_as_open_meteo(
                latitude=location.latitude,
                longitude=location.longitude,
                forecast_days=2,
                db=db,
            )
            rows, _ = normalize_open_meteo_hourly(payload, source_provider="met-no")
        full_df = records_to_dataframe(rows)
        if full_df.empty:
            raise InsufficientDataError("Provider returned no records for hazard assessment.")

        now = utc_now()
        now_ts = pd.Timestamp(now)
        observed_df = full_df[full_df["timestamp_utc"] <= now_ts].reset_index(drop=True)
        forecast_df = full_df[full_df["timestamp_utc"] > now_ts].reset_index(drop=True)

        observed_out: list[dict[str, Any]] = []
        forecast_out: list[dict[str, Any]] = []
        primary_stored: list[HazardAssessment] = []

        if not observed_df.empty:
            obs_start = observed_df["timestamp_utc"].iloc[0].to_pydatetime()
            obs_baseline = compute_local_hazard_baseline(db, location.id, obs_start)
            obs_data = self.evaluate_dataframe(
                df=observed_df,
                location=location,
                baseline_ctx=obs_baseline,
                data_horizon="recent_observed",
            )
            obs_stored = self._persist_assessments(db, location, obs_data)
            observed_out = [self._serialize_stored(r) for r in obs_stored]
            primary_stored = obs_stored

        if not forecast_df.empty:
            fc_start = forecast_df["timestamp_utc"].iloc[0].to_pydatetime()
            fc_baseline = compute_local_hazard_baseline(db, location.id, fc_start)
            fc_data = self.evaluate_dataframe(
                df=forecast_df,
                location=location,
                baseline_ctx=fc_baseline,
                data_horizon="forecast_outlook",
            )
            fc_stored = self._persist_assessments(db, location, fc_data)
            forecast_out = [self._serialize_stored(r) for r in fc_stored]
            if not primary_stored:
                primary_stored = fc_stored

        official = self.noaa_nws.fetch_active_advisories(
            latitude=location.latitude,
            longitude=location.longitude,
            db=db,
        )

        ml_hazard_predictions: dict[str, Any]
        loaded_clf = load_hazard_classifier_artifact()
        if loaded_clf is not None and not observed_df.empty:
            clf_model, clf_meta = loaded_clf
            ml_hazard_predictions = {
                "available": True,
                "model_name": clf_meta.get("model_name"),
                "model_version": clf_meta.get("model_version"),
                "label_source": clf_meta.get("label_source"),
                "supervision_disclaimer": clf_meta.get("supervision_disclaimer"),
                "predictions": clf_model.predict_frame(observed_df),
            }
        else:
            ml_hazard_predictions = {
                "available": False,
                "reason": "Member 3 hazard classifier artifact unavailable or no observed records.",
            }

        return {
            "location_id": location.id,
            "location_name": location.name,
            "assessed_at_utc": utc_now(),
            "analytical_assessments": [self._serialize_stored(rec) for rec in primary_stored],
            "observed_assessments": observed_out,
            "forecast_assessments": forecast_out,
            "window_separation": {
                "observed_window_hours": len(observed_df),
                "forecast_window_hours": len(forecast_df),
                "cutoff_utc": now.isoformat(),
                "note": "Observed/recent hours (<= now) and forecast outlook hours (> now) are evaluated independently.",
            },
            "official_advisories": official,
            "ml_hazard_predictions": ml_hazard_predictions,
            "distinction_notice": (
                "ClimaQuest AI analytical hazard assessments are evidence-based research estimates "
                "and must NOT be treated as official government meteorological warnings."
            ),
        }

    def backtest_historical_window(
        self,
        db: Session,
        location: Location,
        window_hours: int = 72,
        max_windows: int = 12,
    ) -> dict[str, Any]:
        """
        Replay chronological historical_reanalysis windows using only preceding records
        for each window's baseline (zero future leakage).
        """
        records = (
            db.query(WeatherRecord)
            .filter(
                WeatherRecord.location_id == location.id,
                WeatherRecord.data_category == "historical_reanalysis",
            )
            .order_by(WeatherRecord.timestamp_utc.asc())
            .all()
        )
        if len(records) < MIN_BASELINE_HOURS + window_hours:
            raise InsufficientDataError(
                f"Need at least {MIN_BASELINE_HOURS + window_hours} historical_reanalysis hours for backtesting "
                f"(found {len(records)})."
            )

        rows_dicts = [
            {
                "timestamp_utc": ensure_utc(r.timestamp_utc),
                "temperature_c": r.temperature_c,
                "apparent_temperature_c": r.apparent_temperature_c,
                "humidity_pct": r.humidity_pct,
                "precipitation_mm": r.precipitation_mm,
                "wind_speed_kmh": r.wind_speed_kmh,
                "wind_gusts_kmh": r.wind_gusts_kmh,
                "pressure_hpa": r.pressure_hpa,
            }
            for r in records
        ]
        full_df = records_to_dataframe(rows_dicts)

        windows_out: list[dict[str, Any]] = []
        start_idx = MIN_BASELINE_HOURS
        step = max(window_hours, (len(full_df) - start_idx) // max_windows)

        idx = start_idx
        while idx + window_hours <= len(full_df) and len(windows_out) < max_windows:
            win_df = full_df.iloc[idx : idx + window_hours].reset_index(drop=True)
            win_start = win_df["timestamp_utc"].iloc[0].to_pydatetime()
            baseline_ctx = compute_local_hazard_baseline_from_records(records, win_start)
            evaluated = self.evaluate_dataframe(
                df=win_df,
                location=location,
                baseline_ctx=baseline_ctx,
                data_horizon="historical_backtest",
            )
            windows_out.append(
                {
                    "window_start_utc": win_start.isoformat(),
                    "window_end_utc": win_df["timestamp_utc"].iloc[-1].to_pydatetime().isoformat(),
                    "calibration_mode": baseline_ctx["calibration_mode"],
                    "baseline_sample_count": baseline_ctx["baseline_sample_count"],
                    "baseline_date_range": baseline_ctx["baseline_date_range"],
                    "scores": {
                        item["category"]: {
                            "risk_level": item["risk_level"],
                            "risk_score": item["risk_score"],
                        }
                        for item in evaluated
                    },
                }
            )
            idx += step

        return {
            "location_id": location.id,
            "location_name": location.name,
            "total_historical_hours": len(full_df),
            "window_hours": window_hours,
            "windows_evaluated": len(windows_out),
            "windows": windows_out,
            "scientific_disclaimer": (
                "Historical backtesting replays relative analytical hazard scores across historical reanalysis "
                "windows using strictly preceding baselines; it does not measure disaster-prediction accuracy "
                "because labeled real-world disaster ground truth is not present."
            ),
        }
