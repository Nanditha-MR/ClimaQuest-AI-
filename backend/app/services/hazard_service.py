"""Extensible Hazard Intelligence assessors for rainfall/flood, storms, heatwaves, and winds."""

from datetime import datetime
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.models.intelligence import HazardAssessment
from app.models.location import Location
from app.pipeline.cleaning import normalize_open_meteo_hourly
from app.pipeline.features import engineer_time_series_features, records_to_dataframe
from app.providers.noaa import NOAANWSProvider
from app.providers.open_meteo import OpenMeteoProvider
from app.utils.time_utils import utc_now


def _risk_level_from_score(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.50:
        return "elevated"
    if score >= 0.25:
        return "moderate"
    return "low"


class BaseHazardAssessor:
    """Base interface for modular hazard assessment evaluators."""

    category: str = "base"

    def evaluate(self, df: pd.DataFrame, location: Location) -> dict[str, Any]:
        raise NotImplementedError


class HeavyRainfallFloodAssessor(BaseHazardAssessor):
    """Assesses heavy rainfall accumulation and short-burst intensity indicators."""

    category = "heavy_rainfall_flood"

    def evaluate(self, df: pd.DataFrame, location: Location) -> dict[str, Any]:
        max_1h = float(df["precipitation_mm"].dropna().max()) if "precipitation_mm" in df and df["precipitation_mm"].notna().any() else 0.0
        max_24h = float(df["precip_roll_24h_sum"].dropna().max()) if "precip_roll_24h_sum" in df and df["precip_roll_24h_sum"].notna().any() else 0.0
        total_precip = float(df["precipitation_mm"].dropna().sum()) if "precipitation_mm" in df else 0.0

        score = round(min(1.0, max(max_24h / 120.0, max_1h / 45.0)), 3)
        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": {
                "max_hourly_precip_mm": round(max_1h, 2),
                "max_24h_rolling_precip_mm": round(max_24h, 2),
                "window_total_precip_mm": round(total_precip, 2),
            },
            "variables_involved": ["precipitation_mm", "precip_roll_24h_sum"],
            "explanation": (
                f"Peak 24h precipitation is {max_24h:.1f} mm (max hourly {max_1h:.1f} mm/h), "
                f"yielding a {level} rainfall hazard indicator."
            ),
            "limitations": (
                "Atmospheric rainfall metrics alone do not include local river-basin hydrology, "
                "soil saturation, or drainage infrastructure; this does not predict actual flooding."
            ),
        }


class CycloneStormAssessor(BaseHazardAssessor):
    """Assesses low-pressure deepening, wind gusts, and convective precipitation indicators."""

    category = "cyclone_storm"

    def evaluate(self, df: pd.DataFrame, location: Location) -> dict[str, Any]:
        min_press = float(df["pressure_hpa"].dropna().min()) if "pressure_hpa" in df and df["pressure_hpa"].notna().any() else 1013.0
        max_drop = float(df["pressure_drop_3h"].dropna().max()) if "pressure_drop_3h" in df and df["pressure_drop_3h"].notna().any() else 0.0
        max_gust = float(df["wind_gusts_kmh"].dropna().max()) if "wind_gusts_kmh" in df and df["wind_gusts_kmh"].notna().any() else 0.0

        pressure_factor = max(0.0, (1005.0 - min_press) / 40.0)
        drop_factor = max(0.0, max_drop / 12.0)
        gust_factor = max(0.0, max_gust / 120.0)
        score = round(min(1.0, 0.4 * pressure_factor + 0.3 * drop_factor + 0.3 * gust_factor), 3)
        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": {
                "min_pressure_hpa": round(min_press, 2),
                "max_3h_pressure_drop_hpa": round(max_drop, 2),
                "max_wind_gust_kmh": round(max_gust, 2),
            },
            "variables_involved": ["pressure_hpa", "pressure_drop_3h", "wind_gusts_kmh"],
            "explanation": (
                f"Minimum sea-level pressure {min_press:.1f} hPa with 3h drop {max_drop:.1f} hPa "
                f"and gusts up to {max_gust:.1f} km/h."
            ),
            "limitations": (
                "Single-point atmospheric indicators cannot confirm tropical cyclone formation, "
                "eyewall structure, or cyclone landfall."
            ),
        }


class HeatwaveExtremeTempAssessor(BaseHazardAssessor):
    """Assesses sustained extreme heat or apparent temperature persistence."""

    category = "heatwave_extreme_temp"

    def evaluate(self, df: pd.DataFrame, location: Location) -> dict[str, Any]:
        max_temp = float(df["temperature_c"].dropna().max()) if "temperature_c" in df and df["temperature_c"].notna().any() else 0.0
        max_app = float(df["apparent_temperature_c"].dropna().max()) if "apparent_temperature_c" in df and df["apparent_temperature_c"].notna().any() else max_temp
        hot_hours = int((df["temperature_c"] >= 35.0).sum()) if "temperature_c" in df else 0

        score = round(min(1.0, max((max_temp - 28.0) / 18.0, hot_hours / 24.0)), 3)
        score = max(0.0, score)
        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": {
                "max_temperature_c": round(max_temp, 2),
                "max_apparent_temperature_c": round(max_app, 2),
                "hours_above_35c": hot_hours,
            },
            "variables_involved": ["temperature_c", "apparent_temperature_c"],
            "explanation": (
                f"Peak temperature {max_temp:.1f}°C (feels like {max_app:.1f}°C) with "
                f"{hot_hours} hours at or above 35°C."
            ),
            "limitations": (
                "Heat impact depends on local acclimatization, nighttime cooling, and urban heat island effects; "
                "this is an analytical indicator, not a public health advisory."
            ),
        }


class SevereWindAssessor(BaseHazardAssessor):
    """Assesses sustained strong winds and damaging gust potential."""

    category = "severe_wind"

    def evaluate(self, df: pd.DataFrame, location: Location) -> dict[str, Any]:
        max_wind = float(df["wind_speed_kmh"].dropna().max()) if "wind_speed_kmh" in df and df["wind_speed_kmh"].notna().any() else 0.0
        max_gust = float(df["wind_gusts_kmh"].dropna().max()) if "wind_gusts_kmh" in df and df["wind_gusts_kmh"].notna().any() else max_wind
        strong_hours = int((df["wind_speed_kmh"] >= 45.0).sum()) if "wind_speed_kmh" in df else 0

        score = round(min(1.0, max(max_wind / 90.0, max_gust / 120.0)), 3)
        level = _risk_level_from_score(score)
        return {
            "category": self.category,
            "risk_level": level,
            "risk_score": score,
            "evidence": {
                "max_sustained_wind_kmh": round(max_wind, 2),
                "max_wind_gust_kmh": round(max_gust, 2),
                "hours_above_45kmh": strong_hours,
            },
            "variables_involved": ["wind_speed_kmh", "wind_gusts_kmh"],
            "explanation": (
                f"Peak sustained winds {max_wind:.1f} km/h and gusts up to {max_gust:.1f} km/h "
                f"({strong_hours} hours ≥ 45 km/h)."
            ),
            "limitations": (
                "Gridded 10m wind speeds do not capture localized terrain channeling or microbursts."
            ),
        }


class HazardService:
    """Runs all hazard assessors, stores assessments, and fetches official advisories separately."""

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
    ) -> list[dict[str, Any]]:
        """Evaluate all 4 hazard categories on a cleaned weather DataFrame."""
        featured = engineer_time_series_features(df)
        p_start = period_start or featured["timestamp_utc"].iloc[0].to_pydatetime()
        p_end = period_end or featured["timestamp_utc"].iloc[-1].to_pydatetime()
        now = utc_now()

        results = []
        for assessor in self.assessors:
            item = assessor.evaluate(featured, location)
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

    def assess_location(self, db: Session, location: Location) -> dict[str, Any]:
        """Fetch recent + 48h outlook data, compute hazard assessments, and check official advisories."""
        payload = self.open_meteo.fetch_forecast_and_current(
            latitude=location.latitude,
            longitude=location.longitude,
            forecast_days=2,
            past_days=1,
            db=db,
        )
        rows, _ = normalize_open_meteo_hourly(payload, source_provider="open-meteo")
        df = records_to_dataframe(rows)
        assessments_data = self.evaluate_dataframe(df=df, location=location)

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

        official = self.noaa_nws.fetch_active_advisories(
            latitude=location.latitude,
            longitude=location.longitude,
            db=db,
        )

        return {
            "location_id": location.id,
            "location_name": location.name,
            "assessed_at_utc": utc_now(),
            "analytical_assessments": [
                {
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
                for rec in stored
            ],
            "official_advisories": official,
            "distinction_notice": (
                "ClimaQuest AI analytical hazard assessments are evidence-based research estimates "
                "and must NOT be treated as official government meteorological warnings."
            ),
        }
