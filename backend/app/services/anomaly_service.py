"""AI/ML and statistical anomaly detection service with transparent evidence and Storm DNA linking."""

from datetime import date, timedelta
from typing import Any
import uuid

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from app.core.exceptions import InsufficientDataError
from app.models.intelligence import AnomalyEvent, StormDNAProfile
from app.models.location import Location
from app.pipeline.cleaning import normalize_open_meteo_hourly
from app.pipeline.features import (
    compute_variable_stats,
    engineer_time_series_features,
    records_to_dataframe,
)
from app.providers.open_meteo import OpenMeteoProvider
from app.utils.time_utils import utc_now


class AnomalyService:
    """Detects unusual weather relative to local historical baselines using stats + Isolation Forest."""

    def __init__(self, open_meteo: OpenMeteoProvider | None = None) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()

    def _fetch_baseline_and_recent(
        self,
        db: Session,
        location: Location,
        baseline_days: int = 30,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch historical baseline window and recent/current 72h window."""
        today = utc_now().date()
        baseline_end = today - timedelta(days=3)
        baseline_start = baseline_end - timedelta(days=baseline_days)

        hist_payload = self.open_meteo.fetch_historical(
            latitude=location.latitude,
            longitude=location.longitude,
            start_date=baseline_start,
            end_date=baseline_end,
            db=db,
        )
        hist_rows, _ = normalize_open_meteo_hourly(hist_payload, source_provider="open-meteo-archive")

        recent_payload = self.open_meteo.fetch_forecast_and_current(
            latitude=location.latitude,
            longitude=location.longitude,
            forecast_days=2,
            past_days=3,
            db=db,
        )
        recent_rows, _ = normalize_open_meteo_hourly(recent_payload, source_provider="open-meteo")

        return records_to_dataframe(hist_rows), records_to_dataframe(recent_rows)

    def detect_anomalies(
        self,
        db: Session,
        location: Location,
        baseline_days: int = 30,
    ) -> list[AnomalyEvent]:
        """Run baseline z-score, percentile, rate-of-change, persistence, and Isolation Forest checks."""
        hist_df, recent_df = self._fetch_baseline_and_recent(db, location, baseline_days=baseline_days)
        return self.evaluate_dataframes(db, location, hist_df, recent_df)

    def evaluate_dataframes(
        self,
        db: Session,
        location: Location,
        hist_df: pd.DataFrame,
        recent_df: pd.DataFrame,
    ) -> list[AnomalyEvent]:
        """Evaluate cleaned baseline and target DataFrames; separated for clean unit testing."""
        if recent_df.empty:
            raise InsufficientDataError("No recent weather records available for anomaly detection.")

        featured = engineer_time_series_features(recent_df)
        baseline_stats = {
            var: compute_variable_stats(hist_df[var])
            for var in ["temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"]
            if var in hist_df.columns and not hist_df.empty
        }

        detected_specs: list[dict[str, Any]] = []

        # 1. Thermal percentile & z-score + persistence check
        if "temperature_c" in featured.columns and featured["temperature_c"].notna().any():
            temp_base = baseline_stats.get("temperature_c", {})
            p95 = temp_base.get("p95")
            mean_t = temp_base.get("mean")
            std_t = temp_base.get("std") or 1.0
            max_temp = float(featured["temperature_c"].dropna().max())
            if p95 is not None and max_temp > p95 and mean_t is not None:
                z_val = (max_temp - mean_t) / max(std_t, 0.5)
                if z_val >= 1.8:
                    hot_rows = featured[featured["temperature_c"] > p95]
                    detected_specs.append(
                        {
                            "anomaly_type": "thermal_excess_anomaly",
                            "start_time": hot_rows["timestamp_utc"].iloc[0].to_pydatetime(),
                            "end_time": hot_rows["timestamp_utc"].iloc[-1].to_pydatetime(),
                            "intensity": round(min(1.0, z_val / 4.0), 3),
                            "deviation": round(max_temp - mean_t, 2),
                            "variables": ["temperature_c"],
                            "context": {
                                "baseline_mean_c": mean_t,
                                "baseline_p95_c": p95,
                                "observed_peak_c": round(max_temp, 2),
                                "z_score": round(z_val, 2),
                                "persistent_hours": int(len(hot_rows)),
                            },
                            "method": "historical_percentile_zscore_persistence",
                            "confidence": round(min(0.95, 0.65 + 0.05 * len(hot_rows)), 2),
                            "explanation": (
                                f"Peak temperature ({max_temp:.1f}°C) exceeded the local 95th percentile "
                                f"({p95:.1f}°C) for {len(hot_rows)} hours (z={z_val:.2f})."
                            ),
                        }
                    )

        # 2. Heavy rainfall surge & 24h rolling accumulation check
        if "precip_roll_24h_sum" in featured.columns and featured["precip_roll_24h_sum"].notna().any():
            max_24h_rain = float(featured["precip_roll_24h_sum"].dropna().max())
            max_1h_rain = float(featured["precipitation_mm"].dropna().max()) if "precipitation_mm" in featured else 0.0
            p95_rain = (baseline_stats.get("precipitation_mm") or {}).get("p95") or 2.0
            if max_24h_rain >= 30.0 or max_1h_rain >= max(15.0, p95_rain * 3.0):
                wet_rows = featured[featured["precipitation_mm"] >= 2.0]
                start_t = wet_rows["timestamp_utc"].iloc[0].to_pydatetime() if not wet_rows.empty else featured["timestamp_utc"].iloc[0].to_pydatetime()
                end_t = wet_rows["timestamp_utc"].iloc[-1].to_pydatetime() if not wet_rows.empty else featured["timestamp_utc"].iloc[-1].to_pydatetime()
                detected_specs.append(
                    {
                        "anomaly_type": "heavy_precipitation_anomaly",
                        "start_time": start_t,
                        "end_time": end_t,
                        "intensity": round(min(1.0, max_24h_rain / 120.0), 3),
                        "deviation": round(max_24h_rain, 2),
                        "variables": ["precipitation_mm", "precip_roll_24h_sum"],
                        "context": {
                            "max_1h_mm": round(max_1h_rain, 2),
                            "max_24h_mm": round(max_24h_rain, 2),
                            "baseline_p95_1h_mm": p95_rain,
                        },
                        "method": "rolling_24h_accumulation_threshold",
                        "confidence": 0.82,
                        "explanation": (
                            f"24-hour rolling rainfall reached {max_24h_rain:.1f} mm "
                            f"(peak hourly rate {max_1h_rain:.1f} mm/h), substantially above local baseline."
                        ),
                    }
                )

        # 3. Rapid pressure drop + wind surge (storm kinematics check)
        if "pressure_drop_3h" in featured.columns and featured["pressure_drop_3h"].notna().any():
            max_drop = float(featured["pressure_drop_3h"].dropna().max())
            max_wind = float(featured["wind_speed_kmh"].dropna().max()) if "wind_speed_kmh" in featured else 0.0
            if max_drop >= 4.0 or max_wind >= 50.0:
                idx_peak = featured["pressure_drop_3h"].idxmax() if max_drop >= 4.0 else featured["wind_speed_kmh"].idxmax()
                peak_ts = featured.loc[idx_peak, "timestamp_utc"].to_pydatetime()
                detected_specs.append(
                    {
                        "anomaly_type": "barometric_wind_disturbance",
                        "start_time": featured["timestamp_utc"].iloc[0].to_pydatetime(),
                        "end_time": peak_ts,
                        "intensity": round(min(1.0, max(max_drop / 12.0, max_wind / 100.0)), 3),
                        "deviation": round(max(max_drop, max_wind), 2),
                        "variables": ["pressure_hpa", "pressure_drop_3h", "wind_speed_kmh"],
                        "context": {
                            "max_3h_pressure_drop_hpa": round(max_drop, 2),
                            "max_wind_kmh": round(max_wind, 2),
                        },
                        "method": "rate_of_change_barometric_tendency",
                        "confidence": 0.78,
                        "explanation": (
                            f"Detected 3-hour barometric drop of {max_drop:.1f} hPa "
                            f"with peak winds reaching {max_wind:.1f} km/h."
                        ),
                    }
                )

        # 4. Multivariate Isolation Forest check when >= 24 complete feature rows exist
        ml_cols = [c for c in ["temperature_c", "humidity_pct", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"] if c in featured.columns]
        ml_df = featured[["timestamp_utc"] + ml_cols].dropna()
        if len(ml_df) >= 24 and len(ml_cols) >= 3:
            train_df = hist_df[ml_cols].dropna() if not hist_df.empty and all(c in hist_df.columns for c in ml_cols) else ml_df[ml_cols]
            if len(train_df) >= 24:
                scaler = StandardScaler()
                x_train = scaler.fit_transform(train_df[ml_cols].to_numpy())
                x_eval = scaler.transform(ml_df[ml_cols].to_numpy())
                iso = IsolationForest(contamination=0.05, random_state=42)
                iso.fit(x_train)
                preds = iso.predict(x_eval)
                scores = -iso.decision_function(x_eval)
                outlier_mask = preds == -1
                if int(np.sum(outlier_mask)) >= 2:
                    out_rows = ml_df[outlier_mask]
                    peak_score = float(np.max(scores[outlier_mask]))
                    norm_intensity = round(float(min(1.0, max(0.3, 0.5 + peak_score))), 3)
                    detected_specs.append(
                        {
                            "anomaly_type": "multivariate_isolation_forest_anomaly",
                            "start_time": out_rows["timestamp_utc"].iloc[0].to_pydatetime(),
                            "end_time": out_rows["timestamp_utc"].iloc[-1].to_pydatetime(),
                            "intensity": norm_intensity,
                            "deviation": round(peak_score, 3),
                            "variables": ml_cols,
                            "context": {
                                "training_samples": int(len(train_df)),
                                "flagged_hours": int(len(out_rows)),
                                "max_isolation_score": round(peak_score, 3),
                            },
                            "method": "scikit_learn_isolation_forest",
                            "confidence": 0.74,
                            "explanation": (
                                f"Isolation Forest trained on {len(train_df)} local reference hours flagged "
                                f"{len(out_rows)} multivariate outlier hours across {', '.join(ml_cols)}."
                            ),
                        }
                    )

        persisted: list[AnomalyEvent] = []
        for spec in detected_specs:
            # Prevent duplicate active anomaly/Storm DNA records for overlapping windows of the same type
            existing = (
                db.query(AnomalyEvent)
                .filter(
                    AnomalyEvent.location_id == location.id,
                    AnomalyEvent.anomaly_type == spec["anomaly_type"],
                    AnomalyEvent.status == "active",
                    AnomalyEvent.start_time_utc <= spec["end_time"],
                    AnomalyEvent.end_time_utc >= spec["start_time"],
                )
                .first()
            )
            if existing is not None:
                if spec["intensity"] > existing.intensity_score:
                    existing.intensity_score = spec["intensity"]
                    existing.deviation_value = spec["deviation"]
                if spec["end_time"] > existing.end_time_utc.replace(tzinfo=spec["end_time"].tzinfo):
                    existing.end_time_utc = spec["end_time"]
                existing.explanation = spec["explanation"]
                existing.historical_context_json = spec["context"]
                dna_existing = (
                    db.query(StormDNAProfile)
                    .filter(StormDNAProfile.anomaly_event_id == existing.id)
                    .first()
                )
                if dna_existing is not None:
                    prev_peak = dna_existing.intensity_peak
                    dna_existing.intensity_peak = max(prev_peak, spec["intensity"])
                    dna_existing.trend_status = (
                        "growing"
                        if spec["intensity"] > prev_peak
                        else ("weakening" if spec["intensity"] < prev_peak * 0.85 else "stable")
                    )
                    dna_existing.latest_time_utc = max(
                        dna_existing.latest_time_utc.replace(tzinfo=spec["end_time"].tzinfo),
                        spec["end_time"],
                    )
                    dna_existing.duration_hours = round(
                        max(
                            1.0,
                            (
                                dna_existing.latest_time_utc.replace(tzinfo=spec["start_time"].tzinfo)
                                - dna_existing.start_time_utc.replace(tzinfo=spec["start_time"].tzinfo)
                            ).total_seconds()
                            / 3600.0,
                        ),
                        2,
                    )
                    timeline = list(dna_existing.timeline_json or [])
                    timeline.append(
                        {
                            "timestamp_utc": spec["end_time"].isoformat(),
                            "stage": "updated_detection",
                            "intensity": spec["intensity"],
                            "note": spec["explanation"],
                        }
                    )
                    dna_existing.timeline_json = timeline[-50:]
                    dna_existing.summary = spec["explanation"]
                persisted.append(existing)
                continue

            uid = f"ANM-{location.id}-{uuid.uuid4().hex[:8].upper()}"
            event = AnomalyEvent(
                event_uid=uid,
                location_id=location.id,
                anomaly_type=spec["anomaly_type"],
                start_time_utc=spec["start_time"],
                end_time_utc=spec["end_time"],
                intensity_score=spec["intensity"],
                deviation_value=spec["deviation"],
                variables_json=spec["variables"],
                historical_context_json=spec["context"],
                detection_method=spec["method"],
                confidence=spec["confidence"],
                explanation=spec["explanation"],
                status="active",
            )
            db.add(event)
            db.flush()

            # Create paired Storm DNA profile
            duration_h = round(
                max(1.0, (spec["end_time"] - spec["start_time"]).total_seconds() / 3600.0), 2
            )
            dna = StormDNAProfile(
                event_uid=f"DNA-{location.id}-{uuid.uuid4().hex[:8].upper()}",
                anomaly_event_id=event.id,
                location_id=location.id,
                event_type=spec["anomaly_type"],
                region_label=f"{location.name}{', ' + location.country if location.country else ''}",
                start_time_utc=spec["start_time"],
                latest_time_utc=spec["end_time"],
                intensity_peak=spec["intensity"],
                duration_hours=duration_h,
                trend_status="growing" if spec["intensity"] >= 0.7 else "stable",
                variables_json=spec["variables"],
                historical_context_json=spec["context"],
                detection_confidence=spec["confidence"],
                timeline_json=[
                    {
                        "timestamp_utc": spec["start_time"].isoformat(),
                        "stage": "onset",
                        "intensity": round(spec["intensity"] * 0.7, 3),
                        "note": "Initial departure from baseline detected.",
                    },
                    {
                        "timestamp_utc": spec["end_time"].isoformat(),
                        "stage": "latest_peak",
                        "intensity": spec["intensity"],
                        "note": spec["explanation"],
                    },
                ],
                summary=spec["explanation"],
            )
            db.add(dna)
            persisted.append(event)

        db.commit()
        for e in persisted:
            db.refresh(e)
        return persisted

    def list_anomalies(self, db: Session, location_id: int | None = None) -> list[AnomalyEvent]:
        """List stored anomaly events."""
        q = db.query(AnomalyEvent)
        if location_id is not None:
            q = q.filter(AnomalyEvent.location_id == location_id)
        return q.order_by(AnomalyEvent.detected_at_utc.desc()).limit(100).all()

    def get_anomaly_by_uid(self, db: Session, event_uid: str) -> AnomalyEvent | None:
        """Retrieve a single anomaly event by unique event_uid."""
        return db.query(AnomalyEvent).filter(AnomalyEvent.event_uid == event_uid).first()
