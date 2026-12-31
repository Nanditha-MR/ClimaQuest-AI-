"""AI/ML and statistical anomaly detection service with transparent evidence and Storm DNA linking."""

from datetime import datetime, timedelta
from typing import Any
import uuid

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session

from app.core.exceptions import InsufficientDataError, ProviderUnavailableError
from app.ml.autoencoder import DEFAULT_ARTIFACT_DIR, load_autoencoder_artifact
from app.models.intelligence import AnomalyEvent, StormDNAProfile
from app.models.location import Location
from app.pipeline.cleaning import normalize_open_meteo_hourly
from app.pipeline.features import (
    compute_variable_stats,
    engineer_time_series_features,
    records_to_dataframe,
)
from app.providers.met_no import METNoProvider
from app.providers.nasa import NASAPowerProvider
from app.providers.open_meteo import OpenMeteoProvider
from app.utils.time_utils import parse_iso_utc, utc_now

MIN_ISOLATION_FOREST_TRAIN_ROWS = 48
MIN_ISOLATION_FOREST_EVAL_ROWS = 24
MIN_PERCENTILE_REFERENCE_ROWS = 24


class AnomalyService:
    """Detects unusual weather relative to local historical baselines using stats + Isolation Forest."""

    def __init__(
        self,
        open_meteo: OpenMeteoProvider | None = None,
        artifact_dir=DEFAULT_ARTIFACT_DIR,
        autoencoder_stem: str = "autoencoder_latest",
    ) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()
        self.artifact_dir = artifact_dir
        self.autoencoder_stem = autoencoder_stem

    @staticmethod
    def _empirical_percentile_rank(reference: pd.Series, observed: float) -> float | None:
        """Compute fraction of valid reference values <= observed; returns None if insufficient data."""
        valid = reference.dropna().to_numpy(dtype=float)
        if len(valid) < MIN_PERCENTILE_REFERENCE_ROWS:
            return None
        rank = float(np.mean(valid <= observed))
        return round(min(1.0, max(0.0, rank)), 3)

    def _fetch_baseline_and_recent(
        self,
        db: Session,
        location: Location,
        baseline_days: int = 30,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Fetch historical baseline, recent observed (<= now), and future forecast (> now) separately."""
        now = utc_now()
        today = now.date()
        baseline_end = today - timedelta(days=3)
        baseline_start = baseline_end - timedelta(days=baseline_days)

        try:
            hist_payload = self.open_meteo.fetch_historical(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=baseline_start,
                end_date=baseline_end,
                db=db,
            )
            hist_rows, _ = normalize_open_meteo_hourly(hist_payload, source_provider="open-meteo-archive")
        except ProviderUnavailableError:
            nasa_res = NASAPowerProvider().fetch_daily_meteorology(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=baseline_start,
                end_date=baseline_end,
                db=db,
            )
            hist_rows = [
                {
                    "timestamp_utc": parse_iso_utc(f"{r['date']}T00:00:00Z"),
                    "temperature_c": r.get("temperature_c"),
                    "apparent_temperature_c": None,
                    "humidity_pct": r.get("humidity_pct"),
                    "precipitation_mm": r.get("precipitation_mm"),
                    "wind_speed_kmh": r.get("wind_speed_kmh"),
                    "wind_gusts_kmh": None,
                    "wind_direction_deg": None,
                    "pressure_hpa": r.get("pressure_hpa"),
                    "cloud_cover_pct": None,
                    "solar_radiation_wm2": None,
                    "source_provider": "nasa-power",
                }
                for r in (nasa_res.get("records") or [])
                if r.get("temperature_c") is not None
            ]

        try:
            recent_payload = self.open_meteo.fetch_forecast_and_current(
                latitude=location.latitude,
                longitude=location.longitude,
                forecast_days=2,
                past_days=3,
                db=db,
            )
            window_rows, _ = normalize_open_meteo_hourly(recent_payload, source_provider="open-meteo")
        except ProviderUnavailableError:
            met_payload = METNoProvider().fetch_forecast_as_open_meteo(
                latitude=location.latitude,
                longitude=location.longitude,
                forecast_days=2,
                db=db,
            )
            window_rows, _ = normalize_open_meteo_hourly(met_payload, source_provider="met-no")
            # For MET Norway fallback, treat the first 24h nowcast window as recent observed
            window_df = records_to_dataframe(window_rows)
            if window_df.empty:
                return records_to_dataframe(hist_rows), pd.DataFrame(), pd.DataFrame()
            now_ts = pd.Timestamp(now) + pd.Timedelta(hours=12)
            observed_df = window_df[window_df["timestamp_utc"] <= now_ts].reset_index(drop=True)
            forecast_df = window_df[window_df["timestamp_utc"] > now_ts].reset_index(drop=True)
            return records_to_dataframe(hist_rows), observed_df, forecast_df
        window_df = records_to_dataframe(window_rows)

        if window_df.empty:
            return records_to_dataframe(hist_rows), pd.DataFrame(), pd.DataFrame()

        now_ts = pd.Timestamp(now)
        observed_df = window_df[window_df["timestamp_utc"] <= now_ts].reset_index(drop=True)
        forecast_df = window_df[window_df["timestamp_utc"] > now_ts].reset_index(drop=True)
        return records_to_dataframe(hist_rows), observed_df, forecast_df

    def detect_anomalies(
        self,
        db: Session,
        location: Location,
        baseline_days: int = 30,
    ) -> list[AnomalyEvent]:
        """Run baseline z-score, percentile, rate-of-change, persistence, and Isolation Forest on observed data only."""
        hist_df, observed_df, _ = self._fetch_baseline_and_recent(db, location, baseline_days=baseline_days)
        return self.evaluate_dataframes(db, location, hist_df, observed_df)

    def evaluate_dataframes(
        self,
        db: Session,
        location: Location,
        hist_df: pd.DataFrame,
        recent_df: pd.DataFrame,
        reference_time_utc: datetime | None = None,
        allow_future_forecast: bool = False,
    ) -> list[AnomalyEvent]:
        """
        Evaluate cleaned baseline and observed DataFrames.

        By default, any rows strictly after reference_time_utc (now) are excluded so
        future forecast values never enter observed anomaly detection.
        """
        if recent_df.empty:
            raise InsufficientDataError("No recent observed weather records available for anomaly detection.")

        target_df = recent_df.copy()
        if not allow_future_forecast:
            cutoff = pd.Timestamp(reference_time_utc or utc_now())
            target_df = target_df[target_df["timestamp_utc"] <= cutoff].reset_index(drop=True)
            if target_df.empty:
                raise InsufficientDataError(
                    "No observed/recent weather records available (future forecast rows excluded)."
                )

        featured = engineer_time_series_features(target_df)
        baseline_stats = {
            var: compute_variable_stats(hist_df[var])
            for var in ["temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"]
            if var in hist_df.columns and not hist_df.empty
        }

        data_horizon = "forecast_screening" if allow_future_forecast else "recent_observed"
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
                    pct_rank = (
                        self._empirical_percentile_rank(hist_df["temperature_c"], max_temp)
                        if "temperature_c" in hist_df.columns
                        else None
                    )
                    strength = pct_rank if pct_rank is not None else round(min(1.0, z_val / 4.0), 3)
                    score_type = (
                        "empirical_percentile_rank"
                        if pct_rank is not None
                        else "normalized_zscore_insufficient_reference"
                    )
                    detected_specs.append(
                        {
                            "anomaly_type": "thermal_excess_anomaly",
                            "start_time": hot_rows["timestamp_utc"].iloc[0].to_pydatetime(),
                            "end_time": hot_rows["timestamp_utc"].iloc[-1].to_pydatetime(),
                            "intensity": round(min(1.0, z_val / 4.0), 3),
                            "deviation": round(max_temp - mean_t, 2),
                            "variables": ["temperature_c"],
                            "context": {
                                "data_horizon": data_horizon,
                                "baseline_mean_c": mean_t,
                                "baseline_p95_c": p95,
                                "observed_peak_c": round(max_temp, 2),
                                "z_score": round(z_val, 2),
                                "persistent_hours": int(len(hot_rows)),
                                "anomaly_strength": strength,
                                "score_type": score_type,
                                "score_meaning": (
                                    "Empirical percentile rank of observed peak temperature vs local reference "
                                    "distribution (not a calibrated probability)."
                                ),
                            },
                            "method": "historical_percentile_zscore_persistence",
                            "confidence": strength,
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
                pct_rank = (
                    self._empirical_percentile_rank(hist_df["precipitation_mm"], max_1h_rain)
                    if "precipitation_mm" in hist_df.columns
                    else None
                )
                fallback_strength = round(min(1.0, max(max_24h_rain / 120.0, max_1h_rain / 45.0)), 3)
                strength = pct_rank if pct_rank is not None else fallback_strength
                score_type = (
                    "empirical_percentile_rank"
                    if pct_rank is not None
                    else "normalized_threshold_strength_insufficient_reference"
                )
                detected_specs.append(
                    {
                        "anomaly_type": "heavy_precipitation_anomaly",
                        "start_time": start_t,
                        "end_time": end_t,
                        "intensity": round(min(1.0, max_24h_rain / 120.0), 3),
                        "deviation": round(max_24h_rain, 2),
                        "variables": ["precipitation_mm", "precip_roll_24h_sum"],
                        "context": {
                            "data_horizon": data_horizon,
                            "max_1h_mm": round(max_1h_rain, 2),
                            "max_24h_mm": round(max_24h_rain, 2),
                            "baseline_p95_1h_mm": p95_rain,
                            "anomaly_strength": strength,
                            "score_type": score_type,
                            "score_meaning": (
                                "Empirical percentile rank of peak hourly rainfall vs local reference "
                                "distribution (not a calibrated probability)."
                            ),
                        },
                        "method": "rolling_24h_accumulation_threshold",
                        "confidence": strength,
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
                wind_pct = (
                    self._empirical_percentile_rank(hist_df["wind_speed_kmh"], max_wind)
                    if "wind_speed_kmh" in hist_df.columns
                    else None
                )
                fallback_strength = round(min(1.0, max(max_drop / 12.0, max_wind / 100.0)), 3)
                strength = wind_pct if wind_pct is not None else fallback_strength
                score_type = (
                    "empirical_percentile_rank"
                    if wind_pct is not None
                    else "normalized_threshold_strength_insufficient_reference"
                )
                detected_specs.append(
                    {
                        "anomaly_type": "barometric_wind_disturbance",
                        "start_time": featured["timestamp_utc"].iloc[0].to_pydatetime(),
                        "end_time": peak_ts,
                        "intensity": round(min(1.0, max(max_drop / 12.0, max_wind / 100.0)), 3),
                        "deviation": round(max(max_drop, max_wind), 2),
                        "variables": ["pressure_hpa", "pressure_drop_3h", "wind_speed_kmh"],
                        "context": {
                            "data_horizon": data_horizon,
                            "max_3h_pressure_drop_hpa": round(max_drop, 2),
                            "max_wind_kmh": round(max_wind, 2),
                            "anomaly_strength": strength,
                            "score_type": score_type,
                            "score_meaning": (
                                "Empirical percentile rank of peak wind speed vs local reference "
                                "distribution (not a calibrated probability)."
                            ),
                        },
                        "method": "rate_of_change_barometric_tendency",
                        "confidence": strength,
                        "explanation": (
                            f"Detected 3-hour barometric drop of {max_drop:.1f} hPa "
                            f"with peak winds reaching {max_wind:.1f} km/h."
                        ),
                    }
                )

        # 4. Multivariate Isolation Forest check: strictly trained on historical baseline (>= 48 rows, zero fallback leakage)
        ml_cols = [
            c
            for c in ["temperature_c", "humidity_pct", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"]
            if c in featured.columns and c in hist_df.columns
        ]
        ml_df = featured[["timestamp_utc"] + ml_cols].dropna() if ml_cols else pd.DataFrame()
        train_df = hist_df[ml_cols].dropna() if (not hist_df.empty and ml_cols) else pd.DataFrame()

        if (
            len(train_df) >= MIN_ISOLATION_FOREST_TRAIN_ROWS
            and len(ml_df) >= MIN_ISOLATION_FOREST_EVAL_ROWS
            and len(ml_cols) >= 3
        ):
            scaler = StandardScaler()
            x_train = scaler.fit_transform(train_df[ml_cols].to_numpy())
            x_eval = scaler.transform(ml_df[ml_cols].to_numpy())
            iso = IsolationForest(contamination=0.05, random_state=42)
            iso.fit(x_train)
            preds = iso.predict(x_eval)
            scores = -iso.decision_function(x_eval)
            train_scores = -iso.decision_function(x_train)
            outlier_mask = preds == -1

            if int(np.sum(outlier_mask)) >= 2:
                out_rows = ml_df[outlier_mask]
                out_scores = scores[outlier_mask]
                peak_pos = int(np.argmax(out_scores))
                peak_score = float(out_scores[peak_pos])
                peak_row = out_rows.iloc[peak_pos]

                # Empirical percentile rank of peak outlier score vs training score distribution
                empirical_rank = round(float(np.mean(train_scores <= peak_score)), 3)
                norm_intensity = round(float(min(1.0, max(0.3, 0.5 + peak_score))), 3)

                # Statistical feature attribution at peak outlier hour (handles zero std safely)
                contributions: list[dict[str, Any]] = []
                for col in ml_cols:
                    obs_val = float(peak_row[col])
                    ref_mean = float(train_df[col].mean())
                    ref_std = float(train_df[col].std(ddof=0))
                    std_dev = round((obs_val - ref_mean) / ref_std, 3) if ref_std > 1e-9 else None
                    contributions.append(
                        {
                            "feature": col,
                            "standardized_deviation": std_dev,
                            "observed_value": round(obs_val, 3),
                            "reference_mean": round(ref_mean, 3),
                            "reference_std": round(ref_std, 3),
                            "zero_reference_variance": ref_std <= 1e-9,
                        }
                    )
                contributions.sort(
                    key=lambda item: (
                        item["standardized_deviation"] is None,
                        -abs(item["standardized_deviation"]) if item["standardized_deviation"] is not None else 0.0,
                    )
                )
                top_names = [
                    f"{c['feature']} ({c['standardized_deviation']:+.2f}σ)"
                    for c in contributions[:3]
                    if c["standardized_deviation"] is not None
                ]

                detected_specs.append(
                    {
                        "anomaly_type": "multivariate_isolation_forest_anomaly",
                        "start_time": out_rows["timestamp_utc"].iloc[0].to_pydatetime(),
                        "end_time": out_rows["timestamp_utc"].iloc[-1].to_pydatetime(),
                        "intensity": norm_intensity,
                        "deviation": round(peak_score, 3),
                        "variables": ml_cols,
                        "context": {
                            "data_horizon": data_horizon,
                            "training_samples": int(len(train_df)),
                            "flagged_hours": int(len(out_rows)),
                            "max_isolation_score": round(peak_score, 3),
                            "anomaly_strength": empirical_rank,
                            "score_type": "empirical_percentile_rank",
                            "score_meaning": (
                                "Fraction of historical training hours with lower Isolation Forest "
                                "anomaly scores than the peak outlier (not a calibrated probability)."
                            ),
                            "top_contributing_features": contributions,
                            "attribution_note": (
                                "Statistical contribution indicators based on standardized deviation from "
                                "the historical training distribution; not exact causal explanations of tree splits."
                            ),
                        },
                        "method": "scikit_learn_isolation_forest",
                        "confidence": empirical_rank,
                        "explanation": (
                            f"Isolation Forest trained on {len(train_df)} historical hours flagged "
                            f"{len(out_rows)} multivariate outlier hours; strongest deviations: "
                            f"{', '.join(top_names) if top_names else ', '.join(ml_cols)}."
                        ),
                    }
                )

        # 5. Tabular Autoencoder inference (uses persisted offline artifact ONLY; never trains on-the-fly)
        loaded_ae = load_autoencoder_artifact(
            artifact_dir=self.artifact_dir,
            stem=self.autoencoder_stem,
        )
        if loaded_ae is not None:
            ae_model, ae_meta = loaded_ae
            ae_cols = ae_model.feature_names
            if all(c in featured.columns for c in ae_cols):
                ae_df = featured[["timestamp_utc"] + ae_cols].dropna().reset_index(drop=True)
                if len(ae_df) >= 1:
                    mses, sq_errs = ae_model.reconstruction_errors(ae_df)
                    threshold = float(ae_meta["selected_threshold"])
                    flagged_mask = mses > threshold
                    if int(np.sum(flagged_mask)) >= 1:
                        flagged_rows = ae_df[flagged_mask]
                        flagged_mses = mses[flagged_mask]
                        flagged_sq = sq_errs[flagged_mask]
                        peak_pos = int(np.argmax(flagged_mses))
                        peak_mse = float(flagged_mses[peak_pos])
                        peak_sq = flagged_sq[peak_pos]

                        feature_residuals = sorted(
                            [
                                {
                                    "feature": col,
                                    "squared_reconstruction_error": round(float(peak_sq[idx]), 4),
                                    "observed_value": round(float(flagged_rows.iloc[peak_pos][col]), 3),
                                }
                                for idx, col in enumerate(ae_cols)
                            ],
                            key=lambda item: -item["squared_reconstruction_error"],
                        )
                        val_p99 = float(ae_meta.get("threshold_p99") or threshold) or 1.0
                        norm_strength = round(min(1.0, peak_mse / max(val_p99 * 2.0, 1e-6)), 3)
                        affected_ts = [
                            ts.to_pydatetime().isoformat() for ts in flagged_rows["timestamp_utc"]
                        ]

                        detected_specs.append(
                            {
                                "anomaly_type": "autoencoder_reconstruction_anomaly",
                                "start_time": flagged_rows["timestamp_utc"].iloc[0].to_pydatetime(),
                                "end_time": flagged_rows["timestamp_utc"].iloc[-1].to_pydatetime(),
                                "intensity": norm_strength,
                                "deviation": round(peak_mse, 4),
                                "variables": ae_cols,
                                "context": {
                                    "data_horizon": data_horizon,
                                    "model_name": ae_meta.get("model_name"),
                                    "model_version": ae_meta.get("model_version"),
                                    "is_evaluated_on_held_out_test": ae_meta.get(
                                        "is_evaluated_on_held_out_test", False
                                    ),
                                    "reconstruction_error_mse": round(peak_mse, 6),
                                    "threshold_used": round(threshold, 6),
                                    "flagged_hours": int(len(flagged_rows)),
                                    "affected_timestamps": affected_ts[:50],
                                    "anomaly_strength": norm_strength,
                                    "score_type": "normalized_reconstruction_mse_ratio",
                                    "score_meaning": (
                                        "Normalized ratio of peak reconstruction MSE to validation p99 threshold "
                                        "(not a calibrated probability)."
                                    ),
                                    "top_contributing_features": feature_residuals,
                                },
                                "method": f"tabular_autoencoder@{ae_meta.get('model_version', '1.0.0')}",
                                "confidence": norm_strength,
                                "explanation": (
                                    f"Tabular Autoencoder ({ae_meta.get('model_version')}) flagged "
                                    f"{len(flagged_rows)} hour(s) with peak reconstruction MSE={peak_mse:.4f} "
                                    f"exceeding validation threshold {threshold:.4f}; top residual: "
                                    f"{feature_residuals[0]['feature']}."
                                ),
                            }
                        )

        persisted: list[AnomalyEvent] = []
        for spec in detected_specs:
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
                existing.confidence = spec["confidence"]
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
