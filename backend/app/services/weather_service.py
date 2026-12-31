"""Weather collection, normalization, storage, and Historical/Live/Forecast Explorer services."""

from datetime import date, datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from app.core.exceptions import InsufficientDataError, ProviderUnavailableError
from app.models.location import Location
from app.models.weather import ForecastRun, WeatherRecord
from app.pipeline.cleaning import normalize_open_meteo_current, normalize_open_meteo_hourly
from app.pipeline.features import (
    CORE_VARIABLES,
    compute_seasonal_patterns,
    compute_variable_stats,
    engineer_time_series_features,
    records_to_dataframe,
)
from app.providers.met_no import METNoProvider
from app.providers.nasa import NASAPowerProvider
from app.providers.open_meteo import OpenMeteoProvider
from app.schemas.common import SourceAttribution
from app.utils.time_utils import ensure_utc, parse_iso_utc, utc_now, validate_date_range
from app.utils.units import CANONICAL_UNITS


class WeatherService:
    """Orchestrates weather retrieval, processing pipeline, DB persistence, and Explorer APIs."""

    def __init__(
        self,
        open_meteo: OpenMeteoProvider | None = None,
        nasa_power: NASAPowerProvider | None = None,
        met_no: METNoProvider | None = None,
    ) -> None:
        self.open_meteo = open_meteo or OpenMeteoProvider()
        self.nasa_power = nasa_power or NASAPowerProvider()
        self.met_no = met_no or METNoProvider()

    def _upsert_weather_records(
        self,
        db: Session,
        location: Location,
        rows: list[dict[str, Any]],
        data_category: str,
        resolution: str = "hourly",
    ) -> None:
        """Persist normalized weather records idempotently without creating duplicates."""
        if not rows:
            return
        timestamps = [r["timestamp_utc"] for r in rows]
        existing_rows = (
            db.query(WeatherRecord)
            .filter(
                WeatherRecord.location_id == location.id,
                WeatherRecord.source_provider == rows[0]["source_provider"],
                WeatherRecord.data_category == data_category,
                WeatherRecord.resolution == resolution,
                WeatherRecord.timestamp_utc.in_(timestamps),
            )
            .all()
        )
        existing_map = {ensure_utc(rec.timestamp_utc): rec for rec in existing_rows}

        now = utc_now()
        fields = [
            "temperature_c", "apparent_temperature_c", "humidity_pct",
            "precipitation_mm", "wind_speed_kmh", "wind_gusts_kmh",
            "wind_direction_deg", "pressure_hpa", "cloud_cover_pct",
            "solar_radiation_wm2", "quality_flag", "quality_notes",
        ]
        for row in rows:
            ts = ensure_utc(row["timestamp_utc"])
            existing = existing_map.get(ts)
            if existing is None:
                db.add(
                    WeatherRecord(
                        location_id=location.id,
                        source_provider=row["source_provider"],
                        data_category=data_category,
                        resolution=resolution,
                        timestamp_utc=ts,
                        fetched_at_utc=now,
                        **{f: row.get(f) for f in fields},
                    )
                )
            else:
                for f in fields:
                    setattr(existing, f, row.get(f))
                existing.fetched_at_utc = now
        db.commit()

    def _store_forecast_runs(
        self,
        db: Session,
        location: Location,
        rows: list[dict[str, Any]],
        issue_time_utc: datetime,
        model_name: str = "open-meteo-best-match",
        source_provider: str = "open-meteo",
    ) -> None:
        """Persist forecast steps keeping issue_time_utc strictly separate from valid_time_utc."""
        if not rows:
            return
        valid_times = [ensure_utc(r["timestamp_utc"]) for r in rows]
        existing = (
            db.query(ForecastRun)
            .filter(
                ForecastRun.location_id == location.id,
                ForecastRun.source_provider == source_provider,
                ForecastRun.model_name == model_name,
                ForecastRun.issue_time_utc == issue_time_utc,
                ForecastRun.valid_time_utc.in_(valid_times),
            )
            .all()
        )
        existing_map = {ensure_utc(f.valid_time_utc): f for f in existing}
        now = utc_now()

        for row in rows:
            valid_ts = ensure_utc(row["timestamp_utc"])
            lead_hours = round((valid_ts - issue_time_utc).total_seconds() / 3600.0, 2)
            record = existing_map.get(valid_ts)
            if record is None:
                db.add(
                    ForecastRun(
                        location_id=location.id,
                        source_provider=source_provider,
                        model_name=model_name,
                        issue_time_utc=issue_time_utc,
                        valid_time_utc=valid_ts,
                        lead_time_hours=lead_hours,
                        temperature_c=row.get("temperature_c"),
                        precipitation_mm=row.get("precipitation_mm"),
                        wind_speed_kmh=row.get("wind_speed_kmh"),
                        wind_gusts_kmh=row.get("wind_gusts_kmh"),
                        pressure_hpa=row.get("pressure_hpa"),
                        humidity_pct=row.get("humidity_pct"),
                        fetched_at_utc=now,
                    )
                )
        db.commit()

    def _df_to_chart_records(self, df) -> list[dict[str, Any]]:
        if df.empty:
            return []
        clean_df = df.copy()
        clean_df["timestamp_utc"] = clean_df["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return clean_df.where(clean_df.notna(), None).to_dict(orient="records")

    def get_historical_explorer(
        self,
        db: Session,
        location: Location,
        start_date: date,
        end_date: date,
    ) -> dict[str, Any]:
        """Fetch, clean, store, and analyze historical weather for a global location."""
        validate_date_range(start_date, end_date, max_days=366)
        try:
            payload = self.open_meteo.fetch_historical(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=start_date,
                end_date=end_date,
                db=db,
            )
        except ProviderUnavailableError as exc:
            nasa_res = self.nasa_power.fetch_daily_meteorology(
                latitude=location.latitude,
                longitude=location.longitude,
                start_date=start_date,
                end_date=end_date,
                db=db,
            )
            valid_records = [
                r
                for r in (nasa_res.get("records") or [])
                if r.get("temperature_c") is not None
                or r.get("precipitation_mm") is not None
                or r.get("wind_speed_kmh") is not None
            ]
            if not valid_records:
                raise exc

            fallback_rows = [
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
                for r in valid_records
            ]
            df = records_to_dataframe(fallback_rows)
            featured_df = engineer_time_series_features(df)
            stats = {
                var: compute_variable_stats(df[var])
                for var in CORE_VARIABLES
                if var in df.columns
            }
            seasonal = compute_seasonal_patterns(df)
            total_n = len(fallback_rows)
            missing_counts = {
                var: int(df[var].isna().sum()) if var in df.columns else total_n
                for var in CORE_VARIABLES
            }
            completeness_ratio = {
                var: round((total_n - missing_counts[var]) / total_n, 4) if total_n > 0 else 0.0
                for var in CORE_VARIABLES
            }
            return {
                "mode": "historical_explorer",
                "location": location,
                "start_date": start_date,
                "end_date": end_date,
                "attribution": SourceAttribution(
                    provider="nasa-power",
                    data_category="historical_satellite_daily",
                    fetched_at_utc=utc_now(),
                    units=CANONICAL_UNITS,
                    notes=(
                        "Daily NASA POWER satellite meteorology fallback served because Open-Meteo Archive "
                        "is temporarily rate-limited/unavailable."
                    ),
                ),
                "quality_summary": {
                    "total_records": total_n,
                    "rejected_value_count": 0,
                    "missing_counts": missing_counts,
                    "completeness_ratio": completeness_ratio,
                },
                "statistics": stats,
                "seasonal_patterns": seasonal,
                "hourly_series": self._df_to_chart_records(featured_df),
                "daily_series": valid_records,
            }

        rows, quality_summary = normalize_open_meteo_hourly(payload, source_provider="open-meteo-archive")
        if not rows:
            raise InsufficientDataError(
                "Historical provider returned no hourly records for the requested window."
            )

        self._upsert_weather_records(db, location, rows, data_category="historical_reanalysis")
        df = records_to_dataframe(rows)
        featured_df = engineer_time_series_features(df)

        stats = {
            var: compute_variable_stats(df[var])
            for var in CORE_VARIABLES
            if var in df.columns
        }
        seasonal = compute_seasonal_patterns(df)

        daily_block = payload.get("daily", {}) or {}
        daily_times = daily_block.get("time", []) or []
        daily_series = []
        for idx, day_str in enumerate(daily_times):
            daily_series.append(
                {
                    "date": day_str,
                    "temperature_max_c": (daily_block.get("temperature_2m_max") or [None])[idx]
                    if idx < len(daily_block.get("temperature_2m_max") or [])
                    else None,
                    "temperature_min_c": (daily_block.get("temperature_2m_min") or [None])[idx]
                    if idx < len(daily_block.get("temperature_2m_min") or [])
                    else None,
                    "precipitation_sum_mm": (daily_block.get("precipitation_sum") or [None])[idx]
                    if idx < len(daily_block.get("precipitation_sum") or [])
                    else None,
                    "wind_speed_max_kmh": (daily_block.get("wind_speed_10m_max") or [None])[idx]
                    if idx < len(daily_block.get("wind_speed_10m_max") or [])
                    else None,
                    "wind_gusts_max_kmh": (daily_block.get("wind_gusts_10m_max") or [None])[idx]
                    if idx < len(daily_block.get("wind_gusts_10m_max") or [])
                    else None,
                }
            )

        return {
            "mode": "historical_explorer",
            "location": location,
            "start_date": start_date,
            "end_date": end_date,
            "attribution": SourceAttribution(
                provider="open-meteo-archive",
                data_category="historical_reanalysis",
                fetched_at_utc=utc_now(),
                units=CANONICAL_UNITS,
                notes="Backed by ERA5/ERA5-Land historical reanalysis via Open-Meteo Archive API.",
            ),
            "quality_summary": quality_summary,
            "statistics": stats,
            "seasonal_patterns": seasonal,
            "hourly_series": self._df_to_chart_records(featured_df),
            "daily_series": daily_series,
        }

    def compare_historical_periods(
        self,
        db: Session,
        location: Location,
        start_a: date,
        end_a: date,
        start_b: date,
        end_b: date,
    ) -> dict[str, Any]:
        """Compare summary statistics between two historical date ranges."""
        res_a = self.get_historical_explorer(db, location, start_a, end_a)
        res_b = self.get_historical_explorer(db, location, start_b, end_b)

        deltas: dict[str, float | None] = {}
        for var in ["temperature_c", "precipitation_mm", "wind_speed_kmh", "pressure_hpa"]:
            mean_a = (res_a["statistics"].get(var) or {}).get("mean")
            mean_b = (res_b["statistics"].get(var) or {}).get("mean")
            deltas[f"{var}_mean_delta"] = (
                round(mean_b - mean_a, 3) if mean_a is not None and mean_b is not None else None
            )

        return {
            "location": location,
            "period_a": {"start_date": start_a, "end_date": end_a, "statistics": res_a["statistics"]},
            "period_b": {"start_date": start_b, "end_date": end_b, "statistics": res_b["statistics"]},
            "delta_summary": deltas,
        }

    def get_live_monitor(self, db: Session, location: Location) -> dict[str, Any]:
        """Retrieve latest available provider conditions and past 24h series."""
        try:
            payload = self.open_meteo.fetch_forecast_and_current(
                latitude=location.latitude,
                longitude=location.longitude,
                forecast_days=1,
                past_days=1,
                db=db,
            )
            source_label = "open-meteo"
        except ProviderUnavailableError as exc:
            try:
                payload = self.met_no.fetch_forecast_as_open_meteo(
                    latitude=location.latitude,
                    longitude=location.longitude,
                    forecast_days=2,
                    db=db,
                )
                source_label = "met-no"
            except ProviderUnavailableError:
                payload = None
                source_label = "open-meteo"

            if payload is None:
                stored_rows = (
                    db.query(WeatherRecord)
                    .filter(
                        WeatherRecord.location_id == location.id,
                        WeatherRecord.data_category == "latest_provider_data",
                    )
                    .order_by(WeatherRecord.timestamp_utc.desc())
                    .limit(24)
                    .all()
                )
                if not stored_rows:
                    # Secondary fallback: NASA POWER daily satellite/reanalysis (explicitly labeled delayed, never live)
                    try:
                        end_d = utc_now().date()
                        start_d = end_d - timedelta(days=10)
                        nasa_res = self.nasa_power.fetch_daily_meteorology(
                            latitude=location.latitude,
                            longitude=location.longitude,
                            start_date=start_d,
                            end_date=end_d,
                            db=db,
                        )
                        valid_records = [
                            r
                            for r in (nasa_res.get("records") or [])
                            if r.get("temperature_c") is not None
                            or r.get("precipitation_mm") is not None
                            or r.get("wind_speed_kmh") is not None
                        ]
                        if valid_records:
                            latest_nasa = valid_records[-1]
                            latest_ts = parse_iso_utc(f"{latest_nasa['date']}T00:00:00Z")
                            return {
                                "mode": "live_monitor",
                                "data_status": "delayed_fallback",
                                "degraded_reason": str(exc),
                                "location": location,
                                "latest_provider_conditions": {
                                    "timestamp_utc": ensure_utc(latest_ts).isoformat(),
                                    "temperature_c": latest_nasa.get("temperature_c"),
                                    "apparent_temperature_c": None,
                                    "humidity_pct": latest_nasa.get("humidity_pct"),
                                    "precipitation_mm": latest_nasa.get("precipitation_mm"),
                                    "rain_mm": latest_nasa.get("precipitation_mm"),
                                    "wind_speed_kmh": latest_nasa.get("wind_speed_kmh"),
                                    "wind_gusts_kmh": None,
                                    "wind_direction_deg": None,
                                    "pressure_hpa": latest_nasa.get("pressure_hpa"),
                                    "cloud_cover_pct": None,
                                    "weather_code": None,
                                },
                                "attribution": SourceAttribution(
                                    provider="nasa-power",
                                    data_category="delayed_satellite_meteorology",
                                    fetched_at_utc=utc_now(),
                                    units=CANONICAL_UNITS,
                                    notes=(
                                        "Delayed NASA POWER daily satellite meteorology fallback (1-7 day lag) "
                                        "served because Open-Meteo is rate-limited/unavailable. Not live weather."
                                    ),
                                ),
                                "recent_24h_series": [],
                                "secondary_daily_series": valid_records,
                                "observation_distinction_note": (
                                    "Delayed NASA POWER daily satellite meteorology (not live weather) "
                                    "displayed because Open-Meteo is temporarily unavailable."
                                ),
                            }
                    except ProviderUnavailableError:
                        pass
                    raise exc

                ordered = list(reversed(stored_rows))
                latest = ordered[-1]
                series = [
                    {
                        "timestamp_utc": ensure_utc(r.timestamp_utc),
                        "temperature_c": r.temperature_c,
                        "apparent_temperature_c": r.apparent_temperature_c,
                        "humidity_pct": r.humidity_pct,
                        "precipitation_mm": r.precipitation_mm,
                        "wind_speed_kmh": r.wind_speed_kmh,
                        "wind_gusts_kmh": r.wind_gusts_kmh,
                        "wind_direction_deg": r.wind_direction_deg,
                        "pressure_hpa": r.pressure_hpa,
                        "cloud_cover_pct": r.cloud_cover_pct,
                        "source_provider": r.source_provider,
                    }
                    for r in ordered
                ]
                current_fallback = {
                    "timestamp_utc": ensure_utc(latest.timestamp_utc).isoformat(),
                    "temperature_c": latest.temperature_c,
                    "apparent_temperature_c": latest.apparent_temperature_c,
                    "humidity_pct": latest.humidity_pct,
                    "precipitation_mm": latest.precipitation_mm,
                    "rain_mm": latest.precipitation_mm,
                    "wind_speed_kmh": latest.wind_speed_kmh,
                    "wind_gusts_kmh": latest.wind_gusts_kmh,
                    "wind_direction_deg": latest.wind_direction_deg,
                    "pressure_hpa": latest.pressure_hpa,
                    "cloud_cover_pct": latest.cloud_cover_pct,
                    "weather_code": None,
                }
                return {
                    "mode": "live_monitor",
                    "data_status": "cached_degraded",
                    "degraded_reason": str(exc),
                    "location": location,
                    "latest_provider_conditions": current_fallback,
                    "attribution": SourceAttribution(
                        provider="open-meteo (cached)",
                        data_category="latest_provider_data",
                        fetched_at_utc=ensure_utc(latest.timestamp_utc),
                        units=CANONICAL_UNITS,
                        notes=(
                            "Degraded fallback: serving previously stored latest_provider_data from database "
                            "because upstream Open-Meteo is temporarily rate-limited or unavailable. "
                            "Historical reanalysis is never substituted as live weather."
                        ),
                    ),
                    "recent_24h_series": series,
                    "observation_distinction_note": (
                        "Open-Meteo 'current' values represent the latest gridded provider analysis/model state, "
                        "not direct physical weather station observations."
                    ),
                }

        cache_meta = payload.get("_cache_meta") if isinstance(payload, dict) else None
        is_stale = bool(isinstance(cache_meta, dict) and cache_meta.get("is_stale"))
        current = normalize_open_meteo_current(payload)
        hourly_rows, _ = normalize_open_meteo_hourly(payload, source_provider=source_label)

        now = utc_now()
        past_cutoff = now - timedelta(hours=24)
        recent_rows = [
            r for r in hourly_rows if past_cutoff <= ensure_utc(r["timestamp_utc"]) <= now + timedelta(hours=24)
        ] if source_label == "met-no" else [
            r for r in hourly_rows if past_cutoff <= ensure_utc(r["timestamp_utc"]) <= now
        ]
        self._upsert_weather_records(db, location, recent_rows, data_category="latest_provider_data")

        return {
            "mode": "live_monitor",
            "data_status": "stale_cache" if is_stale else ("fallback_live" if source_label == "met-no" else "live"),
            "degraded_reason": cache_meta.get("fallback_reason") if is_stale else None,
            "location": location,
            "latest_provider_conditions": current,
            "attribution": SourceAttribution(
                provider=f"{source_label} (cached)" if is_stale else source_label,
                data_category="latest_provider_data",
                fetched_at_utc=now,
                units=CANONICAL_UNITS,
                notes=(
                    "Stale cached provider response served because upstream provider is temporarily unavailable."
                    if is_stale
                    else (
                        "MET Norway Locationforecast 2.0 fallback served while Open-Meteo is rate-limited."
                        if source_label == "met-no"
                        else "Latest short-range provider analysis/nowcast; not an in-situ surface gauge observation."
                    )
                ),
            ),
            "recent_24h_series": recent_rows[:24] if source_label == "met-no" else recent_rows[-24:],
            "observation_distinction_note": (
                "MET Norway Locationforecast values represent gridded NWP model guidance/nowcast, not direct physical weather station observations."
                if source_label == "met-no"
                else "Open-Meteo 'current' values represent the latest gridded provider analysis/model state, not direct physical weather station observations."
            ),
        }

    def get_forecast_explorer(
        self,
        db: Session,
        location: Location,
        forecast_days: int = 7,
    ) -> dict[str, Any]:
        """Retrieve hourly and daily model forecasts and archive the forecast run."""
        try:
            payload = self.open_meteo.fetch_forecast_and_current(
                latitude=location.latitude,
                longitude=location.longitude,
                forecast_days=forecast_days,
                past_days=0,
                db=db,
            )
            fc_provider = "open-meteo"
            fc_model = "open-meteo-best-match"
        except ProviderUnavailableError as exc:
            try:
                payload = self.met_no.fetch_forecast_as_open_meteo(
                    latitude=location.latitude,
                    longitude=location.longitude,
                    forecast_days=forecast_days,
                    db=db,
                )
                fc_provider = "met-no"
                fc_model = "met-no-locationforecast"
            except ProviderUnavailableError:
                payload = None
                fc_provider = "open-meteo"
                fc_model = "open-meteo-best-match"

            if payload is None:
                latest_run = (
                    db.query(ForecastRun)
                    .filter(ForecastRun.location_id == location.id)
                    .order_by(ForecastRun.issue_time_utc.desc())
                    .first()
                )
                if latest_run is None:
                    raise exc

                cutoff = utc_now() - timedelta(hours=6)
                stored_runs = (
                    db.query(ForecastRun)
                    .filter(
                        ForecastRun.location_id == location.id,
                        ForecastRun.issue_time_utc == latest_run.issue_time_utc,
                        ForecastRun.valid_time_utc >= cutoff,
                    )
                    .order_by(ForecastRun.valid_time_utc.asc())
                    .all()
                )
                if not stored_runs:
                    raise exc

                issue_dt = ensure_utc(latest_run.issue_time_utc)
                return {
                    "mode": "forecast_explorer",
                    "data_status": "cached_degraded",
                    "degraded_reason": str(exc),
                    "location": location,
                    "issue_time_utc": issue_dt,
                    "forecast_days": forecast_days,
                    "attribution": SourceAttribution(
                        provider="open-meteo (cached)",
                        data_category="model_forecast",
                        fetched_at_utc=issue_dt,
                        units=CANONICAL_UNITS,
                        notes=(
                            "Degraded fallback: serving previously archived ForecastRun records "
                            "because upstream Open-Meteo is temporarily rate-limited or unavailable."
                        ),
                    ),
                    "hourly_forecast": [
                        {
                            "temperature_c": r.temperature_c,
                            "humidity_pct": r.humidity_pct,
                            "precipitation_mm": r.precipitation_mm,
                            "wind_speed_kmh": r.wind_speed_kmh,
                            "pressure_hpa": r.pressure_hpa,
                            "valid_time_utc": ensure_utc(r.valid_time_utc).isoformat(),
                            "issue_time_utc": issue_dt.isoformat(),
                            "lead_time_hours": round(
                                (ensure_utc(r.valid_time_utc) - issue_dt).total_seconds() / 3600.0, 2
                            ),
                        }
                        for r in stored_runs
                    ],
                    "daily_forecast": [],
                    "uncertainty_note": (
                        "Archived deterministic NWP guidance served during upstream provider outage."
                    ),
                }

        cache_meta = payload.get("_cache_meta") if isinstance(payload, dict) else None
        is_stale = bool(isinstance(cache_meta, dict) and cache_meta.get("is_stale"))
        hourly_rows, _ = normalize_open_meteo_hourly(payload, source_provider=fc_provider)
        now = utc_now().replace(minute=0, second=0, microsecond=0)
        future_rows = [r for r in hourly_rows if ensure_utc(r["timestamp_utc"]) >= now]

        if not is_stale:
            self._store_forecast_runs(
                db,
                location=location,
                rows=future_rows,
                issue_time_utc=now,
                model_name=fc_model,
                source_provider=fc_provider,
            )

        daily_block = payload.get("daily", {}) or {}
        daily_times = daily_block.get("time", []) or []
        daily_forecast = []
        for idx, day_str in enumerate(daily_times):
            daily_forecast.append(
                {
                    "date": day_str,
                    "temperature_max_c": (daily_block.get("temperature_2m_max") or [None])[idx]
                    if idx < len(daily_block.get("temperature_2m_max") or [])
                    else None,
                    "temperature_min_c": (daily_block.get("temperature_2m_min") or [None])[idx]
                    if idx < len(daily_block.get("temperature_2m_min") or [])
                    else None,
                    "precipitation_sum_mm": (daily_block.get("precipitation_sum") or [None])[idx]
                    if idx < len(daily_block.get("precipitation_sum") or [])
                    else None,
                    "wind_speed_max_kmh": (daily_block.get("wind_speed_10m_max") or [None])[idx]
                    if idx < len(daily_block.get("wind_speed_10m_max") or [])
                    else None,
                }
            )

        return {
            "mode": "forecast_explorer",
            "data_status": "stale_cache" if is_stale else "live",
            "degraded_reason": cache_meta.get("fallback_reason") if is_stale else None,
            "location": location,
            "issue_time_utc": now,
            "forecast_days": forecast_days,
            "attribution": SourceAttribution(
                provider="open-meteo (cached)" if is_stale else "open-meteo",
                data_category="model_forecast",
                fetched_at_utc=utc_now(),
                units=CANONICAL_UNITS,
                notes=(
                    "Stale cached forecast served because upstream Open-Meteo is temporarily unavailable."
                    if is_stale
                    else "Model forecast explicitly separated from observations; issue_time_utc recorded."
                ),
            ),
            "hourly_forecast": [
                {
                    **{k: v for k, v in r.items() if k != "timestamp_utc"},
                    "valid_time_utc": ensure_utc(r["timestamp_utc"]).isoformat(),
                    "issue_time_utc": now.isoformat(),
                    "lead_time_hours": round(
                        (ensure_utc(r["timestamp_utc"]) - now).total_seconds() / 3600.0, 2
                    ),
                }
                for r in future_rows
            ],
            "daily_forecast": daily_forecast,
            "uncertainty_note": (
                "Single deterministic best-match NWP guidance; use Forecast Autopsy Lab "
                "to inspect historical lead-time error (MAE, RMSE, bias)."
            ),
        }
