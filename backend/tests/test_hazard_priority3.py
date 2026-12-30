"""Priority 3 tests: local/seasonal baselines, 4 enhanced assessors, separation, and backtesting."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from app.api.routes import hazards as hazard_routes
from app.core.exceptions import InsufficientDataError
from app.models.location import Location
from app.models.weather import WeatherRecord
from app.schemas.weather import ScenarioRequest
from app.services.alert_service import AlertService
from app.services.hazard_service import (
    CycloneStormAssessor,
    HazardService,
    HeatwaveExtremeTempAssessor,
    HeavyRainfallFloodAssessor,
    SevereWindAssessor,
    compute_local_hazard_baseline,
)
from app.services.scenario_service import ScenarioService


def _seed_historical_records(
    db_session,
    location_id: int,
    start_dt: datetime,
    hours: int,
    base_temp: float = 22.0,
    base_rain: float = 0.0,
    base_wind: float = 14.0,
    base_press: float = 1014.0,
) -> None:
    rows = []
    for i in range(hours):
        ts = start_dt + timedelta(hours=i)
        rows.append(
            WeatherRecord(
                location_id=location_id,
                source_provider="open-meteo-archive",
                data_category="historical_reanalysis",
                resolution="hourly",
                timestamp_utc=ts,
                temperature_c=base_temp + (i % 12) * 0.2,
                apparent_temperature_c=base_temp + (i % 12) * 0.2,
                humidity_pct=60.0,
                precipitation_mm=base_rain + (0.2 if i % 15 == 0 else 0.0),
                wind_speed_kmh=base_wind + (i % 5) * 0.5,
                wind_gusts_kmh=base_wind + 6.0,
                pressure_hpa=base_press - (i % 4) * 0.2,
            )
        )
    db_session.add_all(rows)
    db_session.commit()


def test_empty_and_all_null_dataframes_raise_insufficient_data() -> None:
    loc = Location(id=1, name="EmptyTest", latitude=0.0, longitude=0.0, timezone="UTC")
    hs = HazardService()

    with pytest.raises(InsufficientDataError):
        hs.evaluate_dataframe(pd.DataFrame(), loc)

    all_null = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2026-09-01", periods=5, freq="1h", tz="UTC"),
            "temperature_c": [None] * 5,
            "precipitation_mm": [None] * 5,
            "wind_speed_kmh": [None] * 5,
            "pressure_hpa": [None] * 5,
        }
    )
    with pytest.raises(InsufficientDataError):
        hs.evaluate_dataframe(all_null, loc)


def test_baseline_excludes_target_and_future_and_selects_seasonal(db_session) -> None:
    loc = Location(name="SeasonalCity", latitude=51.5, longitude=-0.12, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    # Seed 60h in July (seasonal for August target) and 60h in future September (must be excluded!)
    _seed_historical_records(db_session, loc.id, datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc), 60, base_temp=20.0)
    _seed_historical_records(db_session, loc.id, datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc), 60, base_temp=45.0)

    target_start = datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc)
    ctx = compute_local_hazard_baseline(db_session, loc.id, target_start)
    assert ctx["calibration_mode"] == "local_seasonal_baseline"
    assert ctx["baseline_sample_count"] == 60
    assert ctx["percentiles"]["temperature_c"]["p95"] < 25.0  # Future 45C records excluded!


def test_insufficient_history_fallback_and_climate_relative_calibration(db_session) -> None:
    cool_loc = Location(name="CoolCity", latitude=60.0, longitude=10.0, timezone="UTC")
    hot_loc = Location(name="HotCity", latitude=25.0, longitude=55.0, timezone="UTC")
    db_session.add_all([cool_loc, hot_loc])
    db_session.commit()
    db_session.refresh(cool_loc)
    db_session.refresh(hot_loc)

    # Fallback when < 48 rows
    _seed_historical_records(db_session, cool_loc.id, datetime(2026, 7, 1, 0, 0, tzinfo=timezone.utc), 20, base_temp=16.0)
    fb_ctx = compute_local_hazard_baseline(db_session, cool_loc.id, datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc))
    assert fb_ctx["calibration_mode"] == "physical_threshold_only_insufficient_history"

    # Seed >= 48h in both: cool baseline (~16C) vs hot baseline (~36C)
    _seed_historical_records(db_session, cool_loc.id, datetime(2026, 7, 2, 0, 0, tzinfo=timezone.utc), 60, base_temp=16.0)
    _seed_historical_records(db_session, hot_loc.id, datetime(2026, 7, 2, 0, 0, tzinfo=timezone.utc), 60, base_temp=36.0)

    target_df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2026-08-01", periods=12, freq="1h", tz="UTC"),
            "temperature_c": [33.0] * 12,
            "apparent_temperature_c": [34.0] * 12,
        }
    )
    assessor = HeatwaveExtremeTempAssessor()
    cool_ctx = compute_local_hazard_baseline(db_session, cool_loc.id, datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc))
    hot_ctx = compute_local_hazard_baseline(db_session, hot_loc.id, datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc))

    cool_res = assessor.evaluate(target_df, cool_loc, baseline_ctx=cool_ctx)
    hot_res = assessor.evaluate(target_df, hot_loc, baseline_ctx=hot_ctx)
    assert cool_res["risk_score"] > hot_res["risk_score"]


def test_all_four_assessors_indicators_and_missing_variables() -> None:
    loc = Location(id=1, name="ExtremeCity", latitude=20.0, longitude=70.0, timezone="UTC")
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2026-09-01", periods=48, freq="1h", tz="UTC"),
            "precipitation_mm": [3.0] * 40 + [18.0] * 8,
            "precip_roll_3h_sum": [9.0] * 40 + [54.0] * 8,
            "precip_roll_24h_sum": [72.0] * 40 + [150.0] * 8,
            "pressure_hpa": [1010.0] * 44 + [998.0, 994.0, 992.0, 995.0],
            "pressure_drop_3h": [0.0] * 44 + [12.0, 16.0, 18.0, 15.0],
            "wind_speed_kmh": [20.0] * 40 + [55.0] * 8,
            "wind_gusts_kmh": [30.0] * 40 + [95.0] * 8,
            "temperature_c": [25.0] * 40 + [39.0] * 8,
            "apparent_temperature_c": [26.0] * 40 + [43.0] * 8,
        }
    )

    flood = HeavyRainfallFloodAssessor().evaluate(df, loc)
    cyclone = CycloneStormAssessor().evaluate(df, loc)
    heat = HeatwaveExtremeTempAssessor().evaluate(df, loc)
    wind = SevereWindAssessor().evaluate(df, loc)

    for res in (flood, cyclone, heat, wind):
        assert 0.0 <= res["risk_score"] <= 1.0
        assert "score_components" in res["evidence"]
        assert "available_indicators" in res["evidence"]

    assert flood["evidence"]["consecutive_wet_hours_ge_2mm"] == 48
    assert flood["evidence"]["max_48h_rolling_precip_mm"] >= 150.0
    assert cyclone["evidence"]["gust_to_sustained_ratio"] is not None
    assert heat["evidence"]["tropical_night_detected"] is True
    assert wind["evidence"]["consecutive_strong_wind_hours"] == 8

    # Missing variable handling (no apparent_temperature_c, no gusts)
    partial_df = df.drop(columns=["apparent_temperature_c", "wind_gusts_kmh"])
    heat_partial = HeatwaveExtremeTempAssessor().evaluate(partial_df, loc)
    wind_partial = SevereWindAssessor().evaluate(partial_df, loc)
    assert "apparent_temperature_c" in heat_partial["evidence"]["unavailable_indicators"]
    assert "wind_gusts_kmh" in wind_partial["evidence"]["unavailable_indicators"]


def test_observed_vs_forecast_separation_and_scenario_and_alert_compat(client, db_session, monkeypatch) -> None:
    loc = Location(name="SepHazardCity", latitude=13.0, longitude=80.0, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [(now + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(-6, 7)]
    payload = {
        "hourly_units": {"temperature_2m": "°C", "precipitation": "mm", "wind_speed_10m": "km/h", "pressure_msl": "hPa"},
        "hourly": {
            "time": times,
            "temperature_2m": [28.0] * 7 + [42.0] * 6,
            "relative_humidity_2m": [65.0] * len(times),
            "apparent_temperature": [29.0] * 7 + [44.0] * 6,
            "precipitation": [0.0] * 7 + [20.0] * 6,
            "wind_speed_10m": [15.0] * 7 + [60.0] * 6,
            "wind_gusts_10m": [20.0] * 7 + [85.0] * 6,
            "wind_direction_10m": [180.0] * len(times),
            "pressure_msl": [1012.0] * 7 + [996.0] * 6,
            "cloud_cover": [50.0] * len(times),
            "shortwave_radiation": [200.0] * len(times),
        },
    }
    monkeypatch.setattr(
        hazard_routes._hazard_service.open_meteo,
        "fetch_forecast_and_current",
        lambda **kwargs: payload,
    )
    monkeypatch.setattr(
        hazard_routes._hazard_service.noaa_nws,
        "fetch_active_advisories",
        lambda **kwargs: {"available": False, "alerts": []},
    )

    resp = client.post(f"/api/v1/hazards/assess/{loc.id}")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["observed_assessments"]) == 4
    assert len(data["forecast_assessments"]) == 4
    assert data["window_separation"]["observed_window_hours"] == 7
    assert data["window_separation"]["forecast_window_hours"] == 6

    # AlertService compatibility
    alerts = AlertService().evaluate_and_store(db_session, loc, data["forecast_assessments"])
    assert len(alerts) >= 1

    # ScenarioService compatibility
    scen_df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2026-09-01", periods=12, freq="1h", tz="UTC"),
            "temperature_c": [28.0] * 12,
            "precipitation_mm": [2.0] * 12,
            "wind_speed_kmh": [20.0] * 12,
            "pressure_hpa": [1012.0] * 12,
        }
    )
    scen_out = ScenarioService().run_scenario(
        db_session,
        loc,
        ScenarioRequest(location_id=loc.id, baseline_hours=12, temperature_delta_c=5.0),
        baseline_df=scen_df,
    )
    assert scen_out["is_simulated"] is True
    assert len(scen_out["simulated_hazards"]) == 4


def test_historical_backtesting_and_leakage_prevention(client, db_session) -> None:
    loc = Location(name="BacktestCity", latitude=12.97, longitude=77.59, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    _seed_historical_records(db_session, loc.id, datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc), 180, base_temp=24.0)
    resp = client.get(f"/api/v1/hazards/backtest/{loc.id}?window_hours=48&max_windows=4")
    assert resp.status_code == 200
    bt = resp.json()
    assert bt["windows_evaluated"] >= 2
    for w in bt["windows"]:
        assert w["baseline_date_range"]["end_utc"] < w["window_start_utc"]
