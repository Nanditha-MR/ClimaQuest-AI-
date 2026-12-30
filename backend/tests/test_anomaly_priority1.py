"""Priority 1 tests: observed/forecast separation, Isolation Forest attribution, and empirical strength."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from app.api.routes import anomalies as anomaly_routes
from app.core.exceptions import InsufficientDataError
from app.models.location import Location
from app.services.anomaly_service import AnomalyService


def _make_hist_df(rows: int = 60, constant_humidity: bool = False) -> pd.DataFrame:
    base = datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc)
    return pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(base, periods=rows, freq="1h", tz="UTC"),
            "temperature_c": [22.0 + (i % 24) * 0.12 for i in range(rows)],
            "humidity_pct": [60.0 if constant_humidity else 58.0 + (i % 10) * 0.8 for i in range(rows)],
            "precipitation_mm": [0.1 if i % 20 == 0 else 0.0 for i in range(rows)],
            "wind_speed_kmh": [14.0 + (i % 6) * 0.6 for i in range(rows)],
            "pressure_hpa": [1013.5 + ((i % 8) - 4) * 0.25 for i in range(rows)],
        }
    )


def _make_recent_df(
    start: datetime,
    rows: int = 30,
    extreme_last_n: int = 6,
    with_missing: bool = False,
) -> pd.DataFrame:
    normal_n = rows - extreme_last_n
    temps = [22.5] * normal_n + [42.0] * extreme_last_n
    rain = [0.0] * normal_n + [25.0] * extreme_last_n
    wind = [15.0] * normal_n + [78.0] * extreme_last_n
    press = [1013.5] * normal_n + [996.0] * extreme_last_n
    humid = [62.0] * normal_n + [85.0] * extreme_last_n
    if with_missing and rows > 3:
        temps[1] = None
        press[2] = None
    return pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(start, periods=rows, freq="1h", tz="UTC"),
            "temperature_c": temps,
            "humidity_pct": humid,
            "precipitation_mm": rain,
            "wind_speed_kmh": wind,
            "pressure_hpa": press,
        }
    )


def test_observed_and_forecast_separation_excludes_future_anomalies(db_session) -> None:
    loc = Location(name="SeparationCity", latitude=10.0, longitude=20.0, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    ref_now = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)
    hist_df = _make_hist_df(72)

    # Normal observed hours (<= ref_now), extreme spike ONLY in future forecast hours (> ref_now)
    past_df = _make_recent_df(ref_now - timedelta(hours=23), rows=24, extreme_last_n=0)
    future_df = _make_recent_df(ref_now + timedelta(hours=1), rows=12, extreme_last_n=12)
    combined_df = pd.concat([past_df, future_df], ignore_index=True)

    svc = AnomalyService()
    events = svc.evaluate_dataframes(db_session, loc, hist_df, combined_df, reference_time_utc=ref_now)
    assert events == []

    # Pure future-only DataFrame must raise InsufficientDataError
    with pytest.raises(InsufficientDataError):
        svc.evaluate_dataframes(db_session, loc, hist_df, future_df, reference_time_utc=ref_now)


def test_fetch_baseline_and_recent_splits_past_and_future(db_session, monkeypatch) -> None:
    loc = Location(name="SplitCity", latitude=12.0, longitude=77.0, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    svc = AnomalyService()
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    times = [(now + timedelta(hours=offset)).strftime("%Y-%m-%dT%H:%M") for offset in range(-10, 6)]

    monkeypatch.setattr(
        svc.open_meteo,
        "fetch_historical",
        lambda **kwargs: {"hourly": {"time": [], "temperature_2m": []}},
    )
    monkeypatch.setattr(
        svc.open_meteo,
        "fetch_forecast_and_current",
        lambda **kwargs: {
            "hourly": {
                "time": times,
                "temperature_2m": [25.0] * len(times),
                "relative_humidity_2m": [60.0] * len(times),
                "precipitation": [0.0] * len(times),
                "wind_speed_10m": [10.0] * len(times),
                "pressure_msl": [1013.0] * len(times),
            }
        },
    )

    _, observed_df, forecast_df = svc._fetch_baseline_and_recent(db_session, loc, baseline_days=30)
    assert len(observed_df) == 11  # offsets -10..0
    assert len(forecast_df) == 5   # offsets +1..+5


def test_isolation_forest_feature_attribution_and_zero_std_and_missing(db_session) -> None:
    loc = Location(name="AttributionCity", latitude=15.0, longitude=75.0, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    ref_now = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)
    hist_df = _make_hist_df(72, constant_humidity=True)
    recent_df = _make_recent_df(ref_now - timedelta(hours=29), rows=30, extreme_last_n=6, with_missing=True)

    svc = AnomalyService()
    events = svc.evaluate_dataframes(db_session, loc, hist_df, recent_df, reference_time_utc=ref_now)
    iso_events = [e for e in events if e.anomaly_type == "multivariate_isolation_forest_anomaly"]
    assert len(iso_events) == 1

    ctx = iso_events[0].historical_context_json
    contrib = ctx["top_contributing_features"]
    assert len(contrib) == 5
    # Non-zero std features ranked first by |standardized_deviation|
    non_zero = [c for c in contrib if c["standardized_deviation"] is not None]
    assert abs(non_zero[0]["standardized_deviation"]) >= abs(non_zero[-1]["standardized_deviation"])
    # Zero-std humidity_pct handled safely without NaN/crash
    hum = next(c for c in contrib if c["feature"] == "humidity_pct")
    assert hum["zero_reference_variance"] is True
    assert hum["standardized_deviation"] is None
    # Empirical strength bounds [0, 1] and no hardcoded 0.74
    assert 0.0 <= iso_events[0].confidence <= 1.0
    assert ctx["score_type"] == "empirical_percentile_rank"


def test_insufficient_training_rows_skips_isolation_forest_without_leakage(db_session) -> None:
    loc = Location(name="SmallHistCity", latitude=18.0, longitude=72.0, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    ref_now = datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc)
    # Only 30 historical rows (< 48 required for Isolation Forest)
    hist_df = _make_hist_df(30)
    recent_df = _make_recent_df(ref_now - timedelta(hours=29), rows=30, extreme_last_n=6)

    svc = AnomalyService()
    events = svc.evaluate_dataframes(db_session, loc, hist_df, recent_df, reference_time_utc=ref_now)
    assert all(e.anomaly_type != "multivariate_isolation_forest_anomaly" for e in events)
    # Statistical detectors still run and report bounded strength
    assert len(events) >= 1
    for ev in events:
        assert 0.0 <= ev.confidence <= 1.0
        assert "score_type" in ev.historical_context_json


def test_api_anomaly_response_exposes_attribution_and_empirical_strength(client, monkeypatch) -> None:
    loc_id = client.post(
        "/api/v1/locations/by-coordinates?latitude=35.6895&longitude=139.6917&name=Tokyo"
    ).json()["id"]

    hist_df = _make_hist_df(72)
    ref_now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    recent_df = _make_recent_df(ref_now - timedelta(hours=29), rows=30, extreme_last_n=6)

    monkeypatch.setattr(
        anomaly_routes._anomaly_service,
        "_fetch_baseline_and_recent",
        lambda db, location, baseline_days=30: (hist_df, recent_df, pd.DataFrame()),
    )

    resp = client.post(f"/api/v1/anomalies/detect/{loc_id}")
    assert resp.status_code == 200
    items = resp.json()
    iso = next(i for i in items if i["anomaly_type"] == "multivariate_isolation_forest_anomaly")
    assert iso["storm_dna_uid"] is not None
    assert iso["top_contributing_features"] is not None
    assert iso["score_type"] == "empirical_percentile_rank"
    assert 0.0 <= iso["anomaly_strength"] <= 1.0
