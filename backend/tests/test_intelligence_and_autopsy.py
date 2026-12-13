"""Tests for Anomaly Detection, Storm DNA, Hazard Intelligence, Alerts, and Forecast Autopsy Lab."""

from datetime import datetime, timedelta, timezone

import pytest

from app.api.routes import anomalies as anomaly_routes
from app.api.routes import autopsy as autopsy_routes
from app.api.routes import hazards as hazard_routes


def _build_baseline_and_extreme_payloads() -> tuple[dict, dict]:
    base_hist = datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc)
    hist_times = [(base_hist + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(72)]
    hist_payload = {
        "hourly_units": {"temperature_2m": "°C", "precipitation": "mm", "wind_speed_10m": "km/h", "pressure_msl": "hPa"},
        "hourly": {
            "time": hist_times,
            "temperature_2m": [22.0 + (i % 24) * 0.15 + (i % 5) * 0.07 for i in range(72)],
            "relative_humidity_2m": [58.0 + (i % 12) * 0.8 for i in range(72)],
            "apparent_temperature": [22.0 + (i % 24) * 0.15 for i in range(72)],
            "precipitation": [0.1 if i % 19 == 0 else 0.0 for i in range(72)],
            "wind_speed_10m": [13.0 + (i % 7) * 0.7 for i in range(72)],
            "wind_gusts_10m": [19.0 + (i % 7) * 0.9 for i in range(72)],
            "wind_direction_10m": [180.0 for _ in range(72)],
            "pressure_msl": [1013.5 + ((i % 10) - 5) * 0.25 for i in range(72)],
            "cloud_cover": [20.0 for _ in range(72)],
            "shortwave_radiation": [200.0 for _ in range(72)],
        },
    }

    base_recent = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)
    rec_times = [(base_recent + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(30)]
    temps = [23.0] * 24 + [41.5, 42.0, 42.5, 41.8, 40.5, 39.5]
    rain = [0.0] * 24 + [12.0, 28.0, 32.0, 18.0, 6.0, 2.0]
    press = [1014.0] * 24 + [1010.0, 1004.0, 998.0, 996.0, 999.0, 1003.0]
    wind = [15.0] * 24 + [45.0, 72.0, 80.0, 68.0, 50.0, 35.0]
    gust = [22.0] * 24 + [60.0, 95.0, 110.0, 88.0, 70.0, 48.0]

    recent_payload = {
        "hourly_units": {"temperature_2m": "°C", "precipitation": "mm", "wind_speed_10m": "km/h", "pressure_msl": "hPa"},
        "hourly": {
            "time": rec_times,
            "temperature_2m": temps,
            "relative_humidity_2m": [75.0 for _ in range(30)],
            "apparent_temperature": [t + 2.0 for t in temps],
            "precipitation": rain,
            "wind_speed_10m": wind,
            "wind_gusts_10m": gust,
            "wind_direction_10m": [150.0 for _ in range(30)],
            "pressure_msl": press,
            "cloud_cover": [85.0 for _ in range(30)],
            "shortwave_radiation": [100.0 for _ in range(30)],
        },
    }
    return hist_payload, recent_payload


def test_anomaly_detection_storm_dna_hazards_and_dedup_alerts(client, monkeypatch) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=25.7617&longitude=-80.1918&name=Miami").json()["id"]
    hist_payload, recent_payload = _build_baseline_and_extreme_payloads()

    monkeypatch.setattr(
        anomaly_routes._anomaly_service.open_meteo,
        "fetch_historical",
        lambda latitude, longitude, start_date, end_date, db=None: hist_payload,
    )
    monkeypatch.setattr(
        anomaly_routes._anomaly_service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=2, past_days=3, db=None: recent_payload,
    )

    anm_resp = client.post(f"/api/v1/anomalies/detect/{loc_id}")
    assert anm_resp.status_code == 200
    anomalies = anm_resp.json()
    types = {a["anomaly_type"] for a in anomalies}
    assert "thermal_excess_anomaly" in types
    assert "heavy_precipitation_anomaly" in types
    assert "barometric_wind_disturbance" in types
    assert "multivariate_isolation_forest_anomaly" in types

    dna_list = client.get(f"/api/v1/storm-dna?location_id={loc_id}").json()
    assert len(dna_list) >= 3
    dna_uid = dna_list[0]["event_uid"]
    cmp_dna = client.get(f"/api/v1/storm-dna/{dna_uid}/compare")
    assert cmp_dna.status_code == 200

    # Hazard assessment + deduplicated alerts
    monkeypatch.setattr(
        hazard_routes._hazard_service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=2, past_days=1, db=None: recent_payload,
    )
    monkeypatch.setattr(
        hazard_routes._hazard_service.noaa_nws,
        "fetch_active_advisories",
        lambda latitude, longitude, db=None: {
            "available": True,
            "provider": "noaa-nws",
            "coverage_note": "Mocked US NWS response",
            "alerts": [],
        },
    )

    haz_1 = client.post(f"/api/v1/hazards/assess/{loc_id}")
    assert haz_1.status_code == 200
    haz_data = haz_1.json()
    assert len(haz_data["analytical_assessments"]) == 4
    assert all(a["is_official_warning"] is False for a in haz_data["analytical_assessments"])

    alerts_after_first = client.get(f"/api/v1/alerts?location_id={loc_id}").json()
    assert len(alerts_after_first) >= 2
    assert all(al["is_official_warning"] is False for al in alerts_after_first)

    # Re-running immediately must NOT create duplicate active alerts
    client.post(f"/api/v1/hazards/assess/{loc_id}")
    alerts_after_second = client.get(f"/api/v1/alerts?location_id={loc_id}").json()
    assert len(alerts_after_second) == len(alerts_after_first)

    ack = client.patch(f"/api/v1/alerts/{alerts_after_first[0]['alert_uid']}/acknowledge")
    assert ack.status_code == 200
    assert ack.json()["acknowledged"] is True


def test_forecast_autopsy_lab_exact_metrics(client, monkeypatch) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=48.8566&longitude=2.3522&name=Paris").json()["id"]

    base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=10)
    times = [(base + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(6)]
    # Reference = [10, 12, 14, 16, 18, 20], Day-1 Forecast = [12, 14, 16, 18, 20, 22] -> constant +2 error
    monkeypatch.setattr(
        autopsy_routes._autopsy_service.open_meteo,
        "fetch_previous_runs",
        lambda latitude, longitude, past_days=5, forecast_days=1, db=None: {
            "hourly": {
                "time": times,
                "temperature_2m": [10.0, 12.0, 14.0, 16.0, 18.0, 20.0],
                "temperature_2m_previous_day1": [12.0, 14.0, 16.0, 18.0, 20.0, 22.0],
            }
        },
    )

    resp = client.post(
        "/api/v1/autopsy/run",
        json={"location_id": loc_id, "variable": "temperature_c", "past_days": 5, "lead_day": 1},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sample_count"] == 6
    assert data["mae"] == pytest.approx(2.0)
    assert data["rmse"] == pytest.approx(2.0)
    assert data["bias"] == pytest.approx(2.0)

    hist = client.get(f"/api/v1/autopsy/history?location_id={loc_id}")
    assert hist.status_code == 200
    assert len(hist.json()) == 1
