"""Integration tests for global location services and Historical/Live/Forecast modes."""

from datetime import datetime, timedelta, timezone

from app.api.routes import explorer as explorer_routes
from app.api.routes import locations as locations_routes
from app.core.exceptions import ProviderUnavailableError


def _fake_hourly_payload(hours: int = 48, start_offset_hours: int = -24) -> dict:
    base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) + timedelta(
        hours=start_offset_hours
    )
    times = [(base + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(hours)]
    return {
        "current_units": {"temperature_2m": "°C", "precipitation": "mm", "wind_speed_10m": "km/h", "pressure_msl": "hPa"},
        "current": {
            "time": times[-1],
            "temperature_2m": 22.5,
            "relative_humidity_2m": 62,
            "apparent_temperature": 22.1,
            "precipitation": 0.0,
            "pressure_msl": 1013.2,
            "cloud_cover": 25,
            "wind_speed_10m": 14.0,
            "wind_direction_10m": 210,
            "wind_gusts_10m": 24.0,
        },
        "hourly_units": {"temperature_2m": "°C", "precipitation": "mm", "wind_speed_10m": "km/h", "pressure_msl": "hPa"},
        "hourly": {
            "time": times,
            "temperature_2m": [18.0 + (i % 12) * 0.6 for i in range(hours)],
            "relative_humidity_2m": [65.0 for _ in range(hours)],
            "apparent_temperature": [18.0 + (i % 12) * 0.6 for i in range(hours)],
            "precipitation": [0.2 if i % 6 == 0 else 0.0 for i in range(hours)],
            "pressure_msl": [1014.0 - (i % 5) * 0.3 for i in range(hours)],
            "cloud_cover": [40.0 for _ in range(hours)],
            "wind_speed_10m": [12.0 + (i % 4) for i in range(hours)],
            "wind_direction_10m": [180.0 for _ in range(hours)],
            "wind_gusts_10m": [20.0 + (i % 5) for i in range(hours)],
            "shortwave_radiation": [200.0 for _ in range(hours)],
        },
        "daily": {
            "time": ["2026-10-01", "2026-10-02"],
            "temperature_2m_max": [25.0, 26.0],
            "temperature_2m_min": [17.0, 18.0],
            "precipitation_sum": [1.2, 0.8],
            "wind_speed_10m_max": [18.0, 19.0],
            "wind_gusts_10m_max": [28.0, 30.0],
        },
    }


def test_global_location_search_save_and_compare(client, monkeypatch) -> None:
    monkeypatch.setattr(
        locations_routes._service.open_meteo,
        "search_locations",
        lambda query, count=10, db=None: [
            {
                "id": 1850147,
                "name": "Tokyo",
                "country": "Japan",
                "admin1": "Tokyo",
                "latitude": 35.6895,
                "longitude": 139.6917,
                "timezone": "Asia/Tokyo",
                "elevation": 44.0,
            }
        ],
    )

    search_resp = client.get("/api/v1/locations/search?q=Tokyo")
    assert search_resp.status_code == 200
    assert search_resp.json()[0]["country"] == "Japan"

    create_1 = client.post(
        "/api/v1/locations",
        json={
            "name": "Tokyo",
            "country": "Japan",
            "latitude": 35.6895,
            "longitude": 139.6917,
            "timezone": "Asia/Tokyo",
            "external_id": "1850147",
            "is_saved": True,
        },
    )
    assert create_1.status_code == 201
    loc1_id = create_1.json()["id"]

    create_2 = client.post("/api/v1/locations/by-coordinates?latitude=51.5074&longitude=-0.1278&name=London&is_saved=true")
    assert create_2.status_code == 201
    loc2_id = create_2.json()["id"]

    monkeypatch.setattr(
        locations_routes._service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=1, past_days=0, db=None: _fake_hourly_payload(24, -12),
    )
    cmp_resp = client.post("/api/v1/locations/compare", json={"location_ids": [loc1_id, loc2_id]})
    assert cmp_resp.status_code == 200
    assert cmp_resp.json()["locations_compared"] == 2


def test_invalid_coordinates_rejected(client) -> None:
    resp = client.post("/api/v1/locations/by-coordinates?latitude=120.0&longitude=10.0")
    assert resp.status_code == 422


def test_historical_live_and_forecast_modes(client, monkeypatch) -> None:
    loc_resp = client.post("/api/v1/locations/by-coordinates?latitude=-33.8688&longitude=151.2093&name=Sydney")
    loc_id = loc_resp.json()["id"]

    monkeypatch.setattr(
        explorer_routes._weather_service.open_meteo,
        "fetch_historical",
        lambda latitude, longitude, start_date, end_date, db=None: _fake_hourly_payload(48, -96),
    )
    monkeypatch.setattr(
        explorer_routes._weather_service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=7, past_days=1, db=None: _fake_hourly_payload(72, -24),
    )

    hist = client.get(f"/api/v1/locations/{loc_id}/historical?start_date=2026-09-01&end_date=2026-09-05")
    assert hist.status_code == 200
    hist_json = hist.json()
    assert hist_json["mode"] == "historical_explorer"
    assert hist_json["attribution"]["data_category"] == "historical_reanalysis"
    assert len(hist_json["hourly_series"]) == 48

    live = client.get(f"/api/v1/locations/{loc_id}/live")
    assert live.status_code == 200
    live_json = live.json()
    assert live_json["mode"] == "live_monitor"
    assert live_json["attribution"]["data_category"] == "latest_provider_data"
    assert "not direct physical weather station observations" in live_json["observation_distinction_note"]

    fc = client.get(f"/api/v1/locations/{loc_id}/forecast?forecast_days=3")
    assert fc.status_code == 200
    fc_json = fc.json()
    assert fc_json["mode"] == "forecast_explorer"
    assert fc_json["attribution"]["data_category"] == "model_forecast"
    assert len(fc_json["hourly_forecast"]) > 0
    assert "issue_time_utc" in fc_json["hourly_forecast"][0]
    assert "valid_time_utc" in fc_json["hourly_forecast"][0]


def test_provider_failure_returns_503_honestly(client, monkeypatch) -> None:
    loc_resp = client.post("/api/v1/locations/by-coordinates?latitude=40.7128&longitude=-74.0060&name=New+York")
    loc_id = loc_resp.json()["id"]

    def raise_unavailable(*args, **kwargs):
        raise ProviderUnavailableError("open-meteo", "Connection timeout")

    monkeypatch.setattr(
        explorer_routes._weather_service.open_meteo,
        "fetch_forecast_and_current",
        raise_unavailable,
    )
    resp = client.get(f"/api/v1/locations/{loc_id}/live")
    assert resp.status_code == 503
    assert resp.json()["error_code"] == "provider_unavailable"
