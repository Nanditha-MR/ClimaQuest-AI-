"""Regression tests for Open-Meteo 429 rate-limit handling, stale-cache fallback, and degraded DB fallback."""

from datetime import timedelta
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.exceptions import ProviderUnavailableError
from app.db.base import Base
from app.models.location import Location
from app.models.weather import ApiCache, WeatherRecord
from app.providers.base import BaseWeatherProvider, clear_provider_cooldowns
from app.providers.nasa import NASAPowerProvider
from app.providers.open_meteo import OpenMeteoProvider
from app.services.weather_service import WeatherService
from app.utils.time_utils import utc_now


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        clear_provider_cooldowns()
        yield session
    finally:
        clear_provider_cooldowns()
        session.close()


class _SequenceMockClient:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls += 1
        idx = min(self.calls - 1, len(self._responses) - 1)
        return self._responses[idx]


def test_429_retry_after_and_exponential_backoff_recovery(db_session):
    req = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    client = _SequenceMockClient(
        [
            httpx.Response(429, headers={"Retry-After": "2"}, request=req),
            httpx.Response(200, json={"current": {"temperature_2m": 27.5}}, request=req),
        ]
    )
    provider = BaseWeatherProvider(http_client=client)
    provider.provider_key = "open-meteo-test-retry"

    with patch("app.providers.base.time.sleep") as mock_sleep:
        payload = provider.get_json("https://api.open-meteo.com/v1/forecast", params={"q": "1"}, db=db_session)

    assert payload["current"]["temperature_2m"] == 27.5
    assert client.calls == 2
    mock_sleep.assert_called_once()
    assert mock_sleep.call_args[0][0] >= 2.0


def test_stale_cache_served_on_429_and_during_cooldown(db_session):
    req = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    client = _SequenceMockClient(
        [
            httpx.Response(429, headers={"Retry-After": "45"}, request=req),
        ]
    )
    provider = BaseWeatherProvider(http_client=client)
    provider.provider_key = "open-meteo-test-stale"

    url = "https://api.open-meteo.com/v1/forecast"
    params = {"latitude": 12.97, "longitude": 77.59}
    cache_key = provider._build_cache_key(url, params)
    expired_at = utc_now() - timedelta(minutes=10)
    db_session.add(
        ApiCache(
            cache_key=cache_key,
            payload_json={"current": {"temperature_2m": 25.4}},
            created_at_utc=expired_at - timedelta(minutes=15),
            expires_at_utc=expired_at,
        )
    )
    db_session.commit()

    with patch("app.providers.base.time.sleep"):
        first = provider.get_json(url, params=params, db=db_session)
        calls_after_first = client.calls
        second = provider.get_json(url, params=params, db=db_session)

    assert first["current"]["temperature_2m"] == 25.4
    assert first["_cache_meta"]["is_stale"] is True
    assert second["current"]["temperature_2m"] == 25.4
    assert second["_cache_meta"]["is_stale"] is True
    assert client.calls == calls_after_first  # Cooldown prevented hammering upstream


def test_live_monitor_degraded_fallback_never_uses_historical_reanalysis(db_session):
    loc = Location(
        name="Bengaluru",
        country="India",
        latitude=12.9716,
        longitude=77.5946,
        timezone="Asia/Kolkata",
    )
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    # Insert ONLY historical_reanalysis data first -> must NOT be returned as live weather!
    db_session.add(
        WeatherRecord(
            location_id=loc.id,
            timestamp_utc=utc_now() - timedelta(days=5),
            source_provider="open-meteo-archive",
            data_category="historical_reanalysis",
            resolution="hourly",
            temperature_c=19.0,
        )
    )
    db_session.commit()

    req = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    failing_client = _SequenceMockClient([httpx.Response(429, headers={"Retry-After": "30"}, request=req)])
    om = OpenMeteoProvider(http_client=failing_client)
    om.provider_key = "open-meteo-test-live-fallback"
    failing_nasa = NASAPowerProvider(http_client=failing_client)
    failing_nasa.provider_key = "nasa-power-test-failing"
    svc = WeatherService(open_meteo=om, nasa_power=failing_nasa)

    with patch("app.providers.base.time.sleep"):
        with pytest.raises(ProviderUnavailableError):
            svc.get_live_monitor(db_session, loc)

    # Now insert stored latest_provider_data -> should be served as cached_degraded
    db_session.add(
        WeatherRecord(
            location_id=loc.id,
            timestamp_utc=utc_now() - timedelta(hours=1),
            source_provider="open-meteo-forecast",
            data_category="latest_provider_data",
            resolution="hourly",
            temperature_c=28.2,
            humidity_pct=45.0,
            wind_speed_kmh=11.0,
            pressure_hpa=1012.0,
        )
    )
    db_session.commit()

    res = svc.get_live_monitor(db_session, loc)
    assert res["data_status"] == "cached_degraded"
    assert res["latest_provider_conditions"]["temperature_c"] == 28.2
    assert len(res["recent_24h_series"]) == 1


def test_live_monitor_nasa_power_delayed_fallback_when_empty_cache(db_session):
    loc = Location(
        name="Bengaluru",
        country="India",
        latitude=12.9716,
        longitude=77.5946,
        timezone="Asia/Kolkata",
    )
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    om_req = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    failing_om = _SequenceMockClient([httpx.Response(429, headers={"Retry-After": "30"}, request=om_req)])
    om = OpenMeteoProvider(http_client=failing_om)
    om.provider_key = "open-meteo-test-nasa-fallback"

    nasa_req = httpx.Request("GET", "https://power.larc.nasa.gov/api/temporal/daily/point")
    nasa_payload = {
        "properties": {
            "parameter": {
                "T2M": {"20261229": 24.5},
                "PRECTOTCORR": {"20261229": 0.4},
                "WS10M": {"20261229": 3.0},
                "RH2M": {"20261229": 58.0},
            }
        }
    }
    nasa_client = _SequenceMockClient([httpx.Response(200, json=nasa_payload, request=nasa_req)])
    nasa = NASAPowerProvider(http_client=nasa_client)
    nasa.provider_key = "nasa-power-test-ok"

    svc = WeatherService(open_meteo=om, nasa_power=nasa)
    with patch("app.providers.base.time.sleep"):
        res = svc.get_live_monitor(db_session, loc)

    assert res["data_status"] == "delayed_fallback"
    assert res["attribution"].provider == "nasa-power"
    assert res["attribution"].data_category == "delayed_satellite_meteorology"
    assert res["latest_provider_conditions"]["temperature_c"] == 24.5
    assert res["latest_provider_conditions"]["pressure_hpa"] is None
    assert res["recent_24h_series"] == []


def test_historical_explorer_nasa_power_fallback(db_session):
    from datetime import date

    loc = Location(
        name="Bengaluru",
        country="India",
        latitude=12.9716,
        longitude=77.5946,
        timezone="Asia/Kolkata",
    )
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    om_req = httpx.Request("GET", "https://archive-api.open-meteo.com/v1/archive")
    failing_om = _SequenceMockClient([httpx.Response(429, headers={"Retry-After": "30"}, request=om_req)])
    om = OpenMeteoProvider(http_client=failing_om)
    om.provider_key = "open-meteo-test-hist-fallback"

    nasa_req = httpx.Request("GET", "https://power.larc.nasa.gov/api/temporal/daily/point")
    nasa_payload = {
        "properties": {
            "parameter": {
                "T2M": {"20261221": 21.0, "20261222": 22.0},
                "PRECTOTCORR": {"20261221": 0.2, "20261222": 0.0},
                "WS10M": {"20261221": 2.5, "20261222": 3.0},
                "RH2M": {"20261221": 70.0, "20261222": 65.0},
            }
        }
    }
    nasa_client = _SequenceMockClient([httpx.Response(200, json=nasa_payload, request=nasa_req)])
    nasa = NASAPowerProvider(http_client=nasa_client)
    nasa.provider_key = "nasa-power-test-hist-ok"

    svc = WeatherService(open_meteo=om, nasa_power=nasa)
    with patch("app.providers.base.time.sleep"):
        res = svc.get_historical_explorer(db_session, loc, date(2026, 12, 21), date(2026, 12, 22))

    assert res["attribution"].provider == "nasa-power"
    assert res["attribution"].data_category == "historical_satellite_daily"
    assert res["quality_summary"]["total_records"] == 2
    assert len(res["hourly_series"]) == 2


def test_expired_cache_refresh_updates_without_integrity_error(db_session):
    req = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    client = _SequenceMockClient(
        [
            httpx.Response(200, json={"current": {"temperature_2m": 31.2}}, request=req),
        ]
    )
    provider = BaseWeatherProvider(http_client=client)
    provider.provider_key = "open-meteo-test-refresh"

    url = "https://api.open-meteo.com/v1/forecast"
    params = {"latitude": 12.97, "longitude": 77.59}
    cache_key = provider._build_cache_key(url, params)
    expired_at = utc_now() - timedelta(minutes=10)
    db_session.add(
        ApiCache(
            cache_key=cache_key,
            payload_json={"current": {"temperature_2m": 22.0}},
            created_at_utc=expired_at - timedelta(minutes=15),
            expires_at_utc=expired_at,
        )
    )
    db_session.commit()

    payload = provider.get_json(url, params=params, db=db_session)
    assert payload["current"]["temperature_2m"] == 31.2
    row = db_session.query(ApiCache).filter(ApiCache.cache_key == cache_key).first()
    assert row is not None
    assert row.payload_json["current"]["temperature_2m"] == 31.2
