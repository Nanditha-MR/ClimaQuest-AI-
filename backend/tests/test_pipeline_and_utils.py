"""Unit tests for geospatial validation, unit normalization, time parsing, and data pipeline."""

from datetime import date

import pytest

from app.core.exceptions import ValidationError
from app.pipeline.cleaning import normalize_open_meteo_hourly
from app.pipeline.features import compute_seasonal_patterns, engineer_time_series_features, records_to_dataframe
from app.pipeline.validation import validate_weather_row
from app.utils.geo import bearing_deg, compass_direction, haversine_km, validate_coordinates
from app.utils.time_utils import parse_iso_utc, validate_date_range
from app.utils.units import to_celsius, to_hpa, to_kmh, to_mm


def test_coordinate_validation_and_kinematics() -> None:
    lat, lon = validate_coordinates(35.6762, 139.6503)
    assert lat == 35.6762
    assert lon == 139.6503

    with pytest.raises(ValidationError):
        validate_coordinates(95.0, 10.0)
    with pytest.raises(ValidationError):
        validate_coordinates(10.0, -181.0)

    dist = haversine_km(0.0, 0.0, 0.0, 1.0)
    assert 110.0 < dist < 112.5
    assert round(bearing_deg(0.0, 0.0, 0.0, 1.0), 1) == 90.0
    assert compass_direction(90.0) == "E"


def test_unit_conversions_preserve_none() -> None:
    assert to_celsius(300.15, "K") == 27.0
    assert to_celsius(68.0, "°F") == 20.0
    assert to_celsius(None, "K") is None
    assert to_kmh(10.0, "m/s") == 36.0
    assert to_mm(1.0, "inch") == 25.4
    assert to_hpa(101325.0, "Pa") == 1013.25


def test_time_utils_and_date_range_validation() -> None:
    ts = parse_iso_utc("2026-08-15T12:00:00Z")
    assert ts.tzinfo is not None
    assert ts.hour == 12

    with pytest.raises(ValidationError):
        parse_iso_utc("not-a-date")
    with pytest.raises(ValidationError):
        validate_date_range(date(2026, 5, 10), date(2026, 5, 1))


def test_weather_validation_nulls_impossible_values_without_fabricating() -> None:
    cleaned, flag, notes = validate_weather_row(
        {
            "temperature_c": 999.0,
            "humidity_pct": 65.0,
            "precipitation_mm": -5.0,
            "pressure_hpa": 1012.0,
        }
    )
    assert flag == "suspect_values_nulled"
    assert cleaned["temperature_c"] is None
    assert cleaned["precipitation_mm"] is None
    assert cleaned["humidity_pct"] == 65.0
    assert len(notes) == 2


def test_pipeline_cleaning_and_feature_engineering() -> None:
    sample_payload = {
        "hourly_units": {"temperature_2m": "°C", "precipitation": "mm", "wind_speed_10m": "km/h", "pressure_msl": "hPa"},
        "hourly": {
            "time": ["2026-07-01T00:00", "2026-07-01T01:00", "2026-07-01T02:00", "2026-07-01T03:00"],
            "temperature_2m": [20.0, None, 24.0, 26.0],
            "relative_humidity_2m": [70, 72, 68, 65],
            "apparent_temperature": [20.0, None, 24.5, 26.5],
            "precipitation": [0.0, 5.0, 10.0, 0.0],
            "wind_speed_10m": [12.0, 15.0, 22.0, 18.0],
            "wind_gusts_10m": [20.0, 25.0, 35.0, 28.0],
            "wind_direction_10m": [180, 190, 200, 210],
            "pressure_msl": [1014.0, 1012.0, 1009.0, 1008.0],
            "cloud_cover": [30, 80, 90, 50],
            "shortwave_radiation": [0, 0, 100, 300],
        },
    }
    rows, summary = normalize_open_meteo_hourly(sample_payload)
    assert summary["total_records"] == 4
    assert summary["missing_counts"]["temperature_c"] == 1
    assert rows[1]["temperature_c"] is None

    df = records_to_dataframe(rows)
    feat = engineer_time_series_features(df)
    assert "precip_roll_3h_sum" in feat.columns
    assert feat.loc[2, "precip_roll_3h_sum"] == pytest.approx(15.0)
    assert feat.loc[3, "pressure_drop_3h"] == pytest.approx(6.0)

    seasonal = compute_seasonal_patterns(df)
    assert len(seasonal) == 1
    assert seasonal[0]["month"] == 7
