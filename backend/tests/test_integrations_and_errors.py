"""Tests for Scenario Explorer, Computer Vision ingestion, AI/ML Bridge, and invalid payloads."""

from datetime import datetime, timedelta, timezone

from app.api.routes import hazards as hazard_routes


def test_scenario_explorer_marks_simulated_and_does_not_pollute_db(client, monkeypatch) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=19.0760&longitude=72.8777&name=Mumbai").json()["id"]

    base = datetime(2026, 9, 10, 0, 0, tzinfo=timezone.utc)
    times = [(base + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(12)]
    monkeypatch.setattr(
        hazard_routes._scenario_service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=1, past_days=1, db=None: {
            "hourly_units": {"temperature_2m": "°C", "precipitation": "mm", "wind_speed_10m": "km/h", "pressure_msl": "hPa"},
            "hourly": {
                "time": times,
                "temperature_2m": [30.0] * 12,
                "relative_humidity_2m": [75.0] * 12,
                "apparent_temperature": [32.0] * 12,
                "precipitation": [5.0] * 12,
                "wind_speed_10m": [25.0] * 12,
                "wind_gusts_10m": [40.0] * 12,
                "wind_direction_10m": [220.0] * 12,
                "pressure_msl": [1008.0] * 12,
                "cloud_cover": [80.0] * 12,
                "shortwave_radiation": [150.0] * 12,
            },
        },
    )

    resp = client.post(
        "/api/v1/scenarios/run",
        json={
            "location_id": loc_id,
            "baseline_hours": 12,
            "temperature_delta_c": 4.0,
            "precipitation_multiplier": 2.5,
            "wind_delta_kmh": 20.0,
            "pressure_delta_hpa": -8.0,
            "scenario_name": "Extreme Monsoon Stress Test",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_simulated"] is True
    assert "SIMULATED SCENARIO OUTPUT" in data["simulation_disclaimer"]
    assert data["simulated_summary"]["temperature_c"]["mean"] == 34.0

    # Ensure simulated scenario did not insert fake records into weather_records
    overview = client.get("/api/v1/dashboard/overview").json()
    assert overview["counts"]["weather_records"] == 0


def test_cv_detection_ingestion_updates_storm_dna_kinematics(client) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=13.0827&longitude=80.2707&name=Chennai").json()["id"]

    det_1 = client.post(
        "/api/v1/cv/detections",
        json={
            "location_id": loc_id,
            "timestamp_utc": "2026-10-12T06:00:00Z",
            "latitude": 13.0,
            "longitude": 80.0,
            "area_sqkm": 420.0,
            "intensity_estimate": 0.6,
            "confidence": 0.88,
            "region_geojson": {
                "type": "Polygon",
                "coordinates": [[[79.9, 12.9], [80.1, 12.9], [80.1, 13.1], [79.9, 13.1], [79.9, 12.9]]],
            },
            "image_reference": "insat3d_20261012_0600.png",
        },
    )
    assert det_1.status_code == 201
    event_uid = det_1.json()["external_event_ref"]

    # Second detection 2 hours later moving north-east with stronger intensity
    det_2 = client.post(
        "/api/v1/cv/detections",
        json={
            "event_uid": event_uid,
            "location_id": loc_id,
            "timestamp_utc": "2026-10-12T08:00:00Z",
            "latitude": 13.5,
            "longitude": 80.5,
            "area_sqkm": 680.0,
            "intensity_estimate": 0.85,
            "confidence": 0.92,
            "image_reference": "insat3d_20261012_0800.png",
        },
    )
    assert det_2.status_code == 201

    dna = client.get(f"/api/v1/storm-dna/{event_uid}").json()
    assert dna["duration_hours"] == 2.0
    assert dna["trend_status"] == "growing"
    assert dna["affected_area_sqkm"] == 680.0
    assert dna["movement_speed_kmh"] > 30.0
    assert dna["movement_compass"] == "NE"
    assert len(dna["linked_cv_detections"]) == 2


def test_aiml_bridge_endpoints(client) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=52.52&longitude=13.405&name=Berlin").json()["id"]

    status_resp = client.get("/api/v1/aiml/status")
    assert status_resp.status_code == 200
    assert "scikit_learn_isolation_forest" in status_resp.json()["backend_implemented_analytics"]

    feat_resp = client.get(f"/api/v1/aiml/features/{loc_id}")
    assert feat_resp.status_code == 200
    assert feat_resp.json()["record_count"] == 0

    submit_resp = client.post(
        "/api/v1/aiml/outputs",
        json={
            "location_id": loc_id,
            "model_name": "autoencoder_v1",
            "model_version": "0.1-dev",
            "is_evaluated_model": False,
            "timestamp_utc": "2026-10-12T10:00:00Z",
            "anomaly_score": 0.81,
            "is_anomaly": True,
            "variables": ["temperature_c", "pressure_hpa"],
            "uncertainty_interval": {"lower": 0.72, "upper": 0.89},
            "explanation": "Reconstruction error exceeded development threshold.",
        },
    )
    assert submit_resp.status_code == 201
    assert submit_resp.json()["is_evaluated_model"] is False
