"""Regression tests for Storm DNA UID resolution, enrichment, warnings, uncertainty, and full E2E."""

from datetime import datetime, timedelta, timezone

import pytest

from app.api.routes import anomalies as anomaly_routes
from app.api.routes import autopsy as autopsy_routes
from app.api.routes import explorer as explorer_routes
from app.api.routes import hazards as hazard_routes
from app.api.routes import intelligence_extra as extra_routes
from app.api.routes import locations as locations_routes
from app.models.weather import ForecastRun
from tests.test_intelligence_and_autopsy import _build_baseline_and_extreme_payloads


def test_storm_dna_lookup_and_compare_by_both_uids_plus_404_and_dedup(client, monkeypatch) -> None:
    loc_id = client.post(
        "/api/v1/locations/by-coordinates?latitude=12.9716&longitude=77.5946&name=Bengaluru"
    ).json()["id"]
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

    detect_1 = client.post(f"/api/v1/anomalies/detect/{loc_id}")
    assert detect_1.status_code == 200
    events_1 = detect_1.json()
    assert len(events_1) >= 2
    first = events_1[0]
    anm_uid = first["event_uid"]
    dna_uid = first["storm_dna_uid"]
    assert anm_uid.startswith("ANM-")
    assert dna_uid is not None and dna_uid.startswith("DNA-")

    # Anomaly list and detail endpoints must also expose storm_dna_uid
    assert client.get(f"/api/v1/anomalies/{anm_uid}").json()["storm_dna_uid"] == dna_uid
    assert any(a["storm_dna_uid"] == dna_uid for a in client.get(f"/api/v1/anomalies?location_id={loc_id}").json())

    # Lookup by DNA UID
    by_dna = client.get(f"/api/v1/storm-dna/{dna_uid}")
    assert by_dna.status_code == 200
    assert by_dna.json()["event_uid"] == dna_uid
    assert by_dna.json()["linked_anomaly_uid"] == anm_uid

    # Lookup by linked ANM UID (regression test for the reported 404 bug!)
    by_anm = client.get(f"/api/v1/storm-dna/{anm_uid}")
    assert by_anm.status_code == 200
    assert by_anm.json()["event_uid"] == dna_uid
    assert by_anm.json()["linked_anomaly_uid"] == anm_uid

    # Compare by BOTH DNA UID and ANM UID
    cmp_dna = client.get(f"/api/v1/storm-dna/{dna_uid}/compare")
    cmp_anm = client.get(f"/api/v1/storm-dna/{anm_uid}/compare")
    assert cmp_dna.status_code == 200
    assert cmp_anm.status_code == 200
    assert cmp_dna.json()["target_event_uid"] == dna_uid
    assert cmp_anm.json()["target_event_uid"] == dna_uid

    # Nonexistent identifiers must return HTTP 404
    assert client.get("/api/v1/storm-dna/ANM-999-DOESNOTEXIST").status_code == 404
    assert client.get("/api/v1/storm-dna/DNA-999-DOESNOTEXIST").status_code == 404
    assert client.get("/api/v1/storm-dna/ANM-999-DOESNOTEXIST/compare").status_code == 404

    # Re-running anomaly detection on the same window must deduplicate rather than duplicate rows
    client.post(f"/api/v1/anomalies/detect/{loc_id}")
    all_anomalies = client.get(f"/api/v1/anomalies?location_id={loc_id}").json()
    assert len(all_anomalies) == len(events_1)

    # Event evolution endpoint accepts both ANM and DNA UIDs
    evo_anm = client.get(f"/api/v1/events/{anm_uid}/evolution")
    evo_dna = client.get(f"/api/v1/events/{dna_uid}/evolution")
    assert evo_anm.status_code == 200
    assert evo_dna.status_code == 200
    assert evo_anm.json()["storm_dna"]["event_uid"] == dna_uid


def test_location_metadata_enrichment_update_and_delete(client, monkeypatch) -> None:
    monkeypatch.setattr(
        locations_routes._service.open_meteo,
        "search_locations",
        lambda query, count=5, db=None: [
            {
                "id": 1277333,
                "name": "Bengaluru",
                "country": "India",
                "admin1": "Karnataka",
                "latitude": 12.97194,
                "longitude": 77.59369,
                "timezone": "Asia/Kolkata",
                "elevation": 920.0,
            }
        ],
    )
    created = client.post(
        "/api/v1/locations/by-coordinates?latitude=12.9716&longitude=77.5946&name=Bengaluru&is_saved=true"
    )
    assert created.status_code == 201
    loc = created.json()
    assert loc["country"] == "India"
    assert loc["admin1"] == "Karnataka"
    assert loc["timezone"] == "Asia/Kolkata"
    assert loc["elevation_m"] == 920.0

    updated = client.patch(f"/api/v1/locations/{loc['id']}", json={"name": "Bengaluru HQ", "is_saved": False})
    assert updated.status_code == 200
    assert updated.json()["name"] == "Bengaluru HQ"
    assert updated.json()["is_saved"] is False

    deleted = client.delete(f"/api/v1/locations/{loc['id']}")
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/locations/{loc['id']}").status_code == 404


def test_readiness_warning_registry_and_data_quality(client, monkeypatch) -> None:
    ready = client.get("/api/v1/health/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert "gdacs" in ready.json()["providers"]

    sources = client.get("/api/v1/warnings/sources")
    assert sources.status_code == 200
    keys = {s["source_key"] for s in sources.json()}
    assert {"noaa-nws", "gdacs", "meteoalarm", "wmo-cap"}.issubset(keys)

    monkeypatch.setattr(
        extra_routes,
        "fetch_combined_advisories",
        lambda lat, lon, db=None: {
            "official_national_warnings": {"available": False, "alerts": []},
            "supplementary_global_events": {"available": True, "events": []},
            "coverage_disclaimer": "Coverage disclaimer present.",
        },
    )
    adv = client.get("/api/v1/warnings/advisories?latitude=12.9716&longitude=77.5946")
    assert adv.status_code == 200
    assert "official_national_warnings" in adv.json()


def test_forecast_uncertainty_honest_single_vs_multi_run(client, db_session) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=35.6895&longitude=139.6917&name=Tokyo").json()["id"]

    # Zero / single run -> honestly reports insufficient data
    empty = client.get(f"/api/v1/locations/{loc_id}/uncertainty?variable=temperature_c")
    assert empty.status_code == 200
    assert empty.json()["model_disagreement_available"] is False
    assert empty.json()["agreement_level"] == "insufficient_data"

    # Insert 2 distinct forecast runs sharing the same valid times
    issue_1 = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    issue_2 = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
    valid_1 = datetime(2026, 10, 2, 0, 0, tzinfo=timezone.utc)
    valid_2 = datetime(2026, 10, 2, 6, 0, tzinfo=timezone.utc)

    db_session.add_all(
        [
            ForecastRun(
                location_id=loc_id, source_provider="open-meteo", model_name="run_a",
                issue_time_utc=issue_1, valid_time_utc=valid_1, lead_time_hours=24, temperature_c=20.0,
            ),
            ForecastRun(
                location_id=loc_id, source_provider="open-meteo", model_name="run_b",
                issue_time_utc=issue_2, valid_time_utc=valid_1, lead_time_hours=12, temperature_c=22.0,
            ),
            ForecastRun(
                location_id=loc_id, source_provider="open-meteo", model_name="run_a",
                issue_time_utc=issue_1, valid_time_utc=valid_2, lead_time_hours=30, temperature_c=23.0,
            ),
            ForecastRun(
                location_id=loc_id, source_provider="open-meteo", model_name="run_b",
                issue_time_utc=issue_2, valid_time_utc=valid_2, lead_time_hours=18, temperature_c=23.4,
            ),
        ]
    )
    db_session.commit()

    multi = client.get(f"/api/v1/locations/{loc_id}/uncertainty?variable=temperature_c")
    assert multi.status_code == 200
    data = multi.json()
    assert data["model_disagreement_available"] is True
    assert data["distinct_forecast_runs"] == 2
    assert data["summary"]["overlapping_valid_hours"] == 2
    assert data["summary"]["mean_std_dev"] == pytest.approx(0.6)


def test_full_end_to_end_backend_workflow(client, monkeypatch) -> None:
    hist_payload, recent_payload = _build_baseline_and_extreme_payloads()

    # Shared mocks for deterministic offline E2E test
    monkeypatch.setattr(
        locations_routes._service.open_meteo,
        "search_locations",
        lambda query, count=10, db=None: [
            {
                "id": 2643743, "name": "London", "country": "United Kingdom",
                "admin1": "England", "latitude": 51.5085, "longitude": -0.1257,
                "timezone": "Europe/London", "elevation": 25.0,
            }
        ],
    )
    monkeypatch.setattr(
        explorer_routes._weather_service.open_meteo,
        "fetch_historical",
        lambda latitude, longitude, start_date, end_date, db=None: hist_payload,
    )
    monkeypatch.setattr(
        explorer_routes._weather_service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=7, past_days=1, db=None: recent_payload,
    )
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
    monkeypatch.setattr(
        hazard_routes._hazard_service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=2, past_days=1, db=None: recent_payload,
    )
    monkeypatch.setattr(
        hazard_routes._hazard_service.noaa_nws,
        "fetch_active_advisories",
        lambda latitude, longitude, db=None: {"available": False, "alerts": []},
    )
    monkeypatch.setattr(
        hazard_routes._scenario_service.open_meteo,
        "fetch_forecast_and_current",
        lambda latitude, longitude, forecast_days=1, past_days=1, db=None: recent_payload,
    )
    base_fc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=8)
    times_fc = [(base_fc + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(6)]
    monkeypatch.setattr(
        autopsy_routes._autopsy_service.open_meteo,
        "fetch_previous_runs",
        lambda latitude, longitude, past_days=5, forecast_days=1, db=None: {
            "hourly": {
                "time": times_fc,
                "temperature_2m": [15.0, 16.0, 17.0, 18.0, 19.0, 20.0],
                "temperature_2m_previous_day1": [16.0, 17.0, 18.0, 19.0, 20.0, 21.0],
            }
        },
    )

    # 1. Search -> 2. Create -> 3. Historical -> 4. Live -> 5. Forecast
    search = client.get("/api/v1/locations/search?q=London").json()
    loc_id = client.post("/api/v1/locations", json={**search[0], "is_saved": True}).json()["id"]
    assert client.get(f"/api/v1/locations/{loc_id}/historical?start_date=2026-08-01&end_date=2026-08-04").status_code == 200
    assert client.get(f"/api/v1/locations/{loc_id}/live").status_code == 200
    assert client.get(f"/api/v1/locations/{loc_id}/forecast?forecast_days=2").status_code == 200

    # 6. Data quality report
    dq = client.get(f"/api/v1/data-quality/{loc_id}").json()
    assert dq["total_records"] > 0

    # 7. Anomaly detection -> 8. Storm DNA by ANM & DNA -> 9. Compare
    anomalies = client.post(f"/api/v1/anomalies/detect/{loc_id}").json()
    assert len(anomalies) >= 2
    anm_uid = anomalies[0]["event_uid"]
    dna_uid = anomalies[0]["storm_dna_uid"]
    assert client.get(f"/api/v1/storm-dna/{anm_uid}").json()["event_uid"] == dna_uid
    assert client.get(f"/api/v1/storm-dna/{dna_uid}").json()["event_uid"] == dna_uid
    assert client.get(f"/api/v1/storm-dna/{anm_uid}/compare").status_code == 200

    # 10. Hazards & alerts -> 11. Evolution -> 12. Scenario -> 13. Autopsy -> 14. Overview
    assert len(client.post(f"/api/v1/hazards/assess/{loc_id}").json()["analytical_assessments"]) == 4
    assert len(client.get(f"/api/v1/alerts?location_id={loc_id}").json()) >= 1
    assert len(client.get(f"/api/v1/events/evolution?location_id={loc_id}").json()) >= 2
    assert client.post("/api/v1/scenarios/run", json={"location_id": loc_id, "temperature_delta_c": 2.0}).json()["is_simulated"] is True
    assert client.post("/api/v1/autopsy/run", json={"location_id": loc_id, "variable": "temperature_c"}).json()["mae"] == pytest.approx(1.0)
    assert client.get("/api/v1/dashboard/overview").status_code == 200
