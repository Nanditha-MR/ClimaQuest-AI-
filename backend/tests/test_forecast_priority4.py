"""Priority 4 tests: Forecast Autopsy, multi-lead, safe MAPE, anti-leakage, dedup, and uncertainty."""

from datetime import datetime, timedelta, timezone

import pytest

from app.api.routes import autopsy as autopsy_routes
from app.models.intelligence import ForecastVerification
from app.models.location import Location
from app.models.weather import ForecastRun, WeatherRecord
from app.services.autopsy_service import AutopsyService


def test_autopsy_anti_leakage_lead_buckets_ref_category_and_dedup(db_session) -> None:
    loc = Location(name="AutopsyCity", latitude=12.97, longitude=77.59, timezone="UTC")
    db_session.add(loc)
    db_session.commit()
    db_session.refresh(loc)

    cutoff = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)

    # Seed historical_reanalysis AND latest_provider_data (must prefer historical_reanalysis without mixing)
    obs_rows = []
    fc_rows = []
    for i in range(10):
        v_ts = cutoff - timedelta(hours=9 - i)  # 10 hours up to cutoff
        obs_rows.append(
            WeatherRecord(
                location_id=loc.id,
                source_provider="open-meteo-archive",
                data_category="historical_reanalysis",
                resolution="hourly",
                timestamp_utc=v_ts,
                temperature_c=20.0 + i,
            )
        )
        # Valid 12h lead forecast (0-24h bucket)
        fc_rows.append(
            ForecastRun(
                location_id=loc.id,
                source_provider="open-meteo",
                model_name="open-meteo-best-match",
                issue_time_utc=v_ts - timedelta(hours=12),
                valid_time_utc=v_ts,
                lead_time_hours=12.0,
                temperature_c=21.0 + i,  # constant +1.0 error
            )
        )
        # Valid 36h lead forecast (24-48h bucket)
        fc_rows.append(
            ForecastRun(
                location_id=loc.id,
                source_provider="open-meteo",
                model_name="open-meteo-best-match",
                issue_time_utc=v_ts - timedelta(hours=36),
                valid_time_utc=v_ts,
                lead_time_hours=36.0,
                temperature_c=22.0 + i,  # constant +2.0 error
            )
        )

    # Invalid forecast issued AFTER valid_time (must be excluded by anti-leakage!)
    fc_rows.append(
        ForecastRun(
            location_id=loc.id,
            source_provider="open-meteo",
            model_name="open-meteo-best-match",
            issue_time_utc=cutoff + timedelta(hours=1),
            valid_time_utc=cutoff,
            lead_time_hours=-1.0,
            temperature_c=99.0,
        )
    )
    # Pending future forecast (valid_time > cutoff, must be counted in pending_future_count, not verified)
    fc_rows.append(
        ForecastRun(
            location_id=loc.id,
            source_provider="open-meteo",
            model_name="open-meteo-best-match",
            issue_time_utc=cutoff - timedelta(hours=6),
            valid_time_utc=cutoff + timedelta(hours=6),
            lead_time_hours=12.0,
            temperature_c=25.0,
        )
    )

    db_session.add_all(obs_rows + fc_rows)
    db_session.commit()

    svc = AutopsyService()
    res1 = svc.run_autopsy(db_session, loc, variable="temperature_c", cutoff_utc=cutoff)
    assert res1["reference_data_category"] == "historical_reanalysis"
    assert res1["sample_count"] == 20
    assert res1["pending_future_count"] == 1
    assert res1["mae"] == pytest.approx(1.5)
    assert res1["mape"] is not None and res1["mape"] > 0.0

    # Lead-time bucket verification
    bd = res1["lead_time_breakdown"]
    assert bd["0-24h"]["sample_count"] == 10
    assert bd["0-24h"]["mae"] == pytest.approx(1.0)
    assert bd["24-48h"]["sample_count"] == 10
    assert bd["24-48h"]["mae"] == pytest.approx(2.0)
    assert bd["48-72h"]["status"] == "insufficient_data"

    # Persistence deduplication: re-running identical verification must NOT add a duplicate row
    res2 = svc.run_autopsy(db_session, loc, variable="temperature_c", cutoff_utc=cutoff)
    assert res2["sample_count"] == 20
    count_rows = db_session.query(ForecastVerification).filter(ForecastVerification.location_id == loc.id).count()
    assert count_rows == 1


def test_safe_mape_skips_near_zero_observations() -> None:
    metrics = AutopsyService.compute_error_metrics(
        forecasts=[1.0, 2.0, 0.5],
        observations=[0.0, 0.2, 0.0],
    )
    assert metrics["mape"] is None
    assert "MAPE unavailable" in metrics["mape_note"]

    mixed = AutopsyService.compute_error_metrics(
        forecasts=[1.0, 12.0],
        observations=[0.0, 10.0],
    )
    assert mixed["mape"] == pytest.approx(20.0)


def test_multi_lead_comparison_24h_48h_72h_and_missing_provider_var(client, db_session, monkeypatch) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=35.68&longitude=139.69&name=Tokyo").json()["id"]

    base = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=8)
    times = [(base + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(6)]
    monkeypatch.setattr(
        autopsy_routes._autopsy_service.open_meteo,
        "fetch_previous_runs",
        lambda **kwargs: {
            "hourly": {
                "time": times,
                "temperature_2m": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
                "temperature_2m_previous_day1": [11.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                "temperature_2m_previous_day2": [12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
                # Intentionally omit temperature_2m_previous_day3 to verify honest insufficient_data handling
            }
        },
    )

    resp = client.get(f"/api/v1/autopsy/multi-lead/{loc_id}?variable=temperature_c&past_days=5")
    assert resp.status_code == 200
    data = resp.json()
    leads = data["previous_runs_by_lead"]
    assert leads["24h"]["status"] == "verified"
    assert leads["24h"]["mae"] == pytest.approx(1.0)
    assert leads["48h"]["status"] == "verified"
    assert leads["48h"]["mae"] == pytest.approx(2.0)
    assert leads["72h"]["status"] == "insufficient_data"


def test_uncertainty_distinguishes_same_model_revisions_from_independent_models(client, db_session) -> None:
    loc_id = client.post("/api/v1/locations/by-coordinates?latitude=19.07&longitude=72.87&name=Mumbai").json()["id"]

    v1 = datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc)
    v2 = datetime(2026, 12, 20, 6, 0, tzinfo=timezone.utc)

    # Case A: Two issue times of the SAME model -> run_to_run_revision_spread (model_disagreement_available = False)
    db_session.add_all(
        [
            ForecastRun(
                location_id=loc_id, source_provider="open-meteo", model_name="open-meteo-best-match",
                issue_time_utc=v1 - timedelta(hours=24), valid_time_utc=v1, lead_time_hours=24.0, temperature_c=26.0,
            ),
            ForecastRun(
                location_id=loc_id, source_provider="open-meteo", model_name="open-meteo-best-match",
                issue_time_utc=v1 - timedelta(hours=12), valid_time_utc=v1, lead_time_hours=12.0, temperature_c=27.0,
            ),
        ]
    )
    db_session.commit()

    rev_resp = client.get(f"/api/v1/locations/{loc_id}/uncertainty?variable=temperature_c").json()
    assert rev_resp["independent_model_count"] == 1
    assert rev_resp["distinct_issue_runs"] == 2
    assert rev_resp["model_disagreement_available"] is False
    assert rev_resp["run_revision_spread_available"] is True
    assert rev_resp["uncertainty_type"] == "run_to_run_revision_spread"

    # Case B: Add a genuinely distinct second model -> independent_multi_model_disagreement
    db_session.add(
        ForecastRun(
            location_id=loc_id, source_provider="noaa-gfs", model_name="gfs-global",
            issue_time_utc=v1 - timedelta(hours=12), valid_time_utc=v1, lead_time_hours=12.0, temperature_c=29.0,
        )
    )
    db_session.commit()

    multi_resp = client.get(f"/api/v1/locations/{loc_id}/uncertainty?variable=temperature_c").json()
    assert multi_resp["independent_model_count"] == 2
    assert multi_resp["model_disagreement_available"] is True
    assert multi_resp["uncertainty_type"] == "independent_multi_model_disagreement"

    # Case C: Non-overlapping valid time -> insufficient_overlap
    loc2_id = client.post("/api/v1/locations/by-coordinates?latitude=40.71&longitude=-74.0&name=NYC").json()["id"]
    db_session.add_all(
        [
            ForecastRun(
                location_id=loc2_id, source_provider="open-meteo", model_name="m1",
                issue_time_utc=v1 - timedelta(hours=12), valid_time_utc=v1, lead_time_hours=12.0, temperature_c=5.0,
            ),
            ForecastRun(
                location_id=loc2_id, source_provider="noaa-gfs", model_name="m2",
                issue_time_utc=v2 - timedelta(hours=12), valid_time_utc=v2, lead_time_hours=12.0, temperature_c=7.0,
            ),
        ]
    )
    db_session.commit()
    overlap_resp = client.get(f"/api/v1/locations/{loc2_id}/uncertainty?variable=temperature_c").json()
    assert overlap_resp["uncertainty_type"] == "insufficient_overlap"
