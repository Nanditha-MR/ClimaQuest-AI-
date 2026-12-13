"""Tests for root, health-check, provider status, and dashboard overview endpoints."""


def test_root_endpoint(client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "ClimaQuest AI Backend"
    assert data["health_url"] == "/api/v1/health"


def test_health_check_verifies_database(client) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert "timestamp_utc" in data


def test_provider_status_endpoint_lists_all_sources(client) -> None:
    response = client.get("/api/v1/providers")
    assert response.status_code == 200
    providers = response.json()
    keys = {p["provider_key"] for p in providers}
    assert {"open-meteo", "noaa-nws", "noaa-cdo", "nasa-power", "nasa-earthdata", "era5-cds"}.issubset(keys)

    era5 = next(p for p in providers if p["provider_key"] == "era5-cds")
    assert era5["requires_credentials"] is True
    assert era5["credential_env_vars"] == "CDSAPI_URL,CDSAPI_KEY"


def test_dashboard_overview_returns_counts(client) -> None:
    response = client.get("/api/v1/dashboard/overview")
    assert response.status_code == 200
    data = response.json()
    assert "counts" in data
    assert "provider_summary" in data
    assert data["counts"]["total_locations"] == 0
