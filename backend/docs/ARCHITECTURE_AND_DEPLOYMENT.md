# ClimaQuest AI — Architecture, Database, Providers & Deployment

## 1. Architecture Overview
- **API Layer (`app/api/routes/`)**: FastAPI versioned `/api/v1` routers with Pydantic v2 validation, CORS, request-size limit (`MAX_REQUEST_SIZE_BYTES`), and per-client rate limiting (`RATE_LIMIT_PER_MINUTE`).
- **Services Layer (`app/services/`)**: Clean domain services orchestrating geocoding & metadata enrichment, weather modes, data quality, anomaly detection, Storm DNA lifecycle & UID resolution, 4 hazard assessors, Forecast Autopsy Lab, forecast uncertainty/disagreement, scenarios (`is_simulated=true`), deduplicated analytical alerts, CV ingestion, and AI/ML bridge.
- **Data Pipeline (`app/pipeline/`)**: Physical range validation (invalid values nulled without fabrication), canonical unit & UTC normalization, missing-value auditing, rolling features, rates of change, percentiles, and monthly patterns.
- **Provider Layer (`app/providers/`)**: Shared `BaseWeatherProvider` with retries, timeouts, DB-backed `ApiCache`, and health tracking across Open-Meteo, NOAA NWS/CDO, NASA POWER/Earthdata, Copernicus ERA5 CDS, and GDACS (supplementary global monitoring).

## 2. Database & Non-Destructive Migrations
- Local default: `sqlite:///./climaquest.db`
- Production path: Set `DATABASE_URL=postgresql+psycopg://user:password@host:5432/climaquest`
- Startup runs `Base.metadata.create_all()` followed by idempotent `run_non_destructive_migrations()` in `app/db/migrations.py`, adding required indexes without ever dropping or recreating existing tables/rows.

## 3. Core Tables
- `locations` (unique coords index, saved flag, IANA timezone, elevation, country/admin1)
- `provider_statuses` (credential readiness, health, last error)
- `api_cache` (TTL-expiring JSON cache)
- `weather_records` (unique on location/provider/category/resolution/timestamp_utc)
- `forecast_runs` (strictly separates `issue_time_utc` from `valid_time_utc`)
- `anomaly_events` (`ANM-...` UID, method, intensity, context, explanation)
- `storm_dna_profiles` (`DNA-...` UID, FK `anomaly_event_id` -> `anomaly_events.id`, timeline, kinematics)
- `cv_detections` (optional GeoJSON polygon, centroid, confidence, FK `storm_dna_id`)
- `hazard_assessments` (4 categories, `is_official_warning=False`, evidence, limitations)
- `forecast_verifications` (`MAE`, `RMSE`, `bias`, `sample_count`, lead time)
- `alert_records` (dedup key, threshold used, acknowledgement, `is_official_warning=False`)

## 4. Production Deployment (Docker)
```powershell
cd C:\Users\Lenovo\OneDrive\Desktop\ClimaQuest-AI-NEW\backend
Copy-Item .env.example .env
# Edit .env for production CORS_ORIGINS, DATABASE_URL, and optional provider keys
docker compose up --build -d
```

- Health check: `GET /api/v1/health`
- Readiness check: `GET /api/v1/health/ready`
- Swagger docs: `http://127.0.0.1:8000/docs`

## 5. Known Limitations & External Dependencies
- Direct `NOAA CDO`, `NASA Earthdata` binary granules, and `Copernicus ERA5 CDS` downloads require real tokens in `.env`.
- `NOAA NWS` covers US territories only; `GDACS` is supplementary global monitoring (not an official national warning replacement).
- `MeteoAlarm` and `WMO CAP` appear in the warning registry (`GET /api/v1/warnings/sources`) pending regional feed parsers.
- Tabular Autoencoder (`backend/artifacts/models/autoencoder_latest.joblib`) is trained and evaluated chronologically; Priority 5 SEVIR 2-channel U-Net (`backend/app/cv/`) awaits Colab GPU training weights in `backend/artifacts/cv/`, while Member 2's Engine 1 (`computer-vision/`) ingests detections via `POST /api/v1/cv/detections`.

### Member 3 Models (Phase 2)
- `member3_hazard_classifier`: Proxy-supervised per-hazard Random Forest (`7,475` train / `1,602` val / `1,603` test); **does not represent real-world disaster ground-truth labels**.
- `member3_conformal_uncertainty_calibrator`: Split-conformal quantile intervals (`80%` / `90%`) calibrated on historical `ForecastRun` errors (`779` cal / `335` test).
