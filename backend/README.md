# ClimaQuest AI — Backend

**Tagline:** *Understand. Analyze. Prepare for a Safer Tomorrow.*

Fresh, modular FastAPI backend for **ClimaQuest AI** (Global Weather Intelligence, Predictive Hazard Analysis & Early-Warning Platform).

---

## 1. Tech Stack

- **Python 3.10+** & **FastAPI** + **Uvicorn**
- **Pydantic v2** & **pydantic-settings**
- **SQLAlchemy 2.x** with **SQLite** (`sqlite:///./climaquest.db`) and clean path to **PostgreSQL** via `DATABASE_URL`
- **HTTPX** (retries, timeouts, DB caching)
- **Pandas**, **NumPy**, **Scikit-learn** (`IsolationForest`, rolling features, percentiles, MAE/RMSE/Bias)
- **Pytest**

---

## 2. Setup & Run Commands (Windows PowerShell)

```powershell
cd C:\Users\Lenovo\OneDrive\Desktop\ClimaQuest-AI-NEW\backend

# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env

# 4. Run automated test suite
pytest -v

# 5. Start the API server
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Interactive API Documentation
- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc
- **OpenAPI JSON:** http://127.0.0.1:8000/api/v1/openapi.json

---

## 3. Folder Structure

```text
backend/
├── .env.example
├── pyproject.toml
├── requirements.txt
├── README.md
├── docs/
│   └── API_CONTRACTS.md
├── app/
│   ├── main.py                  # FastAPI app, lifespan DB init, CORS, error handlers
│   ├── core/                    # Settings, logging, domain exceptions
│   ├── db/                      # SQLAlchemy engine, sessions, init_db & provider seed
│   ├── models/                  # ORM tables (Location, WeatherRecord, ForecastRun, StormDNA, etc.)
│   ├── schemas/                 # Pydantic request/response contracts
│   ├── providers/               # Open-Meteo, NOAA NWS/CDO, NASA POWER/Earthdata, ERA5 CDS
│   ├── pipeline/                # Validation, cleaning/normalization, feature engineering
│   ├── services/                # Business logic, anomaly detection, hazards, autopsy, CV, AI/ML
│   ├── api/                     # Versioned /api/v1 routes
│   └── utils/                   # Coordinates/Haversine, unit conversions, UTC time utils
└── tests/                       # Pytest unit & integration tests
```

---

## 4. Environment Variables & Optional External Credentials

All optional keys live in `.env` (copied from `.env.example`):
- **Open-Meteo** (Geocoding, Forecast, Historical Archive, Previous Runs): **No API key required.**
- **NOAA NWS Active Alerts** (`api.weather.gov`): **No API key required** (US coordinates only).
- **NASA POWER Daily Meteorology**: **No API key required.**
- **NOAA CDO Station Observations**: Set `NOAA_CDO_TOKEN` in `.env`.
- **NASA Earthdata Binary Granules**: Set `NASA_EARTHDATA_TOKEN` in `.env`.
- **Copernicus ERA5 CDS Direct Downloads**: Set `CDSAPI_URL` and `CDSAPI_KEY` in `.env`.

---

## 5. Key API Endpoints (`/api/v1`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Server and DB health check |
| `GET` | `/api/v1/health/ready` | Readiness check (app, DB, providers, optional integrations) |
| `GET` | `/api/v1/providers` | Status and credential readiness of all weather providers |
| `GET` | `/api/v1/warnings/sources` | Global warning-source coverage registry |
| `GET` | `/api/v1/warnings/advisories` | Official NWS advisories + supplementary GDACS global events |
| `GET` | `/api/v1/locations/search?q=Tokyo` | Global geocoding search |
| `POST` | `/api/v1/locations` | Save/register a global location (auto-enriches metadata) |
| `POST` | `/api/v1/locations/by-coordinates` | Register location by lat/lon (auto-enriches timezone/country/elevation) |
| `PATCH` / `DELETE` | `/api/v1/locations/{id}` | Update or delete a location |
| `POST` | `/api/v1/locations/compare` | Compare live conditions across multiple global locations |
| `GET` | `/api/v1/locations/{id}/historical` | Historical Explorer (series, stats, rolling features, seasonal patterns) |
| `GET` | `/api/v1/locations/{id}/historical/compare` | Compare two historical periods |
| `GET` | `/api/v1/locations/{id}/live` | Live Monitor (distinguishes provider analysis from observations) |
| `GET` | `/api/v1/locations/{id}/forecast` | Forecast Explorer (hourly/daily + stored `issue_time_utc`) |
| `GET` | `/api/v1/locations/{id}/uncertainty` | Forecast uncertainty & multi-run model disagreement |
| `GET` | `/api/v1/data-quality/{id}` | Stored data completeness, missing/suspect counts & provenance |
| `POST` | `/api/v1/anomalies/detect/{id}` | Statistical + Isolation Forest anomaly detection & Storm DNA creation |
| `GET` | `/api/v1/storm-dna` / `/{event_uid}` | Storm DNA profiles (accepts **both** `DNA-...` and `ANM-...` UIDs) |
| `GET` | `/api/v1/events/evolution` / `/{event_uid}/evolution` | Full event lifecycle evolution (accepts `DNA-...` or `ANM-...`) |
| `POST` | `/api/v1/hazards/assess/{id}` | 4 Hazard assessors + deduplicated alerts + official NWS advisories |
| `POST` | `/api/v1/autopsy/run` | Forecast Autopsy Lab (MAE, RMSE, bias on aligned valid times) |
| `POST` | `/api/v1/scenarios/run` | Scenario Explorer (`is_simulated=true`) |
| `GET` | `/api/v1/alerts` | Analytical alert history & acknowledgement |
| `POST` | `/api/v1/cv/detections` | Member 2 CV storm detection ingestion |
| `GET/POST` | `/api/v1/aiml/...` | Member 3 AI/ML clean feature export & model output ingestion |
| `GET` | `/api/v1/dashboard/overview` | Global overview for Member 1 React dashboard |

See [docs/ARCHITECTURE_AND_DEPLOYMENT.md](docs/ARCHITECTURE_AND_DEPLOYMENT.md) and [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md) for deployment, Docker, migrations, and team contracts.
