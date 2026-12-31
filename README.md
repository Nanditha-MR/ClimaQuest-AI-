# ClimaQuest AI

**Global Weather Intelligence, Predictive Hazard Analysis & Early-Warning Platform**  
*Understand. Analyze. Prepare for a Safer Tomorrow.*

ClimaQuest AI combines multi-provider meteorological ingestion, statistical & ML anomaly detection, calibrated hazard risk scoring, Storm DNA event tracking, forecast verification (Forecast Autopsy), and computer-vision storm segmentation into a full-stack analytical command centre.

---

## 1. Architecture Overview

```text
ClimaQuest-AI-NEW/
├── backend/            # FastAPI + SQLAlchemy + AI/ML + Priority 5 U-Net CPU Inference
├── frontend/           # React 18 + TypeScript + Vite + Tailwind + Recharts + Leaflet
└── computer-vision/    # Member 2 Engine 1: Optical Flow AMVs, Storm Tracker & Backend Sync
```

- **Backend (`backend/`):** Python 3.10+ (tested on 3.14.5), FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x (SQLite locally / PostgreSQL via `DATABASE_URL`), HTTPX, Pandas, NumPy, SciPy, Scikit-learn.
- **Frontend (`frontend/`):** React, TypeScript, Vite, Tailwind CSS, TanStack Query, Zustand, Recharts, React-Leaflet, Lucide React.
- **Computer Vision (`computer-vision/`):** OpenCV, SciPy, NumPy, Pillow, Matplotlib, plus `BackendCVSyncClient` posting GeoJSON detections to `POST /api/v1/cv/detections`.

---

## 2. Core Features & Data Sources

### Data Sources
- **Open-Meteo:** Global geocoding, current/hourly/daily forecasts, historical reanalysis archive, and previous forecast runs (`24h`/`48h`/`72h` lead comparison). No API key required.
- **NOAA NWS / CDO:** US official active weather advisories (no key for NWS) and optional station data (`NOAA_CDO_TOKEN`).
- **NASA POWER / Earthdata:** Daily meteorology (no key) and optional granule search (`NASA_EARTHDATA_TOKEN`).
- **ERA5 CDS & GDACS / WMO CAP:** Registry and supplementary global event adapters.
- **SEVIR (Priority 5 CV):** Curated pilot subset (`ir069`, `ir107`, `vil` radar-derived proxy masks) via [prepare_sevir_pilot.py](backend/scripts/prepare_sevir_pilot.py) and [train_sevir_storm_unet_colab.ipynb](backend/notebooks/train_sevir_storm_unet_colab.ipynb).

### AI/ML & Analytical Modules
1. **Anomaly Intelligence (Priority 1):** Strict observed vs. forecast separation, statistical baselines, rolling surges, and `IsolationForest` (`StandardScaler`, `>=48` training rows, `top_contributing_features` attribution, empirical strength/percentile).
2. **Tabular Autoencoder (Priority 2):** `MLPRegressor` (`8 -> 2 -> 8` bottleneck) trained chronologically (70/15/15 split, train-only `StandardScaler`) in `backend/artifacts/models/autoencoder_latest.joblib`. *Note: precision/recall benchmarks use controlled 4.5-sigma synthetic injections, not real-world disaster ground truth.*
3. **Predictive Hazard Intelligence (Priority 3):** Flood/heavy rainfall, cyclone/storm, heatwave, and severe wind assessors calibrated against local/seasonal `historical_reanalysis` baselines, plus chronological `GET /api/v1/hazards/backtest/{location_id}`. *Analytical scores are not official government warnings.*
4. **Forecast Autopsy & Uncertainty (Priority 4):** `MAE`, `RMSE`, `Bias`, safe `MAPE` (`|obs| >= 1.0`), lead-time buckets (`0-24h`, `24-48h`, `48-72h`, `72+h`), `GET /api/v1/autopsy/multi-lead/{location_id}`, and strict separation of run-to-run revision spread vs. independent multi-model disagreement.
5. **Computer Vision (Priority 5 & Member 2):**
   - **Priority 5 SEVIR 2-Channel U-Net (`backend/app/cv/`):** Zero-PyTorch CPU NumPy inference (`192x192x2 -> 192x192x1`), connected contours, optional GeoJSON + `area_sqkm` (computed only when geographic bounds are supplied), `GET /api/v1/cv/status`, `POST /api/v1/cv/analyze`. **Requires running the Colab GPU notebook to export `sevir_storm_unet.npz` + `.json` into `backend/artifacts/cv/`.**
   - **Member 2 Engine 1 (`computer-vision/`):** Optical flow AMVs, storm tracking, Storm DNA synthesis, and live `POST /api/v1/cv/detections` sync.

---

## 3. Local Setup & Run Instructions

### Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
pytest -v
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- SQLite DB persists at `backend/climaquest.db` (auto-initialized on startup; never deleted by tests, which use isolated `tmp_path` DBs).

### Frontend
```powershell
cd frontend
Copy-Item .env.example .env
npm.cmd install
npm.cmd run build
npm.cmd run dev
```

### Member 2 Computer Vision (`computer-vision/`)
```powershell
cd computer-vision
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt pytest
.\.venv\Scripts\python.exe -m pytest tests/test_cv_pipeline.py -v
```

### Priority 5 CV Model Training (Google Colab GPU)
1. Open [backend/notebooks/train_sevir_storm_unet_colab.ipynb](backend/notebooks/train_sevir_storm_unet_colab.ipynb) in Google Colab with GPU runtime enabled.
2. Run all cells to download the curated SEVIR pilot events, build event-grouped 70/15/15 splits, train `CompactStormUNet` against NEXRAD VIL proxy masks, and evaluate held-out test metrics.
3. Copy `sevir_storm_unet.npz` and `sevir_storm_unet.json` into `backend/artifacts/cv/`.

---

## 4. Production Deployment

- **Backend Docker:** `backend/Dockerfile` + `backend/docker-compose.yml` (mounts `./data:/app/data`, healthcheck on `/api/v1/health`). Set `DATABASE_URL` (PostgreSQL recommended in production) and `CORS_ORIGINS` to your production frontend origin.
- **Frontend Docker:** `frontend/Dockerfile` + `frontend/nginx.conf`. Pass `--build-arg VITE_API_BASE_URL=https://your-backend-domain` (never `localhost` in production).
- **Required Production Env Vars:**
  - Backend: `ENVIRONMENT=production`, `DATABASE_URL`, `CORS_ORIGINS`, optional `NOAA_CDO_TOKEN`, `NASA_EARTHDATA_TOKEN`, `CDSAPI_URL`, `CDSAPI_KEY`.
  - Frontend: `VITE_API_BASE_URL`.

---

## 5. Known Limitations
- **SEVIR U-Net Weights:** Not bundled in Git; `POST /api/v1/cv/analyze` returns HTTP `503 model_unavailable` until trained weights are exported from Colab into `backend/artifacts/cv/`.
- **Proxy Supervision:** SEVIR lacks human-drawn storm boundaries; Colab training uses radar-VIL (`>= 74`) proxy masks.
- **Official Warnings:** Live advisory retrieval covers US NWS and supplementary GDACS feeds; global national meteorological agencies are documented in the `/warnings/sources` registry.

### Member 3 Models & Multi-Model Comparison
- **Hazard Classifier (`backend/app/ml/hazard_classifier.py`):** Per-hazard `RandomForestClassifier` trained chronologically (`7,475 / 1,602 / 1,603`) on proxy pseudo-labels (`backend/artifacts/models/hazard_classifier_latest.joblib`).
- **Conformal Uncertainty Calibrator (`backend/app/ml/uncertainty_calibrator.py`):** Split-conformal `80%` / `90%` prediction intervals (`backend/artifacts/models/uncertainty_calibrator_latest.joblib`).
- **Independent NWP Disagreement:** `GET /api/v1/locations/{location_id}/uncertainty?fetch_independent=true` compares `ecmwf_ifs025`, `gfs_seamless`, and `icon_seamless`.
