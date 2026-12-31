# ClimaQuest AI — Team API Contracts & Example Requests

Base URL (local development): `http://127.0.0.1:8000/api/v1`

---

## 1. Member 1 (React Frontend)

CORS is configured via `CORS_ORIGINS` in `.env` (defaults include `http://localhost:3000` and `http://localhost:5173`).

### Search & Register Global Location
```http
GET /api/v1/locations/search?q=London&count=5
```
```json
[
  {
    "external_id": "2643743",
    "name": "London",
    "country": "United Kingdom",
    "admin1": "England",
    "latitude": 51.50853,
    "longitude": -0.12574,
    "timezone": "Europe/London",
    "elevation_m": 25.0
  }
]
```

### Save Location
```http
POST /api/v1/locations
Content-Type: application/json

{
  "name": "London",
  "country": "United Kingdom",
  "latitude": 51.50853,
  "longitude": -0.12574,
  "timezone": "Europe/London",
  "external_id": "2643743",
  "is_saved": true
}
```

### Historical, Live, and Forecast Modes
- `GET /api/v1/locations/{id}/historical?start_date=2026-09-01&end_date=2026-09-30`
- `GET /api/v1/locations/{id}/live`
- `GET /api/v1/locations/{id}/forecast?forecast_days=7`

### Scenario Explorer (`is_simulated: true`)
```http
POST /api/v1/scenarios/run
Content-Type: application/json

{
  "location_id": 1,
  "baseline_hours": 48,
  "temperature_delta_c": 3.5,
  "precipitation_multiplier": 1.8,
  "wind_delta_kmh": 15.0,
  "pressure_delta_hpa": -6.0,
  "scenario_name": "Warm Wet Stress Scenario"
}
```

### Forecast Autopsy Lab
```http
POST /api/v1/autopsy/run
Content-Type: application/json

{
  "location_id": 1,
  "variable": "temperature_c",
  "past_days": 5,
  "lead_day": 1
}
```

---

## 2. Member 2 (Computer Vision)

Submit detected storm regions and optional GeoJSON polygons to automatically link to Storm DNA and compute movement speed/direction:

```http
POST /api/v1/cv/detections
Content-Type: application/json

{
  "event_uid": null,
  "location_id": 1,
  "timestamp_utc": "2026-10-12T08:00:00Z",
  "latitude": 13.5,
  "longitude": 80.5,
  "area_sqkm": 680.0,
  "intensity_estimate": 0.85,
  "confidence": 0.92,
  "region_geojson": {
    "type": "Polygon",
    "coordinates": [[[80.3, 13.3], [80.7, 13.3], [80.7, 13.7], [80.3, 13.7], [80.3, 13.3]]]
  },
  "image_reference": "satellite_frame_002.png",
  "source_label": "cv_storm_segmenter_v1"
}
```

---

## 3. Member 3 (AI/ML)

1. Check implemented vs pending integrations: `GET /api/v1/aiml/status`
2. Pull cleaned, engineered features: `GET /api/v1/aiml/features/{location_id}?limit=240`
3. Submit evaluated model outputs:
```http
POST /api/v1/aiml/outputs
Content-Type: application/json

{
  "location_id": 1,
  "model_name": "autoencoder_v1",
  "model_version": "1.0.0",
  "is_evaluated_model": true,
  "timestamp_utc": "2026-10-12T10:00:00Z",
  "anomaly_score": 0.84,
  "is_anomaly": true,
  "variables": ["temperature_c", "pressure_hpa"],
  "uncertainty_interval": {"lower": 0.77, "upper": 0.91},
  "explanation": "Autoencoder reconstruction error exceeded 99th percentile on held-out validation split."
}
```


---

## Priority 2–5 Additional Endpoints

### `GET /api/v1/aiml/status`
Returns implemented analytics list, Tabular Autoencoder training/evaluation/inference status (`autoencoder_latest.meta.json`), and Member 3 hook readiness.

### `GET /api/v1/hazards/backtest/{location_id}?window_hours=72&max_windows=12`
Chronological replay of hazard scores across `historical_reanalysis` windows using strictly preceding baselines.

### `GET /api/v1/autopsy/multi-lead/{location_id}?variable=temperature_c&past_days=7`
Compares 24h, 48h, and 72h previous runs alongside local archive lead-time buckets (`0-24h`, `24-48h`, `48-72h`, `72+h`).

### `GET /api/v1/cv/status`
Reports CPU U-Net artifact availability (`model_available`, `model_trained`, `artifact_version`, `evaluation_metrics`, `inference_device`, `georeferencing_supported`).

### `POST /api/v1/cv/analyze`
Multipart `file` (`.npz`, `.npy`, `.png`) + optional `location_id`, `event_uid`, `timestamp_utc`, `min_lat`, `min_lon`, `max_lat`, `max_lon`. Returns `503 model_unavailable` when no trained artifact is present in `backend/artifacts/cv/`.

---

## Member 3 Models & Independent NWP Disagreement (Phase 2)
- **Hazard Classifier (`backend/app/ml/hazard_classifier.py`):** Per-hazard `RandomForestClassifier` (`n_estimators=60`, `max_depth=8`, `class_weight="balanced"`) trained chronologically on `7,475 / 1,602 / 1,603` `historical_reanalysis` rows using proxy pseudo-labels (`artifacts/models/hazard_classifier_latest.joblib`). Exposed via `POST /api/v1/hazards/assess/{location_id}` (`ml_hazard_predictions`) and `GET /api/v1/aiml/status`.
- **Uncertainty Calibrator (`backend/app/ml/uncertainty_calibrator.py`):** Split-conformal residual quantile calibrator (`80%` & `90%` nominal intervals by lead-time bucket) calibrated chronologically (`70% / 30%`) on `ForecastRun` errors (`artifacts/models/uncertainty_calibrator_latest.joblib`). Exposed via `GET /api/v1/locations/{location_id}/uncertainty` (`calibrated_intervals`).
- **Independent Multi-Model Forecast Comparison:** `GET /api/v1/locations/{location_id}/uncertainty?fetch_independent=true` queries `ecmwf_ifs025`, `gfs_seamless`, and `icon_seamless` via Open-Meteo (`OpenMeteoProvider.fetch_multi_model_forecast()`).
