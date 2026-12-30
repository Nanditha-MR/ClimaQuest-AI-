# ClimaQuest AI — Engine 1: Visual Weather Intelligence
## Computer Vision, Optical Flow AMVs, Spatiotemporal Storm Tracking, and Storm DNA
**Technical Architecture & System Reference Manual**

---

## 1. System Overview

**ClimaQuest AI** is a software-powered extreme-weather intelligence platform designed to investigate the relationship between real-time atmospheric observation and numerical forecast model predictions.

Within ClimaQuest AI, **Engine 1: Visual Weather Intelligence** provides the core perception, tracking, and short-term nowcasting layer. It ingests high-dimensional meteorological observation grids (Doppler Weather Radar, Geostationary Satellite Infrared, and NetCDF/GeoTIFF precipitation fields), computes dense **Atmospheric Motion Vectors (AMVs)** via optical flow, segments convective systems with cloud-vs-severe-storm filtering, tracks continuous storm lifecycles with shape deformation & topological split/merge analysis, forecasts short-term evolution, and synthesizes a hybrid physical and deep visual fingerprint called **Storm DNA**.

```
                   +--------------------------------------------+
                   |  Raw Weather Imagery / Multi-Sensor Grids  |
                   |  (Radar dBZ / Precip NetCDF / Satellite IR)|
                   +--------------------------------------------+
                                         |
                                         v
                   +--------------------------------------------+
                   |   Optical Flow & Fluid Kinematics (AMVs)   |
                   +--------------------------------------------+
                                         |
                                         v
                   +--------------------------------------------+
                   |   StormDetector & Probabilistic Segmenter  |
                   |   (Multi-Threshold + Core + IR Filtering)  |
                   +--------------------------------------------+
                                         |
                                         v
                   +--------------------------------------------+
                   |  FeatureExtractor (Geometry & Radiometry)  |
                   +--------------------------------------------+
                                         |
                                         v
                   +--------------------------------------------+
                   |   StormTracker (Kalman + Hungarian Match)  |
                   |   Shape Dynamics, Persistence & Split/Merge|
                   +--------------------------------------------+
                                         |
                                         v
                   +--------------------------------------------+
                   |  StormDNAGenerator & Evolution Predictor   |
                   |  (8 Genes + 16D Embeddings + +15/+30/+60m) |
                   +--------------------------------------------+
                                         |
            +----------------------------+----------------------------+
            |                            |                            |
            v                            v                            v
+------------------------+   +------------------------+   +------------------------+
| REST API / FastAPI     |   | Interactive Dashboard  |   | AI/ML Forecast Module  |
| JSON & GeoJSON Service |   | Mission Control Web UI |   | Reality Gap & Memory   |
+------------------------+   +------------------------+   +------------------------+
```

---

## 2. Repository Structure

```
climaquest-cv/
├── README.md                              # Technical documentation and architecture reference
├── app.py                                 # Interactive Dark-Navy Mission Control Web Dashboard
├── requirements.txt                       # Core & optional dependencies
├── .gitignore                             # Git exclusion rules
├── data/
│   └── samples/
│       └── bay_of_bengal_precip_ir.nc     # CF-compliant multi-sensor NetCDF sample (Precip + IR)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── synthetic_radar.py             # 2D meteorological radar & precipitation simulator
│   │   ├── cyclone_michaung.py            # Calibrated case study: Cyclone Michaung (Dec 2023)
│   │   ├── real_data_fetcher.py           # Multi-sensor NetCDF builder & public data fetcher
│   │   └── grid_loader.py                 # Loader for NPY, 8/16-bit images, NetCDF, GeoTIFF
│   ├── vision/
│   │   ├── __init__.py
│   │   ├── detector.py                    # Dual-threshold convective core + IR cloud filtering
│   │   ├── features.py                    # Geometric, physical, and radiometric feature extractor
│   │   ├── optical_flow.py                # Dense Farneback optical flow, AMVs, vorticity, divergence
│   │   ├── tracker.py                     # Spatiotemporal Kalman + Hungarian + shape dynamics + split/merge
│   │   ├── cnn_embedder.py                # 16-dimensional multi-scale convolutional structural embedder
│   │   ├── storm_dna.py                   # Hybrid Storm DNA synthesis & archetype classification
│   │   ├── evolution_predictor.py         # Short-term (+15/+30/+60m) nowcasting baseline & error eval
│   │   ├── ml_models.py                   # Probabilistic conv segmenter, SVD encoder, GBM nowcaster (+ PyTorch/XGBoost adapters)
│   │   └── dna_memory.py                  # Historical Storm Memory Bank & k-NN analogue retrieval
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── engine.py                      # End-to-end streaming Visual Weather Intelligence engine
│   │   └── live_watcher.py                # Automated daemon persisting live GeoJSON & JSON ledgers
│   ├── export/
│   │   ├── __init__.py
│   │   ├── schema.py                      # Standardized JSON & GeoJSON data contracts
│   │   └── api_server.py                  # Zero-dependency REST microservice & FastAPI router factory
│   └── viz/
│       ├── __init__.py
│       └── renderer.py                    # Mission-control visual renderer (radar, AMVs, spider chart)
├── examples/
│   ├── run_demo.py                        # 12-frame convective demonstration script
│   ├── run_cyclone_michaung.py            # Historical Cyclone Michaung case study script
│   ├── run_netcdf_ingestion.py            # Multi-sensor NetCDF (Precip + IR) ingestion demo
│   ├── run_nowcast_evaluation.py          # Short-term evolution predictor validation script
│   ├── run_ml_models_demo.py              # Probabilistic segmentation, SVD encoder & GBM demo
│   ├── run_historical_analogue_search.py  # Live Storm DNA -> Engine 5 analogue retrieval demo
│   ├── benchmark_dna.py                   # Forecast Reality Gap benchmark & scenario comparison
│   ├── api_bridge_for_member4.py          # Backend service bridge verification
│   └── make_animation.py                  # Mission control animated GIF compiler
├── tests/
│   └── test_cv_pipeline.py                # Automated unit test suite (18 passing tests)
└── output/
    ├── frames/                            # Rendered mission-control PNG frames
    ├── michaung_case_study/               # Cyclone Michaung case study outputs and GIF
    ├── event_tracking_ledger.json         # Historical tracking telemetry ledger in JSON
    ├── latest_events.geojson              # Standard GeoJSON FeatureCollection for mapping
    └── mission_control_surveillance.gif     # Looping surveillance animation
```

---

## 3. Core Scientific & ML Capabilities

### 3.1 Optical Flow & Atmospheric Motion Vectors (AMVs)
Calculates dense pixel-level velocity fields via Farneback optical flow adapted for physical radiometric grids:
- **Velocity Vectors**: Converts optical flow into ground velocity $(\vec{u}_{\text{kmh}}, \vec{v}_{\text{kmh}})$ and speed.
- **Relative Vorticity ($\zeta$)**: $\zeta = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$ measures local cyclonic/anticyclonic circulation.
- **Horizontal Divergence ($\delta$)**: $\delta = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y}$ measures boundary inflow/convergence and outflow.
- **Convective Shear Deformation ($E$)**: Quantifies atmospheric stretching along frontal boundaries.

### 3.2 Multi-Threshold Convective Core Isolation & Cloud Filtering
- **Dual-Threshold Segmentation**: Separates outer precipitation envelopes ($25\text{ dBZ}$) from convective updraft cores ($42\text{ dBZ}$) with watershed splitting.
- **Cloud vs. Severe Storm Filtering**: Rejects diffuse non-convective clouds (`require_convective_core`) and warm low-level cloud shields (`ir_grid` brightness temperature check).
- **Probabilistic Segmentation (`ml_models.py`)**: `ProbabilisticConvSegmenter` produces continuous storm probability maps $P(\text{storm}) \in [0, 1]$ (with optional `build_pytorch_unet_if_available()` when PyTorch is installed).

### 3.3 Spatiotemporal Tracking, Shape Dynamics & Topology
- **Kalman + Hungarian Assignment**: Tracks cells with state $\mathbf{x} = [x, y, v_x, v_y]^T$ using spatial distance, mask IoU, intensity delta, and area ratio.
- **Shape Deformation & Persistence**: Computes $\Delta\text{Solidity}/\text{hr}$, $\Delta\text{Eccentricity}/\text{hr}$, $\Delta\text{Circularity}/\text{hr}$, axis rotation rate ($^\circ/\text{hr}$), frame-to-frame `shape_persistence_iou`, and composite `persistence_score`.
- **Topological Splitting & Merging**: Detects `SPLIT` daughter cells and `MERGED` cell coalescences while preserving `parent_ids` and `child_ids`.

### 3.4 "Storm DNA" & Short-Term Nowcasting
- **8 Physical Genes** ($\vec{D} \in [0.0, 1.0]^8$): Spatial Scale, Convective Vigour, Structural Compactness, Shear Asymmetry, Core Density, Ground Speed, Growth Momentum, and Textural Gradient.
- **16-Dimensional Structural Embeddings**: `DeepStormEmbedder` (multi-scale Gabor filter bank) + `LearnedCNNPatchEncoder` (trainable SVD/whitened latent projection).
- **Nowcasting Baseline**: `StormEvolutionPredictor` forecasts $+15$, $+30$, and $+60$ min centroids, areas, intensities, uncertainty bounds, and predicted Storm DNA vectors, complemented by `GradientBoostedNowcaster` (using XGBoost / scikit-learn if installed, or built-in `NumPyGBMRegressor`).

---

## 4. Quickstart & Verification Commands

### Interactive Mission Control Web Dashboard
```powershell
python app.py --port 8050
```
*Open `http://127.0.0.1:8050` in your browser to scrub timelines, switch datasets (`Convective`, `Cyclone Michaung`, `NetCDF Precip+IR`), toggle Optical Flow AMVs and nowcast cones, and inspect Storm DNA radar charts.*

### REST Microservice (for Backend & Frontend Integration)
```powershell
python -m src.export.api_server --port 8002
```
*Exposes `GET /health`, `GET /api/v1/surveillance/active-storms`, `GET /api/v1/surveillance/geojson`, `GET /api/v1/surveillance/dna/{track_id}`, `GET /api/v1/surveillance/predict/{track_id}`, and `POST /api/v1/surveillance/process-grid`.*

### Demonstration & Evaluation Scripts
```powershell
# 12-frame convective surveillance + animated GIF
python examples/run_demo.py

# Historical Cyclone Michaung (Dec 2023) case study
python examples/run_cyclone_michaung.py

# Multi-sensor NetCDF (precipitation + IR brightness temp) ingestion
python examples/run_netcdf_ingestion.py

# Short-term evolution predictor validation
python examples/run_nowcast_evaluation.py

# ML/DL segmentation, SVD encoder, and gradient-boosted nowcaster demo
python examples/run_ml_models_demo.py

# Live Storm DNA -> Historical Memory & Forecast Autopsy lookup
python examples/run_historical_analogue_search.py

# Forecast Reality Gap distance benchmark
python examples/benchmark_dna.py
```

### Automated Unit Test Suite
```powershell
python -m unittest tests/test_cv_pipeline.py -v
```
*Runs all 18 automated unit tests covering segmentation, cloud filtering, tracking, shape dynamics, optical flow, Storm DNA, ML models, nowcasting, NetCDF/16-bit loading, live watcher persistence, HTTP REST API, and the interactive dashboard.*
