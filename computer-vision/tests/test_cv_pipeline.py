"""
Unit tests for ClimaQuest AI Computer Vision & Storm Tracking Pipeline (Member 2).
"""

import unittest
import tempfile
import shutil
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
import numpy as np
import cv2
import os
import sys

# Ensure src is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.synthetic_radar import MeteorologicalSequenceGenerator
from src.data.cyclone_michaung import CycloneMichaungCaseStudy
from src.data.grid_loader import MeteorologicalGridLoader
from src.data.real_data_fetcher import MultiSensorNetCDFBuilder
from src.vision.detector import StormDetector
from src.vision.features import FeatureExtractor
from src.vision.tracker import StormTracker
from src.vision.storm_dna import StormDNAGenerator, StormDNA
from src.vision.optical_flow import OpticalFlowTracker, AtmosphericMotionField
from src.vision.dna_memory import HistoricalStormMemoryBank
from src.vision.evolution_predictor import StormEvolutionPredictor
from src.vision.ml_models import (
    ProbabilisticConvSegmenter,
    LearnedCNNPatchEncoder,
    GradientBoostedNowcaster,
)
from src.pipeline.engine import VisualWeatherIntelligencePipeline
from src.pipeline.live_watcher import LiveMeteorologicalWatcher
from src.export.api_server import SurveillanceServiceState, make_http_handler
from src.export.backend_sync import BackendCVSyncClient
from app import DashboardDatasetCache, make_dashboard_handler


class TestClimaQuestCVPipeline(unittest.TestCase):

    def setUp(self):
        self.generator = MeteorologicalSequenceGenerator(height=200, width=200, seed=42)
        self.frames = self.generator.generate_scenario(num_frames=8)

    def test_synthetic_data_generation(self):
        """Verify simulated frames have correct shape, values, and timestamps."""
        self.assertEqual(len(self.frames), 8)
        grid0 = self.frames[0]["grid"]
        self.assertEqual(grid0.shape, (200, 200))
        self.assertGreaterEqual(grid0.min(), 0.0)
        self.assertLessEqual(grid0.max(), 75.0)

    def test_cyclone_michaung_dataset(self):
        """Verify Cyclone Michaung historical case study generator."""
        loader = CycloneMichaungCaseStudy(height=150, width=150, seed=42)
        m_frames = loader.generate_sequence(num_frames=4)
        self.assertEqual(len(m_frames), 4)
        self.assertEqual(m_frames[0]["grid"].shape, (150, 150))
        self.assertIn("bounds", m_frames[0])

    def test_storm_cell_detector(self):
        """Verify multi-threshold detection finds convective storms."""
        detector = StormDetector(envelope_threshold=25.0, core_threshold=40.0, min_cell_area_px=20)
        grid0 = self.frames[0]["grid"]
        cells = detector.detect(grid0)
        self.assertGreater(len(cells), 0, "Detector should locate convective storms in test grid.")

        for c in cells:
            self.assertGreaterEqual(c.mask.sum(), 20 * 255)
            self.assertTrue(c.contour is not None)

    def test_feature_extractor(self):
        """Verify physical and geometric feature calculations."""
        detector = StormDetector(envelope_threshold=25.0, core_threshold=40.0, min_cell_area_px=20)
        extractor = FeatureExtractor(resolution_km=2.5)

        grid0 = self.frames[0]["grid"]
        cells = detector.detect(grid0)
        feat = extractor.extract(grid0, cells[0].mask, cells[0].contour, cells[0].core_mask)

        self.assertGreater(feat.area_km2, 0.0)
        self.assertGreater(feat.max_intensity, 25.0)
        self.assertGreaterEqual(feat.solidity, 0.0)
        self.assertLessEqual(feat.solidity, 1.0)
        self.assertGreaterEqual(feat.circularity, 0.0)
        self.assertLessEqual(feat.circularity, 1.0)

    def test_tracking_and_kinematics(self):
        """Verify tracking maintains persistent identity across sequential frames."""
        tracker = StormTracker(max_search_radius_px=60.0, dt_hours=0.25, resolution_km=2.5)
        detector = StormDetector(envelope_threshold=25.0, core_threshold=40.0, min_cell_area_px=20)
        extractor = FeatureExtractor(resolution_km=2.5)

        for f in self.frames:
            grid = f["grid"]
            ts = f["timestamp"]
            cands = detector.detect(grid)
            feats = [extractor.extract(grid, c.mask, c.contour, c.core_mask) for c in cands]
            active = tracker.update_frame(cands, feats, ts)

        # After frames, persistent tracks should exist
        self.assertGreater(len(active), 0)
        t0 = active[0]
        self.assertGreaterEqual(t0.age_frames, 2)
        self.assertGreater(t0.speed_kmh, 0.0)
        self.assertGreaterEqual(t0.bearing_deg, 0.0)
        self.assertLess(t0.bearing_deg, 360.0)

    def test_optical_flow_tracking(self):
        """Verify Farneback optical flow and Atmospheric Motion Field derivatives."""
        flow_tracker = OpticalFlowTracker(dt_hours=0.25, resolution_km=2.5)
        grid0 = self.frames[0]["grid"]
        grid1 = self.frames[1]["grid"]

        # First frame returns None (needs a pair)
        field0 = flow_tracker.compute_flow(grid0)
        self.assertIsNone(field0)

        # Second frame returns valid AtmosphericMotionField
        field1 = flow_tracker.compute_flow(grid1)
        self.assertIsNotNone(field1)
        self.assertEqual(field1.u_px.shape, grid0.shape)
        self.assertEqual(field1.v_px.shape, grid0.shape)
        self.assertEqual(field1.speed_kmh.shape, grid0.shape)
        self.assertEqual(field1.vorticity.shape, grid0.shape)
        self.assertEqual(field1.divergence.shape, grid0.shape)

        # Extract cell flow within a mask
        detector = StormDetector(envelope_threshold=25.0, core_threshold=40.0, min_cell_area_px=20)
        cells = detector.detect(grid1)
        cell_flow = field1.extract_cell_flow(cells[0].mask)
        self.assertIn("mean_flow_speed_kmh", cell_flow)
        self.assertIn("mean_vorticity_per_hr", cell_flow)
        self.assertIn("convective_shear_rate", cell_flow)

        # Sample AMVs
        amvs = field1.sample_motion_vectors(step=20)
        self.assertIsInstance(amvs, list)

    def test_historical_memory_bank(self):
        """Verify k-NN analogue search over Storm DNA fingerprints."""
        memory_bank = HistoricalStormMemoryBank()
        test_dna = StormDNA(
            vector=np.array([0.9, 0.8, 0.7, 0.6, 0.9, 0.2, 0.5, 0.1], dtype=np.float32),
            archetype="Mesoscale Convective System (MCS)",
            raw_metrics={"area_km2": 8000.0, "max_intensity": 60.0, "speed_kmh": 15.0, "growth_rate_pct_hr": 5.0},
        )
        matches = memory_bank.query_analogs(test_dna, top_k=2)
        self.assertEqual(len(matches), 2)
        self.assertIn("similarity_score", matches[0])
        self.assertIn("forecast_autopsy", matches[0])
        self.assertGreater(matches[0]["similarity_score"], 0.70)

    def test_storm_dna_synthesis(self):
        """Verify Storm DNA 8-gene normalized vector and deep embeddings."""
        pipeline = VisualWeatherIntelligencePipeline()
        res = pipeline.process_sequence(self.frames[:5])
        self.assertEqual(len(res), 5)

        last_res = res[-1]
        self.assertGreater(len(last_res["active_tracks"]), 0)

        for track_id, dna in last_res["dna_map"].items():
            self.assertEqual(len(dna.vector), 8)
            self.assertTrue(np.all(dna.vector >= 0.0))
            self.assertTrue(np.all(dna.vector <= 1.0))
            self.assertIn(dna.archetype, [
                "Severe Supercell",
                "Squall Line / Linear Multicell",
                "Mesoscale Convective System (MCS)",
                "Rapidly Intensifying Pulse Cell",
                "Decaying Stratiform Shield",
                "Isolated Convective Cluster",
            ])
            self.assertIn("genes", dna.to_dict())
            self.assertIn("deep_embedding", dna.to_dict())
            self.assertEqual(len(dna.deep_embedding), 16)

    def test_data_export_schema(self):
        """Verify JSON and GeoJSON outputs conform to Member 4 and Member 1 contracts."""
        pipeline = VisualWeatherIntelligencePipeline()
        res = pipeline.process_sequence(self.frames[:5])
        last_summary = res[-1]["summary"]
        last_geojson = res[-1]["geojson"]

        self.assertIn("active_event_count", last_summary)
        self.assertIn("events", last_summary)
        first_event = last_summary["events"][0]
        self.assertIn("lineage", first_event)
        self.assertIn("optical_flow", first_event)
        self.assertIn("shape_dynamics", first_event)
        self.assertIn("persistence", first_event)
        self.assertIn("nowcast_horizons", first_event)

        self.assertEqual(last_geojson["type"], "FeatureCollection")
        self.assertGreater(len(last_geojson["features"]), 0)
        first_feat_props = last_geojson["features"][0]["properties"]
        self.assertIn("parent_ids", first_feat_props)
        self.assertIn("vorticity_per_hr", first_feat_props)
        self.assertIn("persistence_score", first_feat_props)

    def test_cloud_vs_severe_storm_filtering(self):
        """Verify passive/warm non-convective clouds are rejected when filtering is active."""
        grid = np.zeros((150, 150), dtype=np.float32)
        # Non-severe diffuse cloud (30 dBZ, no >40 dBZ core)
        cv2.circle(grid, (40, 40), 15, 30.0, -1)
        # Severe convective cell (32 dBZ shield + 55 dBZ core)
        cv2.circle(grid, (100, 100), 18, 32.0, -1)
        cv2.circle(grid, (100, 100), 7, 55.0, -1)

        strict_detector = StormDetector(
            envelope_threshold=25.0,
            core_threshold=40.0,
            min_cell_area_px=20,
            require_convective_core=True,
            min_core_area_px=4,
        )
        cells = strict_detector.detect(grid)
        self.assertEqual(len(cells), 1, "Only the storm with an active convective core should pass.")
        self.assertTrue(cells[0].has_convective_core)

        # Also test IR brightness temperature filter (warm low cloud rejected, cold top kept)
        ir_grid = np.full((150, 150), 285.0, dtype=np.float32)  # Warm 285 K everywhere
        ir_grid[82:118, 82:118] = 215.0  # Cold cloud top over severe cell
        ir_detector = StormDetector(
            envelope_threshold=25.0,
            core_threshold=40.0,
            min_cell_area_px=20,
            require_convective_core=False,
            max_ir_brightness_temp_k=245.0,
        )
        ir_cells = ir_detector.detect(grid, ir_grid=ir_grid)
        self.assertEqual(len(ir_cells), 1)
        self.assertLess(ir_cells[0].mean_ir_temp_k, 245.0)

    def test_shape_dynamics_and_persistence(self):
        """Verify shape change rates and persistence scores are tracked."""
        pipeline = VisualWeatherIntelligencePipeline()
        res = pipeline.process_sequence(self.frames[:5])
        ev = res[-1]["summary"]["events"][0]

        self.assertIn("solidity_rate_per_hr", ev["shape_dynamics"])
        self.assertIn("eccentricity_rate_per_hr", ev["shape_dynamics"])
        self.assertIn("shape_persistence_iou", ev["shape_dynamics"])
        self.assertGreater(ev["shape_dynamics"]["shape_persistence_iou"], 0.0)
        self.assertGreater(ev["persistence"]["persistence_score"], 0.0)
        self.assertLessEqual(ev["persistence"]["persistence_score"], 1.0)

    def test_evolution_predictor_and_error(self):
        """Verify short-term nowcast horizon prediction and error validation."""
        pipeline = VisualWeatherIntelligencePipeline()
        res = pipeline.process_sequence(self.frames[:5])
        predictor = StormEvolutionPredictor(dt_hours=0.25, resolution_km=2.5)

        track = res[-1]["active_tracks"][0]
        horizons = predictor.predict_multi_horizon(
            track, horizons=[1, 2, 4], bounds=self.frames[4]["bounds"], grid_shape=(200, 200)
        )
        self.assertEqual(len(horizons), 3)
        self.assertEqual(horizons[0]["lead_time_minutes"], 15)
        self.assertEqual(len(horizons[0]["predicted_dna_vector"]), 8)
        self.assertIn("position_radius_km", horizons[0]["uncertainty"])

        # Validate against frame 5 observation
        obs_res = pipeline.process_frame(
            self.frames[5]["grid"],
            self.frames[5]["timestamp"],
            self.frames[5]["frame_idx"],
            bounds=self.frames[5]["bounds"],
        )
        obs_track = next(t for t in obs_res["active_tracks"] if t.track_id == track.track_id)
        obs_dna = obs_res["dna_map"][track.track_id]
        err = StormEvolutionPredictor.evaluate_nowcast_error(
            horizons[0], obs_dna, obs_track.history_features[-1].centroid_px, resolution_km=2.5
        )
        self.assertGreaterEqual(err["position_error_km"], 0.0)
        self.assertLess(err["position_error_km"], 40.0)

    def test_grid_loader_16bit_and_netcdf(self):
        """Verify 16-bit image normalization and NetCDF-3 ingestion."""
        from scipy.io import netcdf_file

        tmp_dir = tempfile.mkdtemp()
        try:
            # 16-bit PNG test
            png_path = os.path.join(tmp_dir, "radar_16bit.png")
            arr16 = np.full((64, 64), 32768, dtype=np.uint16)
            cv2.imwrite(png_path, arr16)
            grid16 = MeteorologicalGridLoader.load_image_as_grid(png_path, val_min=0.0, val_max=100.0)
            self.assertAlmostEqual(float(grid16.mean()), 50.0, delta=0.5)

            # NetCDF-3 test
            nc_path = os.path.join(tmp_dir, "precip.nc")
            with netcdf_file(nc_path, "w") as nc:
                nc.createDimension("lat", 10)
                nc.createDimension("lon", 12)
                lat = nc.createVariable("lat", "f", ("lat",))
                lon = nc.createVariable("lon", "f", ("lon",))
                precip = nc.createVariable("precip", "f", ("lat", "lon"))
                precip.units = "mm/hr"
                lat[:] = np.linspace(12.0, 21.0, 10, dtype=np.float32)
                lon[:] = np.linspace(72.0, 83.0, 12, dtype=np.float32)
                precip[:] = np.full((10, 12), 42.5, dtype=np.float32)

            loaded = MeteorologicalGridLoader.load_auto(nc_path)
            self.assertEqual(loaded["grid"].shape, (10, 12))
            self.assertAlmostEqual(float(loaded["grid"].mean()), 42.5, places=3)
            self.assertAlmostEqual(loaded["bounds"]["lon_min"], 72.0, places=3)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_live_watcher_persistence(self):
        """Verify LiveMeteorologicalWatcher writes GeoJSON and ledger files on ingestion."""
        tmp_dir = tempfile.mkdtemp()
        try:
            watch_dir = os.path.join(tmp_dir, "incoming")
            out_dir = os.path.join(tmp_dir, "output")
            os.makedirs(watch_dir, exist_ok=True)
            npy_path = os.path.join(watch_dir, "frame_00.npy")
            np.save(npy_path, self.frames[0]["grid"])

            watcher = LiveMeteorologicalWatcher(watch_dir=watch_dir, output_dir=out_dir)
            watcher.process_file(npy_path)

            self.assertTrue(os.path.exists(os.path.join(out_dir, "latest_events.geojson")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "event_tracking_ledger.json")))
            with open(os.path.join(out_dir, "event_tracking_ledger.json"), "r") as f:
                ledger = json.load(f)
            self.assertEqual(len(ledger), 1)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_http_api_server_endpoints(self):
        """Verify Engine 1 HTTP REST microservice endpoints end-to-end."""
        tmp_dir = tempfile.mkdtemp()
        state = SurveillanceServiceState(output_dir=tmp_dir)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_http_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")

            payload = json.dumps({
                "grid": self.frames[0]["grid"].tolist(),
                "timestamp": self.frames[0]["timestamp"],
                "bounds": self.frames[0]["bounds"],
            }).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/v1/surveillance/process-grid",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                post_res = json.loads(resp.read().decode("utf-8"))
                self.assertGreater(post_res["summary"]["active_event_count"], 0)
                self.assertEqual(post_res["geojson"]["type"], "FeatureCollection")

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/surveillance/predict/1") as resp:
                pred_res = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(pred_res["track_id"], 1)
                self.assertEqual(len(pred_res["nowcast_horizons"]), 3)
        finally:
            server.shutdown()
            server.server_close()
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_multisensor_netcdf_sequence_and_filtering(self):
        """Verify multi-timestep NetCDF sequence creation, loading, and IR/core filtering."""
        tmp_dir = tempfile.mkdtemp()
        try:
            nc_path = os.path.join(tmp_dir, "sample.nc")
            MultiSensorNetCDFBuilder.build_bay_of_bengal_sample(nc_path, num_frames=4)
            frames = MeteorologicalGridLoader.load_netcdf_sequence(nc_path)
            self.assertEqual(len(frames), 4)
            self.assertIsNotNone(frames[0]["ir_grid"])
            self.assertIsNotNone(frames[0]["bounds"])

            pipeline = VisualWeatherIntelligencePipeline(
                envelope_threshold=22.0,
                core_threshold=40.0,
                min_cell_area_px=20,
                resolution_km=5.5,
                dt_hours=3.0,
                require_convective_core=True,
            )
            res = pipeline.process_sequence(frames)
            self.assertGreater(res[-1]["summary"]["active_event_count"], 0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_ml_models_pipeline(self):
        """Verify probabilistic segmenter, learned SVD encoder, and GBM nowcaster."""
        segmenter = ProbabilisticConvSegmenter(prob_threshold=0.55, core_prob_threshold=0.80)
        cells, prob_map = segmenter.segment_to_cells(self.frames[0]["grid"])
        self.assertEqual(prob_map.shape, self.frames[0]["grid"].shape)
        self.assertGreaterEqual(float(prob_map.min()), 0.0)
        self.assertLessEqual(float(prob_map.max()), 1.0)
        self.assertGreater(len(cells), 0)

        pipeline = VisualWeatherIntelligencePipeline()
        res = pipeline.process_sequence(self.frames[:6])
        tracks = res[-1]["active_tracks"]

        grids = [self.frames[i]["grid"] for i in range(6) for _ in res[i]["active_tracks"]]
        masks = [t.latest_mask for i in range(6) for t in res[i]["active_tracks"]]
        encoder = LearnedCNNPatchEncoder(latent_dim=8).fit(grids, masks)
        emb = encoder.encode(self.frames[5]["grid"], tracks[0].latest_mask)
        self.assertEqual(len(emb), 8)
        self.assertAlmostEqual(float(np.linalg.norm(emb)), 1.0, delta=1e-3)

        gbm = GradientBoostedNowcaster(n_estimators=25, learning_rate=0.15)
        train_stats = gbm.fit_from_tracks(tracks)
        self.assertGreater(train_stats["samples"], 0)
        pred = gbm.predict_next(tracks[0])
        self.assertIn("predicted_area_km2", pred)
        self.assertIn("predicted_max_intensity", pred)

    def test_interactive_dashboard_server(self):
        """Verify Mission Control web dashboard HTML and dataset API endpoint."""
        cache = DashboardDatasetCache()
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_dashboard_handler(cache))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
                html = resp.read().decode("utf-8")
                self.assertIn("CLIMAQUEST AI", html)

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/dashboard/dataset?name=convective") as resp:
                bundle = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(bundle["dataset_key"], "convective")
                self.assertEqual(len(bundle["frames"]), 12)
                self.assertIn("image_b64", bundle["frames"][0])
        finally:
            server.shutdown()
            server.server_close()

    def test_backend_cv_detection_contract(self):
        """Verify payloads match Member 4's backend CVDetectionIn schema and Polygon contract."""
        pipeline = VisualWeatherIntelligencePipeline()
        res = pipeline.process_sequence(self.frames[:3])
        client = BackendCVSyncClient()
        payloads = client.build_frame_payloads(res[-1], location_id=1, image_reference="test.png")

        self.assertGreater(len(payloads), 0)
        p = payloads[0]
        self.assertEqual(p["location_id"], 1)
        self.assertGreaterEqual(p["latitude"], -90.0)
        self.assertLessEqual(p["latitude"], 90.0)
        self.assertGreaterEqual(p["longitude"], -180.0)
        self.assertLessEqual(p["longitude"], 180.0)
        self.assertGreaterEqual(p["confidence"], 0.0)
        self.assertLessEqual(p["confidence"], 1.0)
        self.assertGreaterEqual(p["intensity_estimate"], 0.0)
        self.assertIn(p["region_geojson"]["type"], {"Polygon", "MultiPolygon", "Feature"})


if __name__ == "__main__":
    unittest.main()
