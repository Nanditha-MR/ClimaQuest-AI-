"""
ClimaQuest AI — Member 2 Nowcasting & Evolution Prediction Demo
Demonstrates StormEvolutionPredictor forecasting short-term centroid, area,
intensity, and Storm DNA vectors, and validating against later observed frames.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.synthetic_radar import MeteorologicalSequenceGenerator
from src.pipeline.engine import VisualWeatherIntelligencePipeline
from src.vision.evolution_predictor import StormEvolutionPredictor


def main():
    print("=" * 80)
    print("CLIMAQUEST AI — SHORT-TERM EVOLUTION PREDICTOR (CV NOWCASTING BASELINE)")
    print("=" * 80)

    generator = MeteorologicalSequenceGenerator(height=350, width=350, seed=101)
    frames = generator.generate_scenario(num_frames=8)

    pipeline = VisualWeatherIntelligencePipeline(dt_hours=0.25, resolution_km=2.5)
    predictor = StormEvolutionPredictor(dt_hours=0.25, resolution_km=2.5)

    # Process first 6 frames and predict frame 7 (+15 min)
    results = pipeline.process_sequence(frames[:6])
    frame5_res = results[-1]
    bounds = frames[5]["bounds"]

    predictions = {}
    for track in frame5_res["active_tracks"]:
        pred = predictor.predict_track(
            track=track,
            horizon_steps=1,
            bounds=bounds,
            grid_shape=(350, 350),
        )
        predictions[track.track_id] = pred

    # Process actual frame 6 (observed t+1)
    obs_res = pipeline.process_frame(
        grid=frames[6]["grid"],
        timestamp=frames[6]["timestamp"],
        frame_idx=frames[6]["frame_idx"],
        bounds=frames[6]["bounds"],
    )

    print("\nValidation: Frame 5 -> Frame 6 (+15 min Nowcast vs Observed Reality)")
    print("-" * 80)
    print(f"{'Track':<8} | {'Pos Err (km)':<14} | {'Area Err (%)':<14} | {'Int Err (dBZ)':<15} | {'DNA Gap'}")
    print("-" * 80)

    for track in obs_res["active_tracks"]:
        tid = track.track_id
        if tid not in predictions:
            continue
        obs_dna = obs_res["dna_map"][tid]
        obs_centroid = track.history_features[-1].centroid_px
        err = StormEvolutionPredictor.evaluate_nowcast_error(
            prediction=predictions[tid],
            observed_dna=obs_dna,
            observed_centroid_px=obs_centroid,
            resolution_km=2.5,
        )
        print(
            f"ID #{tid:<4} | {err['position_error_km']:<14.2f} | "
            f"{err['area_error_pct']:<14.2f} | {err['intensity_error_dbz']:<15.2f} | "
            f"{err['dna_divergence']:.4f}"
        )

    print("-" * 80)
    print("Nowcasting baseline ready for Member 3's Forecast Reality Gap comparison!\n")


if __name__ == "__main__":
    main()
