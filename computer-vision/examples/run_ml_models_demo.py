"""
ClimaQuest AI — ML / DL Models Demonstration
Demonstrates:
  1. ProbabilisticConvSegmenter producing continuous storm probability heatmaps.
  2. LearnedCNNPatchEncoder fitting whitened SVD visual embeddings.
  3. GradientBoostedNowcaster training on tracked storm transitions to predict t+1.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.synthetic_radar import MeteorologicalSequenceGenerator
from src.pipeline.engine import VisualWeatherIntelligencePipeline
from src.vision.ml_models import (
    ProbabilisticConvSegmenter,
    LearnedCNNPatchEncoder,
    GradientBoostedNowcaster,
    build_pytorch_unet_if_available,
)


def main():
    print("=" * 80)
    print("CLIMAQUEST AI — ML / DL MODELS BENCHMARK")
    print("=" * 80)

    gen = MeteorologicalSequenceGenerator(height=250, width=250, seed=77)
    frames = gen.generate_scenario(num_frames=10)

    # 1. Probabilistic Segmentation Heatmap
    segmenter = ProbabilisticConvSegmenter(prob_threshold=0.55, core_prob_threshold=0.80)
    cells, prob_map = segmenter.segment_to_cells(frames[4]["grid"])
    print(f"\n[1] ProbabilisticConvSegmenter: detected {len(cells)} cells | max P(storm) = {prob_map.max():.3f}")
    unet = build_pytorch_unet_if_available()
    print(f"    PyTorch U-Net available: {unet is not None}")

    # 2. Run pipeline to build tracks and patches
    pipeline = VisualWeatherIntelligencePipeline()
    results = pipeline.process_sequence(frames)
    latest_tracks = results[-1]["active_tracks"]

    # 3. Fit LearnedCNNPatchEncoder on observed patches
    grids = [frames[i]["grid"] for i in range(len(frames)) for _ in results[i]["active_tracks"]]
    masks = [t.latest_mask for i in range(len(frames)) for t in results[i]["active_tracks"]]
    encoder = LearnedCNNPatchEncoder(latent_dim=8).fit(grids, masks)
    emb = encoder.encode(frames[-1]["grid"], latest_tracks[0].latest_mask)
    print(f"\n[2] LearnedCNNPatchEncoder (8-dim SVD projection): {[round(float(v), 3) for v in emb]}")

    # 4. Train GradientBoostedNowcaster on track histories
    gbm = GradientBoostedNowcaster(n_estimators=40, learning_rate=0.15)
    metrics = gbm.fit_from_tracks(latest_tracks)
    print(f"\n[3] GradientBoostedNowcaster trained: {metrics}")
    for tr in latest_tracks:
        pred = gbm.predict_next(tr)
        print(f"    -> Track #{tr.track_id}: next_area={pred['predicted_area_km2']} km², next_peak={pred['predicted_max_intensity']} dBZ")
    print("=" * 80)


if __name__ == "__main__":
    main()
