"""
ClimaQuest AI — Member 2 -> Member 4 Live Backend Sync Script
Runs Engine 1 on a convective sequence and pushes detections into Member 4's
FastAPI endpoint (`POST /api/v1/cv/detections`), or previews payloads in dry-run mode.
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.synthetic_radar import MeteorologicalSequenceGenerator
from src.pipeline.engine import VisualWeatherIntelligencePipeline
from src.export.backend_sync import BackendCVSyncClient


def main():
    parser = argparse.ArgumentParser(description="Sync Engine 1 CV Detections to ClimaQuest Backend")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000/api/v1")
    parser.add_argument("--location-id", type=int, default=None)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--live", action="store_true", help="Actually POST to running FastAPI backend")
    args = parser.parse_args()

    gen = MeteorologicalSequenceGenerator(height=250, width=250, seed=101)
    frames = gen.generate_scenario(num_frames=args.frames)

    pipeline = VisualWeatherIntelligencePipeline()
    results = pipeline.process_sequence(frames)

    client = BackendCVSyncClient(backend_base_url=args.backend_url)

    print("=" * 75)
    print(f"CLIMAQUEST AI — MEMBER 2 -> MEMBER 4 SYNC ({'LIVE POST' if args.live else 'DRY RUN'})")
    print("=" * 75)

    for idx, res in enumerate(results):
        img_ref = f"radar_frame_{idx:04d}.png"
        if args.live:
            responses = client.submit_frame(
                res, location_id=args.location_id, image_reference=img_ref
            )
            print(f"[Frame {idx}] Submitted {len(responses)} detections -> Linked UIDs: {client.track_to_event_uid}")
        else:
            payloads = client.build_frame_payloads(
                res, location_id=args.location_id, image_reference=img_ref
            )
            print(f"[Frame {idx}] Prepared {len(payloads)} CVDetectionIn payloads")
            if idx == len(results) - 1 and payloads:
                sample = dict(payloads[0])
                if sample.get("region_geojson"):
                    coords = sample["region_geojson"]["coordinates"][0]
                    sample["region_geojson"] = {
                        "type": "Polygon",
                        "coordinates": [coords[:3] + ["..."]],
                    }
                print("\nSample CVDetectionIn payload matching backend/docs/API_CONTRACTS.md:")
                print(json.dumps(sample, indent=2))


if __name__ == "__main__":
    main()
