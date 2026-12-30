"""
ClimaQuest AI — Member 2 Case Study Demonstration
Runs complete Visual Weather Intelligence Pipeline on Historical Tropical Cyclone Michaung
(Severe Cyclonic Storm, Bay of Bengal, December 2023).
Tracks spiral rain bands, eyewall convection, and coastal landfall interaction.
"""

import os
import sys
import glob
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.cyclone_michaung import CycloneMichaungCaseStudy
from src.pipeline.engine import VisualWeatherIntelligencePipeline


def main():
    print("=" * 80)
    print("CLIMAQUEST AI — HISTORICAL CASE STUDY: CYCLONE MICHAUNG (DECEMBER 2023)")
    print("Engine 1: Visual Weather Intelligence & Cyclonic Storm DNA")
    print("=" * 80)

    case_output_dir = os.path.join(os.path.dirname(__file__), "..", "output", "michaung_case_study")
    frames_dir = os.path.join(case_output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # Step 1: Generate calibrated Cyclone Michaung sequence
    print("\n[Phase 1] Ingesting 8 calibrated satellite/radar observation cycles (Dec 3-4, 2023)...")
    loader = CycloneMichaungCaseStudy(height=400, width=400, seed=2023)
    frames = loader.generate_sequence(num_frames=8)
    print(f"Loaded {len(frames)} frames covering Chennai-Andhra maritime corridor (Lon 78-86E, Lat 11-18N).")

    # Step 2: Initialize Pipeline for Cyclonic Scale
    print("\n[Phase 2] Initializing Visual Intelligence Engine (Resolution: 2.2 km/px, dt: 3.0 hrs)...")
    pipeline = VisualWeatherIntelligencePipeline(
        envelope_threshold=28.0,  # 28 dBZ outer spiral rain envelope
        core_threshold=45.0,      # 45 dBZ eyewall / inner convective core
        min_cell_area_px=50,
        resolution_km=2.2,
        dt_hours=3.0,
        max_search_radius_px=90.0,
        enable_watershed=True,
    )

    # Step 3: Run streaming pipeline
    print("\n[Phase 3] Tracking cyclone eyewall, spiral bands, and optical flow AMVs...")
    results = pipeline.process_sequence(frames, output_dir=case_output_dir)

    # Step 4: Display telemetry for the peak landfall frame (t=6, Dec 4)
    peak_res = results[5]
    summary = peak_res["summary"]
    tracks = peak_res["active_tracks"]
    dna_map = peak_res["dna_map"]

    print("\n" + "=" * 80)
    print(f"CASE STUDY TELEMETRY — TIMESTAMP: {summary['timestamp']} [PEAK COASTAL INTERACTION]")
    print(f"Tracked Atmospheric Objects: {summary['active_event_count']}")
    print("=" * 80)

    for track in tracks:
        dna = dna_map[track.track_id]
        feat = track.history_features[-1]
        flow = track.optical_flow_metrics

        vort_str = f"{flow.get('mean_vorticity_per_hr', 0.0):+.3f} / hr" if flow else "N/A"
        flow_spd_str = f"{flow.get('mean_flow_speed_kmh', 0.0):.1f} km/h" if flow else "N/A"

        print(f"\n STORM CELL [ID #{track.track_id:02d}] — {dna.archetype.upper()}")
        print(f"   Lineage:          {track.lineage_event} (Age: {track.age_frames * 3} hours)")
        print(f"   Eye / Centroid:   Lon {feat.lon:.2f}°E, Lat {feat.lat:.2f}°N")
        print(f"   Physical Extent:  {feat.area_km2:.1f} km² (Perimeter: {feat.perimeter_km:.1f} km)")
        print(f"   Propagation:      Ground Speed = {track.speed_kmh:.1f} km/h | Bearing = {track.bearing_deg:.1f}° (NNW)")
        print(f"   Optical Flow:     AMV Mean Speed = {flow_spd_str} | Relative Vorticity = {vort_str}")
        print(f"   Convective Core:  Peak = {feat.max_intensity:.1f} dBZ | Core-to-Envelope Ratio = {feat.core_ratio * 100:.1f}%")
        print(f"   Evolution Trend:  Growth Rate = {track.growth_rate_pct_hr:+.1f}%/hr")
        print(f"   Storm DNA:        {dna.vector.tolist()}")

    # Step 5: Compile animated GIF
    print("\n[Phase 4] Compiling Cyclone Michaung animated mission-control GIF...")
    frame_files = sorted(glob.glob(os.path.join(frames_dir, "frame_*.png")))
    if frame_files:
        images = [Image.open(f) for f in frame_files]
        output_gif = os.path.join(case_output_dir, "cyclone_michaung_surveillance.gif")
        images[0].save(
            output_gif,
            save_all=True,
            append_images=images[1:],
            duration=600,
            loop=0,
            optimize=True,
        )
        print(f"Animated GIF saved: {output_gif}")

    print("\n" + "=" * 80)
    print("Historical Case Study executed successfully!")
    print(f"Results archived at: {case_output_dir}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
