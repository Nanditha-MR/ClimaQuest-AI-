"""
ClimaQuest AI — Multi-Sensor NetCDF Ingestion Demo
Builds/loads a CF-compliant NetCDF dataset containing both precipitation rate (mm/hr)
and satellite IR brightness temperature (K), filters out warm passive clouds,
and tracks severe convective systems end-to-end.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.real_data_fetcher import MultiSensorNetCDFBuilder
from src.data.grid_loader import MeteorologicalGridLoader
from src.pipeline.engine import VisualWeatherIntelligencePipeline


def main():
    print("=" * 80)
    print("CLIMAQUEST AI — MULTI-SENSOR NETCDF (PRECIPITATION + IR) INGESTION DEMO")
    print("=" * 80)

    sample_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "samples", "bay_of_bengal_precip_ir.nc"
    )
    MultiSensorNetCDFBuilder.build_bay_of_bengal_sample(sample_path, num_frames=6)
    print(f"\n[1] Generated/Loaded CF NetCDF sample: {os.path.abspath(sample_path)}")

    frames = MeteorologicalGridLoader.load_netcdf_sequence(
        sample_path,
        precip_var="precipitation_rate",
        ir_var="ir_brightness_temp",
        convert_mmhr_to_dbz=True,
    )
    print(f"[2] Loaded {len(frames)} multi-sensor frames (Bounds: {frames[0]['bounds']})")

    # Enable strict cloud-vs-storm filtering (rejects warm decoy clouds!)
    pipeline = VisualWeatherIntelligencePipeline(
        envelope_threshold=22.0,
        core_threshold=40.0,
        min_cell_area_px=20,
        resolution_km=5.5,
        dt_hours=3.0,
        max_search_radius_px=45.0,
        require_convective_core=True,
    )

    results = pipeline.process_sequence(frames)
    latest = results[-1]
    print(f"\n[3] Active Severe Storms Tracked (Warm Non-Convective Clouds Rejected): {latest['summary']['active_event_count']}")
    for ev in latest["summary"]["events"]:
        print(
            f"   -> ID #{ev['track_id']:02d} [{ev['status']}] | "
            f"Archetype: {ev['storm_dna']['archetype']} | "
            f"Area: {ev['spatial']['area_km2']} km² | "
            f"Peak: {ev['radiometric']['max_intensity']} dBZ | "
            f"Persistence: {ev['persistence']['persistence_score']}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
