"""
ClimaQuest AI — Member 2 & Engine 5 Integration Demo:
Historical Storm DNA Memory & Analogue Retrieval
Given a live tracked extreme-weather event, retrieves the closest historical twin cases
and extracts past forecast autopsy lessons (what models got wrong and what fixed it).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data.synthetic_radar import MeteorologicalSequenceGenerator
from src.pipeline.engine import VisualWeatherIntelligencePipeline
from src.vision.dna_memory import HistoricalStormMemoryBank


def main():
    print("=" * 80)
    print("CLIMAQUEST AI — ENGINE 1 -> ENGINE 5 INTEGRATION:")
    print("HISTORICAL STORM DNA RETRIEVAL & FORECAST AUTOPSY")
    print("=" * 80)

    # Step 1: Run CV pipeline on a simulated active event
    print("\n[Step 1] Ingesting current live radar surveillance...")
    generator = MeteorologicalSequenceGenerator(height=350, width=350, seed=101)
    frames = generator.generate_scenario(num_frames=5)

    pipeline = VisualWeatherIntelligencePipeline()
    results = pipeline.process_sequence(frames)
    latest = results[-1]

    # Select the primary active storm cell (ID #1)
    primary_track = latest["active_tracks"][0]
    primary_dna = latest["dna_map"][primary_track.track_id]

    print(f"\n[Step 2] Live Storm Entity Fingerprinted:")
    print(f"   Event ID:       #{primary_track.track_id:02d}")
    print(f"   Archetype:      {primary_dna.archetype}")
    print(f"   Area:           {primary_track.history_features[-1].area_km2:.1f} km²")
    print(f"   Peak Intensity: {primary_track.history_features[-1].max_intensity:.1f} dBZ")
    print(f"   Storm DNA:      {[round(float(g), 2) for g in primary_dna.vector]}")

    # Step 3: Query Historical Memory Bank
    print("\n[Step 3] Querying Historical Storm Memory Bank for Structural & Physical Analogues...")
    memory_bank = HistoricalStormMemoryBank()
    analogs = memory_bank.query_analogs(primary_dna, top_k=2)

    print("-" * 80)
    print(f"{'Rank':<5} | {'Case Name':<30} | {'Cosine Sim':<12} | {'DNA Dist':<10} | {'Historical Date'}")
    print("-" * 80)

    for i, match in enumerate(analogs, 1):
        print(f"#{i:<4} | {match['name']:<30} | {match['similarity_score']:<12.3f} | {match['dna_distance']:<10.3f} | {match['date']}")

    print("-" * 80)

    # Step 4: Extract Forecast Autopsy for the Top Match
    top_match = analogs[0]
    autopsy = top_match["forecast_autopsy"]
    print(f"\n[Step 4] FORECAST AUTOPSY LESSON FOR TOP ANALOGUE ({top_match['name']}):")
    print(f"   Historic Region:       {top_match['region']}")
    print(f"   Observed Past Error:   {autopsy['dominant_error']}")
    print(f"   Reliable Past Model:   {autopsy['reliable_model']}")
    print(f"   Unreliable Past Model: {autopsy['unreliable_model']}")
    print(f"   Key Watchpoint Sensor: {autopsy['watchpoint_key']}")
    print("=" * 80)
    print("Key Takeaway:")
    print("Engine 1's Storm DNA enables immediate retrieval of comparable historical cases,")
    print("alerting forecasters to past model failure modes before they recur!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
