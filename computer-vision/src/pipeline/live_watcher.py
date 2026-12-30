"""
ClimaQuest AI — Pipeline Module: Live Ingestion & Streaming Watcher Daemon
Continuously monitors an incoming data directory for new radar or satellite rasters,
processing them in real time and persisting live GeoJSON and JSON ledger files.
"""

import os
import json
import time
import argparse
from typing import Set, Optional, List, Dict, Any

from ..data.grid_loader import MeteorologicalGridLoader
from .engine import VisualWeatherIntelligencePipeline


class LiveMeteorologicalWatcher:
    """
    Watches a target directory for newly arrived observation rasters
    (PNG, GeoTIFF, NetCDF, NPY), automatically streaming them into Engine 1's
    computer vision pipeline and persisting live outputs for Member 4 & Member 1.
    """

    SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy", ".nc", ".nc4"}

    def __init__(
        self,
        watch_dir: str,
        output_dir: str,
        poll_interval_sec: float = 1.0,
        resolution_km: float = 2.5,
        dt_hours: float = 0.25,
        bounds: Optional[Dict[str, float]] = None,
    ):
        self.watch_dir = watch_dir
        self.output_dir = output_dir
        self.poll_interval_sec = poll_interval_sec
        self.default_bounds = bounds
        self.pipeline = VisualWeatherIntelligencePipeline(
            resolution_km=resolution_km,
            dt_hours=dt_hours,
        )
        self.processed_files: Set[str] = set()
        self.ledger: List[Dict[str, Any]] = []
        self.frame_counter: int = 0

        os.makedirs(self.watch_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

        # Load existing ledger if present so streaming appends cleanly
        ledger_path = os.path.join(self.output_dir, "event_tracking_ledger.json")
        if os.path.exists(ledger_path):
            try:
                with open(ledger_path, "r") as f:
                    existing = json.load(f)
                if isinstance(existing, list):
                    self.ledger = existing
                    self.frame_counter = len(existing)
            except (json.JSONDecodeError, OSError):
                self.ledger = []

    @staticmethod
    def _atomic_write_json(target_path: str, payload: Any):
        """Writes JSON atomically via a temporary file to prevent partial reads."""
        tmp_path = f"{target_path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, target_path)

    def process_file(self, filepath: str) -> Optional[dict]:
        """Loads and processes a single newly arrived file and persists outputs."""
        t_start = time.perf_counter()
        loaded = MeteorologicalGridLoader.load_auto(filepath)
        grid = loaded["grid"]
        bounds = loaded.get("bounds") or self.default_bounds

        timestamp_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        render_dir = os.path.join(self.output_dir, "frames")

        result = self.pipeline.process_frame(
            grid=grid,
            timestamp=timestamp_str,
            frame_idx=self.frame_counter,
            bounds=bounds,
            render_output_dir=render_dir,
        )

        # Persist latest GeoJSON and append to tracking ledger atomically
        self.ledger.append(result["summary"])
        ledger_path = os.path.join(self.output_dir, "event_tracking_ledger.json")
        geojson_path = os.path.join(self.output_dir, "latest_events.geojson")
        self._atomic_write_json(ledger_path, self.ledger)
        self._atomic_write_json(geojson_path, result["geojson"])

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.frame_counter += 1

        summary = result["summary"]
        active_count = summary["active_event_count"]
        top_storm = summary["events"][0] if summary["events"] else None

        top_info = (
            f"Top Event ID {top_storm['track_id']} ({top_storm['status']} | {top_storm['radiometric']['max_intensity']} dBZ)"
            if top_storm
            else "No convective cells"
        )

        print(
            f"[LIVE INGESTION] '{os.path.basename(filepath)}' processed in {elapsed_ms:.1f}ms | "
            f"Active Storms: {active_count} | {top_info}",
            flush=True,
        )

        return result

    def run_poll_loop(self, max_cycles: Optional[int] = None):
        """Runs the monitoring loop."""
        print("[*] ClimaQuest AI Watcher started.", flush=True)
        print(f"[*] Monitoring directory: {os.path.abspath(self.watch_dir)}", flush=True)
        print(f"[*] Output directory:     {os.path.abspath(self.output_dir)}", flush=True)
        print(f"[*] Polling every {self.poll_interval_sec}s. Drop radar/satellite files to process.\n", flush=True)

        cycles = 0
        try:
            while max_cycles is None or cycles < max_cycles:
                files = sorted(os.listdir(self.watch_dir))
                for fname in files:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in self.SUPPORTED_EXTENSIONS and fname not in self.processed_files:
                        full_path = os.path.join(self.watch_dir, fname)
                        try:
                            self.process_file(full_path)
                            self.processed_files.add(fname)
                        except Exception as e:
                            print(f"[!] Error processing {fname}: {e}")

                time.sleep(self.poll_interval_sec)
                cycles += 1
        except KeyboardInterrupt:
            print("\n[*] Watcher terminated by user.")


def main():
    parser = argparse.ArgumentParser(description="ClimaQuest AI Real-Time Ingestion Watcher")
    parser.add_argument("--watch-dir", default="data/incoming", help="Path to monitor for incoming images")
    parser.add_argument("--output-dir", default="output", help="Path to write live JSON and GeoJSON outputs")
    parser.add_argument("--poll-interval", type=float, default=1.0, help="Polling interval in seconds")
    args = parser.parse_args()

    watcher = LiveMeteorologicalWatcher(
        watch_dir=args.watch_dir,
        output_dir=args.output_dir,
        poll_interval_sec=args.poll_interval,
    )
    watcher.run_poll_loop()


if __name__ == "__main__":
    main()
