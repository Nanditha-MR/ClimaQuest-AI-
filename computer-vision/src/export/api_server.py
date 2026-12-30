"""
ClimaQuest AI — Export Module: HTTP Microservice & FastAPI Router Bridge
Provides a zero-dependency REST HTTP server and an optional FastAPI router factory
for Member 4 (Backend) to query live storm tracking, Storm DNA, GeoJSON, and nowcasts.
"""

import os
import json
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Any, Optional, List
import numpy as np

from ..vision.dna_memory import HistoricalStormMemoryBank


class SurveillanceServiceState:
    """In-memory + disk-backed state shared across HTTP endpoints."""

    def __init__(self, output_dir: str = "output"):
        from ..pipeline.engine import VisualWeatherIntelligencePipeline

        self.output_dir = output_dir
        self.pipeline = VisualWeatherIntelligencePipeline()
        self.memory_bank = HistoricalStormMemoryBank()
        self.frame_idx: int = 0
        self.latest_summary: Optional[Dict[str, Any]] = None
        self.latest_geojson: Optional[Dict[str, Any]] = None
        self._load_disk_cache()

    def _load_disk_cache(self):
        ledger_path = os.path.join(self.output_dir, "event_tracking_ledger.json")
        geojson_path = os.path.join(self.output_dir, "latest_events.geojson")
        if os.path.exists(ledger_path):
            try:
                with open(ledger_path, "r") as f:
                    ledger = json.load(f)
                if isinstance(ledger, list) and ledger:
                    self.latest_summary = ledger[-1]
                    self.frame_idx = len(ledger)
            except (json.JSONDecodeError, OSError):
                pass
        if os.path.exists(geojson_path):
            try:
                with open(geojson_path, "r") as f:
                    self.latest_geojson = json.load(f)
            except (json.JSONDecodeError, OSError):
                pass

    def get_active_storms(self) -> Dict[str, Any]:
        if self.latest_summary is None:
            self._load_disk_cache()
        if self.latest_summary is None:
            return {"timestamp": None, "frame_idx": 0, "active_event_count": 0, "events": []}
        return self.latest_summary

    def get_geojson(self) -> Dict[str, Any]:
        if self.latest_geojson is None:
            self._load_disk_cache()
        if self.latest_geojson is None:
            return {"type": "FeatureCollection", "features": []}
        return self.latest_geojson

    def get_storm_dna(self, track_id: int) -> Optional[Dict[str, Any]]:
        summary = self.get_active_storms()
        for ev in summary.get("events", []):
            if ev.get("track_id") == track_id:
                return ev.get("storm_dna")
        return None

    def get_prediction(self, track_id: int) -> Optional[List[Dict[str, Any]]]:
        summary = self.get_active_storms()
        for ev in summary.get("events", []):
            if ev.get("track_id") == track_id:
                return ev.get("nowcast_horizons", [])
        return None

    def process_grid_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Processes a 2D physical grid submitted via POST JSON."""
        grid = np.array(payload["grid"], dtype=np.float32)
        timestamp = payload.get("timestamp", "1970-01-01T00:00:00Z")
        bounds = payload.get("bounds")
        ir_raw = payload.get("ir_grid")
        ir_grid = np.array(ir_raw, dtype=np.float32) if ir_raw is not None else None

        res = self.pipeline.process_frame(
            grid=grid,
            timestamp=timestamp,
            frame_idx=self.frame_idx,
            bounds=bounds,
            ir_grid=ir_grid,
        )
        self.frame_idx += 1
        self.latest_summary = res["summary"]
        self.latest_geojson = res["geojson"]
        return {
            "summary": res["summary"],
            "geojson": res["geojson"],
        }


def make_http_handler(state: SurveillanceServiceState):
    """Creates a ThreadingHTTPServer request handler bound to a shared state."""

    class ClimaQuestCVHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status_code: int, payload: Any):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.connection.sendall(body)
            self.close_connection = False

        def log_message(self, format, *args):  # noqa: A002
            # Silence noisy default stdout logging during tests
            pass

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send_json(200, {
                    "service": "ClimaQuest AI — Engine 1 REST Microservice",
                    "status": "running",
                    "endpoints": {
                        "health": "/health",
                        "active_storms": "/api/v1/surveillance/active-storms",
                        "geojson": "/api/v1/surveillance/geojson",
                        "storm_dna": "/api/v1/surveillance/dna/{track_id}",
                        "nowcast_predict": "/api/v1/surveillance/predict/{track_id}",
                        "process_grid_post": "POST /api/v1/surveillance/process-grid",
                    },
                })
                return
            if path == "/health":
                self._send_json(200, {"status": "ok", "engine": "Engine 1 - Visual Weather Intelligence"})
                return
            if path == "/api/v1/surveillance/active-storms":
                self._send_json(200, state.get_active_storms())
                return
            if path == "/api/v1/surveillance/geojson":
                self._send_json(200, state.get_geojson())
                return
            if path.startswith("/api/v1/surveillance/dna/"):
                try:
                    tid = int(path.rsplit("/", 1)[-1])
                except ValueError:
                    self._send_json(400, {"error": "Invalid track_id"})
                    return
                dna = state.get_storm_dna(tid)
                if dna is None:
                    self._send_json(404, {"error": f"Track {tid} not found"})
                else:
                    self._send_json(200, dna)
                return
            if path.startswith("/api/v1/surveillance/predict/"):
                try:
                    tid = int(path.rsplit("/", 1)[-1])
                except ValueError:
                    self._send_json(400, {"error": "Invalid track_id"})
                    return
                pred = state.get_prediction(tid)
                if pred is None:
                    self._send_json(404, {"error": f"Track {tid} not found"})
                else:
                    self._send_json(200, {"track_id": tid, "nowcast_horizons": pred})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/v1/surveillance/process-grid":
                self._send_json(404, {"error": f"Unknown endpoint: {path}"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
                if "grid" not in payload:
                    self._send_json(400, {"error": "Missing required field 'grid'"})
                    return
                result = state.process_grid_payload(payload)
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})

    return ClimaQuestCVHandler


def create_fastapi_router(output_dir: str = "output"):
    """
    Optional FastAPI APIRouter factory for Member 4's FastAPI application.
    Requires `fastapi` to be installed in the host backend environment.
    """
    from fastapi import APIRouter, HTTPException  # type: ignore

    router = APIRouter(prefix="/api/v1/surveillance", tags=["Engine 1 - Visual Intelligence"])
    state = SurveillanceServiceState(output_dir=output_dir)

    @router.get("/active-storms")
    def active_storms():
        return state.get_active_storms()

    @router.get("/geojson")
    def geojson():
        return state.get_geojson()

    @router.get("/dna/{track_id}")
    def storm_dna(track_id: int):
        dna = state.get_storm_dna(track_id)
        if dna is None:
            raise HTTPException(status_code=404, detail=f"Track {track_id} not found")
        return dna

    @router.get("/predict/{track_id}")
    def predict_track(track_id: int):
        pred = state.get_prediction(track_id)
        if pred is None:
            raise HTTPException(status_code=404, detail=f"Track {track_id} not found")
        return {"track_id": track_id, "nowcast_horizons": pred}

    @router.post("/process-grid")
    def process_grid(payload: Dict[str, Any]):
        if "grid" not in payload:
            raise HTTPException(status_code=400, detail="Missing required field 'grid'")
        return state.process_grid_payload(payload)

    return router


def main():
    parser = argparse.ArgumentParser(description="ClimaQuest AI Engine 1 REST Microservice")
    parser.add_argument("--host", default="127.0.0.1", help="Host address")
    parser.add_argument("--port", type=int, default=8002, help="Port to listen on")
    parser.add_argument("--output-dir", default="output", help="Output directory with tracking ledger")
    args = parser.parse_args()

    state = SurveillanceServiceState(output_dir=args.output_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_http_handler(state))
    print(f"[*] ClimaQuest AI Engine 1 API server listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Server stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
