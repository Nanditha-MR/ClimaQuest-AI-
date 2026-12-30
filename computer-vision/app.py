"""
ClimaQuest AI — Interactive Mission Control Web Dashboard (Engine 1)
Zero-dependency dark-navy interactive web UI powered by Python stdlib http.server.
Run: python app.py --port 8050
"""

import os
import sys
import json
import base64
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Any, List
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.synthetic_radar import MeteorologicalSequenceGenerator
from src.data.cyclone_michaung import CycloneMichaungCaseStudy
from src.data.real_data_fetcher import MultiSensorNetCDFBuilder
from src.data.grid_loader import MeteorologicalGridLoader
from src.pipeline.engine import VisualWeatherIntelligencePipeline
from src.vision.dna_memory import HistoricalStormMemoryBank


def _grid_to_base64_png(grid: np.ndarray) -> str:
    """Encodes a 2D physical dBZ grid into a base64 false-color radar PNG."""
    norm = np.clip((grid - 5.0) / 65.0 * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    # Darken very low background noise (< 12 dBZ) into deep navy (#060a14)
    bg_mask = grid < 12.0
    colored[bg_mask] = [20, 10, 6]  # BGR for #060a14
    ok, buf = cv2.imencode(".png", colored)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


class DashboardDatasetCache:
    """Precomputes and caches Engine 1 surveillance sequences for interactive browsing."""

    def __init__(self):
        self.memory_bank = HistoricalStormMemoryBank()
        self.datasets: Dict[str, Dict[str, Any]] = {}

    def get_dataset(self, key: str) -> Dict[str, Any]:
        if key in self.datasets:
            return self.datasets[key]

        if key == "michaung":
            loader = CycloneMichaungCaseStudy(height=320, width=320, seed=2023)
            raw_frames = loader.generate_sequence(num_frames=8)
            pipeline = VisualWeatherIntelligencePipeline(
                envelope_threshold=28.0,
                core_threshold=45.0,
                min_cell_area_px=35,
                resolution_km=2.75,
                dt_hours=3.0,
                max_search_radius_px=80.0,
            )
            title = "Cyclone Michaung (Bay of Bengal, Dec 2023)"
        elif key == "netcdf":
            nc_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "data",
                "samples",
                "bay_of_bengal_precip_ir.nc",
            )
            if not os.path.exists(nc_path):
                MultiSensorNetCDFBuilder.build_bay_of_bengal_sample(nc_path, num_frames=6)
            raw_frames = MeteorologicalGridLoader.load_netcdf_sequence(nc_path)
            pipeline = VisualWeatherIntelligencePipeline(
                envelope_threshold=22.0,
                core_threshold=40.0,
                min_cell_area_px=20,
                resolution_km=5.5,
                dt_hours=3.0,
                max_search_radius_px=45.0,
                require_convective_core=True,
            )
            title = "Bay of Bengal Multi-Sensor NetCDF (Precip + IR Filter)"
        else:
            key = "convective"
            gen = MeteorologicalSequenceGenerator(height=320, width=320, seed=101)
            raw_frames = gen.generate_scenario(num_frames=12)
            pipeline = VisualWeatherIntelligencePipeline(
                envelope_threshold=25.0,
                core_threshold=42.0,
                min_cell_area_px=25,
                resolution_km=2.7,
                dt_hours=0.25,
                max_search_radius_px=55.0,
            )
            title = "Convective Supercell & Squall Line Sequence"

        results = pipeline.process_sequence(raw_frames)
        payload_frames: List[Dict[str, Any]] = []

        # Maintain centroid trails per track across frames
        trails: Dict[int, List[List[float]]] = {}

        for idx, (raw, res) in enumerate(zip(raw_frames, results)):
            grid = raw["grid"]
            summary = res["summary"]
            dna_map = res["dna_map"]

            events_enriched = []
            for ev in summary["events"]:
                tid = ev["track_id"]
                trails.setdefault(tid, []).append(ev["spatial"]["centroid_px"])

                # Contour points in pixel space for canvas overlay
                track_obj = next((t for t in res["active_tracks"] if t.track_id == tid), None)
                contour_pts = []
                if track_obj is not None:
                    sq = track_obj.latest_contour.squeeze()
                    if sq.ndim == 2:
                        contour_pts = [[int(p[0]), int(p[1])] for p in sq[::2]]

                analogs = self.memory_bank.query_analogs(dna_map[tid], top_k=2) if tid in dna_map else []
                ev_copy = dict(ev)
                ev_copy["trail_px"] = [list(pt) for pt in trails[tid]]
                ev_copy["contour_px"] = contour_pts
                ev_copy["historical_analogs"] = analogs
                events_enriched.append(ev_copy)

            payload_frames.append({
                "frame_idx": idx,
                "timestamp": summary["timestamp"],
                "width": int(grid.shape[1]),
                "height": int(grid.shape[0]),
                "image_b64": _grid_to_base64_png(grid),
                "events": events_enriched,
                "amv_vectors": summary.get("atmospheric_motion_vectors", []),
            })

        bundle = {
            "dataset_key": key,
            "title": title,
            "frames": payload_frames,
        }
        self.datasets[key] = bundle
        return bundle


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ClimaQuest AI — Engine 1 Mission Control</title>
  <style>
    :root {
      --bg: #070c1a;
      --panel: #0d152b;
      --border: #1d2d4e;
      --cyan: #00f5d4;
      --amber: #ffbe0b;
      --magenta: #f72585;
      --text: #e2e8f0;
      --muted: #94a3b8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text);
    }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; padding: 14px 22px; border-bottom: 1px solid var(--border);
      background: #0a1022;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); }
    .brand h1 { margin: 0; font-size: 16px; letter-spacing: 0.08em; color: var(--cyan); }
    .brand span { font-size: 12px; color: var(--muted); }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    select, button {
      background: var(--panel); color: var(--text); border: 1px solid var(--border);
      padding: 7px 12px; border-radius: 6px; font-size: 13px; cursor: pointer;
    }
    button.primary { border-color: var(--cyan); color: var(--cyan); font-weight: 600; }
    button:hover, select:hover { border-color: var(--cyan); }
    main {
      display: grid; grid-template-columns: minmax(360px, 1.45fr) 1fr; gap: 16px;
      padding: 16px 20px; max-width: 1500px; margin: 0 auto;
    }
    @media (max-width: 1000px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 14px;
    }
    .card-title {
      font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase;
      color: var(--cyan); margin: 0 0 10px 0; font-weight: 700;
      display: flex; justify-content: space-between; align-items: center;
    }
    .canvas-wrap {
      position: relative; width: 100%; aspect-ratio: 1 / 1; max-height: 540px;
      background: #050914; border-radius: 8px; overflow: hidden; border: 1px solid #16223d;
      display: flex; align-items: center; justify-content: center;
    }
    canvas { width: 100%; height: 100%; object-fit: contain; cursor: crosshair; }
    .timeline-bar {
      display: flex; align-items: center; gap: 12px; margin-top: 12px;
    }
    .timeline-bar input[type=range] { flex: 1; accent-color: var(--cyan); }
    .toggles { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 10px; font-size: 12px; color: var(--muted); }
    .toggles label { display: flex; align-items: center; gap: 5px; cursor: pointer; }
    .stack { display: flex; flex-direction: column; gap: 14px; }
    .storm-list { display: flex; flex-wrap: wrap; gap: 8px; }
    .storm-pill {
      padding: 6px 10px; border-radius: 6px; border: 1px solid var(--border);
      background: #0a1124; font-size: 12px; cursor: pointer;
    }
    .storm-pill.active { border-color: var(--cyan); background: rgba(0, 245, 212, 0.12); color: var(--cyan); }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .metric { background: #091021; padding: 8px 10px; border-radius: 6px; border: 1px solid #15213b; }
    .metric .k { font-size: 11px; color: var(--muted); }
    .metric .v { font-size: 14px; font-weight: 600; margin-top: 2px; color: #f8fafc; }
    .dna-row { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    svg#dnaRadar { width: 220px; height: 220px; flex-shrink: 0; }
    .emb-bars { display: flex; align-items: flex-end; gap: 3px; height: 64px; margin-top: 6px; }
    .emb-bar { flex: 1; background: linear-gradient(180deg, var(--cyan), #0284c7); border-radius: 2px 2px 0 0; min-height: 2px; }
    .autopsy { font-size: 12px; line-height: 1.5; color: #cbd5e1; background: #091021; padding: 10px; border-radius: 6px; border-left: 3px solid var(--amber); }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <div class="dot"></div>
      <div>
        <h1>CLIMAQUEST AI — ENGINE 1 MISSION CONTROL</h1>
        <span id="datasetTitle">Loading surveillance dataset...</span>
      </div>
    </div>
    <div class="controls">
      <select id="datasetSelect">
        <option value="convective">Convective Supercell & Squall Line</option>
        <option value="michaung">Cyclone Michaung (Bay of Bengal, Dec 2023)</option>
        <option value="netcdf">Multi-Sensor NetCDF (Precip + IR Filter)</option>
      </select>
      <button class="primary" id="playBtn">Play</button>
    </div>
  </header>

  <main>
    <section class="card">
      <div class="card-title">
        <span>Radar / Precipitation Surveillance</span>
        <span id="tsBadge" style="color: var(--amber);">--</span>
      </div>
      <div class="canvas-wrap">
        <canvas id="radarCanvas"></canvas>
      </div>
      <div class="timeline-bar">
        <span style="font-size:12px; color:var(--muted);">Frame</span>
        <input type="range" id="frameSlider" min="0" max="0" value="0" />
        <span id="frameLabel" style="font-size:12px; min-width:52px; text-align:right;">0 / 0</span>
      </div>
      <div class="toggles">
        <label><input type="checkbox" id="togContours" checked /> Contours</label>
        <label><input type="checkbox" id="togTrails" checked /> Past Trails</label>
        <label><input type="checkbox" id="togAmv" checked /> Optical Flow AMVs</label>
        <label><input type="checkbox" id="togNowcast" checked /> +15/+30/+60m Nowcast Cone</label>
      </div>
    </section>

    <section class="stack">
      <div class="card">
        <div class="card-title">Active Tracked Storms <span id="stormCount">0</span></div>
        <div class="storm-list" id="stormList"></div>
      </div>

      <div class="card">
        <div class="card-title">Storm DNA Studio <span id="archetypeTag" style="color: var(--amber);">--</span></div>
        <div class="dna-row">
          <svg id="dnaRadar" viewBox="0 0 240 240"></svg>
          <div style="flex:1; min-width: 180px;">
            <div class="grid-2" id="metricsGrid"></div>
            <div style="margin-top:10px; font-size:11px; color:var(--muted);">16-Dim Deep Visual Embedding</div>
            <div class="emb-bars" id="embBars"></div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Engine 5 Historical Analogue & Forecast Autopsy</div>
        <div class="autopsy" id="autopsyBox">Select a storm cell to inspect closest historical twins.</div>
      </div>
    </section>
  </main>

  <script>
    let bundle = null;
    let currentIdx = 0;
    let selectedTrackId = null;
    let timer = null;

    const canvas = document.getElementById('radarCanvas');
    const ctx = canvas.getContext('2d');
    const bgImg = new Image();

    async function loadDataset(key) {
      stopPlay();
      document.getElementById('datasetTitle').textContent = 'Processing sequence...';
      const resp = await fetch('/api/dashboard/dataset?name=' + encodeURIComponent(key));
      bundle = await resp.json();
      document.getElementById('datasetTitle').textContent = bundle.title;
      const slider = document.getElementById('frameSlider');
      slider.max = Math.max(0, bundle.frames.length - 1);
      currentIdx = bundle.frames.length > 1 ? bundle.frames.length - 1 : 0;
      slider.value = currentIdx;
      selectedTrackId = null;
      renderFrame();
    }

    function stopPlay() {
      if (timer) { clearInterval(timer); timer = null; }
      document.getElementById('playBtn').textContent = 'Play';
    }

    document.getElementById('playBtn').onclick = () => {
      if (timer) { stopPlay(); return; }
      document.getElementById('playBtn').textContent = 'Pause';
      timer = setInterval(() => {
        if (!bundle) return;
        currentIdx = (currentIdx + 1) % bundle.frames.length;
        document.getElementById('frameSlider').value = currentIdx;
        renderFrame();
      }, 650);
    };

    document.getElementById('datasetSelect').onchange = (e) => loadDataset(e.target.value);
    document.getElementById('frameSlider').oninput = (e) => {
      currentIdx = parseInt(e.target.value, 10);
      renderFrame();
    };
    ['togContours', 'togTrails', 'togAmv', 'togNowcast'].forEach(id => {
      document.getElementById(id).onchange = () => renderFrame();
    });

    canvas.onclick = (evt) => {
      if (!bundle) return;
      const frame = bundle.frames[currentIdx];
      const rect = canvas.getBoundingClientRect();
      const px = (evt.clientX - rect.left) / rect.width * frame.width;
      const py = (evt.clientY - rect.top) / rect.height * frame.height;
      let bestId = selectedTrackId, bestDist = 45;
      for (const ev of frame.events) {
        const [cx, cy] = ev.spatial.centroid_px;
        const d = Math.hypot(cx - px, cy - py);
        if (d < bestDist) { bestDist = d; bestId = ev.track_id; }
      }
      if (bestId !== null) { selectedTrackId = bestId; renderFrame(); }
    };

    function renderFrame() {
      if (!bundle || !bundle.frames.length) return;
      const frame = bundle.frames[currentIdx];
      document.getElementById('tsBadge').textContent = frame.timestamp;
      document.getElementById('frameLabel').textContent = `${currentIdx + 1} / ${bundle.frames.length}`;
      document.getElementById('stormCount').textContent = `${frame.events.length} active`;

      if (!frame.events.some(e => e.track_id === selectedTrackId)) {
        selectedTrackId = frame.events.length ? frame.events[0].track_id : null;
      }

      canvas.width = frame.width;
      canvas.height = frame.height;

      bgImg.onload = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(bgImg, 0, 0, canvas.width, canvas.height);
        drawOverlays(frame);
      };
      bgImg.src = 'data:image/png;base64,' + frame.image_b64;

      renderSidebar(frame);
    }

    function drawOverlays(frame) {
      const showContours = document.getElementById('togContours').checked;
      const showTrails = document.getElementById('togTrails').checked;
      const showAmv = document.getElementById('togAmv').checked;
      const showNowcast = document.getElementById('togNowcast').checked;

      if (showAmv && frame.amv_vectors) {
        ctx.strokeStyle = 'rgba(255,255,255,0.45)';
        ctx.lineWidth = 1.1;
        for (const v of frame.amv_vectors) {
          const ex = v.x + v.u_kmh * 0.25;
          const ey = v.y - v.v_kmh * 0.25;
          ctx.beginPath(); ctx.moveTo(v.x, v.y); ctx.lineTo(ex, ey); ctx.stroke();
        }
      }

      for (const ev of frame.events) {
        const isSel = ev.track_id === selectedTrackId;
        const color = isSel ? '#00f5d4' : '#ffbe0b';

        if (showTrails && ev.trail_px && ev.trail_px.length > 1) {
          ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ev.trail_px.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
          ctx.stroke(); ctx.setLineDash([]);
        }

        if (showContours && ev.contour_px && ev.contour_px.length > 2) {
          ctx.strokeStyle = color; ctx.lineWidth = isSel ? 2.2 : 1.4;
          ctx.beginPath();
          ev.contour_px.forEach((p, i) => i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1]));
          ctx.closePath(); ctx.stroke();
        }

        if (showNowcast && ev.nowcast_horizons && ev.nowcast_horizons.length) {
          ctx.strokeStyle = '#f72585'; ctx.lineWidth = 1.5; ctx.setLineDash([2, 3]);
          ctx.beginPath();
          const [cx, cy] = ev.spatial.centroid_px;
          ctx.moveTo(cx, cy);
          for (const h of ev.nowcast_horizons) {
            ctx.lineTo(h.predicted_centroid_px[0], h.predicted_centroid_px[1]);
          }
          ctx.stroke(); ctx.setLineDash([]);
          for (const h of ev.nowcast_horizons) {
            ctx.fillStyle = '#f72585';
            ctx.beginPath(); ctx.arc(h.predicted_centroid_px[0], h.predicted_centroid_px[1], 3, 0, Math.PI * 2); ctx.fill();
          }
        }

        const [cx, cy] = ev.spatial.centroid_px;
        ctx.fillStyle = '#ffffff'; ctx.strokeStyle = color; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(cx, cy, 4.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

        ctx.font = 'bold 11px monospace';
        ctx.fillStyle = 'rgba(8, 14, 30, 0.85)';
        const label = `ID:${ev.track_id} ${ev.radiometric.max_intensity}dBZ`;
        ctx.fillRect(cx + 8, cy - 12, ctx.measureText(label).width + 8, 16);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, cx + 12, cy);
      }
    }

    function renderSidebar(frame) {
      const list = document.getElementById('stormList');
      list.innerHTML = '';
      for (const ev of frame.events) {
        const pill = document.createElement('div');
        pill.className = 'storm-pill' + (ev.track_id === selectedTrackId ? ' active' : '');
        pill.textContent = `ID #${ev.track_id} · ${ev.status} (${ev.radiometric.max_intensity} dBZ)`;
        pill.onclick = () => { selectedTrackId = ev.track_id; renderFrame(); };
        list.appendChild(pill);
      }

      const sel = frame.events.find(e => e.track_id === selectedTrackId);
      if (!sel) return;

      document.getElementById('archetypeTag').textContent = sel.storm_dna.archetype;
      drawDnaRadar(sel.storm_dna.genes);

      const sd = sel.shape_dynamics || {};
      const pers = sel.persistence || {};
      const flow = sel.optical_flow || {};
      const metrics = [
        ['Area', `${sel.spatial.area_km2} km²`],
        ['Peak / Mean', `${sel.radiometric.max_intensity} / ${sel.radiometric.mean_intensity} dBZ`],
        ['Speed / Bearing', `${sel.kinematics.speed_kmh} km/h @ ${sel.kinematics.bearing_deg}°`],
        ['Growth Rate', `${sel.kinematics.growth_rate_pct_hr > 0 ? '+' : ''}${sel.kinematics.growth_rate_pct_hr}% / hr`],
        ['AMV Vorticity', `${flow.mean_vorticity_per_hr ?? 0} / hr`],
        ['Persistence', `${pers.persistence_score ?? 0} (IoU ${sd.shape_persistence_iou ?? 1})`],
      ];
      document.getElementById('metricsGrid').innerHTML = metrics.map(
        ([k, v]) => `<div class="metric"><div class="k">${k}</div><div class="v">${v}</div></div>`
      ).join('');

      const emb = sel.storm_dna.deep_embedding || [];
      const maxE = Math.max(0.01, ...emb);
      document.getElementById('embBars').innerHTML = emb.map(
        v => `<div class="emb-bar" style="height:${Math.round((v / maxE) * 100)}%" title="${v}"></div>`
      ).join('');

      const topA = (sel.historical_analogs && sel.historical_analogs[0]) || null;
      if (topA) {
        const aut = topA.forecast_autopsy;
        document.getElementById('autopsyBox').innerHTML =
          `<b>Top Twin:</b> ${topA.name} (${topA.date}) — Cosine Sim <b>${topA.similarity_score}</b><br>` +
          `<b>Past Model Error:</b> ${aut.dominant_error}<br>` +
          `<b>Reliable Model:</b> ${aut.reliable_model}<br>` +
          `<b>Key Watchpoint:</b> ${aut.watchpoint_key}`;
      }
    }

    function drawDnaRadar(genes) {
      const svg = document.getElementById('dnaRadar');
      const labels = Object.keys(genes);
      const vals = Object.values(genes);
      const cx = 120, cy = 120, r = 78;
      let html = '';
      for (const ring of [0.25, 0.5, 0.75, 1.0]) {
        html += `<circle cx="${cx}" cy="${cy}" r="${r * ring}" fill="none" stroke="#1e293b" stroke-width="1"/>`;
      }
      const pts = [];
      labels.forEach((lbl, i) => {
        const ang = (Math.PI * 2 * i / labels.length) - Math.PI / 2;
        const x2 = cx + r * Math.cos(ang), y2 = cy + r * Math.sin(ang);
        html += `<line x1="${cx}" y1="${cy}" x2="${x2}" y2="${y2}" stroke="#1e293b" stroke-width="1"/>`;
        const lx = cx + (r + 16) * Math.cos(ang), ly = cy + (r + 16) * Math.sin(ang);
        const shortLbl = lbl.split(' ').map(w => w[0]).join('');
        html += `<text x="${lx}" y="${ly}" fill="#94a3b8" font-size="9" text-anchor="middle" dominant-baseline="middle">${shortLbl}</text>`;
        const vr = r * vals[i];
        pts.push(`${cx + vr * Math.cos(ang)},${cy + vr * Math.sin(ang)}`);
      });
      html += `<polygon points="${pts.join(' ')}" fill="rgba(0,245,212,0.25)" stroke="#00f5d4" stroke-width="2"/>`;
      svg.innerHTML = html;
    }

    loadDataset('convective');
  </script>
</body>
</html>
"""


def make_dashboard_handler(cache: DashboardDatasetCache):
    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            pass

        def _send_bytes(self, status_code: int, content_type: str, body: bytes):
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.connection.sendall(body)
            self.close_connection = False

        def do_GET(self):  # noqa: N802
            try:
                if self.path == "/" or self.path.startswith("/?"):
                    self._send_bytes(200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
                    return

                if self.path.startswith("/api/dashboard/dataset"):
                    name = "convective"
                    if "name=" in self.path:
                        name = self.path.split("name=", 1)[1].split("&", 1)[0]
                    bundle = cache.get_dataset(name)
                    self._send_bytes(200, "application/json", json.dumps(bundle).encode("utf-8"))
                    return

                self._send_bytes(404, "application/json", b'{"error":"Not found"}')
            except Exception as exc:
                self._send_bytes(500, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))

    return DashboardHandler


def main():
    parser = argparse.ArgumentParser(description="ClimaQuest AI Engine 1 Interactive Dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    cache = DashboardDatasetCache()
    server = ThreadingHTTPServer((args.host, args.port), make_dashboard_handler(cache))
    print(f"[*] ClimaQuest AI Mission Control Dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Dashboard stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
