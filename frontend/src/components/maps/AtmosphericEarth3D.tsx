import { useEffect, useRef } from 'react';
import type { LocationOut } from '../../types/api';

interface AtmosphericEarth3DProps {
  locations: LocationOut[];
  selectedLocationId: number | null;
  anomalyLocationIds?: number[];
  onSelectLocation?: (id: number) => void;
  size?: number;
}

export function AtmosphericEarth3D({
  locations,
  selectedLocationId,
  anomalyLocationIds = [],
  onSelectLocation,
  size = 420,
}: AtmosphericEarth3DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rotationRef = useRef(0.35);
  const texOffsetRef = useRef(0.0);
  const projectedRef = useRef<Array<{ id: number; x: number; y: number; visible: boolean }>>([]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    const earthImg = new Image();
    earthImg.src = '/images/earth-satellite-globe.jpg';

    let animId = 0;
    const anomalySet = new Set(anomalyLocationIds);

    const particles = Array.from({ length: 40 }, (_, i) => ({
      lat: ((i * 37) % 130) - 65,
      lon: (i * 53) % 360,
      speed: 0.004 + (i % 5) * 0.0014,
      len: 0.14 + (i % 3) * 0.06,
    }));

    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (canvas.width !== size * dpr || canvas.height !== size * dpr) {
        canvas.width = size * dpr;
        canvas.height = size * dpr;
      }
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, size, size);

      const cx = size / 2;
      const cy = size / 2;
      const r = size * 0.375;
      const rot = rotationRef.current;

      // Outer atmospheric halo
      const halo = ctx.createRadialGradient(cx - r * 0.15, cy - r * 0.15, r * 0.85, cx, cy, r + 40);
      halo.addColorStop(0, 'rgba(66, 214, 195, 0.22)');
      halo.addColorStop(0.55, 'rgba(8, 126, 131, 0.14)');
      halo.addColorStop(1, 'rgba(3, 6, 9, 0)');
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(cx, cy, r + 40, 0, Math.PI * 2);
      ctx.fill();

      // Outer orbital telemetry rings & degree ticks (Deep Ocean + Turquoise + Champagne Gold)
      ctx.strokeStyle = 'rgba(66, 214, 195, 0.22)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(cx, cy, r + 26, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(8, 126, 131, 0.42)';
      ctx.setLineDash([4, 6]);
      ctx.beginPath();
      ctx.ellipse(cx, cy, r + 34, r * 0.42, -0.35 + rot * 0.15, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = 'rgba(66, 214, 195, 0.28)';
      ctx.beginPath();
      ctx.ellipse(cx, cy, r + 30, r * 0.38, 0.42 - rot * 0.12, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      for (let deg = 0; deg < 360; deg += 15) {
        const rad = (deg * Math.PI) / 180;
        const inner = r + 22;
        const outer = deg % 45 === 0 ? r + 30 : r + 26;
        ctx.strokeStyle = deg % 45 === 0 ? 'rgba(230, 181, 102, 0.55)' : 'rgba(145, 170, 169, 0.22)';
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(rad) * inner, cy + Math.sin(rad) * inner);
        ctx.lineTo(cx + Math.cos(rad) * outer, cy + Math.sin(rad) * outer);
        ctx.stroke();
      }

      // Clipped 3D rotating Earth sphere
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.clip();

      // Base ocean fill
      ctx.fillStyle = '#070D12';
      ctx.fillRect(cx - r, cy - r, r * 2, r * 2);

      // Continuously scrolling satellite Earth texture inside the spherical clip
      if (earthImg.complete && earthImg.naturalWidth > 0) {
        const span = r * 2.18;
        const shift = (texOffsetRef.current % span);
        const yTop = cy - r * 1.04;
        const h = r * 2.08;
        ctx.drawImage(earthImg, cx - r - shift, yTop, span, h);
        ctx.drawImage(earthImg, cx - r - shift + span, yTop, span, h);
      }

      // 3D spherical lighting & day/night terminator
      const sphereShade = ctx.createRadialGradient(cx - r * 0.34, cy - r * 0.32, r * 0.12, cx, cy, r);
      sphereShade.addColorStop(0, 'rgba(243, 250, 250, 0.08)');
      sphereShade.addColorStop(0.55, 'rgba(7, 13, 18, 0.18)');
      sphereShade.addColorStop(0.88, 'rgba(3, 6, 9, 0.72)');
      sphereShade.addColorStop(1, 'rgba(3, 6, 9, 0.92)');
      ctx.fillStyle = sphereShade;
      ctx.fillRect(cx - r, cy - r, r * 2, r * 2);

      // Lat/lon graticule
      ctx.strokeStyle = 'rgba(66, 214, 195, 0.16)';
      ctx.lineWidth = 0.7;
      for (const latDeg of [-45, 0, 45]) {
        const latRad = (latDeg * Math.PI) / 180;
        const ry = Math.cos(latRad) * r * 0.18;
        const yPos = cy - Math.sin(latRad) * r;
        ctx.beginPath();
        ctx.ellipse(cx, yPos, Math.cos(latRad) * r, ry, 0, 0, Math.PI * 2);
        ctx.stroke();
      }
      for (let lonDeg = 0; lonDeg < 180; lonDeg += 45) {
        const a = (lonDeg * Math.PI) / 180 + rot;
        ctx.beginPath();
        ctx.ellipse(cx, cy, Math.max(1, Math.abs(Math.cos(a)) * r), r, 0, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Animated jet-stream wind streaks
      ctx.strokeStyle = 'rgba(243, 250, 250, 0.34)';
      ctx.lineWidth = 1.1;
      for (const p of particles) {
        const latRad = (p.lat * Math.PI) / 180;
        const lon1 = (p.lon * Math.PI) / 180 + rot * (1 + p.speed * 120);
        const lon2 = lon1 + p.len;
        const z1 = Math.cos(latRad) * Math.cos(lon1);
        const z2 = Math.cos(latRad) * Math.cos(lon2);
        if (z1 > 0.05 && z2 > 0.05) {
          ctx.beginPath();
          ctx.moveTo(cx + r * Math.cos(latRad) * Math.sin(lon1), cy - r * Math.sin(latRad));
          ctx.lineTo(cx + r * Math.cos(latRad) * Math.sin(lon2), cy - r * Math.sin(latRad));
          ctx.stroke();
        }
      }

      // Atmospheric turquoise rim
      ctx.strokeStyle = 'rgba(66, 214, 195, 0.55)';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(cx, cy, r - 0.8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      // Monitored station beacons
      const nextProjected: Array<{ id: number; x: number; y: number; visible: boolean }> = [];
      for (const loc of locations) {
        const lat = (loc.latitude * Math.PI) / 180;
        const lon = (loc.longitude * Math.PI) / 180 + rot;
        const z = Math.cos(lat) * Math.cos(lon);
        const x = cx + r * Math.cos(lat) * Math.sin(lon);
        const y = cy - r * Math.sin(lat);
        const visible = z > -0.08;
        nextProjected.push({ id: loc.id, x, y, visible });
        if (!visible) continue;

        const isSelected = loc.id === selectedLocationId;
        const hasAnomaly = anomalySet.has(loc.id);
        const color = hasAnomaly ? '#E6B566' : isSelected ? '#42D6C3' : '#087E83';

        ctx.strokeStyle = color;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 12 : 8, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 4.5 : 3.2, 0, Math.PI * 2);
        ctx.fill();

        if (isSelected) {
          ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = '#F3FAFA';
          ctx.fillText(loc.name.toUpperCase(), Math.min(size - 82, x + 10), y + 3);
        }
      }
      projectedRef.current = nextProjected;

      ctx.restore();
      if (!prefersReducedMotion) {
        rotationRef.current += 0.0028;
        texOffsetRef.current += 0.24;
      }
      animId = requestAnimationFrame(draw);
    };

    animId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animId);
  }, [locations, selectedLocationId, anomalyLocationIds, size]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSelectLocation || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const scaleX = size / rect.width;
    const scaleY = size / rect.height;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;
    let best: { id: number; dist: number } | null = null;
    for (const p of projectedRef.current) {
      if (!p.visible) continue;
      const dist = Math.hypot(p.x - mx, p.y - my);
      if (dist <= 18 && (!best || dist < best.dist)) best = { id: p.id, dist };
    }
    if (best) onSelectLocation(best.id);
  };

  return (
    <div className="relative flex flex-shrink-0 flex-col items-center justify-center">
      <canvas
        ref={canvasRef}
        width={size}
        height={size}
        onClick={handleClick}
        style={{ width: size, height: size, maxWidth: '100%' }}
        aria-label="Interactive Rotating 3D Atmospheric Earth Visualization"
        className="block cursor-pointer rounded-full drop-shadow-[0_0_48px_rgba(66,214,195,0.22)]"
      />
      <div className="mt-1.5 flex items-center gap-2 text-[10px] font-mono uppercase tracking-widest text-[#42D6C3]">
        <span className="cq-live-dot" />
        GLOBAL EARTH MONITORING • {locations.length} STATION{locations.length === 1 ? '' : 'S'}
      </div>
    </div>
  );
}
