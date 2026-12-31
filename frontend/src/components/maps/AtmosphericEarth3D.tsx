import { useEffect, useRef } from 'react';
import type { LocationOut } from '../../types/api';

interface AtmosphericEarth3DProps {
  locations: LocationOut[];
  selectedLocationId: number | null;
  anomalyLocationIds?: number[];
  onSelectLocation?: (id: number) => void;
}

export function AtmosphericEarth3D({
  locations,
  selectedLocationId,
  anomalyLocationIds = [],
  onSelectLocation,
}: AtmosphericEarth3DProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rotationRef = useRef(0.35);
  const projectedRef = useRef<Array<{ id: number; x: number; y: number; visible: boolean }>>([]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId = 0;
    const anomalySet = new Set(anomalyLocationIds);

    const particles = Array.from({ length: 34 }, (_, i) => ({
      lat: ((i * 37) % 130) - 65,
      lon: (i * 53) % 360,
      speed: 0.004 + (i % 5) * 0.0014,
      len: 0.14 + (i % 3) * 0.06,
    }));

    const draw = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const size = 280;
      if (canvas.width !== size * dpr || canvas.height !== size * dpr) {
        canvas.width = size * dpr;
        canvas.height = size * dpr;
      }
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, size, size);

      const cx = size / 2;
      const cy = size / 2;
      const r = 124;
      const rot = rotationRef.current;

      // Subtle lat/lon graticule over the satellite sphere
      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.clip();

      ctx.strokeStyle = 'rgba(40, 215, 242, 0.13)';
      ctx.lineWidth = 0.7;
      for (const latDeg of [-45, 0, 45]) {
        const latRad = (latDeg * Math.PI) / 180;
        const ry = Math.cos(latRad) * r * 0.18;
        const yPos = cy - Math.sin(latRad) * r;
        ctx.beginPath();
        ctx.ellipse(cx, yPos, Math.cos(latRad) * r, ry, 0, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Animated atmospheric jet-stream wind streaks
      ctx.strokeStyle = 'rgba(225, 245, 255, 0.32)';
      ctx.lineWidth = 1.1;
      for (const p of particles) {
        const latRad = (p.lat * Math.PI) / 180;
        const lon1 = ((p.lon * Math.PI) / 180) + rot * (1 + p.speed * 120);
        const lon2 = lon1 + p.len;
        const z1 = Math.cos(latRad) * Math.cos(lon1);
        const z2 = Math.cos(latRad) * Math.cos(lon2);
        if (z1 > 0.05 && z2 > 0.05) {
          const x1 = cx + r * Math.cos(latRad) * Math.sin(lon1);
          const y1 = cy - r * Math.sin(latRad);
          const x2 = cx + r * Math.cos(latRad) * Math.sin(lon2);
          const y2 = cy - r * Math.sin(latRad);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
      }
      ctx.restore();

      // Monitored location & anomaly beacons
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
        const color = hasAnomaly ? '#FFB547' : isSelected ? '#28D7F2' : '#22D6B2';

        ctx.fillStyle = hasAnomaly ? 'rgba(255, 181, 71, 0.34)' : isSelected ? 'rgba(40, 215, 242, 0.38)' : 'rgba(34, 214, 178, 0.28)';
        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 11 : 8, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, y, isSelected ? 4.5 : 3.5, 0, Math.PI * 2);
        ctx.fill();

        if (isSelected) {
          ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = '#F2F7FC';
          ctx.fillText(loc.name, Math.min(size - 64, x + 8), y + 3);
        }
      }
      projectedRef.current = nextProjected;

      ctx.restore();
      rotationRef.current += 0.0024;
      animId = requestAnimationFrame(draw);
    };

    animId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animId);
  }, [locations, selectedLocationId, anomalyLocationIds]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!onSelectLocation || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best: { id: number; dist: number } | null = null;
    for (const p of projectedRef.current) {
      if (!p.visible) continue;
      const dist = Math.hypot(p.x - mx, p.y - my);
      if (dist <= 18 && (!best || dist < best.dist)) {
        best = { id: p.id, dist };
      }
    }
    if (best) onSelectLocation(best.id);
  };

  return (
    <div className="relative flex flex-shrink-0 flex-col items-center justify-center">
      {/* Outer orbital ring & atmospheric Fresnel halo */}
      <div className="relative flex h-[280px] w-[280px] items-center justify-center rounded-full shadow-[0_0_65px_rgba(40,215,242,0.22),inset_0_0_32px_rgba(67,139,255,0.28)]">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute -inset-3 rounded-full border border-dashed border-cq-cyan/25 animate-[spin_45s_linear_infinite]"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-[16px] overflow-hidden rounded-full border border-cq-cyan/45 shadow-[0_0_28px_rgba(40,215,242,0.3)]"
        >
          <img
            src="/images/earth-satellite-globe.jpg"
            alt="Satellite Earth Sphere"
            className="h-full w-full scale-[1.06] object-cover"
          />
          {/* Atmospheric limb & day/night terminator */}
          <div
            className="pointer-events-none absolute inset-0 rounded-full"
            style={{
              background:
                'radial-gradient(circle at 32% 30%, rgba(255,255,255,0.06) 0%, rgba(5,11,20,0.18) 58%, rgba(4,10,20,0.78) 100%)',
              boxShadow: 'inset 0 0 24px rgba(40, 215, 242, 0.45)',
            }}
          />
        </div>
        <canvas
          ref={canvasRef}
          width={280}
          height={280}
          onClick={handleClick}
          style={{ width: 280, height: 280 }}
          aria-label="Interactive 3D Atmospheric Earth Visualization"
          className="relative z-10 block cursor-pointer rounded-full"
        />
      </div>
      <div className="mt-2.5 flex items-center gap-2 text-[10px] font-mono uppercase tracking-wider text-cq-cyan/90">
        <span className="cq-live-dot" />
        Satellite Earth Sphere • {locations.length} Monitored Point{locations.length === 1 ? '' : 's'}
      </div>
    </div>
  );
}
