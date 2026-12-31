import 'leaflet/dist/leaflet.css';
import { Link } from 'react-router-dom';
import { CircleMarker, MapContainer, Popup, TileLayer } from 'react-leaflet';
import { Maximize2 } from 'lucide-react';
import type { LocationOut } from '../../types/api';

export function MiniGlobalMap({
  locations,
  selectedLocationId,
  onSelect,
  anomalyLocationIds = [],
}: {
  locations: LocationOut[];
  selectedLocationId: number | null;
  onSelect: (id: number) => void;
  anomalyLocationIds?: number[];
}) {
  const anomalySet = new Set(anomalyLocationIds);
  const active = locations.find((l) => l.id === selectedLocationId) || locations[0];
  const center: [number, number] = active ? [active.latitude, active.longitude] : [18, 12];

  return (
    <div className="cq-card relative overflow-hidden">
      <div className="absolute left-12 top-3 z-[1001] flex items-center gap-2 rounded-lg px-3 py-1.5 cq-glass-float">
        <span className="cq-live-dot" />
        <span className="text-xs font-medium text-cq-text">Global Monitoring Grid</span>
      </div>
      <Link
        to="/map"
        className="cq-glass-float absolute right-3 top-3 z-[1001] inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-cq-cyan hover:border-cq-cyan/50"
      >
        <Maximize2 className="h-3.5 w-3.5" />
        Expand
      </Link>
      <div style={{ height: 320, width: '100%' }}>
        <MapContainer
          center={center}
          zoom={2}
          scrollWheelZoom={false}
          attributionControl={false}
          style={{ width: '100%', height: '100%', background: '#050B14' }}
        >
          <TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" />
          {locations.map((loc) => {
            const isSelected = loc.id === selectedLocationId;
            const hasAnomaly = anomalySet.has(loc.id);
            const color = hasAnomaly ? '#FFB547' : isSelected ? '#28D7F2' : '#22D6B2';
            return (
              <CircleMarker
                key={loc.id}
                center={[loc.latitude, loc.longitude]}
                radius={isSelected ? 10 : hasAnomaly ? 8 : 6}
                pathOptions={{ color, fillColor: color, fillOpacity: 0.72, weight: 2 }}
                eventHandlers={{ click: () => onSelect(loc.id) }}
              >
                <Popup>
                  <div className="space-y-1 text-xs">
                    <div className="font-semibold text-cq-text">{loc.name}</div>
                    <div className="text-cq-muted">
                      {[loc.admin1, loc.country].filter(Boolean).join(', ') || 'Global point'}
                    </div>
                    <div className="font-mono text-[11px] text-cq-cyan">
                      {loc.latitude.toFixed(3)}, {loc.longitude.toFixed(3)}
                    </div>
                    {hasAnomaly && (
                      <div className="text-[11px] font-medium text-cq-amber">
                        Active anomaly record(s)
                      </div>
                    )}
                  </div>
                </Popup>
              </CircleMarker>
            );
          })}
        </MapContainer>
      </div>
      <div className="flex flex-wrap items-center gap-4 border-t border-slate-700/30 bg-cq-bg2/90 px-4 py-2 text-[11px] text-cq-muted">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-cq-cyan" /> Active Location
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-cq-amber" /> Location w/ Anomaly
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-cq-teal" /> Saved Location
        </span>
      </div>
    </div>
  );
}
