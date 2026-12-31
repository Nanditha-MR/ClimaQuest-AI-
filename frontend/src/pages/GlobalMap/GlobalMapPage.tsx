import 'leaflet/dist/leaflet.css';
import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import L from 'leaflet';
import { CircleMarker, GeoJSON as LeafletGeoJSON, MapContainer, Popup, TileLayer, useMapEvents } from 'react-leaflet';
import { Layers } from 'lucide-react';
import { ErrorState, NoticeBanner, PageHeader } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import type { WeatherConditions } from '../../types/api';
import { formatTemp, formatWind } from '../../utils/units';

delete (L.Icon.Default.prototype as unknown as Record<string, unknown>)._getIconUrl;

type MapLayer = 'locations' | 'temperature' | 'wind' | 'precipitation' | 'cloud' | 'pressure' | 'radar_unavailable';

const LAYERS: Array<{ id: MapLayer; label: string }> = [
  { id: 'locations', label: 'Locations & Anomalies' },
  { id: 'temperature', label: 'Temperature' },
  { id: 'wind', label: 'Wind Speed' },
  { id: 'precipitation', label: 'Precipitation' },
  { id: 'cloud', label: 'Cloud Cover' },
  { id: 'pressure', label: 'Pressure' },
  { id: 'radar_unavailable', label: 'Satellite / Radar Raster' },
];

function MapClickHandler({ onPick }: { onPick: (lat: number, lon: number) => void }) {
  useMapEvents({
    click(e) {
      onPick(Number(e.latlng.lat.toFixed(4)), Number(e.latlng.lng.toFixed(4)));
    },
  });
  return null;
}

function markerColorForLayer(
  layer: MapLayer,
  cond: WeatherConditions | null | undefined,
  hasAnomaly: boolean,
  isSelected: boolean
): string {
  if (layer === 'locations') {
    return hasAnomaly ? '#FFB547' : isSelected ? '#28D7F2' : '#22D6B2';
  }
  if (!cond) return '#64748B';
  if (layer === 'temperature') {
    const t = cond.temperature_c ?? 15;
    return t >= 32 ? '#FF586B' : t >= 22 ? '#FFB547' : t >= 10 ? '#22D6B2' : '#438BFF';
  }
  if (layer === 'wind') {
    const w = cond.wind_speed_kmh ?? 0;
    return w >= 50 ? '#FF586B' : w >= 25 ? '#FFB547' : '#22D6B2';
  }
  if (layer === 'precipitation') {
    const p = cond.precipitation_mm ?? 0;
    return p >= 10 ? '#FF586B' : p >= 1 ? '#28D7F2' : '#438BFF';
  }
  if (layer === 'cloud') {
    const c = cond.cloud_cover_pct ?? 0;
    return c >= 75 ? '#91A7BE' : c >= 35 ? '#438BFF' : '#FFB547';
  }
  if (layer === 'pressure') {
    const pr = cond.pressure_hpa ?? 1013;
    return pr < 1002 ? '#FF586B' : pr < 1010 ? '#FFB547' : '#22D6B2';
  }
  return '#28D7F2';
}

export function GlobalMapPage() {
  const { selectedLocationId, setSelectedLocationId, tempUnit, windUnit } = useAppStore();
  const [layer, setLayer] = useState<MapLayer>('locations');
  const [picked, setPicked] = useState<{ lat: number; lon: number } | null>(null);
  const [label, setLabel] = useState('');
  const [adding, setAdding] = useState(false);
  const queryClient = useQueryClient();

  const locationsQuery = useQuery({
    queryKey: ['locations'],
    queryFn: () => cqApi.listLocations(false),
  });

  const anomaliesQuery = useQuery({
    queryKey: ['anomalies'],
    queryFn: () => cqApi.listAnomalies(),
  });

  const cvDetectionsQuery = useQuery({
    queryKey: ['cv-detections'],
    queryFn: () => cqApi.listCvDetections(),
  });

  const locations = locationsQuery.data ?? [];
  const locationIds = locations.map((l) => l.id);

  const compareQuery = useQuery({
    queryKey: ['map-weather-layer', locationIds.join(',')],
    queryFn: () => cqApi.compareLocations(locationIds.slice(0, 10)),
    enabled: locationIds.length >= 2 && layer !== 'locations' && layer !== 'radar_unavailable',
    staleTime: 120_000,
  });

  if (locationsQuery.isError) return <ErrorState error={locationsQuery.error} onRetry={() => void locationsQuery.refetch()} />;

  const anomalySet = new Set((anomaliesQuery.data ?? []).map((a) => a.location_id));
  const conditionsByLoc = new Map<number, WeatherConditions | null>(
    (compareQuery.data?.items ?? []).map((item) => [item.location.id, item.latest_conditions])
  );

  const active = locations.find((l) => l.id === selectedLocationId) || locations[0];
  const center: [number, number] = active ? [active.latitude, active.longitude] : [20, 0];

  const handleAddPicked = async () => {
    if (!picked) return;
    setAdding(true);
    try {
      const created = await cqApi.registerByCoords(picked.lat, picked.lon, label.trim() || undefined, true);
      await queryClient.invalidateQueries({ queryKey: ['locations'] });
      setSelectedLocationId(created.id);
      setPicked(null);
      setLabel('');
    } finally {
      setAdding(false);
    }
  };

  return (
    <div className="space-y-4">
      <PageHeader
        title="Global Weather Map"
        subtitle="Interactive dark atmospheric map with layer controls, real saved-point telemetry, and click-to-register coordinates."
      />

      {layer === 'radar_unavailable' ? (
        <NoticeBanner tone="warning" title="Satellite / Radar Raster Unavailable">
          No live satellite or radar raster tile stream is currently integrated in the backend. ClimaQuest AI does not fabricate radar imagery or storm tracks.
        </NoticeBanner>
      ) : (
        <NoticeBanner tone="info" title="Spatial Honesty">
          Weather layers visualize real point values from connected providers across your saved global locations.
        </NoticeBanner>
      )}

      {picked && (
        <div className="cq-card flex flex-wrap items-center gap-3 p-4">
          <span className="font-mono text-xs text-cq-cyan">
            Selected: {picked.lat}, {picked.lon}
          </span>
          <input
            type="text"
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            placeholder="Optional location name"
            className="cq-input flex-1 min-w-[180px]"
          />
          <button onClick={() => void handleAddPicked()} disabled={adding} className="cq-btn-primary">
            {adding ? 'Saving...' : 'Save Location'}
          </button>
          <button onClick={() => setPicked(null)} className="cq-btn-secondary">
            Cancel
          </button>
        </div>
      )}

      <div className="cq-card relative overflow-hidden" style={{ height: '68vh', minHeight: 460 }}>
        {/* Floating Layer Selector */}
        <div className="cq-glass-float absolute right-3 top-3 z-[1001] w-[176px] sm:w-[228px] rounded-xl p-2.5 sm:p-3">
          <div className="mb-1.5 sm:mb-2 flex items-center gap-1.5 text-[10px] sm:text-[11px] font-semibold uppercase tracking-wider text-cq-cyan">
            <Layers className="h-3.5 w-3.5" />
            Map Layers
          </div>
          <div className="space-y-0.5 sm:space-y-1">
            {LAYERS.map((item) => (
              <button
                key={item.id}
                onClick={() => setLayer(item.id)}
                className={`block w-full rounded-md px-2 py-1 sm:px-2.5 sm:py-1.5 text-left text-[11px] sm:text-xs transition-colors ${
                  layer === item.id
                    ? 'bg-cq-cyan/20 text-cq-cyan font-medium'
                    : 'text-cq-muted hover:bg-cq-elevated/60 hover:text-cq-text'
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>
          {active && (
            <div className="mt-2.5 hidden sm:block border-t border-slate-700/40 pt-2.5 text-[11px] space-y-1">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-cq-muted">Active Station</div>
              <div className="font-semibold text-cq-text">{active.name}</div>
              <div className="font-mono text-[10px] text-cq-cyan">
                {active.latitude.toFixed(3)}, {active.longitude.toFixed(3)}
              </div>
              {conditionsByLoc.get(active.id) && (
                <div className="font-mono text-[10px] text-cq-teal">
                  {formatTemp(conditionsByLoc.get(active.id)?.temperature_c, tempUnit)} •{' '}
                  {formatWind(conditionsByLoc.get(active.id)?.wind_speed_kmh, windUnit)}
                </div>
              )}
              <div className="text-[10px] text-cq-muted">
                CV Storm Polygons: {(cvDetectionsQuery.data ?? []).filter((d) => d.region_geojson != null).length}
              </div>
            </div>
          )}
        </div>

        <MapContainer center={center} zoom={active ? 4 : 2} style={{ width: '100%', height: '100%', background: '#050B14' }}>
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          />
          <MapClickHandler onPick={(lat, lon) => setPicked({ lat, lon })} />
          {locations.map((loc) => {
            const isSelected = loc.id === selectedLocationId;
            const hasAnomaly = anomalySet.has(loc.id);
            const cond = conditionsByLoc.get(loc.id);
            const color = markerColorForLayer(layer, cond, hasAnomaly, isSelected);
            return (
              <CircleMarker
                key={loc.id}
                center={[loc.latitude, loc.longitude]}
                radius={isSelected ? 11 : hasAnomaly ? 9 : 7}
                pathOptions={{ color, fillColor: color, fillOpacity: 0.78, weight: 2 }}
              >
                <Popup>
                  <div className="space-y-1 text-xs">
                    <div className="font-semibold text-sm">{loc.name}</div>
                    <div className="text-cq-muted">
                      {[loc.admin1, loc.country].filter(Boolean).join(', ') || 'Coordinates only'}
                    </div>
                    <div className="font-mono text-cq-cyan">
                      {loc.latitude.toFixed(4)}, {loc.longitude.toFixed(4)}
                    </div>
                    <div>Timezone: {loc.timezone}</div>
                    {cond && (
                      <div className="mt-1 space-y-0.5 border-t border-slate-700/40 pt-1 font-mono text-[11px]">
                        <div>Temp: {formatTemp(cond.temperature_c, tempUnit)}</div>
                        <div>Wind: {formatWind(cond.wind_speed_kmh, windUnit)}</div>
                        <div>Pressure: {cond.pressure_hpa != null ? `${cond.pressure_hpa} hPa` : '—'}</div>
                      </div>
                    )}
                    <button
                      onClick={() => setSelectedLocationId(loc.id)}
                      className="cq-btn-primary mt-2 w-full py-1 text-xs"
                    >
                      Set Active
                    </button>
                  </div>
                </Popup>
              </CircleMarker>
            );
          })}
          {picked && (
            <CircleMarker
              center={[picked.lat, picked.lon]}
              radius={8}
              pathOptions={{ color: '#FFB547', fillColor: '#FFB547', fillOpacity: 0.75 }}
            />
          )}
          {(cvDetectionsQuery.data ?? [])
            .filter((det) => det.region_geojson != null)
            .map((det) => (
              <LeafletGeoJSON
                key={`cv-poly-${det.id}`}
                data={det.region_geojson as unknown as GeoJSON.GeoJsonObject}
                style={{ color: '#FF586B', fillColor: '#FF586B', fillOpacity: 0.28, weight: 2 }}
              >
                <Popup>
                  <div className="space-y-1 text-xs">
                    <div className="font-semibold text-cq-coral">CV Storm Region #{det.id}</div>
                    <div>Source: {det.source_label}</div>
                    <div>Area: {det.area_sqkm != null ? `${det.area_sqkm} km²` : '—'}</div>
                    <div>Intensity: {det.intensity_estimate != null ? det.intensity_estimate.toFixed(2) : '—'}</div>
                    {det.external_event_ref && <div className="font-mono text-cq-cyan">DNA: {det.external_event_ref}</div>}
                  </div>
                </Popup>
              </LeafletGeoJSON>
            ))}
        </MapContainer>

        {/* Floating Map Legend + Colorbar */}
        <div className="cq-glass-float absolute bottom-8 sm:bottom-3 left-3 z-[1001] flex flex-col gap-1.5 rounded-xl px-3 py-2 sm:px-3.5 text-[10px] sm:text-[11px] text-cq-muted">
          <div className="flex flex-wrap items-center gap-2.5 sm:gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-cq-cyan" /> Active / Low
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-cq-amber" /> Anomaly / Moderate
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-cq-coral" /> Severe / CV Polygon
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-cq-teal" /> Saved Point
            </span>
          </div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-[9px] uppercase text-cq-muted">Scale</span>
            <div className="h-1.5 w-36 sm:w-48 rounded-full bg-gradient-to-r from-[#438BFF] via-[#22D6B2] via-[#FFB547] to-[#FF586B]" />
            <span className="font-mono text-[9px] text-cq-cyan">{LAYERS.find((l) => l.id === layer)?.label}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
