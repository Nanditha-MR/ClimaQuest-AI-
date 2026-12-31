import 'leaflet/dist/leaflet.css';
import { useState } from 'react';
import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { CircleMarker, GeoJSON as LeafletGeoJSON, MapContainer, Popup, TileLayer } from 'react-leaflet';
import {
  Activity,
  AlertTriangle,
  Brain,
  Cloud,
  CloudRain,
  Droplets,
  Gauge,
  Globe,
  Layers,
  Maximize2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Sun,
  Thermometer,
  Wind,
} from 'lucide-react';
import { MetricLineChart } from '../../components/charts/MetricLineChart';
import {
  EmptyState,
  ErrorState,
  LoadingState,
  TelemetryRingGauge,
} from '../../components/common/UI';
import { AtmosphericEarth3D } from '../../components/maps/AtmosphericEarth3D';
import { AnimatedWeatherGlyph } from '../../components/weather/AnimatedWeatherGlyph';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import type { WeatherConditions } from '../../types/api';
import { formatShortHour, formatTimestamp, humanizeLabel, riskBadgeClass } from '../../utils/format';
import { convertTemp, convertWind, formatPrecip, formatTemp, formatWind, windLabel } from '../../utils/units';

type MapLayer = 'locations' | 'temperature' | 'wind' | 'precipitation' | 'cloud';
type TimelineMode = 'recent_observed' | 'model_forecast';

const MAP_LAYERS: Array<{ id: MapLayer; label: string; short: string }> = [
  { id: 'locations', label: 'Stations & Anomalies', short: 'Stations' },
  { id: 'temperature', label: 'Temperature (°C)', short: 'Temp' },
  { id: 'wind', label: 'Wind Speed (km/h)', short: 'Wind' },
  { id: 'precipitation', label: 'Precipitation (mm)', short: 'Rain' },
  { id: 'cloud', label: 'Cloud Cover (%)', short: 'Clouds' },
];

function layerMarkerColor(
  layer: MapLayer,
  cond: WeatherConditions | null | undefined,
  hasAnomaly: boolean,
  isSelected: boolean
): string {
  if (layer === 'locations') {
    return hasAnomaly ? '#E6B566' : isSelected ? '#42D6C3' : '#42D6C3';
  }
  if (!cond) return '#64748B';
  if (layer === 'temperature') {
    const t = cond.temperature_c ?? 15;
    return t >= 32 ? '#FF5364' : t >= 22 ? '#E6B566' : t >= 10 ? '#42D6C3' : '#087E83';
  }
  if (layer === 'wind') {
    const w = cond.wind_speed_kmh ?? 0;
    return w >= 50 ? '#FF5364' : w >= 25 ? '#E6B566' : '#42D6C3';
  }
  if (layer === 'precipitation') {
    const p = cond.precipitation_mm ?? 0;
    return p >= 10 ? '#FF5364' : p >= 1 ? '#42D6C3' : '#087E83';
  }
  const c = cond.cloud_cover_pct ?? 0;
  return c >= 75 ? '#91AAA9' : c >= 35 ? '#087E83' : '#E6B566';
}

export function OverviewPage() {
  const { selectedLocationId, setSelectedLocationId, tempUnit, windUnit, precipUnit, timeMode } = useAppStore();
  const [mapLayer, setMapLayer] = useState<MapLayer>('locations');
  const [timelineMode, setTimelineMode] = useState<TimelineMode>('recent_observed');

  const overviewQuery = useQuery({
    queryKey: ['dashboard-overview'],
    queryFn: cqApi.overview,
    staleTime: 60_000,
  });

  const locationsQuery = useQuery({
    queryKey: ['locations'],
    queryFn: () => cqApi.listLocations(false),
    staleTime: 60_000,
  });

  const locations = locationsQuery.data ?? [];
  const locationIds = locations.map((l) => l.id);
  const activeLoc = locations.find((l) => l.id === selectedLocationId) || locations[0] || null;
  const effectiveLocationId = activeLoc?.id ?? null;

  const liveQuery = useQuery({
    queryKey: ['live-monitor', effectiveLocationId],
    queryFn: () => cqApi.liveMonitor(effectiveLocationId!),
    enabled: effectiveLocationId !== null,
    staleTime: 60_000,
    retry: 1,
  });

  const forecastQuery = useQuery({
    queryKey: ['forecast', effectiveLocationId, 5],
    queryFn: () => cqApi.forecastExplorer(effectiveLocationId!, 5),
    enabled: effectiveLocationId !== null,
    staleTime: 120_000,
    retry: 1,
  });

  const hazardsQuery = useQuery({
    queryKey: ['hazards', effectiveLocationId],
    queryFn: () => cqApi.listHazards(effectiveLocationId ?? undefined),
    staleTime: 60_000,
  });

  const alertsQuery = useQuery({
    queryKey: ['alerts', effectiveLocationId],
    queryFn: () => cqApi.listAlerts(effectiveLocationId ?? undefined, true),
    staleTime: 60_000,
  });

  const aimlStatusQuery = useQuery({
    queryKey: ['aiml-status'],
    queryFn: cqApi.aimlStatus,
    staleTime: 120_000,
  });

  const cvDetectionsQuery = useQuery({
    queryKey: ['cv-detections'],
    queryFn: () => cqApi.listCvDetections(),
    staleTime: 120_000,
  });

  const compareQuery = useQuery({
    queryKey: ['overview-map-layer', locationIds.join(',')],
    queryFn: () => cqApi.compareLocations(locationIds.slice(0, 10)),
    enabled: locationIds.length >= 2 && mapLayer !== 'locations',
    staleTime: 120_000,
    retry: 1,
  });

  if (overviewQuery.isLoading) return <LoadingState label="Initializing Global Meteorological Intelligence Command Centre..." />;
  if (overviewQuery.isError) return <ErrorState error={overviewQuery.error} onRetry={() => void overviewQuery.refetch()} />;

  const overview = overviewQuery.data!;
  const live = liveQuery.data;
  const current = live?.latest_provider_conditions;
  const series = live?.recent_24h_series ?? [];
  const hazards = hazardsQuery.data?.slice(0, 4) ?? [];
  const alerts = alertsQuery.data?.slice(0, 3) ?? [];
  const forecastHourly = (forecastQuery.data?.hourly_forecast ?? []) as Array<Record<string, unknown>>;
  const forecastDaily = (forecastQuery.data?.daily_forecast ?? []) as Array<Record<string, unknown>>;

  const onlineProviders = overview.provider_summary.filter((p) => p.status === 'online' || p.status === 'ready').length;
  const anomalyLocationIds = Array.from(new Set(overview.recent_anomalies.map((a) => a.location_id)));
  const anomalySet = new Set(anomalyLocationIds);
  const mapCenter: [number, number] = activeLoc ? [activeLoc.latitude, activeLoc.longitude] : [20, 10];
  const conditionsByLoc = new Map<number, WeatherConditions | null>(
    (compareQuery.data?.items ?? []).map((item) => [item.location.id, item.latest_conditions])
  );
  const cvPolygons = (cvDetectionsQuery.data ?? []).filter((d) => d.region_geojson != null);

  const secondaryDaily = ((live as { secondary_daily_series?: Array<Record<string, unknown>> } | undefined)?.secondary_daily_series ?? []);
  const usingDelayedSecondary = timelineMode === 'recent_observed' && series.length === 0 && secondaryDaily.length > 0;

  const activeTimeline =
    timelineMode === 'recent_observed'
      ? series.length > 0
        ? series.map((p) => ({
            time: p.timestamp_utc || '',
            temp: convertTemp(p.temperature_c, tempUnit),
            wind: convertWind(p.wind_speed_kmh, windUnit),
            precip: p.precipitation_mm ?? null,
            pressure: p.pressure_hpa ?? null,
          }))
        : secondaryDaily.map((d) => ({
            time: String(d.date ?? ''),
            temp: convertTemp((d.temperature_c as number | null) ?? null, tempUnit),
            wind: convertWind((d.wind_speed_kmh as number | null) ?? null, windUnit),
            precip: (d.precipitation_mm as number | null) ?? null,
            pressure: (d.pressure_hpa as number | null) ?? null,
          }))
      : forecastHourly.slice(0, 24).map((p) => ({
          time: String(p.valid_time_utc ?? p.timestamp_utc ?? ''),
          temp: convertTemp(p.temperature_c as number | null, tempUnit),
          wind: convertWind(p.wind_speed_kmh as number | null, windUnit),
          precip: (p.precipitation_mm as number | null) ?? null,
          pressure: (p.pressure_hpa as number | null) ?? null,
        }));

  const latestAnomaly = overview.recent_anomalies[0] ?? null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-5"
    >
      {/* 1. THREE-COLUMN CINEMATIC HERO COMMAND CENTRE */}
      <section className="relative overflow-hidden rounded-2xl border border-[#1B3438] bg-[#030609] shadow-[0_24px_80px_rgba(2,8,20,0.85)]">
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_50%_46%,rgba(66,214,195,0.14)_0%,rgba(8,126,131,0.08)_34%,rgba(7,13,18,0.92)_68%,#030609_100%)]"
        />

        <div className="relative z-10 grid grid-cols-1 items-center gap-5 p-5 xl:grid-cols-12 xl:p-6">
          {/* LEFT — INTELLIGENCE PANEL */}
          <div className="space-y-3.5 xl:col-span-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2 rounded-full border border-[#42D6C3]/35 bg-[#070D12] px-3 py-1 text-[10px] font-semibold uppercase tracking-widest text-[#42D6C3]">
                <span className="cq-live-dot" />
                ClimaQuest AI
              </span>
              <button
                onClick={() => {
                  void overviewQuery.refetch();
                  void liveQuery.refetch();
                  void forecastQuery.refetch();
                  void hazardsQuery.refetch();
                }}
                title="Refresh telemetry"
                className="rounded-lg border border-[#1B3438] bg-[#070D12] p-1.5 text-[#42D6C3] hover:border-[#42D6C3]/60 transition-colors"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${liveQuery.isFetching ? 'animate-spin' : ''}`} />
              </button>
            </div>

            <div>
              <h1 className="text-xl font-bold tracking-tight text-[#F3FAFA]">
                Meteorological Command
              </h1>
              <p className="mt-1 text-xs leading-relaxed text-[#91AAA9]">
                Global weather intelligence, predictive hazard scoring, Storm DNA tracking, and forecast autopsy.
              </p>
            </div>

            {/* Compact Live Indicators */}
            <div className="rounded-xl border border-[#1B3438] bg-[#070D12]/90 divide-y divide-[#1B3438]/70 text-xs">
              <div className="flex items-center justify-between px-3 py-2">
                <span className="inline-flex items-center gap-2 text-[#91AAA9]">
                  <Activity className="h-3.5 w-3.5 text-[#42D6C3]" /> Providers Online
                </span>
                <span className="font-mono font-semibold text-[#42D6C3]">{onlineProviders}/{overview.provider_summary.length}</span>
              </div>
              <div className="flex items-center justify-between px-3 py-2">
                <span className="inline-flex items-center gap-2 text-[#91AAA9]">
                  <Brain className="h-3.5 w-3.5 text-[#087E83]" /> AI/ML Models
                </span>
                <span className="font-mono font-semibold text-[#087E83]">
                  {aimlStatusQuery.data?.autoencoder_model.available_for_inference ? 'AE + M3 Ready' : 'Statistical'}
                </span>
              </div>
              <div className="flex items-center justify-between px-3 py-2">
                <span className="inline-flex items-center gap-2 text-[#91AAA9]">
                  <Globe className="h-3.5 w-3.5 text-[#42D6C3]" /> Monitored Points
                </span>
                <span className="font-mono font-semibold text-[#42D6C3]">{overview.counts.total_locations}</span>
              </div>
              <div className="flex items-center justify-between px-3 py-2">
                <span className="inline-flex items-center gap-2 text-[#91AAA9]">
                  <AlertTriangle className="h-3.5 w-3.5 text-[#E6B566]" /> Active Anomalies
                </span>
                <span className="font-mono font-semibold text-[#E6B566]">{overview.counts.anomalies_detected}</span>
              </div>
            </div>

            {/* Concise Live Intelligence Briefing */}
            <div className="rounded-xl border border-[#1B3438] bg-[#0C171B]/85 p-3 space-y-1.5 text-xs">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[#42D6C3]">
                  <Sparkles className="h-3 w-3" /> Live Briefing
                </span>
                <span className="font-mono text-[10px] text-[#91AAA9]">{overview.counts.storm_dna_profiles} DNA</span>
              </div>
              {latestAnomaly ? (
                <p className="text-[11px] leading-relaxed text-[#F3FAFA]/90">
                  Latest anomaly: <strong>{humanizeLabel(latestAnomaly.anomaly_type)}</strong> (intensity{' '}
                  <span className="font-mono text-[#E6B566]">{latestAnomaly.intensity_score.toFixed(2)}</span>).{' '}
                  <Link to={`/storm-dna?uid=${encodeURIComponent(latestAnomaly.event_uid)}`} className="text-[#42D6C3] hover:underline">
                    {latestAnomaly.event_uid} →
                  </Link>
                </p>
              ) : (
                <p className="text-[11px] text-[#91AAA9]">No active anomalies detected across monitored locations.</p>
              )}
            </div>
          </div>

          {/* CENTRE — LARGE 420px 3D EARTH GLOBE */}
          <div className="flex flex-col items-center justify-center gap-3 xl:col-span-5">
            <AtmosphericEarth3D
              locations={locations}
              selectedLocationId={selectedLocationId}
              anomalyLocationIds={anomalyLocationIds}
              onSelectLocation={setSelectedLocationId}
              size={420}
            />
            <div className="flex flex-wrap items-center justify-center gap-2 text-center">
              <div className="rounded-lg border border-[#1B3438] bg-[#070D12]/90 px-3 py-1 font-mono text-[11px] text-[#F3FAFA]">
                {activeLoc
                  ? `${activeLoc.name} • ${activeLoc.latitude.toFixed(2)}°, ${activeLoc.longitude.toFixed(2)}°`
                  : 'Select Location'}
              </div>
              {locations.slice(0, 5).map((loc) => (
                <button
                  key={loc.id}
                  onClick={() => setSelectedLocationId(loc.id)}
                  className={`rounded-lg border px-2.5 py-1 text-[11px] transition-colors ${
                    loc.id === selectedLocationId
                      ? 'border-[#42D6C3] bg-[#42D6C3]/15 text-[#42D6C3] font-semibold'
                      : 'border-[#1B3438] bg-[#070D12]/80 text-[#91AAA9] hover:text-[#F3FAFA]'
                  }`}
                >
                  {loc.name}
                </button>
              ))}
            </div>
          </div>

          {/* RIGHT — WEATHER INTELLIGENCE & FORECAST PANEL */}
          <div className="space-y-3 xl:col-span-4">
            {/* Current Conditions */}
            <div className="rounded-xl border border-[#1B3438] bg-[#0C171B]/90 p-4 space-y-3">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <div className="text-[10px] font-semibold uppercase tracking-widest text-[#42D6C3]">
                    Current Conditions • {live?.attribution.provider ?? 'Provider'}
                  </div>
                  <div className="mt-0.5 text-3xl font-bold tracking-tight text-[#F3FAFA] tabular-nums">
                    {formatTemp(current?.temperature_c, tempUnit)}
                  </div>
                  <div className="text-[11px] text-[#91AAA9]">
                    Feels {formatTemp(current?.apparent_temperature_c, tempUnit)} • {activeLoc?.timezone ?? 'UTC'}
                    {live?.attribution.fetched_at_utc ? ` • ${formatTimestamp(live.attribution.fetched_at_utc, timeMode)}` : ''}
                  </div>
                </div>
                <AnimatedWeatherGlyph
                  precipitationMm={current?.precipitation_mm}
                  cloudCoverPct={current?.cloud_cover_pct}
                  windSpeedKmh={current?.wind_speed_kmh}
                  size="md"
                />
              </div>

              <div className="grid grid-cols-3 gap-2 border-t border-[#1B3438] pt-2.5 text-[11px]">
                <div>
                  <div className="text-[#91AAA9]">Humidity</div>
                  <div className="font-mono font-semibold text-[#42D6C3]">
                    {current?.humidity_pct != null ? `${current.humidity_pct}%` : '—'}
                  </div>
                </div>
                <div>
                  <div className="text-[#91AAA9]">Wind</div>
                  <div className="font-mono font-semibold text-[#42D6C3]">
                    {formatWind(current?.wind_speed_kmh, windUnit)}
                  </div>
                </div>
                <div>
                  <div className="text-[#91AAA9]">Pressure</div>
                  <div className="font-mono font-semibold text-[#087E83]">
                    {current?.pressure_hpa != null ? `${current.pressure_hpa.toFixed(0)} hPa` : '—'}
                  </div>
                </div>
              </div>
            </div>

            {/* Compact Hourly Forecast with Icons */}
            <div className="rounded-xl border border-[#1B3438] bg-[#070D12]/90 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold uppercase tracking-wider text-[#91AAA9]">Hourly Forecast</span>
                <Link to="/forecast" className="text-[#42D6C3] hover:underline">Full Outlook →</Link>
              </div>
              {forecastHourly.length > 0 ? (
                <div className="grid grid-cols-6 gap-1.5 text-center text-[10px]">
                  {forecastHourly.slice(0, 6).map((h, i) => {
                    const p = Number(h.precipitation_mm ?? 0);
                    return (
                      <div key={i} className="rounded-lg border border-[#1B3438]/80 bg-[#0C171B]/75 py-1.5 px-1">
                        <div className="font-mono text-[#91AAA9]">{formatShortHour(String(h.valid_time_utc ?? h.timestamp_utc ?? ''))}</div>
                        <div className="my-1 flex justify-center">
                          {p > 0.2 ? (
                            <CloudRain className="h-3.5 w-3.5 text-[#42D6C3]" />
                          ) : (
                            <Sun className="h-3.5 w-3.5 text-[#E6B566]" />
                          )}
                        </div>
                        <div className="font-mono font-semibold text-[#F3FAFA]">
                          {formatTemp(h.temperature_c as number | null, tempUnit)}
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="text-xs text-[#91AAA9]">Hourly forecast unavailable.</div>
              )}
            </div>

            {/* 5-Day Outlook + Hazard & Alert Summary */}
            <div className="rounded-xl border border-[#1B3438] bg-[#070D12]/90 p-3.5 space-y-2.5">
              {forecastDaily.length > 0 && (
                <div className="space-y-1">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-[#91AAA9]">5-Day Range</div>
                  {forecastDaily.slice(0, 3).map((d, i) => (
                    <div key={i} className="flex items-center justify-between gap-2 text-[11px]">
                      <span className="w-12 font-mono text-[#91AAA9]">{String(d.date ?? '').slice(5)}</span>
                      <div className="h-1.5 flex-1 rounded-full bg-[#0C171B] overflow-hidden">
                        <div className="h-full w-3/4 rounded-full bg-gradient-to-r from-[#087E83] via-[#42D6C3] to-[#E6B566]" />
                      </div>
                      <span className="font-mono text-[10px] text-[#F3FAFA]">
                        {formatTemp(d.temperature_min_c as number | null, tempUnit)} / {formatTemp(d.temperature_max_c as number | null, tempUnit)}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              <div className="border-t border-[#1B3438] pt-2 space-y-1.5">
                <div className="flex items-center justify-between text-[10px]">
                  <span className="font-semibold uppercase tracking-wider text-[#91AAA9]">Analytical Hazards &amp; Alerts</span>
                  <span className="font-mono text-[#E6B566]">{alerts.length} Active Alerts</span>
                </div>
                {hazards.length > 0 ? (
                  <div className="grid grid-cols-2 gap-1.5">
                    {hazards.map((h) => (
                      <div key={h.id} className="flex items-center justify-between rounded-md border border-[#1B3438] bg-[#0C171B]/80 px-2 py-1 text-[10px]">
                        <span className="truncate text-[#F3FAFA]">{humanizeLabel(h.category).split(' ')[0]}</span>
                        <span className={`rounded px-1.5 py-0.5 font-semibold uppercase ${riskBadgeClass(h.risk_level)}`}>
                          {h.risk_level}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-[11px] text-[#91AAA9]">No hazard assessments stored yet.</div>
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 2. WIDE INTERACTIVE GLOBAL WEATHER MAP */}
      <section className="cq-card relative overflow-hidden border-[#1B3438]" style={{ height: 430 }}>
        <div className="cq-glass-float absolute left-12 top-3 z-[1001] flex items-center gap-2.5 rounded-xl px-3 py-1.5 text-xs">
          <span className="cq-live-dot" />
          <span className="font-semibold text-[#F3FAFA]">Global Weather Map</span>
          <span className="hidden sm:inline font-mono text-[10px] text-[#42D6C3]">
            {MAP_LAYERS.find((l) => l.id === mapLayer)?.label}
          </span>
        </div>

        <div className="cq-glass-float absolute right-3 top-3 z-[1001] flex flex-col gap-1.5 rounded-xl p-2.5 text-[11px]">
          <div className="flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-[#42D6C3]">
              <Layers className="h-3 w-3" /> Layers
            </span>
            <Link to="/map" className="inline-flex items-center gap-1 text-[10px] text-[#91AAA9] hover:text-[#42D6C3]">
              <Maximize2 className="h-3 w-3" /> Expand
            </Link>
          </div>
          <div className="flex flex-wrap gap-1 max-w-[220px]">
            {MAP_LAYERS.map((l) => (
              <button
                key={l.id}
                onClick={() => setMapLayer(l.id)}
                className={`rounded px-2 py-1 text-[10px] font-medium transition-colors ${
                  mapLayer === l.id
                    ? 'bg-[#42D6C3] text-[#030609] font-semibold'
                    : 'bg-[#070D12] text-[#91AAA9] hover:text-[#F3FAFA]'
                }`}
              >
                {l.short}
              </button>
            ))}
          </div>
        </div>

        <MapContainer
          center={mapCenter}
          zoom={activeLoc ? 3 : 2}
          scrollWheelZoom={false}
          attributionControl={false}
          style={{ width: '100%', height: '100%', background: '#030609' }}
        >
          <TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" />
          {locations.map((loc) => {
            const isSelected = loc.id === selectedLocationId;
            const hasAnomaly = anomalySet.has(loc.id);
            const cond = conditionsByLoc.get(loc.id);
            const color = layerMarkerColor(mapLayer, cond, hasAnomaly, isSelected);
            return (
              <CircleMarker
                key={loc.id}
                center={[loc.latitude, loc.longitude]}
                radius={isSelected ? 11 : hasAnomaly ? 9 : 7}
                pathOptions={{ color, fillColor: color, fillOpacity: 0.8, weight: 2 }}
                eventHandlers={{ click: () => setSelectedLocationId(loc.id) }}
              >
                <Popup>
                  <div className="space-y-1 text-xs">
                    <div className="font-semibold">{loc.name}</div>
                    <div className="font-mono text-[11px] text-[#42D6C3]">
                      {loc.latitude.toFixed(3)}, {loc.longitude.toFixed(3)}
                    </div>
                    {cond && (
                      <div className="font-mono text-[11px]">
                        {formatTemp(cond.temperature_c, tempUnit)} • {formatWind(cond.wind_speed_kmh, windUnit)}
                      </div>
                    )}
                  </div>
                </Popup>
              </CircleMarker>
            );
          })}
          {cvPolygons.map((det) => (
            <LeafletGeoJSON
              key={`ov-cv-${det.id}`}
              data={det.region_geojson as unknown as GeoJSON.GeoJsonObject}
              style={{ color: '#FF5364', fillColor: '#FF5364', fillOpacity: 0.28, weight: 2 }}
            />
          ))}
        </MapContainer>

        <div className="cq-glass-float absolute bottom-3 left-3 right-3 z-[1001] flex flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-1.5 text-[10px] text-[#91AAA9]">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-[#42D6C3]" /> Active</span>
            <span className="inline-flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-[#E6B566]" /> Anomaly</span>
            <span className="inline-flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-[#42D6C3]" /> Saved</span>
            <span className="inline-flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-[#FF5364]" /> CV Polygons ({cvPolygons.length})</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="h-1.5 w-28 rounded-full bg-gradient-to-r from-[#087E83] via-[#42D6C3] via-[#E6B566] to-[#FF5364]" />
            <span className="font-mono text-[#42D6C3]">{locations.length} Stations</span>
          </div>
        </div>
      </section>

      {/* 3. OPERATIONAL ANALYTICS */}
      {!selectedLocationId ? (
        <EmptyState title="No location selected" description="Select a global location to display telemetry gauges and evolution charts." />
      ) : liveQuery.isLoading ? (
        <LoadingState label="Loading operational telemetry..." />
      ) : (
        <section className="space-y-4">
          {(liveQuery.isError || forecastQuery.isError || (live as { data_status?: string } | undefined)?.data_status === 'stale_cache' || (live as { data_status?: string } | undefined)?.data_status === 'cached_degraded') && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#E6B566]/40 bg-[#E6B566]/10 px-4 py-2.5 text-xs text-[#E6B566]">
              <div>
                <span className="font-semibold">Provider Notice:</span>{' '}
                {liveQuery.isError
                  ? 'Upstream Open-Meteo is temporarily rate-limited or unavailable. Showing remaining platform intelligence without fabricating weather values.'
                  : 'Serving cached provider data while upstream Open-Meteo is rate-limited or degraded.'}
              </div>
              <button
                onClick={() => {
                  void liveQuery.refetch();
                  void forecastQuery.refetch();
                }}
                className="rounded-lg border border-[#E6B566]/50 px-2.5 py-1 font-medium hover:bg-[#E6B566]/20"
              >
                Retry Provider
              </button>
            </div>
          )}
          {/* Six Circular Telemetry Gauges */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <TelemetryRingGauge
              label="Temperature"
              valueText={formatTemp(current?.temperature_c, tempUnit)}
              sublabel={`Feels ${formatTemp(current?.apparent_temperature_c, tempUnit)}`}
              ratio={((current?.temperature_c ?? 20) + 20) / 70}
              color="#42D6C3"
              icon={<Thermometer className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Wind Speed"
              valueText={formatWind(current?.wind_speed_kmh, windUnit)}
              sublabel={`Gust ${formatWind(current?.wind_gusts_kmh, windUnit)}`}
              ratio={(current?.wind_speed_kmh ?? 0) / 90}
              color="#42D6C3"
              icon={<Wind className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Precipitation"
              valueText={formatPrecip(current?.precipitation_mm, precipUnit)}
              sublabel="Surface Rate"
              ratio={(current?.precipitation_mm ?? 0) / 30}
              color="#E6B566"
              icon={<Droplets className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Pressure"
              valueText={current?.pressure_hpa != null ? `${current.pressure_hpa.toFixed(0)} hPa` : '—'}
              sublabel="Mean Sea Level"
              ratio={((current?.pressure_hpa ?? 1013) - 960) / 80}
              color="#087E83"
              icon={<Gauge className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Humidity"
              valueText={current?.humidity_pct != null ? `${current.humidity_pct}%` : '—'}
              sublabel="Relative Moisture"
              ratio={(current?.humidity_pct ?? 0) / 100}
              color="#42D6C3"
              icon={<Droplets className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Cloud Cover"
              valueText={current?.cloud_cover_pct != null ? `${current.cloud_cover_pct}%` : '—'}
              sublabel="Sky Fraction"
              ratio={(current?.cloud_cover_pct ?? 0) / 100}
              color="#087E83"
              icon={<Cloud className="h-3.5 w-3.5" />}
            />
          </div>

          {/* Evolution Charts & Recent Activity */}
          <div className="cq-card p-4 space-y-4 border-[#1B3438]">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B3438] pb-2.5">
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-[#42D6C3]" />
                <h2 className="text-sm font-semibold text-[#F3FAFA]">
                  Atmospheric Evolution &amp; Operational Trends
                  {usingDelayedSecondary && (
                    <span className="ml-2 rounded border border-[#E6B566]/40 bg-[#E6B566]/10 px-2 py-0.5 text-[10px] font-medium text-[#E6B566]">
                      Delayed NASA POWER Daily
                    </span>
                  )}
                </h2>
              </div>
              <div className="flex rounded-lg border border-[#1B3438] bg-[#030609] p-0.5 text-[11px]">
                <button
                  onClick={() => setTimelineMode('recent_observed')}
                  className={`rounded-md px-3 py-1 font-medium transition-colors ${
                    timelineMode === 'recent_observed' ? 'bg-[#42D6C3] text-[#030609] font-semibold' : 'text-[#91AAA9]'
                  }`}
                >
                  Recent 24h
                </button>
                <button
                  onClick={() => setTimelineMode('model_forecast')}
                  className={`rounded-md px-3 py-1 font-medium transition-colors ${
                    timelineMode === 'model_forecast' ? 'bg-[#42D6C3] text-[#030609] font-semibold' : 'text-[#91AAA9]'
                  }`}
                >
                  Forecast 24h
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <MetricLineChart title="Temperature Evolution" unit={`°${tempUnit}`} color="#42D6C3" data={activeTimeline.map((p) => ({ time: p.time, value: p.temp }))} height={190} />
              <MetricLineChart title="Wind Speed Evolution" unit={windLabel(windUnit)} color="#42D6C3" data={activeTimeline.map((p) => ({ time: p.time, value: p.wind }))} height={190} />
              <MetricLineChart title="Precipitation Trend" unit="mm" color="#E6B566" data={activeTimeline.map((p) => ({ time: p.time, value: p.precip }))} height={175} />
              <MetricLineChart title="Atmospheric Pressure" unit="hPa" color="#087E83" data={activeTimeline.map((p) => ({ time: p.time, value: p.pressure }))} height={175} />
            </div>

            {/* Recent Anomaly Activity & Forecast/Hazard Insights */}
            <div className="grid grid-cols-1 gap-4 border-t border-[#1B3438] pt-4 lg:grid-cols-12">
              <div className="lg:col-span-7 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-[#F3FAFA]">Recent Anomaly Activity</span>
                  <Link to="/anomalies" className="text-[#42D6C3] hover:underline">Investigate All →</Link>
                </div>
                {overview.recent_anomalies.length === 0 ? (
                  <p className="text-xs text-[#91AAA9]">No anomalies detected yet.</p>
                ) : (
                  <div className="space-y-1.5">
                    {overview.recent_anomalies.slice(0, 4).map((a) => (
                      <div key={a.event_uid} className="flex items-center justify-between rounded-lg border border-[#1B3438] bg-[#070D12] px-3 py-2 text-xs">
                        <div>
                          <span className="font-mono text-[#42D6C3] mr-2">{a.event_uid}</span>
                          <span className="text-[#F3FAFA]">{humanizeLabel(a.anomaly_type)}</span>
                        </div>
                        <div className="flex items-center gap-3">
                          <span className="font-mono text-[#E6B566]">{a.intensity_score.toFixed(2)}</span>
                          <Link to={`/storm-dna?uid=${encodeURIComponent(a.event_uid)}`} className="font-mono text-[11px] text-[#42D6C3] hover:underline">
                            DNA →
                          </Link>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="lg:col-span-5 rounded-xl border border-[#1B3438] bg-[#070D12] p-3.5 space-y-2 text-xs">
                <div className="font-semibold text-[#F3FAFA]">Data Provenance &amp; Forecast Insights</div>
                <p className="text-[11px] leading-relaxed text-[#91AAA9]">
                  {live?.observation_distinction_note}
                </p>
                <p className="text-[11px] text-[#91AAA9]">
                  {forecastQuery.data?.uncertainty_note ?? 'Forecast guidance and analytical hazard scores are research estimates, not official government warnings.'}
                </p>
                <div className="flex flex-wrap gap-3 pt-1 text-[11px]">
                  <Link to="/autopsy" className="text-[#42D6C3] hover:underline">Forecast Autopsy →</Link>
                  <Link to="/hazards" className="text-[#087E83] hover:underline">Hazard Matrix →</Link>
                  <Link to="/alerts" className="text-[#42D6C3] hover:underline">Alerts &amp; Warnings →</Link>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}
    </motion.div>
  );
}
