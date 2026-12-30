import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  Activity,
  Bell,
  Cloud,
  CloudLightning,
  CloudRain,
  Droplets,
  Gauge,
  MapPin,
  RefreshCw,
  ShieldCheck,
  Thermometer,
  Wind,
} from 'lucide-react';
import { MetricLineChart } from '../../components/charts/MetricLineChart';
import {
  EmptyState,
  ErrorState,
  LoadingState,
  NoticeBanner,
  StatCard,
} from '../../components/common/UI';
import { MiniGlobalMap } from '../../components/maps/MiniGlobalMap';
import { AnimatedWeatherGlyph } from '../../components/weather/AnimatedWeatherGlyph';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTimestamp, humanizeLabel, riskBadgeClass } from '../../utils/format';
import { convertTemp, convertWind, formatPrecip, formatTemp, formatWind, windLabel } from '../../utils/units';

export function OverviewPage() {
  const { selectedLocationId, setSelectedLocationId, tempUnit, windUnit, precipUnit, timeMode } = useAppStore();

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

  const liveQuery = useQuery({
    queryKey: ['live-monitor', selectedLocationId],
    queryFn: () => cqApi.liveMonitor(selectedLocationId!),
    enabled: selectedLocationId !== null,
    staleTime: 60_000,
  });

  const hazardsQuery = useQuery({
    queryKey: ['hazards', selectedLocationId],
    queryFn: () => cqApi.listHazards(selectedLocationId ?? undefined),
    staleTime: 60_000,
  });

  if (overviewQuery.isLoading) return <LoadingState label="Initializing Global Weather Intelligence Command Centre..." />;
  if (overviewQuery.isError) return <ErrorState error={overviewQuery.error} onRetry={() => void overviewQuery.refetch()} />;

  const overview = overviewQuery.data!;
  const locations = locationsQuery.data ?? [];
  const live = liveQuery.data;
  const current = live?.latest_provider_conditions;
  const series = live?.recent_24h_series ?? [];
  const hazards = hazardsQuery.data?.slice(0, 4) ?? [];

  const tempSpark = series.map((p) => convertTemp(p.temperature_c, tempUnit));
  const feelsSpark = series.map((p) => convertTemp(p.apparent_temperature_c, tempUnit));
  const humidSpark = series.map((p) => p.humidity_pct ?? null);
  const windSpark = series.map((p) => convertWind(p.wind_speed_kmh, windUnit));
  const gustSpark = series.map((p) => convertWind(p.wind_gusts_kmh, windUnit));
  const pressSpark = series.map((p) => p.pressure_hpa ?? null);
  const precipSpark = series.map((p) => p.precipitation_mm ?? null);
  const cloudSpark = series.map((p) => p.cloud_cover_pct ?? null);

  const tempSeries = series.map((p) => ({ time: p.timestamp_utc || '', value: convertTemp(p.temperature_c, tempUnit) }));
  const windSeries = series.map((p) => ({ time: p.timestamp_utc || '', value: convertWind(p.wind_speed_kmh, windUnit) }));
  const pressSeries = series.map((p) => ({ time: p.timestamp_utc || '', value: p.pressure_hpa ?? null }));
  const precipSeries = series.map((p) => ({ time: p.timestamp_utc || '', value: p.precipitation_mm ?? null }));
  const humidSeries = series.map((p) => ({ time: p.timestamp_utc || '', value: p.humidity_pct ?? null }));

  const onlineProviders = overview.provider_summary.filter((p) => p.status === 'online' || p.status === 'ready').length;
  const anomalyLocationIds = Array.from(new Set(overview.recent_anomalies.map((a) => a.location_id)));

  const insights: string[] = [];
  if (current?.temperature_c !== null && current?.temperature_c !== undefined) {
    insights.push(
      `Latest provider temperature for ${live?.location.name ?? 'selected location'} is ${formatTemp(current.temperature_c, tempUnit)} (source: ${live?.attribution.provider}).`
    );
  }
  if (overview.counts.anomalies_detected > 0) {
    insights.push(
      `${overview.counts.anomalies_detected} statistical/ML anomaly event(s) are recorded across monitored locations, linked to ${overview.counts.storm_dna_profiles} Storm DNA profile(s).`
    );
  }
  if (overview.counts.active_analytical_alerts === 0) {
    insights.push('No active unacknowledged analytical alerts are currently triggered.');
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28 }}
      className="space-y-6"
    >
      {/* A. Atmospheric Hero Section */}
      <section className="relative overflow-hidden rounded-2xl border border-cq-cyan/25 bg-cq-bg2 shadow-panel">
        <img
          src="/images/earth-atmosphere-hero.jpg"
          alt=""
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 h-full w-full object-cover object-right opacity-45"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-gradient-to-r from-[#050B14] via-[#050B14]/85 to-[#091525]/35"
        />
        <div className="relative z-10 flex flex-col justify-between gap-6 p-6 lg:flex-row lg:items-center lg:p-8">
          <div className="max-w-2xl space-y-3">
            <div className="inline-flex items-center gap-2 rounded-full border border-cq-cyan/30 bg-cq-bg2/80 px-3 py-1 text-[11px] font-medium uppercase tracking-wider text-cq-cyan backdrop-blur">
              <span className="cq-live-dot" />
              Global Weather Intelligence
            </div>
            <h1 className="text-2xl font-bold tracking-tight text-cq-text sm:text-3xl lg:text-4xl">
              {live
                ? `${live.location.name}${live.location.country ? `, ${live.location.country}` : ''}`
                : 'Global Weather Intelligence'}
            </h1>
            <p className="text-sm text-cq-muted">
              {live
                ? `${live.location.timezone} • Lat ${live.location.latitude.toFixed(3)}, Lon ${live.location.longitude.toFixed(3)} • Updated ${formatTimestamp(live.attribution.fetched_at_utc, timeMode)}`
                : 'Understand. Analyze. Prepare for a Safer Tomorrow.'}
            </p>
            <div className="flex flex-wrap items-center gap-2.5 pt-1">
              <button
                onClick={() => {
                  void overviewQuery.refetch();
                  void liveQuery.refetch();
                  void hazardsQuery.refetch();
                }}
                className="cq-btn-primary inline-flex items-center gap-2"
              >
                <RefreshCw className="h-4 w-4" />
                Refresh Telemetry
              </button>
              <Link to="/locations" className="cq-btn-secondary inline-flex items-center gap-2">
                <MapPin className="h-4 w-4 text-cq-cyan" />
                Manage Locations
              </Link>
              <Link to="/map" className="cq-btn-secondary inline-flex items-center gap-2">
                Open Global Map
              </Link>
            </div>
          </div>

          {live && (
            <div className="cq-glass-float flex items-center gap-5 rounded-2xl px-6 py-5 self-start lg:self-auto">
              <AnimatedWeatherGlyph
                precipitationMm={current?.precipitation_mm}
                cloudCoverPct={current?.cloud_cover_pct}
                windSpeedKmh={current?.wind_speed_kmh}
                size="lg"
              />
              <div>
                <div className="text-[11px] font-medium uppercase tracking-wider text-cq-cyan">
                  Latest Provider Analysis
                </div>
                <div className="mt-0.5 text-4xl font-bold tracking-tight text-cq-text tabular-nums">
                  {formatTemp(current?.temperature_c, tempUnit)}
                </div>
                <div className="mt-1 flex flex-wrap gap-x-3 text-xs text-cq-muted">
                  <span>Feels {formatTemp(current?.apparent_temperature_c, tempUnit)}</span>
                  <span>Wind {formatWind(current?.wind_speed_kmh, windUnit)}</span>
                  <span>{current?.pressure_hpa != null ? `${current.pressure_hpa.toFixed(0)} hPa` : '—'}</span>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {!selectedLocationId ? (
        <EmptyState
          title="No location selected"
          description="Use the global search bar above or visit the Locations page to add any city or coordinate worldwide."
          action={
            <Link to="/locations" className="cq-btn-primary">
              Manage Locations
            </Link>
          }
        />
      ) : liveQuery.isLoading ? (
        <LoadingState label="Fetching latest weather conditions..." />
      ) : liveQuery.isError ? (
        <ErrorState error={liveQuery.error} onRetry={() => void liveQuery.refetch()} />
      ) : (
        <>
          <NoticeBanner tone="info" title="Data Provenance">
            {live?.observation_distinction_note}
          </NoticeBanner>

          {/* C. Weather Metrics with 24h Sparklines */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatCard label="Temperature" value={formatTemp(current?.temperature_c, tempUnit)} icon={<Thermometer className="h-4 w-4" />} sparkline={tempSpark} />
            <StatCard label="Feels Like" value={formatTemp(current?.apparent_temperature_c, tempUnit)} icon={<Thermometer className="h-4 w-4" />} accent="teal" sparkline={feelsSpark} />
            <StatCard label="Humidity" value={current?.humidity_pct != null ? `${current.humidity_pct}%` : '—'} icon={<Droplets className="h-4 w-4" />} accent="blue" sparkline={humidSpark} />
            <StatCard label="Wind Speed" value={formatWind(current?.wind_speed_kmh, windUnit)} icon={<Wind className="h-4 w-4" />} sparkline={windSpark} />
            <StatCard label="Wind Gust" value={formatWind(current?.wind_gusts_kmh, windUnit)} icon={<Wind className="h-4 w-4" />} accent="amber" sparkline={gustSpark} />
            <StatCard label="Pressure" value={current?.pressure_hpa != null ? `${current.pressure_hpa.toFixed(1)} hPa` : '—'} icon={<Gauge className="h-4 w-4" />} accent="teal" sparkline={pressSpark} />
            <StatCard label="Precipitation" value={formatPrecip(current?.precipitation_mm, precipUnit)} icon={<CloudRain className="h-4 w-4" />} accent="blue" sparkline={precipSpark} />
            <StatCard label="Cloud Cover" value={current?.cloud_cover_pct != null ? `${current.cloud_cover_pct}%` : '—'} icon={<Cloud className="h-4 w-4" />} sparkline={cloudSpark} />
          </div>

          {/* B. Global Intelligence Panel (Interactive Map + Intelligence Summary) */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="lg:col-span-2">
              <MiniGlobalMap
                locations={locations}
                selectedLocationId={selectedLocationId}
                onSelect={setSelectedLocationId}
                anomalyLocationIds={anomalyLocationIds}
              />
            </div>
            <div className="cq-card p-5 flex flex-col justify-between space-y-4">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-cq-text">Intelligence Summary</h2>
                  <ShieldCheck className="h-4 w-4 text-cq-cyan" />
                </div>
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg border border-slate-700/35 bg-cq-bg2 p-3">
                    <div className="text-cq-muted">Anomalies</div>
                    <div className="mt-1 text-xl font-bold text-cq-amber tabular-nums">{overview.counts.anomalies_detected}</div>
                  </div>
                  <div className="rounded-lg border border-slate-700/35 bg-cq-bg2 p-3">
                    <div className="text-cq-muted">Storm DNA</div>
                    <div className="mt-1 text-xl font-bold text-cq-cyan tabular-nums">{overview.counts.storm_dna_profiles}</div>
                  </div>
                  <div className="rounded-lg border border-slate-700/35 bg-cq-bg2 p-3">
                    <div className="text-cq-muted">Analytical Alerts</div>
                    <div className="mt-1 text-xl font-bold text-cq-coral tabular-nums">{overview.counts.active_analytical_alerts}</div>
                  </div>
                  <div className="rounded-lg border border-slate-700/35 bg-cq-bg2 p-3">
                    <div className="text-cq-muted">Providers Ready</div>
                    <div className="mt-1 text-xl font-bold text-cq-teal tabular-nums">
                      {onlineProviders}/{overview.provider_summary.length}
                    </div>
                  </div>
                </div>
                {hazards.length > 0 && (
                  <div className="space-y-1.5 pt-1">
                    <div className="text-[11px] font-medium uppercase tracking-wider text-cq-muted">
                      Latest Analytical Hazards
                    </div>
                    {hazards.map((h, i) => (
                      <div key={h.id ?? i} className="flex items-center justify-between rounded-md bg-cq-bg2/80 px-2.5 py-1.5 text-xs">
                        <span className="truncate text-cq-text">{humanizeLabel(h.category)}</span>
                        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${riskBadgeClass(h.risk_level)}`}>
                          {h.risk_level}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
              <div className="flex items-center justify-between border-t border-slate-700/30 pt-3 text-[11px] text-cq-muted">
                <span>Not official government warnings</span>
                <Link to="/alerts" className="inline-flex items-center gap-1 text-cq-cyan hover:underline">
                  <Bell className="h-3 w-3" /> Warnings
                </Link>
              </div>
            </div>
          </div>

          {/* D. Weather Visualizations (5 charts) */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <MetricLineChart title="Temperature Evolution (24h)" unit={`°${tempUnit}`} color="#28D7F2" data={tempSeries} />
            <MetricLineChart title="Wind Speed Evolution (24h)" unit={windLabel(windUnit)} color="#22D6B2" data={windSeries} />
            <MetricLineChart title="Atmospheric Pressure (24h)" unit="hPa" color="#438BFF" data={pressSeries} />
            <MetricLineChart title="Precipitation (24h)" unit="mm" color="#FFB547" data={precipSeries} />
          </div>
          <MetricLineChart title="Relative Humidity (24h)" unit="%" color="#28D7F2" data={humidSeries} height={190} />
        </>
      )}

      {/* E. Recent Events & Analytical Insights */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="cq-card p-5 lg:col-span-2">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-cq-cyan" />
              <h2 className="text-sm font-semibold text-cq-text">Recently Detected Anomalies</h2>
            </div>
            <Link to="/anomalies" className="text-xs font-medium text-cq-cyan hover:underline">
              Investigate all
            </Link>
          </div>
          {overview.recent_anomalies.length === 0 ? (
            <p className="text-sm text-cq-muted">No anomalies detected yet. Run detection on Anomaly Intelligence.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-700/40 text-cq-muted">
                  <tr>
                    <th className="py-2 pr-3">Event UID</th>
                    <th className="py-2 pr-3">Type</th>
                    <th className="py-2 pr-3">Intensity</th>
                    <th className="py-2 pr-3">Detected</th>
                    <th className="py-2 text-right">Details</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-700/25">
                  {overview.recent_anomalies.map((ev) => (
                    <tr key={ev.event_uid} className="hover:bg-cq-elevated/40">
                      <td className="py-2.5 pr-3 font-mono text-cq-cyan">{ev.event_uid}</td>
                      <td className="py-2.5 pr-3">{humanizeLabel(ev.anomaly_type)}</td>
                      <td className="py-2.5 pr-3">
                        <span className={`inline-flex rounded border px-2 py-0.5 text-[11px] font-medium ${riskBadgeClass(ev.intensity_score >= 0.7 ? 'high' : ev.intensity_score >= 0.4 ? 'moderate' : 'low')}`}>
                          {ev.intensity_score.toFixed(2)}
                        </span>
                      </td>
                      <td className="py-2.5 pr-3 text-cq-muted">{formatTimestamp(ev.detected_at_utc, timeMode)}</td>
                      <td className="py-2.5 text-right">
                        <Link to={`/storm-dna?uid=${encodeURIComponent(ev.event_uid)}`} className="text-cq-cyan hover:underline">
                          Storm DNA
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="cq-card p-5">
          <div className="mb-3 flex items-center gap-2">
            <CloudLightning className="h-4 w-4 text-cq-teal" />
            <h2 className="text-sm font-semibold text-cq-text">Evidence-Based Insights</h2>
          </div>
          <ul className="space-y-2.5 text-sm text-cq-muted">
            {insights.map((text, idx) => (
              <li key={idx} className="rounded-lg border border-slate-700/30 bg-cq-bg2/80 p-3 text-xs leading-relaxed text-cq-text/90">
                {text}
              </li>
            ))}
          </ul>
          <p className="mt-4 text-[11px] text-cq-muted">
            ClimaQuest AI analytical insights are research indicators and not official meteorological warnings.
          </p>
        </div>
      </div>
    </motion.div>
  );
}
