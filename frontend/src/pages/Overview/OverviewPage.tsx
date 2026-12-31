import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import {
  Activity,
  Bell,
  Cloud,
  CloudLightning,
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
  TelemetryRingGauge,
} from '../../components/common/UI';
import { AtmosphericEarth3D } from '../../components/maps/AtmosphericEarth3D';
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
      {/* A. Cinematic Aerospace Hero Command Center */}
      <section className="relative overflow-hidden rounded-2xl border border-cq-cyan/30 bg-[#040B16] shadow-[0_20px_60px_rgba(2,8,20,0.7)]">
        <img
          src="/images/earth-atmosphere-hero.jpg"
          alt=""
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 h-full w-full object-cover object-center opacity-25"
        />
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,rgba(40,215,242,0.12)_0%,rgba(5,11,20,0.88)_65%,#040A14_100%)]"
        />
        <div className="relative z-10 grid grid-cols-1 items-center gap-6 p-6 lg:grid-cols-12 lg:p-8">
          {/* Left: Platform & Location Identity */}
          <div className="space-y-4 lg:col-span-4">
            <div className="inline-flex items-center gap-2 rounded-full border border-cq-cyan/35 bg-cq-bg2/85 px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-cq-cyan">
              <span className="cq-live-dot" />
              Global Weather Intelligence
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-cq-text sm:text-3xl">
                {live
                  ? `${live.location.name}${live.location.country ? `, ${live.location.country}` : ''}`
                  : 'ClimaQuest Command Centre'}
              </h1>
              <p className="mt-1.5 font-mono text-xs text-cq-muted">
                {live
                  ? `${live.location.timezone} • ${live.location.latitude.toFixed(3)}°, ${live.location.longitude.toFixed(3)}°`
                  : 'Understand. Analyze. Prepare for a Safer Tomorrow.'}
              </p>
              {live && (
                <p className="mt-0.5 text-[11px] text-cq-cyan/80">
                  Telemetry Updated {formatTimestamp(live.attribution.fetched_at_utc, timeMode)}
                </p>
              )}
            </div>

            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="rounded-xl border border-slate-700/40 bg-cq-bg2/75 px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-cq-muted">Monitored Points</div>
                <div className="mt-0.5 font-mono text-base font-bold text-cq-cyan">{overview.counts.total_locations}</div>
              </div>
              <div className="rounded-xl border border-slate-700/40 bg-cq-bg2/75 px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-cq-muted">Active Anomalies</div>
                <div className="mt-0.5 font-mono text-base font-bold text-cq-amber">{overview.counts.anomalies_detected}</div>
              </div>
              <div className="rounded-xl border border-slate-700/40 bg-cq-bg2/75 px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-cq-muted">Storm DNA Profiles</div>
                <div className="mt-0.5 font-mono text-base font-bold text-cq-teal">{overview.counts.storm_dna_profiles}</div>
              </div>
              <div className="rounded-xl border border-slate-700/40 bg-cq-bg2/75 px-3 py-2">
                <div className="text-[10px] uppercase tracking-wider text-cq-muted">Online Providers</div>
                <div className="mt-0.5 font-mono text-base font-bold text-cq-text">{onlineProviders}/{overview.provider_summary.length}</div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                onClick={() => {
                  void overviewQuery.refetch();
                  void liveQuery.refetch();
                  void hazardsQuery.refetch();
                }}
                className="cq-btn-primary inline-flex items-center gap-1.5 text-xs"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Refresh Telemetry
              </button>
              <Link to="/map" className="cq-btn-secondary inline-flex items-center gap-1.5 text-xs">
                Global Map
              </Link>
              <Link to="/locations" className="cq-btn-secondary inline-flex items-center gap-1.5 text-xs">
                <MapPin className="h-3.5 w-3.5 text-cq-cyan" />
                Locations
              </Link>
            </div>
          </div>

          {/* Center: Photorealistic Spherical Satellite Earth */}
          <div className="flex justify-center lg:col-span-4">
            <AtmosphericEarth3D
              locations={locations}
              selectedLocationId={selectedLocationId}
              anomalyLocationIds={anomalyLocationIds}
              onSelectLocation={setSelectedLocationId}
            />
          </div>

          {/* Right: Live Conditions & Hazard Dock */}
          <div className="space-y-3 lg:col-span-4">
            {live ? (
              <div className="cq-glass-float rounded-2xl p-5 space-y-4">
                <div className="flex items-center justify-between gap-4">
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-wider text-cq-cyan">
                      Latest Provider Analysis
                    </div>
                    <div className="mt-1 text-4xl font-bold tracking-tight text-cq-text tabular-nums">
                      {formatTemp(current?.temperature_c, tempUnit)}
                    </div>
                    <div className="mt-1 text-xs text-cq-muted">
                      Feels {formatTemp(current?.apparent_temperature_c, tempUnit)} • {live.attribution.provider}
                    </div>
                  </div>
                  <AnimatedWeatherGlyph
                    precipitationMm={current?.precipitation_mm}
                    cloudCoverPct={current?.cloud_cover_pct}
                    windSpeedKmh={current?.wind_speed_kmh}
                    size="lg"
                  />
                </div>

                <div className="grid grid-cols-3 gap-2 border-t border-slate-700/35 pt-3 text-xs">
                  <div>
                    <div className="text-[10px] text-cq-muted">Wind</div>
                    <div className="font-mono font-semibold text-cq-text">{formatWind(current?.wind_speed_kmh, windUnit)}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-cq-muted">Humidity</div>
                    <div className="font-mono font-semibold text-cq-cyan">{current?.humidity_pct != null ? `${current.humidity_pct}%` : '—'}</div>
                  </div>
                  <div>
                    <div className="text-[10px] text-cq-muted">Pressure</div>
                    <div className="font-mono font-semibold text-cq-teal">{current?.pressure_hpa != null ? `${current.pressure_hpa.toFixed(0)} hPa` : '—'}</div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="cq-glass-float rounded-2xl p-5 text-xs text-cq-muted">
                Select a global location to display live provider telemetry.
              </div>
            )}

            {/* Quick Hazard Risk Strip */}
            <div className="cq-glass-float rounded-2xl p-4 space-y-2">
              <div className="flex items-center justify-between text-[11px]">
                <span className="font-semibold uppercase tracking-wider text-cq-muted">Analytical Hazard Status</span>
                <Link to="/hazards" className="text-cq-cyan hover:underline">Full Matrix →</Link>
              </div>
              {hazards.length > 0 ? (
                <div className="grid grid-cols-2 gap-2">
                  {hazards.map((h) => (
                    <div key={h.id} className="flex items-center justify-between rounded-lg border border-slate-700/35 bg-cq-bg/70 px-2.5 py-1.5 text-[11px]">
                      <span className="truncate text-cq-text">{humanizeLabel(h.category).split(' ')[0]}</span>
                      <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${riskBadgeClass(h.risk_level)}`}>
                        {h.risk_level}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-xs text-cq-muted">Run Hazard Analysis to populate local risk scores.</div>
              )}
            </div>
          </div>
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

          {/* C. Circular Radial Telemetry Gauges */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <TelemetryRingGauge
              label="Temperature"
              valueText={formatTemp(current?.temperature_c, tempUnit)}
              sublabel={`Feels ${formatTemp(current?.apparent_temperature_c, tempUnit)}`}
              ratio={((current?.temperature_c ?? 20) + 20) / 70}
              color="#28D7F2"
              icon={<Thermometer className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Humidity"
              valueText={current?.humidity_pct != null ? `${current.humidity_pct}%` : '—'}
              sublabel="Relative Moisture"
              ratio={(current?.humidity_pct ?? 0) / 100}
              color="#438BFF"
              icon={<Droplets className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Wind Speed"
              valueText={formatWind(current?.wind_speed_kmh, windUnit)}
              sublabel={`Gust ${formatWind(current?.wind_gusts_kmh, windUnit)}`}
              ratio={(current?.wind_speed_kmh ?? 0) / 90}
              color="#22D6B2"
              icon={<Wind className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Wind Gust"
              valueText={formatWind(current?.wind_gusts_kmh, windUnit)}
              sublabel="Peak Surface Gust"
              ratio={(current?.wind_gusts_kmh ?? 0) / 120}
              color="#FFB547"
              icon={<Wind className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Pressure"
              valueText={current?.pressure_hpa != null ? `${current.pressure_hpa.toFixed(0)} hPa` : '—'}
              sublabel="Mean Sea Level"
              ratio={((current?.pressure_hpa ?? 1013) - 960) / 80}
              color="#22D6B2"
              icon={<Gauge className="h-3.5 w-3.5" />}
            />
            <TelemetryRingGauge
              label="Cloud & Precip"
              valueText={current?.cloud_cover_pct != null ? `${current.cloud_cover_pct}%` : '—'}
              sublabel={`Rain ${formatPrecip(current?.precipitation_mm, precipUnit)}`}
              ratio={(current?.cloud_cover_pct ?? 0) / 100}
              color="#438BFF"
              icon={<Cloud className="h-3.5 w-3.5" />}
            />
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
