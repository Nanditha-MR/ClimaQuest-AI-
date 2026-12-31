import { useQuery } from '@tanstack/react-query';
import { motion } from 'framer-motion';
import { Cloud, CloudRain, Droplets, Gauge, RefreshCw, Thermometer, Wind } from 'lucide-react';
import { MetricLineChart } from '../../components/charts/MetricLineChart';
import { EmptyState, LoadingState, NoticeBanner, PageHeader, StatCard, TelemetryRingGauge } from '../../components/common/UI';
import { AnimatedWeatherGlyph } from '../../components/weather/AnimatedWeatherGlyph';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTimestamp } from '../../utils/format';
import { convertTemp, convertWind, formatPrecip, formatTemp, formatWind, windLabel } from '../../utils/units';

export function LiveMonitorPage() {
  const { selectedLocationId, tempUnit, windUnit, precipUnit, timeMode, refreshSeconds } = useAppStore();

  const query = useQuery({
    queryKey: ['live-monitor', selectedLocationId],
    queryFn: () => cqApi.liveMonitor(selectedLocationId!),
    enabled: selectedLocationId !== null,
    refetchInterval: refreshSeconds > 0 ? refreshSeconds * 1000 : false,
  });

  if (selectedLocationId === null) {
    return <EmptyState title="Select a location" description="Choose or search a global location to start live monitoring." />;
  }
  if (query.isLoading) return <LoadingState label="Fetching latest available provider conditions..." />;

  const data = query.data;
  const cur = data?.latest_provider_conditions;
  const series = data?.recent_24h_series ?? [];
  const secondaryDaily = (data as { secondary_daily_series?: Array<Record<string, unknown>> } | undefined)?.secondary_daily_series ?? [];
  const dataStatus = (data as { data_status?: string } | undefined)?.data_status;
  const usingDelayedDaily = series.length === 0 && secondaryDaily.length > 0;
  const chartPoints = usingDelayedDaily
    ? secondaryDaily.map((d) => ({
        time: String(d.date ?? ''),
        temp: convertTemp((d.temperature_c as number | null) ?? null, tempUnit),
        wind: convertWind((d.wind_speed_kmh as number | null) ?? null, windUnit),
        humidity: (d.humidity_pct as number | null) ?? null,
        pressure: (d.pressure_hpa as number | null) ?? null,
      }))
    : series.map((p) => ({
        time: p.timestamp_utc || '',
        temp: convertTemp(p.temperature_c, tempUnit),
        wind: convertWind(p.wind_speed_kmh, windUnit),
        humidity: p.humidity_pct ?? null,
        pressure: p.pressure_hpa ?? null,
      }));
  const chartSuffix = usingDelayedDaily ? 'Delayed NASA POWER Daily' : 'Recent 24h';

  if (query.isError || !data) {
    return (
      <div className="space-y-6">
        <PageHeader
          title="Live Monitor"
          subtitle="Upstream weather provider is temporarily rate-limited or unavailable."
          actions={
            <button onClick={() => void query.refetch()} className="cq-btn-primary inline-flex items-center gap-2">
              <RefreshCw className={`h-4 w-4 ${query.isFetching ? 'animate-spin' : ''}`} />
              Retry Provider
            </button>
          }
        />
        <NoticeBanner tone="warning" title="Weather Provider Temporarily Unavailable">
          Open-Meteo is currently rate-limiting requests and no cached live/delayed observations are available yet for this location. No weather values have been fabricated.
        </NoticeBanner>
        <EmptyState
          title="No live or cached observations available"
          description="Try retrying in a moment or inspect Historical Explorer, Hazard Analysis, or Anomaly Intelligence."
        />
      </div>
    );
  }

  return (
    <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
      <PageHeader
        title={`Live Monitor — ${data.location.name}`}
        subtitle={`Provider: ${data.attribution.provider} • Category: ${data.attribution.data_category} • Latest data: ${formatTimestamp(cur?.timestamp_utc, timeMode)}`}
        actions={
          <button onClick={() => void query.refetch()} className="cq-btn-primary inline-flex items-center gap-2">
            <RefreshCw className={`h-4 w-4 ${query.isFetching ? 'animate-spin' : ''}`} />
            Refresh Now
          </button>
        }
      />

      {/* Live Telemetry Spotlight */}
      <div className="cq-card-elevated relative overflow-hidden p-6">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-center">
          <div className="flex items-center gap-5">
            <AnimatedWeatherGlyph
              precipitationMm={cur?.precipitation_mm}
              cloudCoverPct={cur?.cloud_cover_pct}
              windSpeedKmh={cur?.wind_speed_kmh}
              size="lg"
            />
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-cq-teal">
                <span className="cq-live-dot" />
                {dataStatus === 'delayed_fallback'
                  ? 'Delayed NASA POWER Fallback'
                  : dataStatus === 'cached_degraded' || dataStatus === 'stale_cache'
                  ? 'Cached Provider Analysis'
                  : 'Live Provider Analysis'}
              </div>
              <div className="mt-1 text-4xl font-bold tracking-tight text-cq-text tabular-nums">
                {formatTemp(cur?.temperature_c, tempUnit)}
              </div>
              <div className="mt-1 text-xs text-cq-muted">
                Feels like {formatTemp(cur?.apparent_temperature_c, tempUnit)} • {data.location.timezone}
              </div>
            </div>
          </div>
          <div className="grid grid-cols-3 gap-4 border-t border-slate-700/35 pt-4 text-xs md:border-t-0 md:border-l md:pl-6 md:pt-0">
            <div>
              <div className="text-cq-muted">Provider</div>
              <div className="mt-1 font-mono font-semibold text-cq-cyan">{data.attribution.provider}</div>
            </div>
            <div>
              <div className="text-cq-muted">Fetched</div>
              <div className="mt-1 font-mono text-cq-text">{formatTimestamp(data.attribution.fetched_at_utc, timeMode)}</div>
            </div>
            <div>
              <div className="text-cq-muted">Auto-Refresh</div>
              <div className="mt-1 font-mono text-cq-teal">{refreshSeconds > 0 ? `${refreshSeconds}s` : 'Manual'}</div>
            </div>
          </div>
        </div>
      </div>

      <NoticeBanner tone="warning" title="Source Classification">
        {data.observation_distinction_note}
      </NoticeBanner>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <TelemetryRingGauge
          label="Temperature"
          valueText={formatTemp(cur?.temperature_c, tempUnit)}
          sublabel={`Feels ${formatTemp(cur?.apparent_temperature_c, tempUnit)}`}
          ratio={((cur?.temperature_c ?? 20) + 20) / 70}
          color="#28D7F2"
          icon={<Thermometer className="h-3.5 w-3.5" />}
        />
        <TelemetryRingGauge
          label="Humidity"
          valueText={cur?.humidity_pct != null ? `${cur.humidity_pct}%` : '—'}
          sublabel="Relative Moisture"
          ratio={(cur?.humidity_pct ?? 0) / 100}
          color="#438BFF"
          icon={<Droplets className="h-3.5 w-3.5" />}
        />
        <TelemetryRingGauge
          label="Wind Speed"
          valueText={formatWind(cur?.wind_speed_kmh, windUnit)}
          sublabel={`Gust ${formatWind(cur?.wind_gusts_kmh, windUnit)}`}
          ratio={(cur?.wind_speed_kmh ?? 0) / 90}
          color="#22D6B2"
          icon={<Wind className="h-3.5 w-3.5" />}
        />
        <TelemetryRingGauge
          label="Pressure"
          valueText={cur?.pressure_hpa != null ? `${cur.pressure_hpa.toFixed(0)} hPa` : '—'}
          sublabel="MSL Pressure"
          ratio={((cur?.pressure_hpa ?? 1013) - 960) / 80}
          color="#22D6B2"
          icon={<Gauge className="h-3.5 w-3.5" />}
        />
        <TelemetryRingGauge
          label="Precipitation"
          valueText={formatPrecip(cur?.precipitation_mm, precipUnit)}
          sublabel="Surface Rate"
          ratio={(cur?.precipitation_mm ?? 0) / 30}
          color="#FFB547"
          icon={<CloudRain className="h-3.5 w-3.5" />}
        />
        <TelemetryRingGauge
          label="Cloud Cover"
          valueText={cur?.cloud_cover_pct != null ? `${cur.cloud_cover_pct}%` : '—'}
          sublabel="Sky Fraction"
          ratio={(cur?.cloud_cover_pct ?? 0) / 100}
          color="#438BFF"
          icon={<Cloud className="h-3.5 w-3.5" />}
        />
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatCard label="24h Temp Trend" value={formatTemp(cur?.temperature_c, tempUnit)} icon={<Thermometer className="h-4 w-4" />} sparkline={series.map((p) => convertTemp(p.temperature_c, tempUnit))} />
        <StatCard label="24h Wind Trend" value={formatWind(cur?.wind_speed_kmh, windUnit)} icon={<Wind className="h-4 w-4" />} accent="teal" sparkline={series.map((p) => convertWind(p.wind_speed_kmh, windUnit))} />
        <StatCard label="24h Gust Trend" value={formatWind(cur?.wind_gusts_kmh, windUnit)} icon={<Wind className="h-4 w-4" />} accent="amber" sparkline={series.map((p) => convertWind(p.wind_gusts_kmh, windUnit))} />
        <StatCard label="24h Pressure Trend" value={cur?.pressure_hpa != null ? `${cur.pressure_hpa.toFixed(1)} hPa` : '—'} icon={<Gauge className="h-4 w-4" />} accent="blue" sparkline={series.map((p) => p.pressure_hpa ?? null)} />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <MetricLineChart
          title={`Temperature (${chartSuffix})`}
          unit={`°${tempUnit}`}
          color="#28D7F2"
          data={chartPoints.map((p) => ({ time: p.time, value: p.temp }))}
        />
        <MetricLineChart
          title={`Wind Speed (${chartSuffix})`}
          unit={windLabel(windUnit)}
          color="#22D6B2"
          data={chartPoints.map((p) => ({ time: p.time, value: p.wind }))}
        />
        <MetricLineChart
          title={`Humidity (${chartSuffix})`}
          unit="%"
          color="#438BFF"
          data={chartPoints.map((p) => ({ time: p.time, value: p.humidity }))}
        />
        <MetricLineChart
          title={`Pressure (${chartSuffix})`}
          unit="hPa"
          color="#FFB547"
          data={chartPoints.map((p) => ({ time: p.time, value: p.pressure }))}
        />
      </div>
    </motion.div>
  );
}
