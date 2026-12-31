import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { MetricLineChart } from '../../components/charts/MetricLineChart';
import { EmptyState, LoadingState, NoticeBanner, PageHeader, StatCard } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatShortHour, formatTimestamp } from '../../utils/format';
import { convertTemp, convertWind, windLabel } from '../../utils/units';

export function ForecastExplorerPage() {
  const { selectedLocationId, tempUnit, windUnit, timeMode } = useAppStore();
  const [horizonDays, setHorizonDays] = useState<number>(7);
  const [uncertaintyVar, setUncertaintyVar] = useState<string>('temperature_c');

  const forecastQuery = useQuery({
    queryKey: ['forecast', selectedLocationId, horizonDays],
    queryFn: () => cqApi.forecastExplorer(selectedLocationId!, horizonDays),
    enabled: selectedLocationId !== null,
  });

  const uncertaintyQuery = useQuery({
    queryKey: ['uncertainty', selectedLocationId, uncertaintyVar],
    queryFn: () => cqApi.uncertainty(selectedLocationId!, uncertaintyVar),
    enabled: selectedLocationId !== null,
  });

  if (selectedLocationId === null) {
    return <EmptyState title="Select a location" description="Choose a location to explore hourly and daily forecasts." />;
  }

  const data = forecastQuery.data;
  const hourly = (data?.hourly_forecast ?? []) as Array<Record<string, unknown>>;
  const unc = uncertaintyQuery.data;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Forecast Explorer"
        subtitle="Model forecast guidance strictly separated from observations, with issue_time and valid_time tracking."
        actions={
          <div className="flex items-center gap-1 rounded-lg border border-slate-700/35 bg-cq-card p-1">
            {[1, 2, 7].map((d) => (
              <button
                key={d}
                onClick={() => setHorizonDays(d)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  horizonDays === d ? 'bg-cq-cyan text-cq-bg font-semibold' : 'text-cq-muted hover:text-cq-text'
                }`}
              >
                {d === 1 ? '24h' : d === 2 ? '48h' : '7 Days'}
              </button>
            ))}
          </div>
        }
      />

      {forecastQuery.isLoading ? (
        <LoadingState label="Fetching model forecast..." />
      ) : forecastQuery.isError ? (
        <div className="space-y-4">
          <NoticeBanner tone="warning" title="Forecast Provider Temporarily Unavailable">
            Upstream Open-Meteo is currently rate-limiting requests and no archived forecast run is available for this location. No forecast values have been fabricated.
          </NoticeBanner>
          <EmptyState
            title="Forecast temporarily unavailable"
            description="Click retry once the provider rate limit clears."
          />
        </div>
      ) : data ? (
        <>
          <NoticeBanner tone="info" title="Model Forecast">
            Issued at {formatTimestamp(data.issue_time_utc, timeMode)} • Provider: <strong>{data.attribution.provider}</strong> • {data.uncertainty_note}
          </NoticeBanner>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <MetricLineChart
              title="Forecast Temperature"
              unit={`°${tempUnit}`}
              color="#28D7F2"
              data={hourly.map((h) => ({ time: String(h.valid_time_utc ?? ''), value: convertTemp(h.temperature_c as number | null, tempUnit) }))}
            />
            <MetricLineChart
              title="Forecast Precipitation"
              unit="mm"
              color="#FFB547"
              data={hourly.map((h) => ({ time: String(h.valid_time_utc ?? ''), value: (h.precipitation_mm as number | null) ?? null }))}
            />
            <MetricLineChart
              title="Forecast Wind Speed"
              unit={windLabel(windUnit)}
              color="#22D6B2"
              data={hourly.map((h) => ({ time: String(h.valid_time_utc ?? ''), value: convertWind(h.wind_speed_kmh as number | null, windUnit) }))}
            />
            <MetricLineChart
              title="Forecast Pressure"
              unit="hPa"
              color="#438BFF"
              data={hourly.map((h) => ({ time: String(h.valid_time_utc ?? ''), value: (h.pressure_hpa as number | null) ?? null }))}
            />
          </div>

          {/* Forecast Uncertainty Section */}
          <div className="cq-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-cq-text">Forecast Uncertainty & Model Disagreement</h2>
                <p className="text-xs text-cq-muted">{unc?.separation_note}</p>
              </div>
              <select value={uncertaintyVar} onChange={(e) => setUncertaintyVar(e.target.value)} className="cq-input text-xs">
                <option value="temperature_c">Temperature</option>
                <option value="precipitation_mm">Precipitation</option>
                <option value="wind_speed_kmh">Wind Speed</option>
                <option value="pressure_hpa">Pressure</option>
              </select>
            </div>
            {!unc?.model_disagreement_available ? (
              <div className="rounded-lg border border-slate-700/35 bg-cq-bg2 p-4 text-sm text-cq-muted">
                Insufficient forecast-run data to calculate meaningful uncertainty. ({unc?.reason || 'Single deterministic run stored.'})
              </div>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <StatCard label="Distinct Runs" value={unc.distinct_forecast_runs} />
                  <StatCard label="Agreement" value={unc.agreement_level.toUpperCase()} accent="teal" />
                  <StatCard label="Mean Std Dev" value={unc.summary?.mean_std_dev ?? '—'} accent="cyan" />
                  <StatCard label="Max Range" value={unc.summary?.max_range ?? '—'} accent="amber" />
                </div>
                {unc.spread_series.length > 0 && (
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <AreaChart data={unc.spread_series}>
                        <CartesianGrid stroke="rgba(145,167,190,0.08)" strokeDasharray="3 3" />
                        <XAxis dataKey="valid_time_utc" tickFormatter={formatShortHour} tick={{ fill: '#91A7BE', fontSize: 10.5 }} minTickGap={30} />
                        <YAxis tick={{ fill: '#91A7BE', fontSize: 10.5 }} />
                        <Tooltip contentStyle={{ backgroundColor: '#091525', border: '1px solid rgba(40,215,242,0.35)', borderRadius: '0.5rem', fontSize: '12px' }} />
                        <Area type="monotone" dataKey="p90" stroke="#438BFF" fill="#438BFF" fillOpacity={0.18} name="P90" />
                        <Area type="monotone" dataKey="p50" stroke="#28D7F2" fill="#28D7F2" fillOpacity={0.12} name="P50 (Median)" />
                        <Area type="monotone" dataKey="p10" stroke="#22D6B2" fill="#050B14" fillOpacity={0.6} name="P10" />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </>
            )}
          </div>
        </>
      ) : null}
    </div>
  );
}
