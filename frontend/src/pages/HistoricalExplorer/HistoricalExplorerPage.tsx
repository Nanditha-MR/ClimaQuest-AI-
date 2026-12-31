import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { format, subDays } from 'date-fns';
import { MetricLineChart } from '../../components/charts/MetricLineChart';
import { EmptyState, LoadingState, NoticeBanner, PageHeader, StatCard } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { convertTemp, convertWind, formatTemp, formatWind, windLabel } from '../../utils/units';

export function HistoricalExplorerPage() {
  const { selectedLocationId, tempUnit, windUnit } = useAppStore();
  const [startDate, setStartDate] = useState(format(subDays(new Date(), 32), 'yyyy-MM-dd'));
  const [endDate, setEndDate] = useState(format(subDays(new Date(), 2), 'yyyy-MM-dd'));

  const applyPreset = (days: number) => {
    const end = subDays(new Date(), 2);
    const start = subDays(end, days);
    setStartDate(format(start, 'yyyy-MM-dd'));
    setEndDate(format(end, 'yyyy-MM-dd'));
  };

  const query = useQuery({
    queryKey: ['historical', selectedLocationId, startDate, endDate],
    queryFn: () => cqApi.historicalExplorer(selectedLocationId!, startDate, endDate),
    enabled: selectedLocationId !== null && Boolean(startDate) && Boolean(endDate),
  });

  if (selectedLocationId === null) {
    return <EmptyState title="Select a location" description="Choose a saved location to explore historical weather reanalysis." />;
  }

  const data = query.data;
  const rows = (data?.hourly_series ?? []) as Array<Record<string, unknown>>;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Historical Explorer"
        subtitle="ERA5/ERA5-Land backed historical archive via Open-Meteo with completeness auditing and extreme percentiles."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            {[7, 30, 90].map((d) => (
              <button key={d} onClick={() => applyPreset(d)} className="cq-btn-secondary px-2.5 py-1.5 text-xs">
                {d}d
              </button>
            ))}
            <div className="flex flex-nowrap items-center gap-1.5">
              <input type="date" value={startDate} onChange={(e) => setStartDate(e.target.value)} className="cq-input text-xs" aria-label="Start date" />
              <span className="text-xs text-cq-muted">to</span>
              <input type="date" value={endDate} onChange={(e) => setEndDate(e.target.value)} className="cq-input text-xs" aria-label="End date" />
            </div>
          </div>
        }
      />

      <NoticeBanner tone="info" title="Baseline Note">
        Short selected windows reflect short-period historical statistics, not long-term 30-year climatological norms. Source category: <strong>historical_reanalysis</strong>.
      </NoticeBanner>

      {query.isLoading ? (
        <LoadingState label="Retrieving historical archive..." />
      ) : query.isError ? (
        <div className="space-y-4">
          <NoticeBanner tone="warning" title="Historical Provider Temporarily Unavailable">
            Upstream Open-Meteo Archive and fallback historical providers are currently unavailable. No historical weather values have been fabricated.
          </NoticeBanner>
          <EmptyState
            title="Historical archive temporarily unavailable"
            description="Adjust the date range or retry once the provider rate limit clears."
          />
        </div>
      ) : data ? (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatCard label="Records Loaded" value={data.quality_summary.total_records} sublabel={`Rejected invalid: ${data.quality_summary.rejected_value_count}`} />
            <StatCard label="Temp Range" value={`${formatTemp(data.statistics.temperature_c?.min, tempUnit)} – ${formatTemp(data.statistics.temperature_c?.max, tempUnit)}`} sublabel={`Mean: ${formatTemp(data.statistics.temperature_c?.mean, tempUnit)} • P95: ${formatTemp(data.statistics.temperature_c?.p95, tempUnit)}`} accent="cyan" />
            <StatCard label="Max Wind" value={formatWind(data.statistics.wind_speed_kmh?.max, windUnit)} sublabel={`Mean: ${formatWind(data.statistics.wind_speed_kmh?.mean, windUnit)}`} accent="teal" />
            <StatCard label="Temp Completeness" value={`${Math.round((data.quality_summary.completeness_ratio.temperature_c ?? 0) * 100)}%`} sublabel={`Missing: ${data.quality_summary.missing_counts.temperature_c ?? 0}`} accent="blue" />
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <MetricLineChart
              title="Temperature History"
              unit={`°${tempUnit}`}
              color="#28D7F2"
              data={rows.map((r) => ({ time: String(r.timestamp_utc ?? ''), value: convertTemp(r.temperature_c as number | null, tempUnit) }))}
            />
            <MetricLineChart
              title="Precipitation History"
              unit="mm"
              color="#FFB547"
              data={rows.map((r) => ({ time: String(r.timestamp_utc ?? ''), value: (r.precipitation_mm as number | null) ?? null }))}
            />
            <MetricLineChart
              title="Wind Speed History"
              unit={windLabel(windUnit)}
              color="#22D6B2"
              data={rows.map((r) => ({ time: String(r.timestamp_utc ?? ''), value: convertWind(r.wind_speed_kmh as number | null, windUnit) }))}
            />
            <MetricLineChart
              title="Pressure History"
              unit="hPa"
              color="#438BFF"
              data={rows.map((r) => ({ time: String(r.timestamp_utc ?? ''), value: (r.pressure_hpa as number | null) ?? null }))}
            />
          </div>
        </>
      ) : null}
    </div>
  );
}
