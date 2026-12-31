import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Play } from 'lucide-react';
import { EmptyState, ErrorState, LoadingState, NoticeBanner, PageHeader, StatCard } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatShortHour, formatTimestamp } from '../../utils/format';

export function ForecastAutopsyPage() {
  const { selectedLocationId, timeMode } = useAppStore();
  const [variable, setVariable] = useState<'temperature_c' | 'precipitation_mm' | 'wind_speed_kmh'>('temperature_c');
  const [pastDays, setPastDays] = useState(5);
  const [leadDay, setLeadDay] = useState(1);
  const queryClient = useQueryClient();

  const historyQuery = useQuery({
    queryKey: ['autopsy-history', selectedLocationId],
    queryFn: () => cqApi.autopsyHistory(selectedLocationId ?? undefined),
  });

  const multiLeadQuery = useQuery({
    queryKey: ['autopsy-multi-lead', selectedLocationId, variable, pastDays],
    queryFn: () => cqApi.multiLeadAutopsy(selectedLocationId!, variable, pastDays),
    enabled: selectedLocationId !== null,
    retry: false,
  });

  const [fetchIndependent, setFetchIndependent] = useState(false);

  const uncertaintyQuery = useQuery({
    queryKey: ['autopsy-uncertainty', selectedLocationId, variable, fetchIndependent],
    queryFn: () => cqApi.uncertainty(selectedLocationId!, variable, fetchIndependent),
    enabled: selectedLocationId !== null,
    retry: false,
  });

  const runMutation = useMutation({
    mutationFn: () =>
      cqApi.runAutopsy({
        location_id: selectedLocationId!,
        variable,
        past_days: pastDays,
        lead_day: leadDay,
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['autopsy-history'] });
    },
  });

  const result = runMutation.data;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Forecast Autopsy Lab"
        subtitle="Model evaluation workstation comparing past forecasts strictly aligned on valid timestamps using MAE, RMSE, and bias."
        actions={
          selectedLocationId !== null && (
            <div className="flex flex-wrap items-center gap-2">
              <select value={variable} onChange={(e) => setVariable(e.target.value as typeof variable)} className="cq-input text-xs">
                <option value="temperature_c">Temperature (°C)</option>
                <option value="precipitation_mm">Precipitation (mm)</option>
                <option value="wind_speed_kmh">Wind Speed (km/h)</option>
              </select>
              <select value={leadDay} onChange={(e) => setLeadDay(Number(e.target.value))} className="cq-input text-xs">
                <option value={1}>Day-1 Lead</option>
                <option value={2}>Day-2 Lead</option>
              </select>
              <select value={pastDays} onChange={(e) => setPastDays(Number(e.target.value))} className="cq-input text-xs">
                <option value={3}>Past 3d</option>
                <option value={5}>Past 5d</option>
                <option value={7}>Past 7d</option>
              </select>
              <button onClick={() => runMutation.mutate()} disabled={runMutation.isPending} className="cq-btn-primary inline-flex items-center gap-2">
                <Play className="h-3.5 w-3.5" />
                {runMutation.isPending ? 'Verifying...' : 'Run Verification'}
              </button>
            </div>
          )
        }
      />

      {runMutation.isError && <ErrorState error={runMutation.error} />}

      {result ? (
        <>
          <NoticeBanner tone="info" title="Verification Method">
            {result.explanation} {result.limitations}
          </NoticeBanner>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatCard label="MAE" value={`${result.mae} ${result.unit}`} sublabel="Mean Absolute Error" accent="cyan" />
            <StatCard label="RMSE" value={`${result.rmse} ${result.unit}`} sublabel="Root Mean Square Error" accent="blue" />
            <StatCard label="Bias" value={`${result.bias >= 0 ? '+' : ''}${result.bias} ${result.unit}`} sublabel="Forecast − Reference" accent={Math.abs(result.bias) > 1.5 ? 'amber' : 'teal'} />
            <StatCard label="Aligned Samples" value={result.sample_count} sublabel={`Lead: ${result.lead_time_hours}h`} />
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="cq-card p-5">
              <h2 className="mb-3 text-sm font-semibold text-cq-text">Forecast vs Reference ({result.unit})</h2>
              <div style={{ width: '100%', height: 260 }}>
                <ResponsiveContainer>
                  <LineChart
                    data={result.aligned_series.map((p) => ({
                      time: p.valid_time_utc,
                      forecast: p.forecast_value,
                      reference: p.observed_value ?? p.reference_value,
                    }))}
                  >
                    <CartesianGrid stroke="rgba(145,167,190,0.08)" strokeDasharray="3 3" />
                    <XAxis dataKey="time" tickFormatter={formatShortHour} tick={{ fill: '#91A7BE', fontSize: 10.5 }} minTickGap={30} />
                    <YAxis tick={{ fill: '#91A7BE', fontSize: 10.5 }} />
                    <Tooltip contentStyle={{ backgroundColor: '#091525', border: '1px solid rgba(40,215,242,0.35)', borderRadius: '0.5rem', fontSize: '12px' }} />
                    <Legend />
                    <Line type="monotone" dataKey="forecast" stroke="#28D7F2" strokeWidth={2} dot={false} name="Forecast" />
                    <Line type="monotone" dataKey="reference" stroke="#22D6B2" strokeWidth={2} dot={false} name="Observed / Reference" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="cq-card p-5">
              <h2 className="mb-3 text-sm font-semibold text-cq-text">Residual Error Evolution (Forecast − Reference)</h2>
              <div style={{ width: '100%', height: 260 }}>
                <ResponsiveContainer>
                  <BarChart
                    data={result.aligned_series.map((p) => ({
                      time: p.valid_time_utc,
                      error: p.error,
                    }))}
                  >
                    <CartesianGrid stroke="rgba(145,167,190,0.08)" strokeDasharray="3 3" />
                    <XAxis dataKey="time" tickFormatter={formatShortHour} tick={{ fill: '#91A7BE', fontSize: 10.5 }} minTickGap={30} />
                    <YAxis tick={{ fill: '#91A7BE', fontSize: 10.5 }} />
                    <ReferenceLine y={0} stroke="rgba(145,167,190,0.4)" />
                    <Tooltip contentStyle={{ backgroundColor: '#091525', border: '1px solid rgba(255,181,71,0.35)', borderRadius: '0.5rem', fontSize: '12px' }} />
                    <Bar dataKey="error" fill="#FFB547" radius={[3, 3, 0, 0]} name={`Error (${result.unit})`} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      ) : (
        <EmptyState
          title="Run a forecast verification"
          description="Select a variable and lead day above to compare archived forecasts against matching valid-time observations or reference analysis."
        />
      )}

      {/* Multi-Lead Forecast Comparison (24h / 48h / 72h & Local Buckets) */}
      {selectedLocationId !== null && (
        <div className="cq-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-cq-text">Multi-Lead Forecast Comparison (24h / 48h / 72h)</h2>
              <p className="text-xs text-cq-muted">
                Compares previous runs of the same model by lead time (forecast revision spread, distinct from independent multi-model disagreement).
              </p>
            </div>
            {multiLeadQuery.data && (
              <span className="font-mono text-xs text-cq-cyan">
                {multiLeadQuery.data.variable} ({multiLeadQuery.data.unit})
              </span>
            )}
          </div>

          {multiLeadQuery.isLoading ? (
            <LoadingState label="Computing multi-lead forecast comparison..." />
          ) : multiLeadQuery.isError ? (
            <ErrorState error={multiLeadQuery.error} onRetry={() => void multiLeadQuery.refetch()} />
          ) : multiLeadQuery.data ? (
            <>
              {(() => {
                const entries = [
                  ...Object.entries(multiLeadQuery.data.previous_runs_by_lead).map(([k, v]) => ({
                    lead: `${k} (Prev Run)`,
                    ...v,
                  })),
                  ...Object.entries(multiLeadQuery.data.local_archive_verification.lead_time_breakdown).map(([k, v]) => ({
                    lead: `${k} (Archive)`,
                    ...v,
                  })),
                ];
                const chartRows = entries.filter((e) => e.mae != null && e.rmse != null);
                return (
                  <>
                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                      {Object.entries(multiLeadQuery.data.previous_runs_by_lead).map(([lead, m]) => (
                        <div key={lead} className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3 text-xs space-y-1">
                          <div className="flex items-center justify-between">
                            <span className="font-semibold text-cq-text">{lead} Lead</span>
                            <span className="font-mono text-cq-muted">{m.sample_count} samples</span>
                          </div>
                          {m.mae != null ? (
                            <div className="font-mono text-cq-cyan">
                              MAE: {m.mae} | RMSE: {m.rmse} | Bias: {m.bias != null && m.bias >= 0 ? `+${m.bias}` : m.bias}
                              {m.mape != null ? ` | MAPE: ${m.mape}%` : ''}
                            </div>
                          ) : (
                            <div className="text-cq-muted">{m.reason ?? 'Insufficient verified samples'}</div>
                          )}
                        </div>
                      ))}
                    </div>

                    {chartRows.length > 0 && (
                      <div style={{ width: '100%', height: 220 }}>
                        <ResponsiveContainer>
                          <BarChart data={chartRows}>
                            <CartesianGrid stroke="rgba(145,167,190,0.08)" strokeDasharray="3 3" />
                            <XAxis dataKey="lead" tick={{ fill: '#91A7BE', fontSize: 10.5 }} />
                            <YAxis tick={{ fill: '#91A7BE', fontSize: 10.5 }} />
                            <Tooltip contentStyle={{ backgroundColor: '#091525', border: '1px solid rgba(40,215,242,0.35)', borderRadius: '0.5rem', fontSize: '12px' }} />
                            <Legend />
                            <Bar dataKey="mae" fill="#28D7F2" name={`MAE (${multiLeadQuery.data.unit})`} radius={[3, 3, 0, 0]} />
                            <Bar dataKey="rmse" fill="#438BFF" name={`RMSE (${multiLeadQuery.data.unit})`} radius={[3, 3, 0, 0]} />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    )}
                  </>
                );
              })()}
            </>
          ) : null}

          {uncertaintyQuery.data && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <NoticeBanner
                  tone={uncertaintyQuery.data.model_disagreement_available ? 'info' : 'warning'}
                  title={
                    uncertaintyQuery.data.model_disagreement_available
                      ? `Independent Multi-Model Disagreement (${uncertaintyQuery.data.independent_model_count ?? 0} models)`
                      : 'Run-to-Run Revision Spread Only (Single Model)'
                  }
                >
                  {uncertaintyQuery.data.separation_note}{' '}
                  {uncertaintyQuery.data.independent_models && uncertaintyQuery.data.independent_models.length > 0 && (
                    <>Models: <span className="font-mono">{uncertaintyQuery.data.independent_models.join(', ')}</span>. </>
                  )}
                  {uncertaintyQuery.data.summary
                    ? `Mean spread std-dev: ${uncertaintyQuery.data.summary.mean_std_dev}, max range: ${uncertaintyQuery.data.summary.max_range} across ${uncertaintyQuery.data.summary.overlapping_valid_hours}h.`
                    : uncertaintyQuery.data.reason ?? ''}
                </NoticeBanner>
                {!uncertaintyQuery.data.model_disagreement_available && (
                  <button
                    onClick={() => setFetchIndependent(true)}
                    disabled={uncertaintyQuery.isFetching}
                    className="cq-btn-secondary text-xs"
                  >
                    {uncertaintyQuery.isFetching ? 'Syncing ECMWF/GFS/ICON...' : 'Compare Independent NWP Models'}
                  </button>
                )}
              </div>

              {uncertaintyQuery.data.calibrated_intervals?.available && (
                <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-4 text-xs space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-cq-text">
                      Member 3 Split-Conformal Calibrated Prediction Intervals ({variable})
                    </span>
                    <span className="font-mono text-cq-cyan">
                      v{uncertaintyQuery.data.calibrated_intervals.model_version ?? '1.0.0'}
                    </span>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                    {Object.entries(uncertaintyQuery.data.calibrated_intervals.coverage_metrics ?? {}).map(([lvl, m]) => (
                      <div key={lvl} className="rounded border border-slate-700/30 bg-cq-bg/70 p-2.5 font-mono">
                        <div className="text-cq-muted">Nominal {lvl} Interval</div>
                        <div className="mt-0.5 text-cq-teal">
                          Empirical: {(m.empirical_coverage * 100).toFixed(1)}% • Width: {m.mean_interval_width}
                        </div>
                      </div>
                    ))}
                    {uncertaintyQuery.data.calibrated_intervals.next_step_interval_24h?.interval_90 && (
                      <div className="rounded border border-slate-700/30 bg-cq-bg/70 p-2.5 font-mono">
                        <div className="text-cq-muted">Next 24h 90% Bound</div>
                        <div className="mt-0.5 text-cq-cyan">
                          [{uncertaintyQuery.data.calibrated_intervals.next_step_interval_24h.interval_90.lower},{' '}
                          {uncertaintyQuery.data.calibrated_intervals.next_step_interval_24h.interval_90.upper}]
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {uncertaintyQuery.data.spread_series && uncertaintyQuery.data.spread_series.length > 0 && (
                <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-4">
                  <div className="mb-2 flex items-center justify-between text-xs">
                    <span className="font-semibold text-cq-text">
                      Forecast Spread Envelope (P10 / P50 / P90 across {uncertaintyQuery.data.distinct_forecast_runs} runs)
                    </span>
                    <span className="font-mono text-cq-cyan">
                      Agreement: {uncertaintyQuery.data.agreement_level.toUpperCase()}
                    </span>
                  </div>
                  <div style={{ width: '100%', height: 220 }}>
                    <ResponsiveContainer>
                      <ComposedChart data={uncertaintyQuery.data.spread_series.slice(0, 72)}>
                        <defs>
                          <linearGradient id="spreadBandGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#00D9FF" stopOpacity={0.28} />
                            <stop offset="95%" stopColor="#76BFFF" stopOpacity={0.04} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid stroke="rgba(145,164,184,0.08)" strokeDasharray="3 3" />
                        <XAxis dataKey="valid_time_utc" tickFormatter={formatShortHour} tick={{ fill: '#91A4B8', fontSize: 10.5 }} minTickGap={28} />
                        <YAxis tick={{ fill: '#91A4B8', fontSize: 10.5 }} />
                        <Tooltip contentStyle={{ backgroundColor: '#0A1728', border: '1px solid rgba(0,217,255,0.35)', borderRadius: '0.5rem', fontSize: '12px' }} />
                        <Legend />
                        <Area type="monotone" dataKey="p90" stroke="#FFB547" strokeWidth={1.5} strokeDasharray="4 4" fill="url(#spreadBandGrad)" name="P90 Upper" />
                        <Line type="monotone" dataKey="p50" stroke="#00D9FF" strokeWidth={2.2} dot={false} name="P50 Median" />
                        <Line type="monotone" dataKey="p10" stroke="#32D6A0" strokeWidth={1.5} strokeDasharray="4 4" dot={false} name="P10 Lower" />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Historical Verification Runs */}
      {historyQuery.data && historyQuery.data.length > 0 && (
        <div className="cq-card p-5">
          <h3 className="mb-3 text-sm font-semibold text-cq-text">Stored Verification History</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-700/40 text-cq-muted">
                <tr>
                  <th className="py-2 pr-3">Variable</th>
                  <th className="py-2 pr-3">Provider</th>
                  <th className="py-2 pr-3">Lead (h)</th>
                  <th className="py-2 pr-3">Samples</th>
                  <th className="py-2 pr-3">MAE</th>
                  <th className="py-2 pr-3">RMSE</th>
                  <th className="py-2 pr-3">Bias</th>
                  <th className="py-2">Verified</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-700/25 font-mono">
                {historyQuery.data.map((r) => (
                  <tr key={r.id}>
                    <td className="py-2 pr-3 font-sans">{r.variable}</td>
                    <td className="py-2 pr-3 font-sans text-cq-muted">{r.source_provider}</td>
                    <td className="py-2 pr-3">{r.lead_time_hours ?? '—'}</td>
                    <td className="py-2 pr-3">{r.sample_count}</td>
                    <td className="py-2 pr-3 text-cq-cyan">{r.mae}</td>
                    <td className="py-2 pr-3">{r.rmse}</td>
                    <td className="py-2 pr-3">{r.bias >= 0 ? `+${r.bias}` : r.bias}</td>
                    <td className="py-2 font-sans text-cq-muted">{formatTimestamp(r.verified_at_utc, timeMode)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
