import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { CloudLightning, CloudRain, Flame, RefreshCw, Wind } from 'lucide-react';
import { EmptyState, ErrorState, LoadingState, NoticeBanner, PageHeader, RiskGauge } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTimestamp, humanizeLabel, riskBadgeClass, riskBarColor } from '../../utils/format';

function categoryIcon(cat: string) {
  if (cat.includes('rain') || cat.includes('flood')) return <CloudRain className="h-4 w-4 text-cq-cyan" />;
  if (cat.includes('cyclone') || cat.includes('storm')) return <CloudLightning className="h-4 w-4 text-cq-blue" />;
  if (cat.includes('heat')) return <Flame className="h-4 w-4 text-cq-amber" />;
  return <Wind className="h-4 w-4 text-cq-teal" />;
}

export function HazardAnalysisPage() {
  const { selectedLocationId, timeMode } = useAppStore();
  const queryClient = useQueryClient();

  const hazardsQuery = useQuery({
    queryKey: ['hazards', selectedLocationId],
    queryFn: () => cqApi.listHazards(selectedLocationId ?? undefined),
  });

  const backtestQuery = useQuery({
    queryKey: ['hazards-backtest', selectedLocationId],
    queryFn: () => cqApi.backtestHazards(selectedLocationId!, 72, 8),
    enabled: selectedLocationId !== null,
    retry: false,
  });

  const assessMutation = useMutation({
    mutationFn: () => cqApi.assessHazards(selectedLocationId!),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['hazards'] });
      void queryClient.invalidateQueries({ queryKey: ['alerts'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard-overview'] });
    },
  });

  const items = assessMutation.data?.analytical_assessments ?? hazardsQuery.data?.slice(0, 4) ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Hazard Analysis"
        subtitle="Evidence-based risk indicators across heavy rainfall/flood, cyclone/storm, heatwave, and severe wind."
        actions={
          selectedLocationId !== null && (
            <button
              onClick={() => assessMutation.mutate()}
              disabled={assessMutation.isPending}
              className="cq-btn-primary inline-flex items-center gap-2"
            >
              <RefreshCw className={`h-4 w-4 ${assessMutation.isPending ? 'animate-spin' : ''}`} />
              {assessMutation.isPending ? 'Assessing...' : 'Run Assessment'}
            </button>
          )
        }
      />

      <NoticeBanner tone="warning" title="Not an Official Warning">
        ClimaQuest AI analytical hazard scores are research estimates derived from atmospheric variables and must NOT be treated as official government warnings.
      </NoticeBanner>

      {assessMutation.isError && <ErrorState error={assessMutation.error} />}

      {hazardsQuery.isLoading && items.length === 0 ? (
        <LoadingState label="Loading hazard assessments..." />
      ) : items.length === 0 ? (
        <EmptyState
          title="No hazard assessments yet"
          description="Click Run Assessment to evaluate all four hazard pipelines for the selected location."
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {items.map((h, idx) => (
            <div key={h.id ?? `${h.category}-${idx}`} className="cq-card cq-card-hover p-5 space-y-4">
              <div className="flex items-center justify-between gap-4">
                <div className="space-y-1">
                  <div className="flex items-center gap-2">
                    {categoryIcon(h.category)}
                    <h3 className="text-base font-semibold text-cq-text">{humanizeLabel(h.category)}</h3>
                  </div>
                  <div className="text-xs text-cq-muted">Assessed {formatTimestamp(h.assessed_at_utc, timeMode)}</div>
                  <span className={`inline-flex rounded border px-2.5 py-0.5 text-[11px] font-semibold uppercase ${riskBadgeClass(h.risk_level)}`}>
                    {h.risk_level} Risk
                  </span>
                </div>
                <RiskGauge score={h.risk_score} color={riskBarColor(h.risk_level)} size={82} />
              </div>

              <p className="text-sm text-cq-text/90 leading-relaxed">{h.explanation}</p>

              <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/90 p-3 text-xs">
                <div className="mb-1.5 font-semibold text-cq-muted uppercase tracking-wider text-[10px]">Supporting Evidence</div>
                <div className="grid grid-cols-1 gap-1.5 font-mono">
                  {Object.entries(h.evidence)
                    .filter(([, v]) => typeof v !== 'object' || v === null)
                    .slice(0, 8)
                    .map(([k, v]) => (
                      <div key={k} className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="text-cq-muted">{humanizeLabel(k)}:</span>
                        <span className="text-cq-cyan">{v === null ? '—' : String(v)}</span>
                      </div>
                    ))}
                </div>
              </div>

              <p className="text-xs text-cq-muted">
                <strong className="text-cq-text/80">Limitations:</strong> {h.limitations}
              </p>
            </div>
          ))}
        </div>
      )}

      {assessMutation.data?.ml_hazard_predictions?.available && assessMutation.data.ml_hazard_predictions.predictions && (
        <div className="cq-card p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-cq-text">
                Member 3 Supervised Hazard Classifier (Proxy Pseudo-Label RF)
              </h2>
              <p className="text-xs text-cq-muted">
                {assessMutation.data.ml_hazard_predictions.supervision_disclaimer}
              </p>
            </div>
            <span className="rounded-full bg-cq-cyan/15 px-2.5 py-0.5 font-mono text-[11px] text-cq-cyan">
              v{assessMutation.data.ml_hazard_predictions.model_version ?? '1.0.0'}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {Object.entries(assessMutation.data.ml_hazard_predictions.predictions).map(([cat, pred]) => (
              <div key={cat} className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3 text-xs">
                <div className="text-cq-muted">{humanizeLabel(cat)}</div>
                <div className="mt-1 flex items-baseline justify-between">
                  <span className="font-mono text-sm font-semibold text-cq-cyan">
                    {(pred.elevated_risk_probability * 100).toFixed(1)}%
                  </span>
                  <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                    pred.predicted_class === 'elevated' ? 'bg-cq-amber/15 text-cq-amber' : 'bg-cq-teal/15 text-cq-teal'
                  }`}>
                    {pred.predicted_class}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Historical Hazard Backtesting */}
      {selectedLocationId !== null && (
        <div className="cq-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-cq-text">Historical Reanalysis Backtesting</h2>
              <p className="text-xs text-cq-muted">
                Chronological replay using strictly preceding baselines from historical_reanalysis records (zero future leakage).
              </p>
            </div>
            {backtestQuery.data && (
              <span className="font-mono text-xs text-cq-cyan">
                {backtestQuery.data.windows_evaluated} windows ({backtestQuery.data.window_hours}h each) • {backtestQuery.data.total_historical_hours}h total
              </span>
            )}
          </div>

          {backtestQuery.isLoading ? (
            <LoadingState label="Running historical hazard backtest..." />
          ) : backtestQuery.isError ? (
            <NoticeBanner tone="info" title="Historical Backtest Unavailable">
              Not enough historical reanalysis hours stored for this location yet to replay chronological backtest windows.
            </NoticeBanner>
          ) : backtestQuery.data && backtestQuery.data.windows.length > 0 ? (
            <>
              <NoticeBanner tone="warning" title="Analytical Replay — Not Disaster Verification">
                {backtestQuery.data.scientific_disclaimer}
              </NoticeBanner>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-700/40 text-cq-muted">
                    <tr>
                      <th className="py-2 pr-3">Window Start</th>
                      <th className="py-2 pr-3">Calibration</th>
                      <th className="py-2 pr-3">Baseline Rows</th>
                      <th className="py-2 pr-3">Flood</th>
                      <th className="py-2 pr-3">Storm</th>
                      <th className="py-2 pr-3">Heatwave</th>
                      <th className="py-2">Wind</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-700/25 font-mono">
                    {backtestQuery.data.windows.map((w, i) => (
                      <tr key={i}>
                        <td className="py-2 pr-3 font-sans text-cq-text">{formatTimestamp(w.window_start_utc, timeMode)}</td>
                        <td className="py-2 pr-3 font-sans text-cq-muted">{humanizeLabel(w.calibration_mode)}</td>
                        <td className="py-2 pr-3">{w.baseline_sample_count}</td>
                        <td className="py-2 pr-3 text-cq-cyan">{w.scores.heavy_rainfall_flood?.risk_score?.toFixed(2) ?? '—'}</td>
                        <td className="py-2 pr-3">{w.scores.cyclone_storm?.risk_score?.toFixed(2) ?? '—'}</td>
                        <td className="py-2 pr-3">{w.scores.heatwave?.risk_score?.toFixed(2) ?? '—'}</td>
                        <td className="py-2">{w.scores.severe_wind?.risk_score?.toFixed(2) ?? '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <p className="text-xs text-cq-muted">No historical windows available for backtesting.</p>
          )}
        </div>
      )}
    </div>
  );
}
