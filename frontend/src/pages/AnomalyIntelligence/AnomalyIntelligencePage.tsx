import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Brain, Cpu, Play, Sliders } from 'lucide-react';
import { EmptyState, ErrorState, LoadingState, NoticeBanner, PageHeader, StatCard } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTimestamp, humanizeLabel, riskBadgeClass } from '../../utils/format';

type MethodFilter = 'all' | 'statistical' | 'isolation_forest' | 'autoencoder';

function classifyMethod(method: string): 'statistical' | 'isolation_forest' | 'autoencoder' {
  const m = method.toLowerCase();
  if (m.includes('autoencoder')) return 'autoencoder';
  if (m.includes('isolation')) return 'isolation_forest';
  return 'statistical';
}

function methodLabel(kind: 'statistical' | 'isolation_forest' | 'autoencoder'): string {
  if (kind === 'autoencoder') return 'Tabular Autoencoder';
  if (kind === 'isolation_forest') return 'Isolation Forest';
  return 'Statistical Baseline';
}

function severityLabel(score: number): 'high' | 'moderate' | 'low' {
  if (score >= 0.7) return 'high';
  if (score >= 0.4) return 'moderate';
  return 'low';
}

export function AnomalyIntelligencePage() {
  const { selectedLocationId, timeMode } = useAppStore();
  const [baselineDays, setBaselineDays] = useState(30);
  const [methodFilter, setMethodFilter] = useState<MethodFilter>('all');
  const queryClient = useQueryClient();

  const locationsQuery = useQuery({
    queryKey: ['locations'],
    queryFn: () => cqApi.listLocations(false),
    staleTime: 60_000,
  });

  const anomaliesQuery = useQuery({
    queryKey: ['anomalies', selectedLocationId],
    queryFn: () => cqApi.listAnomalies(selectedLocationId ?? undefined),
  });

  const aimlStatusQuery = useQuery({
    queryKey: ['aiml-status'],
    queryFn: () => cqApi.aimlStatus(),
  });

  const detectMutation = useMutation({
    mutationFn: () => cqApi.detectAnomalies(selectedLocationId!, baselineDays),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ['anomalies'] });
      void queryClient.invalidateQueries({ queryKey: ['storm-dna'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard-overview'] });
    },
  });

  const locationMap = useMemo(
    () => new Map((locationsQuery.data ?? []).map((l) => [l.id, l.name])),
    [locationsQuery.data]
  );

  const anomalies = anomaliesQuery.data ?? [];
  const counts = useMemo(() => {
    let statistical = 0;
    let isolation_forest = 0;
    let autoencoder = 0;
    for (const a of anomalies) {
      const k = classifyMethod(a.detection_method);
      if (k === 'autoencoder') autoencoder += 1;
      else if (k === 'isolation_forest') isolation_forest += 1;
      else statistical += 1;
    }
    return { statistical, isolation_forest, autoencoder };
  }, [anomalies]);

  const filtered = useMemo(
    () =>
      methodFilter === 'all'
        ? anomalies
        : anomalies.filter((a) => classifyMethod(a.detection_method) === methodFilter),
    [anomalies, methodFilter]
  );

  const chartData = useMemo(
    () =>
      filtered.slice(0, 12).map((a) => ({
        uid: a.event_uid.slice(-6),
        intensity: Number(a.intensity_score.toFixed(3)),
        strength: Number((a.anomaly_strength ?? a.confidence).toFixed(3)),
      })),
    [filtered]
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Anomaly Intelligence"
        subtitle="Statistical baselines, percentiles, rolling surges, scikit-learn Isolation Forest, and Tabular Autoencoder with feature-level attribution."
        actions={
          selectedLocationId !== null && (
            <div className="flex flex-wrap items-center gap-2">
              <select value={baselineDays} onChange={(e) => setBaselineDays(Number(e.target.value))} className="cq-input text-xs">
                <option value={14}>14-day baseline</option>
                <option value={30}>30-day baseline</option>
                <option value={60}>60-day baseline</option>
                <option value={90}>90-day baseline</option>
              </select>
              <button
                onClick={() => detectMutation.mutate()}
                disabled={detectMutation.isPending}
                className="cq-btn-primary inline-flex items-center gap-2"
              >
                <Play className="h-3.5 w-3.5" />
                {detectMutation.isPending ? 'Analyzing...' : 'Run Detection'}
              </button>
            </div>
          )
        }
      />

      <NoticeBanner tone="warning" title="Analytical Distinction">
        A statistical or ML weather anomaly indicates unusual deviation from local historical baselines — it does <strong>not</strong> automatically represent a disaster or official warning.
      </NoticeBanner>

      {detectMutation.isSuccess && (
        <NoticeBanner tone="info" title="Detection Run Completed">
          {detectMutation.data.length > 0
            ? `Detected ${detectMutation.data.length} anomalous pattern(s) against the ${baselineDays}-day baseline.`
            : `No unusual anomalies detected in the recent window relative to the ${baselineDays}-day baseline (conditions are within normal range).`}
        </NoticeBanner>
      )}

      {/* Autoencoder & AI/ML Engine Status */}
      <div className="cq-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-cq-text">AI/ML &amp; Tabular Autoencoder Status</h2>
            <p className="text-xs text-cq-muted">Live status from /api/v1/aiml/status (statistical baselines, Isolation Forest, and MLP Autoencoder).</p>
          </div>
          {aimlStatusQuery.data && (
            <span
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
                aimlStatusQuery.data.autoencoder_model.available_for_inference
                  ? 'bg-cq-teal/15 text-cq-teal'
                  : 'bg-cq-amber/15 text-cq-amber'
              }`}
            >
              {aimlStatusQuery.data.autoencoder_model.available_for_inference
                ? `Autoencoder v${aimlStatusQuery.data.autoencoder_model.model_version ?? '1.0'} Ready`
                : 'Autoencoder Unavailable'}
            </span>
          )}
        </div>
        {aimlStatusQuery.isLoading ? (
          <LoadingState label="Checking AI/ML model status..." />
        ) : aimlStatusQuery.isError ? (
          <ErrorState error={aimlStatusQuery.error} onRetry={() => void aimlStatusQuery.refetch()} />
        ) : aimlStatusQuery.data ? (
          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3">
              <div className="text-cq-muted">Training Status</div>
              <div className="mt-1 font-semibold text-cq-text">
                {aimlStatusQuery.data.autoencoder_model.trained ? 'Trained' : 'Not Trained'} •{' '}
                {aimlStatusQuery.data.autoencoder_model.evaluated ? 'Evaluated' : 'Unevaluated'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3">
              <div className="text-cq-muted">Split Samples (Tr / Va / Te)</div>
              <div className="mt-1 font-mono text-cq-cyan">
                {aimlStatusQuery.data.autoencoder_model.training_samples ?? '—'} /{' '}
                {aimlStatusQuery.data.autoencoder_model.validation_samples ?? '—'} /{' '}
                {aimlStatusQuery.data.autoencoder_model.test_samples ?? '—'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3">
              <div className="text-cq-muted">Threshold (p99 MSE)</div>
              <div className="mt-1 font-mono text-cq-text">
                {aimlStatusQuery.data.autoencoder_model.selected_threshold != null
                  ? aimlStatusQuery.data.autoencoder_model.selected_threshold.toFixed(4)
                  : '—'}
              </div>
            </div>
            <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3">
              <div className="text-cq-muted">Held-Out Test Mean MSE</div>
              <div className="mt-1 font-mono text-cq-teal">
                {typeof aimlStatusQuery.data.autoencoder_model.test_metrics?.mean_mse === 'number'
                  ? (aimlStatusQuery.data.autoencoder_model.test_metrics.mean_mse as number).toFixed(4)
                  : '—'}
              </div>
            </div>
            {aimlStatusQuery.data.member3_models && (
              <>
                <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3 sm:col-span-2">
                  <div className="text-cq-muted">Member 3 Hazard Classifier (Proxy RF)</div>
                  <div className="mt-1 font-semibold text-cq-text">
                    {aimlStatusQuery.data.member3_models.ml_hazard_classifier?.available_for_inference
                      ? `Trained & Evaluated (${aimlStatusQuery.data.member3_models.ml_hazard_classifier.training_samples ?? 0} train)`
                      : 'Unavailable'}
                  </div>
                </div>
                <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/80 p-3 sm:col-span-2">
                  <div className="text-cq-muted">Member 3 Conformal Uncertainty Calibrator</div>
                  <div className="mt-1 font-semibold text-cq-text">
                    {aimlStatusQuery.data.member3_models.ensemble_uncertainty_calibrator?.available_for_inference
                      ? `Trained & Evaluated (v${aimlStatusQuery.data.member3_models.ensemble_uncertainty_calibrator.model_version ?? '1.0.0'})`
                      : 'Unavailable'}
                  </div>
                </div>
              </>
            )}
          </div>
        ) : null}
      </div>

      {/* Method Breakdown & Filter */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <StatCard label="Total Anomalies" value={anomalies.length} sublabel="Observed records only" accent="cyan" />
        <StatCard label="Statistical Baseline" value={counts.statistical} icon={<Sliders className="h-4 w-4" />} accent="blue" />
        <StatCard label="Isolation Forest" value={counts.isolation_forest} icon={<Cpu className="h-4 w-4" />} accent="teal" />
        <StatCard label="Tabular Autoencoder" value={counts.autoencoder} icon={<Brain className="h-4 w-4" />} accent="amber" />
      </div>

      {anomalies.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-2">
            {(
              [
                ['all', `All (${anomalies.length})`],
                ['statistical', `Statistical (${counts.statistical})`],
                ['isolation_forest', `Isolation Forest (${counts.isolation_forest})`],
                ['autoencoder', `Autoencoder (${counts.autoencoder})`],
              ] as Array<[MethodFilter, string]>
            ).map(([key, label]) => (
              <button
                key={key}
                onClick={() => setMethodFilter(key)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                  methodFilter === key
                    ? 'border-cq-cyan bg-cq-cyan/15 text-cq-cyan'
                    : 'border-slate-700/35 bg-cq-card text-cq-muted hover:text-cq-text'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      )}

      {chartData.length > 0 && (
        <div className="cq-card p-5">
          <h3 className="mb-3 text-sm font-semibold text-cq-text">Anomaly Intensity &amp; Empirical Strength Comparison</h3>
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer>
              <BarChart data={chartData}>
                <CartesianGrid stroke="rgba(145,167,190,0.08)" strokeDasharray="3 3" />
                <XAxis dataKey="uid" tick={{ fill: '#91A7BE', fontSize: 10.5 }} />
                <YAxis domain={[0, 1]} tick={{ fill: '#91A7BE', fontSize: 10.5 }} />
                <Tooltip contentStyle={{ backgroundColor: '#091525', border: '1px solid rgba(40,215,242,0.35)', borderRadius: '0.5rem', fontSize: '12px' }} />
                <Legend />
                <Bar dataKey="intensity" fill="#28D7F2" name="Intensity Score" radius={[3, 3, 0, 0]} />
                <Bar dataKey="strength" fill="#22D6B2" name="Anomaly Strength" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {detectMutation.isError && <ErrorState error={detectMutation.error} />}

      {anomaliesQuery.isLoading ? (
        <LoadingState label="Loading anomaly events..." />
      ) : anomaliesQuery.isError ? (
        <ErrorState error={anomaliesQuery.error} onRetry={() => void anomaliesQuery.refetch()} />
      ) : filtered.length === 0 ? (
        <EmptyState
          title="No anomalies recorded"
          description="Run anomaly detection for the selected location to evaluate statistical, Isolation Forest, and Autoencoder deviations."
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {filtered.map((anm) => {
            const sev = severityLabel(anm.intensity_score);
            const methodKind = classifyMethod(anm.detection_method);
            const contribs =
              anm.top_contributing_features ??
              ((anm.historical_context?.top_contributing_features as typeof anm.top_contributing_features) || null);
            const strengthVal = anm.anomaly_strength ?? anm.confidence;

            return (
              <div key={anm.event_uid} className="cq-card cq-card-hover p-5 space-y-3">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs text-cq-cyan">{anm.event_uid}</span>
                      <span className="rounded bg-cq-elevated/80 px-2 py-0.5 text-[10px] font-medium text-cq-text">
                        {methodLabel(methodKind)}
                      </span>
                    </div>
                    <h3 className="mt-1 text-base font-semibold text-cq-text">{humanizeLabel(anm.anomaly_type)}</h3>
                    <div className="text-xs text-cq-muted">
                      Location: <span className="text-cq-text">{locationMap.get(anm.location_id) ?? `#${anm.location_id}`}</span> • Detected {formatTimestamp(anm.detected_at_utc, timeMode)}
                    </div>
                  </div>
                  <div className="flex flex-col items-end gap-1">
                    <span className={`rounded border px-2 py-0.5 text-[11px] font-semibold uppercase ${riskBadgeClass(sev)}`}>
                      {sev} ({anm.intensity_score.toFixed(2)})
                    </span>
                    <span className="font-mono text-[11px] text-cq-muted">
                      Dev: {anm.deviation_value.toFixed(2)}
                    </span>
                  </div>
                </div>

                <p className="text-sm text-cq-text/90 leading-relaxed">{anm.explanation}</p>

                <div className="flex flex-wrap gap-1.5">
                  {anm.variables.map((v) => (
                    <span key={v} className="rounded border border-slate-700/40 bg-cq-bg2/90 px-2 py-0.5 font-mono text-[11px] text-cq-cyan">
                      {v}
                    </span>
                  ))}
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs text-cq-muted">
                  <div>Method: <span className="text-cq-text">{humanizeLabel(anm.detection_method)}</span></div>
                  <div>
                    Strength ({anm.score_type ? humanizeLabel(anm.score_type) : 'empirical'}):{' '}
                    <span className="text-cq-text">{(strengthVal * 100).toFixed(0)}%</span>
                  </div>
                  <div>Window Start: <span className="text-cq-text">{formatTimestamp(anm.start_time_utc, timeMode)}</span></div>
                  <div>Window End: <span className="text-cq-text">{formatTimestamp(anm.end_time_utc, timeMode)}</span></div>
                </div>

                {/* Feature Attribution Panel */}
                <div className="rounded-lg border border-slate-700/35 bg-cq-bg2/90 p-3 text-xs space-y-2">
                  <div className="font-semibold uppercase tracking-wider text-[10px] text-cq-muted">
                    Top Contributing Features (Statistical Indicators)
                  </div>
                  {contribs && contribs.length > 0 ? (
                    <div className="space-y-2">
                      {contribs.slice(0, 4).map((cf, i) => {
                        const z = cf.standardized_deviation ?? cf.residual_mse ?? 0;
                        const pct = Math.min(100, Math.max(8, Math.abs(z) * 20));
                        return (
                          <div key={`${cf.feature}-${i}`} className="space-y-1">
                            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                              <span className="text-cq-text">{cf.feature}</span>
                              <span className="text-cq-cyan">
                                {cf.observed_value != null ? `obs ${cf.observed_value}` : ''}
                                {cf.reference_mean != null ? ` • mean ${cf.reference_mean}` : ''}
                                {cf.reference_std != null ? ` (±${cf.reference_std})` : ''}
                                {cf.standardized_deviation != null ? ` • z=${cf.standardized_deviation}` : ''}
                              </span>
                            </div>
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-cq-cyan to-cq-amber"
                                style={{ width: `${pct}%` }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 font-mono text-[11px]">
                      {Object.entries(anm.historical_context)
                        .filter(([, v]) => typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean')
                        .slice(0, 6)
                        .map(([k, v]) => (
                          <div key={k} className="flex justify-between gap-2">
                            <span className="text-cq-muted">{humanizeLabel(k)}:</span>
                            <span className="text-cq-cyan">{String(v)}</span>
                          </div>
                        ))}
                    </div>
                  )}
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-700/30 pt-3 text-xs">
                  <span className="font-mono text-cq-muted">
                    Linked Storm DNA: {anm.storm_dna_uid ?? '—'}
                  </span>
                  <Link
                    to={`/storm-dna?uid=${encodeURIComponent(anm.storm_dna_uid || anm.event_uid)}`}
                    className="font-medium text-cq-cyan hover:underline"
                  >
                    Open Storm DNA →
                  </Link>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
