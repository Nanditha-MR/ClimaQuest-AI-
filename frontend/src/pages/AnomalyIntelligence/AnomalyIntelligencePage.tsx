import { useState } from 'react';
import { Link } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Play } from 'lucide-react';
import { EmptyState, ErrorState, LoadingState, NoticeBanner, PageHeader } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTimestamp, humanizeLabel, riskBadgeClass } from '../../utils/format';

export function AnomalyIntelligencePage() {
  const { selectedLocationId, timeMode } = useAppStore();
  const [baselineDays, setBaselineDays] = useState(30);
  const queryClient = useQueryClient();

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

  const anomalies = anomaliesQuery.data ?? [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Anomaly Intelligence"
        subtitle="Statistical baselines, percentiles, rolling surges, barometric tendency, and scikit-learn Isolation Forest."
        actions={
          selectedLocationId !== null && (
            <div className="flex items-center gap-2">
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
        A statistical weather anomaly indicates unusual deviation from local historical baselines — it does <strong>not</strong> automatically represent a disaster or official warning.
      </NoticeBanner>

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
          </div>
        ) : null}
      </div>

      {detectMutation.isError && <ErrorState error={detectMutation.error} />}

      {anomaliesQuery.isLoading ? (
        <LoadingState label="Loading anomaly events..." />
      ) : anomaliesQuery.isError ? (
        <ErrorState error={anomaliesQuery.error} onRetry={() => void anomaliesQuery.refetch()} />
      ) : anomalies.length === 0 ? (
        <EmptyState
          title="No anomalies recorded"
          description="Run anomaly detection for the selected location to evaluate statistical and Isolation Forest deviations."
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {anomalies.map((anm) => (
            <div key={anm.event_uid} className="cq-card p-5 space-y-3">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="font-mono text-xs text-cq-cyan">{anm.event_uid}</div>
                  <h3 className="mt-0.5 text-base font-semibold text-cq-text">{humanizeLabel(anm.anomaly_type)}</h3>
                </div>
                <span className={`rounded border px-2 py-0.5 text-xs font-medium ${riskBadgeClass(anm.intensity_score >= 0.7 ? 'high' : anm.intensity_score >= 0.4 ? 'moderate' : 'low')}`}>
                  Intensity {anm.intensity_score.toFixed(2)}
                </span>
              </div>
              <p className="text-sm text-cq-text/90">{anm.explanation}</p>
              <div className="grid grid-cols-2 gap-2 text-xs text-cq-muted">
                <div>Method: <span className="text-cq-text">{humanizeLabel(anm.detection_method)}</span></div>
                <div>Confidence: <span className="text-cq-text">{(anm.confidence * 100).toFixed(0)}%</span></div>
                <div>Start: <span className="text-cq-text">{formatTimestamp(anm.start_time_utc, timeMode)}</span></div>
                <div>End: <span className="text-cq-text">{formatTimestamp(anm.end_time_utc, timeMode)}</span></div>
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
          ))}
        </div>
      )}
    </div>
  );
}
