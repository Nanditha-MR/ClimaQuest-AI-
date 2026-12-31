import { useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Search, UploadCloud } from 'lucide-react';
import { MetricLineChart } from '../../components/charts/MetricLineChart';
import { EmptyState, ErrorState, LoadingState, NoticeBanner, PageHeader, StatCard } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import type { CVAnalyzeResponse } from '../../types/api';
import { formatTimestamp, humanizeLabel } from '../../utils/format';

export function StormDNAPage() {
  const { selectedLocationId, timeMode } = useAppStore();
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();
  const [uidInput, setUidInput] = useState(searchParams.get('uid') || '');
  const activeUid = searchParams.get('uid') || '';

  const [cvFile, setCvFile] = useState<File | null>(null);
  const [minLat, setMinLat] = useState('');
  const [minLon, setMinLon] = useState('');
  const [maxLat, setMaxLat] = useState('');
  const [maxLon, setMaxLon] = useState('');
  const [cvRunning, setCvRunning] = useState(false);
  const [cvError, setCvError] = useState<string | null>(null);
  const [cvResult, setCvResult] = useState<CVAnalyzeResponse | null>(null);

  const cvStatusQuery = useQuery({
    queryKey: ['cv-status'],
    queryFn: () => cqApi.cvStatus(),
  });

  const listQuery = useQuery({
    queryKey: ['storm-dna', selectedLocationId],
    queryFn: () => cqApi.listStormDna(selectedLocationId ?? undefined),
  });

  useEffect(() => {
    if (!activeUid && listQuery.data && listQuery.data.length > 0) {
      setSearchParams({ uid: listQuery.data[0].event_uid }, { replace: true });
      setUidInput(listQuery.data[0].event_uid);
    }
  }, [activeUid, listQuery.data, setSearchParams]);

  const detailQuery = useQuery({
    queryKey: ['storm-dna-detail', activeUid],
    queryFn: () => cqApi.getStormDna(activeUid),
    enabled: Boolean(activeUid),
  });

  const compareQuery = useQuery({
    queryKey: ['storm-dna-compare', activeUid],
    queryFn: () => cqApi.compareStormDna(activeUid),
    enabled: Boolean(activeUid),
  });

  const profile = detailQuery.data;

  const handleLookup = (e: React.FormEvent) => {
    e.preventDefault();
    if (uidInput.trim()) {
      setSearchParams({ uid: uidInput.trim() });
    }
  };

  const handleCvAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cvFile) return;
    setCvRunning(true);
    setCvError(null);
    setCvResult(null);
    try {
      const form = new FormData();
      form.append('file', cvFile);
      if (selectedLocationId != null) form.append('location_id', String(selectedLocationId));
      if (profile?.event_uid) form.append('event_uid', profile.event_uid);
      if (minLat && minLon && maxLat && maxLon) {
        form.append('min_lat', minLat);
        form.append('min_lon', minLon);
        form.append('max_lat', maxLat);
        form.append('max_lon', maxLon);
      }
      const res = await cqApi.analyzeCvImage(form);
      setCvResult(res);
      await queryClient.invalidateQueries({ queryKey: ['storm-dna-detail', activeUid] });
      await queryClient.invalidateQueries({ queryKey: ['cv-detections'] });
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { message?: string; detail?: string } } })?.response?.data?.message ??
        (err as { response?: { data?: { detail?: string } } })?.response?.data?.detail ??
        (err instanceof Error ? err.message : 'CV analysis failed');
      setCvError(msg);
    } finally {
      setCvRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Storm DNA & Event Evolution"
        subtitle="Structured anomaly profile supporting lookup by either Storm DNA UID (DNA-...) or linked Anomaly UID (ANM-...)."
        actions={
          <form onSubmit={handleLookup} className="flex items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-cq-muted" />
              <input
                type="text"
                value={uidInput}
                onChange={(e) => setUidInput(e.target.value)}
                placeholder="DNA-... or ANM-..."
                aria-label="Lookup Storm DNA or Anomaly UID"
                className="cq-input w-52 pl-8 font-mono text-xs"
              />
            </div>
            <button type="submit" className="cq-btn-primary text-xs">
              Lookup
            </button>
          </form>
        }
      />

      <NoticeBanner tone="info" title="Representation Note">
        Storm DNA is ClimaQuest AI&apos;s internal structured event representation — not an established WMO/meteorological standard.
      </NoticeBanner>

      {/* Profile Selector Pills */}
      {listQuery.data && listQuery.data.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {listQuery.data.map((p) => (
            <button
              key={p.event_uid}
              onClick={() => {
                setUidInput(p.event_uid);
                setSearchParams({ uid: p.event_uid });
              }}
              className={`rounded-lg border px-3 py-1.5 font-mono text-xs transition-colors ${
                profile?.event_uid === p.event_uid
                  ? 'border-cq-cyan bg-cq-cyan/15 text-cq-cyan'
                  : 'border-slate-700/35 bg-cq-card text-cq-muted hover:text-cq-text'
              }`}
            >
              {p.event_uid}
            </button>
          ))}
        </div>
      )}

      {!activeUid ? (
        <EmptyState
          title="No Storm DNA profile selected"
          description="Enter an ANM-... or DNA-... UID above, or run Anomaly Detection to generate a Storm DNA profile."
        />
      ) : detailQuery.isLoading ? (
        <LoadingState label={`Loading Storm DNA profile ${activeUid}...`} />
      ) : detailQuery.isError ? (
        <ErrorState error={detailQuery.error} onRetry={() => void detailQuery.refetch()} />
      ) : profile ? (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatCard label="Peak Intensity" value={profile.intensity_peak.toFixed(2)} sublabel={`Trend: ${humanizeLabel(profile.trend_status)}`} accent="cyan" />
            <StatCard label="Duration" value={`${profile.duration_hours.toFixed(1)} h`} sublabel={`Confidence: ${(profile.detection_confidence * 100).toFixed(0)}%`} accent="teal" />
            <StatCard
              label="Movement"
              value={profile.movement_speed_kmh != null ? `${profile.movement_speed_kmh} km/h ${profile.movement_compass ?? ''}` : 'Unavailable'}
              sublabel={profile.spatial_data_available ? 'From linked CV detections' : 'Single-point data only'}
              accent="blue"
            />
            <StatCard
              label="CV Detections"
              value={profile.linked_cv_detections.length}
              sublabel={profile.affected_area_sqkm != null ? `${profile.affected_area_sqkm} km²` : 'Area unavailable'}
              accent="amber"
            />
          </div>

          <NoticeBanner tone={profile.spatial_data_available ? 'info' : 'warning'} title="Spatial Availability">
            {profile.spatial_data_note}
          </NoticeBanner>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="cq-card p-5 lg:col-span-2">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-cq-text">{humanizeLabel(profile.event_type)}</h2>
                  <div className="mt-0.5 font-mono text-xs text-cq-muted">
                    DNA: <span className="text-cq-cyan">{profile.event_uid}</span> • Anomaly: <span className="text-cq-teal">{profile.linked_anomaly_uid ?? '—'}</span>
                  </div>
                </div>
                <span className="text-xs text-cq-muted">{profile.region_label}</span>
              </div>
              <p className="mb-4 text-sm text-cq-text/90">{profile.summary}</p>
              <MetricLineChart
                title="Intensity Evolution"
                unit="score"
                color="#27C5E8"
                height={200}
                data={profile.timeline.map((t) => ({ time: t.timestamp_utc, value: t.intensity ?? null }))}
              />
            </div>

            <div className="cq-card p-5 space-y-4">
              <h3 className="text-sm font-semibold text-cq-text">Evolution Timeline</h3>
              <ol className="space-y-3 border-l border-cq-cyan/30 pl-4">
                {profile.timeline.map((step, i) => (
                  <li key={i} className="relative text-xs">
                    <span className="absolute -left-[21px] top-1 h-2.5 w-2.5 rounded-full bg-cq-cyan" />
                    <div className="font-semibold text-cq-text">{humanizeLabel(step.stage)}</div>
                    <div className="text-cq-muted">{formatTimestamp(step.timestamp_utc, timeMode)}</div>
                    {step.note && <p className="mt-1 text-cq-text/80">{step.note}</p>}
                  </li>
                ))}
              </ol>
            </div>
          </div>

          {/* Comparable Historical Events */}
          {compareQuery.data && (
            <div className="cq-card p-5">
              <h3 className="mb-3 text-sm font-semibold text-cq-text">Comparable Stored Events ({humanizeLabel(compareQuery.data.event_type)})</h3>
              {compareQuery.data.comparable_events.length === 0 ? (
                <p className="text-xs text-cq-muted">No other stored Storm DNA profiles of this type yet for comparison.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-slate-700/40 text-cq-muted">
                      <tr>
                        <th className="py-2 pr-3">Event UID</th>
                        <th className="py-2 pr-3">Region</th>
                        <th className="py-2 pr-3">Peak Intensity</th>
                        <th className="py-2 pr-3">Duration</th>
                        <th className="py-2">Trend</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-700/25">
                      {compareQuery.data.comparable_events.map((ev) => (
                        <tr key={ev.event_uid}>
                          <td className="py-2 pr-3 font-mono text-cq-cyan">{ev.event_uid}</td>
                          <td className="py-2 pr-3">{ev.region_label}</td>
                          <td className="py-2 pr-3">{ev.intensity_peak.toFixed(2)}</td>
                          <td className="py-2 pr-3">{ev.duration_hours.toFixed(1)} h</td>
                          <td className="py-2">{humanizeLabel(ev.trend_status)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </>
      ) : null}

      {/* Computer Vision Storm-Region Analyzer */}
      <div className="cq-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-cq-text">Satellite Storm-Region CV Analyzer (2-Channel U-Net)</h3>
            <p className="text-xs text-cq-muted">
              CPU inference on SEVIR-normalized frames (.npz, .npy, .png). GeoJSON &amp; area_sqkm are computed only when geographic bounds are provided.
            </p>
          </div>
          <span
            className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${
              cvStatusQuery.data?.model_available
                ? 'bg-cq-teal/15 text-cq-teal'
                : 'bg-cq-amber/15 text-cq-amber'
            }`}
          >
            {cvStatusQuery.data?.model_available
              ? `Model Ready (${cvStatusQuery.data.artifact_version ?? 'CPU'})`
              : 'Model Artifact Not Supplied'}
          </span>
        </div>

        {cvStatusQuery.data && !cvStatusQuery.data.model_available ? (
          <NoticeBanner tone="warning" title="Trained SEVIR U-Net Artifact Unavailable">
            {cvStatusQuery.data.status_note} Note: This is separate from Member 2&apos;s Engine 1 CV tracking pipeline (`computer-vision/`), which ingests detections via <code className="font-mono">POST /api/v1/cv/detections</code>.
          </NoticeBanner>
        ) : cvStatusQuery.data?.model_available ? (
          <NoticeBanner tone="info" title="Experimental SEVIR Proxy-Supervised U-Net Active">
            {cvStatusQuery.data.supervision_note} Threshold: <code className="font-mono">{cvStatusQuery.data.selected_threshold ?? 0.5}</code>
            {typeof (cvStatusQuery.data.evaluation_metrics as Record<string, Record<string, number>> | null)?.held_out_test_proxy?.dice === 'number' && (
              <>
                {' '}• Held-out Test Proxy Dice:{' '}
                <strong className="font-mono">
                  {((cvStatusQuery.data.evaluation_metrics as Record<string, Record<string, number>>).held_out_test_proxy.dice).toFixed(3)}
                </strong>
                {' '}(Precision:{' '}
                <strong className="font-mono">
                  {((cvStatusQuery.data.evaluation_metrics as Record<string, Record<string, number>>).held_out_test_proxy.precision).toFixed(3)}
                </strong>
                )
              </>
            )}
          </NoticeBanner>
        ) : null}

        <form onSubmit={(e) => void handleCvAnalyze(e)} className="grid grid-cols-1 gap-3 md:grid-cols-6">
          <div className="md:col-span-2">
            <label className="mb-1 block text-[11px] text-cq-muted">Satellite Frame (.npz / .npy / .png)</label>
            <input
              type="file"
              accept=".npz,.npy,.png"
              onChange={(e) => setCvFile(e.target.files?.[0] ?? null)}
              className="cq-input w-full text-xs file:mr-3 file:rounded-md file:border-0 file:bg-cq-cyan/15 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-cq-cyan hover:file:bg-cq-cyan/25 cursor-pointer"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-cq-muted">Min Lat (opt)</label>
            <input type="number" step="any" value={minLat} onChange={(e) => setMinLat(e.target.value)} placeholder="28.0" className="cq-input w-full text-xs" />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-cq-muted">Min Lon (opt)</label>
            <input type="number" step="any" value={minLon} onChange={(e) => setMinLon(e.target.value)} placeholder="-98.0" className="cq-input w-full text-xs" />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-cq-muted">Max Lat (opt)</label>
            <input type="number" step="any" value={maxLat} onChange={(e) => setMaxLat(e.target.value)} placeholder="32.0" className="cq-input w-full text-xs" />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-cq-muted">Max Lon (opt)</label>
            <input type="number" step="any" value={maxLon} onChange={(e) => setMaxLon(e.target.value)} placeholder="-94.0" className="cq-input w-full text-xs" />
          </div>
          <div className="md:col-span-6 flex items-center gap-3">
            <button type="submit" disabled={!cvFile || cvRunning} className="cq-btn-primary inline-flex items-center gap-1.5 text-xs">
              <UploadCloud className="h-3.5 w-3.5" />
              {cvRunning ? 'Analyzing...' : 'Run CV Segmentation'}
            </button>
            {cvError && <span className="text-xs text-cq-coral">{cvError}</span>}
          </div>
        </form>

        {cvResult && (
          <div className="rounded-lg border border-slate-700/40 bg-cq-elevated/40 p-4 text-xs space-y-2">
            <div className="flex flex-wrap items-center gap-4">
              <span>Storm Detected: <strong className={cvResult.storm_detected ? 'text-cq-coral' : 'text-cq-teal'}>{String(cvResult.storm_detected)}</strong></span>
              <span>Regions: <strong>{cvResult.region_count}</strong></span>
              <span>Coverage: <strong>{(cvResult.coverage_ratio * 100).toFixed(2)}%</strong></span>
              <span>Area: <strong>{cvResult.total_area_sqkm != null ? `${cvResult.total_area_sqkm} km²` : 'Pixel-space only (not georeferenced)'}</strong></span>
            </div>
            <p className="text-cq-muted">{cvResult.georeferencing_note}</p>
            <p className="text-cq-muted">{cvResult.supervision_note}</p>
          </div>
        )}
      </div>
    </div>
  );
}
