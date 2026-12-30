import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Check } from 'lucide-react';
import { EmptyState, ErrorState, LoadingState, NoticeBanner, PageHeader } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTimestamp, humanizeLabel, riskBadgeClass } from '../../utils/format';

export function AlertsPage() {
  const { selectedLocationId, timeMode } = useAppStore();
  const queryClient = useQueryClient();

  const locationsQuery = useQuery({ queryKey: ['locations'], queryFn: () => cqApi.listLocations(false) });
  const activeLoc = locationsQuery.data?.find((l) => l.id === selectedLocationId);

  const alertsQuery = useQuery({
    queryKey: ['alerts', selectedLocationId],
    queryFn: () => cqApi.listAlerts(selectedLocationId ?? undefined, false),
  });

  const advisoriesQuery = useQuery({
    queryKey: ['combined-advisories', activeLoc?.latitude, activeLoc?.longitude],
    queryFn: () => cqApi.combinedAdvisories(activeLoc!.latitude, activeLoc!.longitude),
    enabled: Boolean(activeLoc),
  });

  const ackMutation = useMutation({
    mutationFn: (uid: string) => cqApi.acknowledgeAlert(uid),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ['alerts'] }),
  });

  const alerts = alertsQuery.data ?? [];
  const adv = advisoriesQuery.data;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Alerts & Official Warnings"
        subtitle="Strict separation between ClimaQuest AI analytical alerts, official national warnings (NOAA NWS), and supplementary global events (GDACS)."
      />

      <NoticeBanner tone="warning" title="Coverage Transparency">
        NOAA NWS provides official active warnings for US territories only. GDACS is supplementary global disaster monitoring. MeteoAlarm and WMO CAP are currently registry-only (not live-integrated).
      </NoticeBanner>

      {/* Analytical Alerts */}
      <section className="space-y-3">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-cq-muted">Analytical Alerts (Internal)</h2>
        {alertsQuery.isLoading ? (
          <LoadingState label="Loading analytical alerts..." />
        ) : alertsQuery.isError ? (
          <ErrorState error={alertsQuery.error} />
        ) : alerts.length === 0 ? (
          <EmptyState title="No analytical alerts" description="No threshold-triggered analytical alerts are currently recorded for this filter." />
        ) : (
          <div className="space-y-3">
            {alerts.map((al) => (
              <div key={al.alert_uid} className="cq-card flex flex-wrap items-start justify-between gap-3 p-4">
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded border px-2 py-0.5 text-[10px] font-semibold uppercase ${riskBadgeClass(al.severity)}`}>
                      {al.severity}
                    </span>
                    <span className="font-mono text-xs text-cq-cyan">{al.alert_uid}</span>
                    <span className="text-xs text-cq-muted">{formatTimestamp(al.triggered_at_utc, timeMode)}</span>
                  </div>
                  <div className="text-sm font-semibold text-cq-text">{al.title}</div>
                  <p className="text-xs text-cq-muted">{al.message}</p>
                </div>
                {!al.acknowledged ? (
                  <button onClick={() => ackMutation.mutate(al.alert_uid)} className="cq-btn-secondary inline-flex items-center gap-1.5 text-xs">
                    <Check className="h-3.5 w-3.5" />
                    Acknowledge
                  </button>
                ) : (
                  <span className="text-xs text-cq-teal">Acknowledged</span>
                )}
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Official Warnings & GDACS */}
      {activeLoc && adv && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          <div className="cq-card p-5 space-y-2">
            <h2 className="text-sm font-semibold text-cq-text">Official National Warnings (NOAA NWS)</h2>
            <p className="text-xs text-cq-muted">{adv.official_national_warnings.coverage_note}</p>
            {(adv.official_national_warnings.alerts ?? []).length === 0 ? (
              <div className="rounded bg-cq-bg2 p-3 text-xs text-cq-muted">No active official NWS alerts for this location.</div>
            ) : (
              <ul className="space-y-2 text-xs">
                {(adv.official_national_warnings.alerts ?? []).map((item, idx) => (
                  <li key={idx} className="rounded border border-cq-coral/35 bg-cq-coral/10 p-3">
                    <div className="font-semibold text-cq-text">{String(item.event ?? 'Official Alert')}</div>
                    <div className="text-cq-muted">{String(item.headline ?? '')}</div>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="cq-card p-5 space-y-2">
            <h2 className="text-sm font-semibold text-cq-text">Supplementary Global Events (GDACS)</h2>
            <p className="text-xs text-cq-muted">{adv.supplementary_global_events.coverage_note}</p>
            {(adv.supplementary_global_events.events ?? []).length === 0 ? (
              <div className="rounded bg-cq-bg2 p-3 text-xs text-cq-muted">No nearby GDACS events returned.</div>
            ) : (
              <ul className="space-y-2 text-xs">
                {(adv.supplementary_global_events.events ?? []).map((ev, idx) => (
                  <li key={idx} className="rounded border border-cq-amber/30 bg-cq-amber/10 p-3">
                    <div className="font-semibold text-cq-text">{String(ev.headline ?? humanizeLabel(String(ev.event_type ?? 'Event')))}</div>
                    <div className="text-cq-muted">Severity: {String(ev.severity ?? '—')} • Authority: {String(ev.issuing_authority ?? 'GDACS')}</div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
