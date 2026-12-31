import { useQuery } from '@tanstack/react-query';
import { ErrorState, LoadingState, PageHeader, StatCard } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { formatTimestamp, humanizeLabel } from '../../utils/format';

export function DataSourcesPage() {
  const { selectedLocationId, timeMode } = useAppStore();

  const providersQuery = useQuery({ queryKey: ['providers'], queryFn: cqApi.listProviders });
  const warningsQuery = useQuery({ queryKey: ['warning-sources'], queryFn: cqApi.warningSources });
  const qualityQuery = useQuery({
    queryKey: ['data-quality', selectedLocationId],
    queryFn: () => cqApi.dataQuality(selectedLocationId!),
    enabled: selectedLocationId !== null,
  });

  if (providersQuery.isLoading) return <LoadingState label="Loading provider status..." />;
  if (providersQuery.isError) return <ErrorState error={providersQuery.error} onRetry={() => void providersQuery.refetch()} />;

  const providers = providersQuery.data ?? [];
  const dq = qualityQuery.data;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Data Sources & Quality"
        subtitle="Transparent status for weather APIs, credential requirements, warning-source coverage, and stored record completeness."
      />

      {/* Provider Table */}
      <div className="cq-card p-5">
        <h2 className="mb-3 text-sm font-semibold text-cq-text">Weather & Scientific Providers</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-700/40 text-cq-muted">
              <tr>
                <th className="py-2 pr-3">Provider</th>
                <th className="py-2 pr-3">Status</th>
                <th className="py-2 pr-3">Auth</th>
                <th className="py-2 pr-3">Last Success</th>
                <th className="py-2">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-700/25">
              {providers.map((p) => (
                <tr key={p.provider_key}>
                  <td className="py-2.5 pr-3">
                    <div className="font-semibold text-cq-text">{p.name}</div>
                    <div className="font-mono text-[10px] text-cq-muted">{p.provider_key}</div>
                  </td>
                  <td className="py-2.5 pr-3">
                    <span className={`inline-block whitespace-nowrap rounded px-2 py-0.5 text-[10px] font-semibold uppercase ${
                      p.status === 'online' || p.status === 'ready'
                        ? 'bg-cq-teal/15 text-cq-teal'
                        : p.status === 'credentials_required'
                          ? 'bg-cq-amber/15 text-cq-amber'
                          : 'bg-cq-coral/15 text-cq-coral'
                    }`}>
                      {humanizeLabel(p.status)}
                    </span>
                  </td>
                  <td className="py-2.5 pr-3 text-cq-muted">
                    {p.requires_credentials ? p.credential_env_vars || 'Token required' : 'Open API'}
                  </td>
                  <td className="py-2.5 pr-3 text-cq-muted">
                    {formatTimestamp(p.last_success_at_utc, timeMode)}
                  </td>
                  <td className="py-2.5 text-cq-muted max-w-xs">
                    {p.provider_key.includes('noaa') && p.last_error?.includes('400')
                      ? 'Active for US coordinates only (non-US test point returned 400 out-of-coverage).'
                      : p.last_error || p.notes}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Warning Source Coverage Registry */}
      {warningsQuery.data && (
        <div className="cq-card p-5">
          <h2 className="mb-3 text-sm font-semibold text-cq-text">Global Warning-Source Coverage Registry</h2>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {warningsQuery.data.map((w) => (
              <div key={w.source_key} className="rounded-lg border border-slate-700/35 bg-cq-bg2 p-4 text-xs space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-cq-text">{w.name}</span>
                  <span className={`rounded px-2 py-0.5 text-[10px] font-semibold uppercase ${
                    w.integrated ? 'bg-cq-teal/15 text-cq-teal' : 'bg-slate-600/25 text-cq-muted'
                  }`}>
                    {w.integrated ? 'Live Integrated' : 'Registry Only'}
                  </span>
                </div>
                <div className="text-cq-cyan">{w.coverage}</div>
                <div className="text-cq-muted">{w.notes}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Data Quality for Active Location */}
      {dq && (
        <div className="space-y-3">
          <h2 className="text-sm font-semibold text-cq-text">Stored Data Quality — {dq.location_name}</h2>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatCard label="Total Stored Rows" value={dq.total_records} sublabel={`Providers: ${dq.providers.join(', ') || '—'}`} />
            <StatCard label="Rejected / Suspect" value={dq.invalid_or_suspect_records} accent={dq.invalid_or_suspect_records > 0 ? 'amber' : 'teal'} />
            <StatCard label="Temp Completeness" value={dq.completeness_ratio.temperature_c != null ? `${Math.round(dq.completeness_ratio.temperature_c * 100)}%` : '—'} accent="cyan" />
            <StatCard label="Rain Completeness" value={dq.completeness_ratio.precipitation_mm != null ? `${Math.round(dq.completeness_ratio.precipitation_mm * 100)}%` : '—'} accent="blue" />
          </div>
        </div>
      )}
    </div>
  );
}
