import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { FlaskConical } from 'lucide-react';
import { EmptyState, ErrorState, NoticeBanner, PageHeader, RiskGauge, StatCard } from '../../components/common/UI';
import { cqApi } from '../../services/endpoints/climaquest';
import { useAppStore } from '../../store/appStore';
import { humanizeLabel, riskBadgeClass, riskBarColor } from '../../utils/format';

export function ScenarioExplorerPage() {
  const { selectedLocationId } = useAppStore();
  const [scenarioName, setScenarioName] = useState('Warm Wet Stress Scenario');
  const [tempDelta, setTempDelta] = useState(3.5);
  const [precipMult, setPrecipMult] = useState(2.0);
  const [windDelta, setWindDelta] = useState(15);
  const [pressureDelta, setPressureDelta] = useState(-6);

  const mutation = useMutation({
    mutationFn: () =>
      cqApi.runScenario({
        location_id: selectedLocationId!,
        baseline_hours: 48,
        temperature_delta_c: tempDelta,
        precipitation_multiplier: precipMult,
        wind_delta_kmh: windDelta,
        pressure_delta_hpa: pressureDelta,
        scenario_name: scenarioName,
      }),
  });

  const data = mutation.data;

  const comparisonChartData = data
    ? [
        {
          metric: 'Mean Temp (°C)',
          baseline: data.baseline_summary.temperature_c?.mean ?? 0,
          simulated: data.simulated_summary.temperature_c?.mean ?? 0,
        },
        {
          metric: 'Max Wind (km/h)',
          baseline: data.baseline_summary.wind_speed_kmh?.max ?? 0,
          simulated: data.simulated_summary.wind_speed_kmh?.max ?? 0,
        },
        {
          metric: 'Mean Rain (mm/h)',
          baseline: data.baseline_summary.precipitation_mm?.mean ?? 0,
          simulated: data.simulated_summary.precipitation_mm?.mean ?? 0,
        },
      ]
    : [];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Scenario Explorer"
        subtitle="Explore hypothetical weather perturbations without modifying or contaminating real observations or forecasts."
      />

      <NoticeBanner tone="simulation" title="SIMULATED SCENARIO — NOT A REAL WEATHER FORECAST">
        Scenario outputs are strictly hypothetical stress-tests (<code>is_simulated = true</code>) and are never saved as real weather records.
      </NoticeBanner>

      {selectedLocationId === null ? (
        <EmptyState title="Select a location" description="Choose a location to run a hypothetical scenario." />
      ) : (
        <div className="cq-card p-5 space-y-4">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            <label className="text-xs text-cq-muted lg:col-span-2">
              Scenario Name
              <input value={scenarioName} onChange={(e) => setScenarioName(e.target.value)} className="cq-input mt-1 w-full" />
            </label>
            <label className="text-xs text-cq-muted">
              Temp Δ ({tempDelta >= 0 ? `+${tempDelta}` : tempDelta}°C)
              <input type="range" min={-10} max={15} step={0.5} value={tempDelta} onChange={(e) => setTempDelta(Number(e.target.value))} className="mt-2 w-full accent-cq-cyan" />
            </label>
            <label className="text-xs text-cq-muted">
              Rain × ({precipMult.toFixed(1)}×)
              <input type="range" min={0} max={4} step={0.1} value={precipMult} onChange={(e) => setPrecipMult(Number(e.target.value))} className="mt-2 w-full accent-cq-amber" />
            </label>
            <label className="text-xs text-cq-muted">
              Wind Δ ({windDelta >= 0 ? `+${windDelta}` : windDelta} km/h)
              <input type="range" min={-30} max={80} step={5} value={windDelta} onChange={(e) => setWindDelta(Number(e.target.value))} className="mt-2 w-full accent-cq-teal" />
            </label>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label className="text-xs text-cq-muted w-60">
              Pressure Δ ({pressureDelta >= 0 ? `+${pressureDelta}` : pressureDelta} hPa)
              <input type="range" min={-40} max={20} step={1} value={pressureDelta} onChange={(e) => setPressureDelta(Number(e.target.value))} className="mt-1 w-full accent-cq-blue" />
            </label>
            <button onClick={() => mutation.mutate()} disabled={mutation.isPending} className="cq-btn-primary inline-flex items-center gap-2">
              <FlaskConical className="h-4 w-4" />
              {mutation.isPending ? 'Simulating...' : 'Run Simulation'}
            </button>
          </div>
        </div>
      )}

      {mutation.isError && <ErrorState error={mutation.error} />}

      {data && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <StatCard label="Simulated Mean Temp" value={`${data.simulated_summary.temperature_c?.mean ?? '—'} °C`} sublabel={`Baseline: ${data.baseline_summary.temperature_c?.mean ?? '—'} °C`} accent="coral" />
            <StatCard label="Simulated Peak Wind" value={`${data.simulated_summary.wind_speed_kmh?.max ?? '—'} km/h`} sublabel={`Baseline: ${data.baseline_summary.wind_speed_kmh?.max ?? '—'} km/h`} accent="amber" />
            <StatCard label="Simulated Min Pressure" value={`${data.simulated_summary.pressure_hpa?.min ?? '—'} hPa`} sublabel={`Baseline: ${data.baseline_summary.pressure_hpa?.min ?? '—'} hPa`} accent="blue" />
            <StatCard label="Status Flag" value={data.is_simulated ? 'SIMULATED' : 'REAL'} sublabel="Isolated from real DB" accent="coral" />
          </div>

          <div className="cq-card p-5">
            <h2 className="mb-3 text-sm font-semibold text-cq-text">Baseline vs Simulated Comparison</h2>
            <div style={{ width: '100%', height: 220 }}>
              <ResponsiveContainer>
                <BarChart data={comparisonChartData}>
                  <CartesianGrid stroke="rgba(145,167,190,0.08)" strokeDasharray="3 3" />
                  <XAxis dataKey="metric" tick={{ fill: '#91A7BE', fontSize: 11 }} />
                  <YAxis tick={{ fill: '#91A7BE', fontSize: 11 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#091525', border: '1px solid rgba(40,215,242,0.35)', borderRadius: '0.5rem', fontSize: '12px' }} />
                  <Legend />
                  <Bar dataKey="baseline" fill="#438BFF" radius={[4, 4, 0, 0]} name="Baseline" />
                  <Bar dataKey="simulated" fill="#FF586B" radius={[4, 4, 0, 0]} name="Simulated" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {data.simulated_hazards.map((h) => (
              <div key={h.category} className="cq-card p-4 flex items-center justify-between gap-3">
                <div className="space-y-1.5">
                  <div className="text-xs font-semibold text-cq-text">{humanizeLabel(h.category)}</div>
                  <span className={`inline-flex rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${riskBadgeClass(h.risk_level)}`}>
                    {h.risk_level}
                  </span>
                  <div className="text-[11px] text-cq-muted">Simulated indicator</div>
                </div>
                <RiskGauge score={h.risk_score} color={riskBarColor(h.risk_level)} size={66} />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
