import { PageHeader } from '../../components/common/UI';
import { useAppStore } from '../../store/appStore';
import type { PrecipUnit, TempUnit, WindUnit } from '../../utils/units';

export function SettingsPage() {
  const {
    tempUnit,
    windUnit,
    precipUnit,
    timeMode,
    refreshSeconds,
    setTempUnit,
    setWindUnit,
    setPrecipUnit,
    setTimeMode,
    setRefreshSeconds,
  } = useAppStore();

  return (
    <div className="space-y-6 max-w-2xl">
      <PageHeader
        title="Settings & Preferences"
        subtitle="Presentation-layer units and display preferences are persisted in your browser without altering raw backend API values."
      />

      <div className="cq-card divide-y divide-slate-700/30">
        <div className="flex items-center justify-between gap-4 p-5">
          <div>
            <div className="text-sm font-medium text-cq-text">Temperature Unit</div>
            <div className="text-xs text-cq-muted">Display Celsius or Fahrenheit across cards and charts.</div>
          </div>
          <select value={tempUnit} onChange={(e) => setTempUnit(e.target.value as TempUnit)} className="cq-input">
            <option value="C">Celsius (°C)</option>
            <option value="F">Fahrenheit (°F)</option>
          </select>
        </div>

        <div className="flex items-center justify-between gap-4 p-5">
          <div>
            <div className="text-sm font-medium text-cq-text">Wind Speed Unit</div>
            <div className="text-xs text-cq-muted">Display km/h, m/s, or mph.</div>
          </div>
          <select value={windUnit} onChange={(e) => setWindUnit(e.target.value as WindUnit)} className="cq-input">
            <option value="kmh">km/h</option>
            <option value="ms">m/s</option>
            <option value="mph">mph</option>
          </select>
        </div>

        <div className="flex items-center justify-between gap-4 p-5">
          <div>
            <div className="text-sm font-medium text-cq-text">Precipitation Unit</div>
            <div className="text-xs text-cq-muted">Display millimeters or inches.</div>
          </div>
          <select value={precipUnit} onChange={(e) => setPrecipUnit(e.target.value as PrecipUnit)} className="cq-input">
            <option value="mm">Millimeters (mm)</option>
            <option value="in">Inches (in)</option>
          </select>
        </div>

        <div className="flex items-center justify-between gap-4 p-5">
          <div>
            <div className="text-sm font-medium text-cq-text">Timestamp Display</div>
            <div className="text-xs text-cq-muted">Show timestamps in browser local time or UTC.</div>
          </div>
          <select value={timeMode} onChange={(e) => setTimeMode(e.target.value as 'local' | 'utc')} className="cq-input">
            <option value="local">Local Time</option>
            <option value="utc">UTC</option>
          </select>
        </div>

        <div className="flex items-center justify-between gap-4 p-5">
          <div>
            <div className="text-sm font-medium text-cq-text">Live Monitor Auto-Refresh</div>
            <div className="text-xs text-cq-muted">Interval for refreshing latest provider data.</div>
          </div>
          <select value={refreshSeconds} onChange={(e) => setRefreshSeconds(Number(e.target.value))} className="cq-input">
            <option value={0}>Manual only</option>
            <option value={60}>Every 1 minute</option>
            <option value={300}>Every 5 minutes</option>
            <option value={900}>Every 15 minutes</option>
          </select>
        </div>
      </div>
    </div>
  );
}
