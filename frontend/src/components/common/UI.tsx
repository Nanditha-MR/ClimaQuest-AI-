import React from 'react';
import { AlertTriangle, Info, RefreshCw, ShieldAlert } from 'lucide-react';
import { extractErrorMessage } from '../../services/api/client';
import { Sparkline } from '../charts/Sparkline';

export function LoadingState({ label = 'Loading weather intelligence...' }: { label?: string }) {
  return (
    <div className="space-y-4 py-4" aria-live="polite">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="cq-card h-28 animate-pulse p-4">
            <div className="h-3 w-24 rounded bg-cq-elevated" />
            <div className="mt-4 h-7 w-20 rounded bg-cq-elevated" />
            <div className="mt-3 h-4 w-full rounded bg-cq-elevated/60" />
          </div>
        ))}
      </div>
      <div className="cq-card flex h-64 animate-pulse items-center justify-center p-6 text-sm text-cq-muted">
        {label}
      </div>
    </div>
  );
}

export function ErrorState({
  error,
  onRetry,
}: {
  error: unknown;
  onRetry?: () => void;
}) {
  return (
    <div className="cq-card border-cq-coral/35 bg-cq-coral/10 p-5 text-cq-text" role="alert">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-cq-coral" />
        <div className="flex-1">
          <h3 className="text-sm font-semibold text-cq-coral">Unable to load data</h3>
          <p className="mt-1 text-sm text-cq-text/90">{extractErrorMessage(error)}</p>
          {onRetry && (
            <button onClick={onRetry} className="cq-btn-secondary mt-3 inline-flex items-center gap-2 text-xs">
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="cq-card flex flex-col items-center justify-center px-6 py-12 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-cq-cyan/25 bg-cq-elevated text-cq-cyan shadow-cyan-soft">
        <Info className="h-5 w-5" />
      </div>
      <h3 className="mt-4 text-base font-semibold text-cq-text">{title}</h3>
      <p className="mt-1.5 max-w-md text-sm text-cq-muted">{description}</p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function NoticeBanner({
  tone = 'info',
  title,
  children,
}: {
  tone?: 'info' | 'warning' | 'simulation';
  title: string;
  children: React.ReactNode;
}) {
  const styles = {
    info: 'border-cq-cyan/25 bg-cq-cyan/10 text-cq-cyan',
    warning: 'border-cq-amber/30 bg-cq-amber/10 text-cq-amber',
    simulation: 'border-cq-coral/40 bg-cq-coral/15 text-cq-coral',
  }[tone];
  return (
    <div className={`rounded-xl border px-4 py-3 text-sm backdrop-blur-sm ${styles}`}>
      <div className="flex items-start gap-2.5">
        {tone === 'info' ? (
          <Info className="mt-0.5 h-4 w-4 shrink-0" />
        ) : (
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
        )}
        <div className="text-cq-text/90">
          <span className="font-semibold text-current">{title}: </span>
          {children}
        </div>
      </div>
    </div>
  );
}

export function StatCard({
  label,
  value,
  sublabel,
  icon,
  accent = 'cyan',
  sparkline,
}: {
  label: string;
  value: string | number;
  sublabel?: string;
  icon?: React.ReactNode;
  accent?: 'cyan' | 'teal' | 'blue' | 'amber' | 'coral';
  sparkline?: Array<number | null | undefined>;
}) {
  const accentHex = {
    cyan: '#28D7F2',
    teal: '#22D6B2',
    blue: '#438BFF',
    amber: '#FFB547',
    coral: '#FF586B',
  }[accent];
  const accentText = {
    cyan: 'text-cq-cyan',
    teal: 'text-cq-teal',
    blue: 'text-cq-blue',
    amber: 'text-cq-amber',
    coral: 'text-cq-coral',
  }[accent];
  return (
    <div className="cq-card cq-card-hover relative overflow-hidden p-4">
      <div
        className="absolute inset-x-0 top-0 h-[2px] opacity-70"
        style={{ background: `linear-gradient(90deg, ${accentHex}, transparent 85%)` }}
      />
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wider text-cq-muted">{label}</span>
        {icon && <span className={`${accentText} opacity-90`}>{icon}</span>}
      </div>
      <div className="mt-2 text-2xl font-semibold tracking-tight text-cq-text tabular-nums">{value}</div>
      {sublabel && <div className="mt-1 text-xs text-cq-muted">{sublabel}</div>}
      {sparkline && sparkline.length >= 2 && (
        <div className="mt-2">
          <Sparkline values={sparkline} color={accentHex} height={26} />
        </div>
      )}
    </div>
  );
}

export function RiskGauge({
  score,
  color,
  size = 84,
}: {
  score: number;
  color: string;
  size?: number;
}) {
  const clamped = Math.max(0, Math.min(1, score));
  const stroke = 7;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - clamped);

  return (
    <div className="relative flex shrink-0 items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="rgba(145,167,190,0.16)"
          strokeWidth={stroke}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={color}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: 'stroke-dashoffset 450ms ease' }}
        />
      </svg>
      <div className="absolute text-center tabular-nums">
        <div className="text-sm font-bold text-cq-text">{Math.round(clamped * 100)}%</div>
      </div>
    </div>
  );
}

export function TelemetryRingGauge({
  label,
  valueText,
  sublabel,
  ratio,
  color = '#28D7F2',
  icon,
}: {
  label: string;
  valueText: string;
  sublabel?: string;
  ratio: number;
  color?: string;
  icon?: React.ReactNode;
}) {
  const clamped = Math.max(0.04, Math.min(1, Number.isFinite(ratio) ? ratio : 0.04));
  const size = 90;
  const stroke = 6.5;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - clamped);

  return (
    <div className="cq-card cq-card-hover flex flex-col items-center justify-between p-4 text-center">
      <div className="flex w-full items-center justify-between text-[10px] font-semibold uppercase tracking-widest text-cq-muted">
        <span className="truncate">{label}</span>
        {icon && <span style={{ color }}>{icon}</span>}
      </div>
      <div className="relative my-3 inline-flex items-center justify-center" style={{ width: size, height: size }}>
        <svg width={size} height={size} className="-rotate-90">
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="rgba(145,164,184,0.12)"
            strokeWidth={stroke}
          />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={color}
            strokeWidth={stroke}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            style={{
              filter: `drop-shadow(0 0 7px ${color}66)`,
              transition: 'stroke-dashoffset 550ms cubic-bezier(0.22, 1, 0.36, 1)',
            }}
          />
        </svg>
        <div className="absolute px-1 text-center tabular-nums">
          <div className="text-[15px] font-bold tracking-tight leading-tight text-cq-text">{valueText}</div>
        </div>
      </div>
      {sublabel && <div className="text-[11px] font-medium text-cq-muted truncate w-full">{sublabel}</div>}
    </div>
  );
}

export function PageHeader({
  title,
  subtitle,
  actions,
}: {
  title: string;
  subtitle: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-cq-text sm:text-2xl">{title}</h1>
        <p className="mt-1 text-sm text-cq-muted">{subtitle}</p>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}
