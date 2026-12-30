import { format, parseISO } from 'date-fns';

export function formatTimestamp(
  iso: string | null | undefined,
  mode: 'local' | 'utc' = 'local',
  pattern = 'MMM d, HH:mm'
): string {
  if (!iso) return '—';
  try {
    const dt = parseISO(iso);
    if (mode === 'utc') {
      const utcStr = dt.toISOString().replace('T', ' ').slice(0, 16);
      return `${utcStr} UTC`;
    }
    return format(dt, pattern);
  } catch {
    return iso;
  }
}

export function formatShortHour(iso: string | null | undefined): string {
  if (!iso) return '';
  try {
    return format(parseISO(iso), 'MMM d HH:mm');
  } catch {
    return String(iso).slice(5, 16);
  }
}

export function humanizeLabel(value: string | null | undefined): string {
  if (!value) return 'Unknown';
  return value
    .replace(/_/g, ' ')
    .replace(/-/g, ' ')
    .replace(/\b\w/g, (m) => m.toUpperCase());
}

export function riskBadgeClass(level: string | null | undefined): string {
  switch ((level || '').toLowerCase()) {
    case 'high':
    case 'severe':
      return 'bg-cq-coral/15 text-cq-coral border-cq-coral/35';
    case 'elevated':
      return 'bg-orange-500/15 text-orange-400 border-orange-500/35';
    case 'moderate':
      return 'bg-cq-amber/15 text-cq-amber border-cq-amber/35';
    case 'low':
      return 'bg-cq-teal/15 text-cq-teal border-cq-teal/35';
    default:
      return 'bg-slate-500/15 text-cq-muted border-slate-500/30';
  }
}

export function riskBarColor(level: string | null | undefined): string {
  switch ((level || '').toLowerCase()) {
    case 'high':
    case 'severe':
      return '#FF5C6C';
    case 'elevated':
      return '#FB923C';
    case 'moderate':
      return '#FFB547';
    default:
      return '#20D6B0';
  }
}
