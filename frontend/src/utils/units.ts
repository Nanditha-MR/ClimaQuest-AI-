export type TempUnit = 'C' | 'F';
export type WindUnit = 'kmh' | 'ms' | 'mph';
export type PrecipUnit = 'mm' | 'in';

export function convertTemp(c: number | null | undefined, unit: TempUnit): number | null {
  if (c === null || c === undefined || Number.isNaN(c)) return null;
  return unit === 'F' ? Number(((c * 9) / 5 + 32).toFixed(1)) : Number(c.toFixed(1));
}

export function formatTemp(c: number | null | undefined, unit: TempUnit): string {
  const val = convertTemp(c, unit);
  return val === null ? '—' : `${val.toFixed(1)}°${unit}`;
}

export function convertWind(kmh: number | null | undefined, unit: WindUnit): number | null {
  if (kmh === null || kmh === undefined || Number.isNaN(kmh)) return null;
  if (unit === 'ms') return Number((kmh / 3.6).toFixed(1));
  if (unit === 'mph') return Number((kmh / 1.60934).toFixed(1));
  return Number(kmh.toFixed(1));
}

export function windLabel(unit: WindUnit): string {
  if (unit === 'ms') return 'm/s';
  if (unit === 'mph') return 'mph';
  return 'km/h';
}

export function formatWind(kmh: number | null | undefined, unit: WindUnit): string {
  const val = convertWind(kmh, unit);
  return val === null ? '—' : `${val.toFixed(1)} ${windLabel(unit)}`;
}

export function convertPrecip(mm: number | null | undefined, unit: PrecipUnit): number | null {
  if (mm === null || mm === undefined || Number.isNaN(mm)) return null;
  return unit === 'in' ? Number((mm / 25.4).toFixed(2)) : Number(mm.toFixed(2));
}

export function formatPrecip(mm: number | null | undefined, unit: PrecipUnit): string {
  const val = convertPrecip(mm, unit);
  return val === null ? '—' : `${val.toFixed(unit === 'in' ? 2 : 1)} ${unit}`;
}
