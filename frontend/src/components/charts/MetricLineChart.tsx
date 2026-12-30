import { useId } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatShortHour } from '../../utils/format';

export interface TimeSeriesPoint {
  time: string;
  value: number | null;
}

export function MetricLineChart({
  title,
  unit,
  color = '#28D7F2',
  data,
  height = 220,
}: {
  title: string;
  unit: string;
  color?: string;
  data: TimeSeriesPoint[];
  height?: number;
}) {
  const gradId = useId().replace(/:/g, '');
  const validValues = data
    .map((d) => d.value)
    .filter((v): v is number => v !== null && v !== undefined && !Number.isNaN(v));
  const latest = validValues.length > 0 ? validValues[validValues.length - 1] : null;
  const minVal = validValues.length > 0 ? Math.min(...validValues) : null;
  const maxVal = validValues.length > 0 ? Math.max(...validValues) : null;

  return (
    <div className="cq-card cq-card-hover p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="h-2 w-2 rounded-full" style={{ backgroundColor: color, boxShadow: `0 0 8px ${color}80` }} />
          <h3 className="text-sm font-semibold text-cq-text">{title}</h3>
        </div>
        <div className="flex items-center gap-3 font-mono text-[11px] text-cq-muted tabular-nums">
          {minVal !== null && maxVal !== null && (
            <span className="hidden sm:inline">
              {minVal.toFixed(1)}–{maxVal.toFixed(1)} {unit}
            </span>
          )}
          {latest !== null && (
            <span className="font-semibold" style={{ color }}>
              {latest.toFixed(1)} {unit}
            </span>
          )}
        </div>
      </div>
      {validValues.length === 0 ? (
        <div
          className="flex items-center justify-center rounded-lg border border-dashed border-slate-700/40 bg-cq-bg2/50 text-xs text-cq-muted"
          style={{ height }}
        >
          No measurements available for this variable in the selected window.
        </div>
      ) : (
        <div style={{ width: '100%', height }}>
          <ResponsiveContainer>
            <AreaChart data={data} margin={{ top: 10, right: 12, left: -14, bottom: 0 }}>
              <defs>
                <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={color} stopOpacity={0.32} />
                  <stop offset="95%" stopColor={color} stopOpacity={0.01} />
                </linearGradient>
              </defs>
              <CartesianGrid stroke="rgba(145,167,190,0.08)" strokeDasharray="3 4" vertical={false} />
              <XAxis
                dataKey="time"
                tickFormatter={formatShortHour}
                tick={{ fill: '#91A7BE', fontSize: 10.5 }}
                minTickGap={34}
                axisLine={{ stroke: 'rgba(145,167,190,0.16)' }}
                tickLine={false}
              />
              <YAxis
                tick={{ fill: '#91A7BE', fontSize: 10.5 }}
                axisLine={false}
                tickLine={false}
                domain={['auto', 'auto']}
              />
              <Tooltip
                cursor={{ stroke: 'rgba(40,215,242,0.35)', strokeWidth: 1 }}
                contentStyle={{
                  backgroundColor: 'rgba(9, 21, 37, 0.96)',
                  border: `1px solid ${color}55`,
                  borderRadius: '0.6rem',
                  fontSize: '12px',
                  color: '#F2F7FC',
                  boxShadow: '0 8px 24px rgba(0,0,0,0.45)',
                }}
                labelFormatter={(l) => formatShortHour(String(l))}
                formatter={(val: unknown) => [
                  val === null || val === undefined ? '—' : `${Number(val).toFixed(2)} ${unit}`,
                  title,
                ]}
              />
              <Area
                type="monotone"
                dataKey="value"
                stroke={color}
                strokeWidth={2}
                fill={`url(#${gradId})`}
                connectNulls={false}
                dot={false}
                activeDot={{ r: 4.5, fill: color, stroke: '#050B14', strokeWidth: 2 }}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
