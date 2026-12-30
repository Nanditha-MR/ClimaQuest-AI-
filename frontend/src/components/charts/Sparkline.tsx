import { useId } from 'react';
import { Area, AreaChart, ResponsiveContainer } from 'recharts';

export function Sparkline({
  values,
  color = '#28D7F2',
  height = 28,
}: {
  values: Array<number | null | undefined>;
  color?: string;
  height?: number;
}) {
  const gradId = useId().replace(/:/g, '');
  const clean = values
    .filter((v): v is number => v !== null && v !== undefined && !Number.isNaN(v))
    .map((v, i) => ({ i, v }));

  if (clean.length < 2) return null;

  return (
    <div style={{ width: '100%', height }} aria-hidden="true">
      <ResponsiveContainer>
        <AreaChart data={clean} margin={{ top: 2, right: 0, left: 0, bottom: 2 }}>
          <defs>
            <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={color} stopOpacity={0.35} />
              <stop offset="100%" stopColor={color} stopOpacity={0} />
            </linearGradient>
          </defs>
          <Area
            type="monotone"
            dataKey="v"
            stroke={color}
            strokeWidth={1.6}
            fill={`url(#${gradId})`}
            dot={false}
            isAnimationActive={false}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
