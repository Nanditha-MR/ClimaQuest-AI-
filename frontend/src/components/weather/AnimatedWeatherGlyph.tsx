import { motion } from 'framer-motion';
import { Cloud, CloudRain, Sun, Wind } from 'lucide-react';

export function AnimatedWeatherGlyph({
  precipitationMm = 0,
  cloudCoverPct = 0,
  windSpeedKmh = 0,
  size = 'lg',
}: {
  precipitationMm?: number | null;
  cloudCoverPct?: number | null;
  windSpeedKmh?: number | null;
  size?: 'md' | 'lg';
}) {
  const rain = (precipitationMm ?? 0) > 0.2;
  const windy = (windSpeedKmh ?? 0) >= 35;
  const cloudy = (cloudCoverPct ?? 0) >= 55;
  const dim = size === 'lg' ? 'h-16 w-16' : 'h-12 w-12';
  const iconDim = size === 'lg' ? 'h-9 w-9' : 'h-6 w-6';

  return (
    <motion.div
      animate={{ y: [0, -3, 0] }}
      transition={{ duration: 4.2, repeat: Infinity, ease: 'easeInOut' }}
      className={`relative flex ${dim} shrink-0 items-center justify-center rounded-2xl border border-cq-cyan/30 bg-cq-elevated/70 shadow-cyan-soft backdrop-blur`}
      aria-hidden="true"
    >
      {rain ? (
        <CloudRain className={`${iconDim} text-cq-cyan`} />
      ) : windy ? (
        <Wind className={`${iconDim} text-cq-teal`} />
      ) : cloudy ? (
        <Cloud className={`${iconDim} text-cq-blue`} />
      ) : (
        <Sun className={`${iconDim} text-cq-amber`} />
      )}
    </motion.div>
  );
}
