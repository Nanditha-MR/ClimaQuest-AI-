import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        cq: {
          bg: '#050B14',
          bg2: '#091525',
          card: '#101F32',
          elevated: '#162A40',
          cyan: '#28D7F2',
          blue: '#438BFF',
          teal: '#22D6B2',
          amber: '#FFB547',
          coral: '#FF586B',
          text: '#F2F7FC',
          muted: '#91A7BE',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Consolas', 'monospace'],
      },
      boxShadow: {
        panel: '0 8px 32px rgba(2, 8, 20, 0.45)',
        'cyan-soft': '0 0 0 1px rgba(40, 215, 242, 0.25), 0 8px 28px rgba(40, 215, 242, 0.08)',
      },
    },
  },
  plugins: [],
};

export default config;
