import type { Config } from 'tailwindcss';

const config: Config = {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        cq: {
          bg: '#030609',
          bg2: '#070D12',
          card: '#0C171B',
          elevated: '#101C20',
          cyan: '#42D6C3',
          blue: '#087E83',
          teal: '#42D6C3',
          amber: '#E6B566',
          coral: '#FF647C',
          text: '#F3FAFA',
          muted: '#91AAA9',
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
