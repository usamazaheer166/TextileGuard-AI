/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#040814',
          900: '#070D1D',
          850: '#0B1328',
          800: '#0F1A33',
          750: '#142240',
          700: '#1B2C52',
        },
        charcoal: {
          950: '#090D16',
          900: '#0E1525',
          850: '#131C30',
          800: '#18233A',
          700: '#22314F',
        },
        cyan: {
          300: '#67E8F9',
          400: '#22D3EE',
          500: '#06B6D4',
          600: '#0891B2',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      boxShadow: {
        glow: '0 0 24px -4px rgba(6, 182, 212, 0.25)',
        panel: '0 12px 32px -12px rgba(0, 0, 0, 0.55)',
      },
    },
  },
  plugins: [],
};
