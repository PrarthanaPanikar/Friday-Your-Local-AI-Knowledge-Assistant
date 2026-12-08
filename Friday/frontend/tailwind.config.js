/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Friday brand colours â€” dark slate base
        surface: {
          DEFAULT: '#0f1117',
          raised: '#161b22',
          card:   '#1c2128',
          border: '#30363d',
        },
        accent: {
          DEFAULT: '#58a6ff',
          hover:   '#79b8ff',
        },
        muted: '#8b949e',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
}
