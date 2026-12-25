/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "#0D1117",
        "bg-2": "#161B22",
        "bg-3": "#1C2230",
        border: "#2D333B",
        muted: "#8B949E",
        text: "#E6EDF3",
        accent: "#3B82F6",
        "accent-2": "#60A5FA",
        good: "#3FB950",
        bad: "#F85149",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
