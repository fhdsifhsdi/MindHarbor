/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        sand: {
          50: '#FBF9F5',
          100: '#F4F0E8',
          200: '#E8E3DA',
          300: '#D6CEC0',
        },
        sage: {
          50: '#F1F6F3',
          100: '#DFECE5',
          200: '#C2DBCE',
          500: '#4E7D6A',
          600: '#3E6656',
          700: '#2E4D41',
        },
        clay: {
          50: '#FBF3EE',
          100: '#F4E0D4',
          500: '#C87A52',
          600: '#AA613D',
        },
        ink: {
          900: '#1F2A26',
          700: '#40504A',
          500: '#6B7A74',
          400: '#8FA099',
        },
      },
      fontFamily: {
        sans: ['Inter', '"PingFang SC"', '"Microsoft YaHei"', '"Noto Sans SC"', 'system-ui', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
