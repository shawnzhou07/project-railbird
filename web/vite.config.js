import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The build lands in web/dist, which FastAPI serves. In dev, /api and
// /evidence are proxied to the Python server so the front end never needs to
// know which port it is really talking to.
export default defineConfig({
  plugins: [react()],
  build: { outDir: 'dist', emptyOutDir: true },
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/evidence': 'http://127.0.0.1:8000',
    },
  },
})
