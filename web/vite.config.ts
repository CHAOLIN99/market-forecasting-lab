import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the FastAPI server runs on :8000 (uvicorn api.main:app --port 8000).
// The browser tests point API_PROXY at their own synthetic-price API (web/playwright.config.ts).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': process.env.API_PROXY ?? 'http://127.0.0.1:8000',
    },
  },
})
