import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In development the FastAPI server runs on :8000 (uvicorn api.main:app --port 8000).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
})
