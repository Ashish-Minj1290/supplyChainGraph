import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The dashboard talks only to the FastAPI backend; /api/* is proxied to it in development.
const API = process.env.SUPPLYGRAPH_API ?? 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { '/api': { target: API, rewrite: (p) => p.replace(/^\/api/, '') } } },
  preview: { port: 4173, proxy: { '/api': { target: API, rewrite: (p) => p.replace(/^\/api/, '') } } },
})
