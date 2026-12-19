import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));

// In dev the frontend runs on :5173 and the API on :8000; proxy API paths so
// the app can use same-origin relative URLs (same as in production).
const apiProxy = {
  target: 'http://localhost:8000',
  changeOrigin: true,
};

export default defineConfig({
  // Relative asset paths: the build works served from any path/prefix.
  base: './',
  plugins: [react()],
  resolve: {
    alias: { '@': path.resolve(root, 'src') },
  },
  server: {
    port: 5173,
    proxy: {
      '/route': apiProxy,
      '/validate': apiProxy,
      '/models': apiProxy,
      '/registry': apiProxy,
      '/health': apiProxy,
      '/ready': apiProxy,
      '/pipeline': apiProxy,
      '/circuit-breaker': apiProxy,
    },
  },
  build: { outDir: 'dist' },
});
