import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5174,
    proxy: {
      '/health': 'http://127.0.0.1:8788',
      '/v1': 'http://127.0.0.1:8788',
    },
  },
  build: {
    outDir: '../server/assets',
    emptyOutDir: true,
    sourcemap: false,
  },
});
