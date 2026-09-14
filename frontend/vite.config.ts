import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  build: { outDir: '../src/magma_gen_gui/static', emptyOutDir: true },
  server: {
    host: '127.0.0.1',
    proxy: { '/api': process.env.MAGMA_VIEWER_API ?? 'http://127.0.0.1:8900' },
  },
});
