import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    outDir: '../qt_app/assets/editor',
    emptyOutDir: true,
    assetsInlineLimit: 4096,
  },
});
