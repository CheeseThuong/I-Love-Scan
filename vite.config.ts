import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import basicSsl from '@vitejs/plugin-basic-ssl';
import { VitePWA } from 'vite-plugin-pwa';

const isolationHeaders = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
};

export default defineConfig({
  plugins: [
    react(),
    basicSsl(),
    VitePWA({
      registerType: 'autoUpdate',
      injectRegister: 'auto',
      includeAssets: [],
      manifest: {
        name: 'I Love Scan — Smart Document Scanner',
        short_name: 'I Love Scan',
        description:
          'Offline-First Smart Web Document Scanner with OpenCV.js, ONNX AI Corner Detection, Vietnamese/English OCR, Searchable PDF & Word export.',
        theme_color: '#0f172a',
        background_color: '#0f172a',
        display: 'standalone',
        orientation: 'any',
        start_url: '/',
        scope: '/',
        icons: [
          {
            src: '/icons/icon-192.png',
            sizes: '192x192',
            type: 'image/png',
            purpose: 'any maskable',
          },
          {
            src: '/icons/icon-512.png',
            sizes: '512x512',
            type: 'image/png',
            purpose: 'any maskable',
          },
        ],
      },
      workbox: {
        maximumFileSizeToCacheInBytes: 35 * 1024 * 1024,
        // Precache App Shell, JS/CSS, Vietnamese TTF font, WASM engines & core corner ONNX models.
        // OCR traineddata packs (tessdata/**) and Pro ONNX OCR models (models/ocr/**) are
        // intentionally excluded here and lazy-cached via CacheFirst Runtime Caching on first use.
        globPatterns: ['**/*.{js,mjs,css,html,ico,png,svg,ttf,woff2,wasm,onnx,json}'],
        globIgnores: ['tessdata/**', 'models/ocr/**'],
        cleanupOutdatedCaches: true,
        clientsClaim: true,
        skipWaiting: true,
        runtimeCaching: [
          {
            urlPattern: /\/tessdata\/.*\.traineddata\.gz$/i,
            handler: 'CacheFirst',
            options: {
              cacheName: 'scanner-ocr-tessdata-v1',
              expiration: {
                maxEntries: 12,
                maxAgeSeconds: 60 * 60 * 24 * 365,
              },
              cacheableResponse: {
                statuses: [0, 200],
              },
            },
          },
          {
            urlPattern: /\/models\/ocr\/.*$/i,
            handler: 'CacheFirst',
            options: {
              cacheName: 'scanner-ocr-onnx-v1',
              expiration: {
                maxEntries: 16,
                maxAgeSeconds: 60 * 60 * 24 * 365,
              },
              cacheableResponse: {
                statuses: [0, 200],
              },
            },
          },
          {
            urlPattern: /^\/(wasm|models|fonts)\/.*/i,
            handler: 'CacheFirst',
            options: {
              cacheName: 'scanner-offline-assets-v1',
              expiration: {
                maxEntries: 64,
                maxAgeSeconds: 60 * 60 * 24 * 365,
              },
              cacheableResponse: {
                statuses: [0, 200],
              },
            },
          },
        ],
      },
      devOptions: {
        enabled: false,
      },
    }),
  ],
  server: {
    host: true,
    port: 5173,
    headers: isolationHeaders,
  },
  preview: {
    host: true,
    port: 4173,
    headers: isolationHeaders,
  },
  resolve: {
    conditions: ['onnxruntime-web-use-extern-wasm'],
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web', '@techstark/opencv-js'],
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes('node_modules')) return undefined;
          if (id.includes('pdfjs-dist')) return 'vendor-pdfjs';
          if (id.includes('@dnd-kit')) return 'vendor-dnd';
          if (id.includes('dexie')) return 'vendor-dexie';
          if (id.includes('lucide-react') || id.includes('sonner')) return 'vendor-ui';
          if (id.includes('react-dom') || id.includes('/react/')) return 'vendor-react';
          return undefined;
        },
      },
    },
  },
});
