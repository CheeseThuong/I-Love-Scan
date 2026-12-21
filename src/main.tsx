import React from 'react';
import ReactDOM from 'react-dom/client';
import { registerSW } from 'virtual:pwa-register';
import { markPwaNeedRefresh, markPwaOfflineReady } from './hooks/usePwaStatus';
import App from './App';
import './index.css';

// Register Offline-First Workbox Service Worker and notify reactive UI status badge
const updateSW = registerSW({
  immediate: true,
  onOfflineReady() {
    markPwaOfflineReady();
    console.info('[PWA] I Love Scan đã sẵn sàng hoạt động 100% Offline.');
  },
  onNeedRefresh() {
    markPwaNeedRefresh(updateSW);
  },
  onRegisterError(error) {
    console.warn('[PWA] Service Worker registration skipped:', error);
  },
});

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
