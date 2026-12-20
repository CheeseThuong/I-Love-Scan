import React from 'react';
import ReactDOM from 'react-dom/client';
import { registerSW } from 'virtual:pwa-register';
import App from './App';
import './index.css';

// Register Offline-First Workbox Service Worker
registerSW({
  immediate: true,
  onOfflineReady() {
    console.info('[PWA] I Love Scan đã sẵn sàng hoạt động 100% Offline.');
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

