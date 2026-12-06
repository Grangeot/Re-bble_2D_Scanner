// Mūro service worker: keeps the app (this folder's page and its icons) available offline.
const CACHE = 'muro-v3.25';
self.addEventListener('install', e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(['./', 'manifest.webmanifest', 'icon-192.png', 'icon-512.png']).catch(() => {}))); self.skipWaiting(); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
// the page itself: network first (to get updates), the cache when offline; everything else: cache first, then network (libraries from the CDN are kept)
self.addEventListener('fetch', e => {
  const r = e.request; if (r.method !== 'GET') return;
  if (r.mode === 'navigate') { e.respondWith(fetch(r).then(res => { const c = res.clone(); caches.open(CACHE).then(k => k.put('./', c)); return res; }).catch(() => caches.match('./'))); return; }
  e.respondWith(caches.match(r).then(hit => hit || fetch(r).then(res => { if (res.ok && (r.url.startsWith(self.location.origin) || /cdnjs|jsdelivr|unpkg/.test(r.url))) { const c = res.clone(); caches.open(CACHE).then(k => k.put(r, c)); } return res; })));
});
