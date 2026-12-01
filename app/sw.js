// Service worker: makes Tynys work without internet.
//
// On the first visit every file the app needs is saved in the phone's cache.
// Afterwards:
//   * vendor/ (ONNX Runtime, 15 MB, never changes for a given version):
//     cache first;
//   * everything else (pages, code, models): network first with a short
//     timeout, so a new model is picked up when there is internet, and the
//     cached copy is used when there is none.

const CACHE = "tynys-v1";
const NETWORK_TIMEOUT_MS = 3000;

const FILES = [
  "./",
  "index.html",
  "manifest.webmanifest",
  "css/app.css",
  "icons/icon.svg",
  "icons/icon-192.png",
  "icons/icon-512.png",
  "js/main.js",
  "js/i18n.js",
  "js/models.js",
  "js/recorder.js",
  "js/capture-worklet.js",
  "js/dsp.js",
  "js/screening.js",
  "js/wav.js",
  "js/waveform.js",
  "js/questions.js",
  "js/history.js",
  "vendor/ort/ort.wasm.min.js",
  "vendor/ort/ort-wasm-simd-threaded.mjs",
  "vendor/ort/ort-wasm-simd-threaded.wasm",
  "models/pipeline_config.json",
  "models/fusion_model.json",
  "models/audio_only_model.json",
  "models/cough_detector.onnx",
  "models/tb_cough.onnx",
];
const OPTIONAL = ["samples/sample.wav"];

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    await cache.addAll(FILES);
    await Promise.all(OPTIONAL.map((f) => cache.add(f).catch(() => {})));
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) if (key !== CACHE) await caches.delete(key);
    await self.clients.claim();
  })());
});

async function cacheFirst(request) {
  const cached = await caches.match(request);
  if (cached) return cached;
  const response = await fetch(request);
  if (response.ok) (await caches.open(CACHE)).put(request, response.clone());
  return response;
}

async function networkFirst(request) {
  const cache = await caches.open(CACHE);
  const fromNetwork = fetch(request).then((response) => {
    if (response.ok) cache.put(request, response.clone());
    return response;
  });
  const timeout = new Promise((resolve) => setTimeout(resolve, NETWORK_TIMEOUT_MS, null));
  try {
    const response = await Promise.race([fromNetwork, timeout]);
    if (response) return response;
  } catch {
    /* offline: use the cache below */
  }
  const cached = await cache.match(request, { ignoreSearch: true });
  if (cached) return cached;
  return fromNetwork;                 // nothing cached: wait for the network after all
}

/** HEAD = "does this file exist?" (used for the optional sample recording). */
async function head(request) {
  try {
    const response = await fetch(request);
    if (response.ok) return response;
  } catch {
    /* offline */
  }
  const cached = await caches.match(request.url);
  return new Response(null, { status: cached ? 200 : 404 });
}

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;
  if (event.request.method === "HEAD") event.respondWith(head(event.request));
  else if (event.request.method === "GET") {
    event.respondWith(url.pathname.includes("/vendor/") ? cacheFirst(event.request) : networkFirst(event.request));
  }
});
