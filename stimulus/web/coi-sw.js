// Cross-origin isolation for static hosts that can't set response headers (e.g. GitHub Pages).
//
// The CPU engine uses WebAssembly threads, which need SharedArrayBuffer, which browsers only enable
// when the page is served with COOP/COEP headers. This service worker adds them to same-origin
// responses. Cross-origin requests (the model downloads) are left alone, so they keep streaming
// natively; their host must allow CORS, which Hugging Face and a configured R2 bucket do.
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (new URL(req.url).origin !== self.location.origin) return;
  if (req.cache === "only-if-cached" && req.mode !== "same-origin") return;
  e.respondWith(
    fetch(req).then((res) => {
      if (res.status === 0) return res;
      const h = new Headers(res.headers);
      h.set("Cross-Origin-Opener-Policy", "same-origin");
      h.set("Cross-Origin-Embedder-Policy", "require-corp");
      h.set("Cross-Origin-Resource-Policy", "same-origin");
      return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
    })
  );
});
