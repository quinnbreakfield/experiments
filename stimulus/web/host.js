// Engine host: runs the WebAssembly engine (llama.cpp + emotion steering) in the main Web Worker.
//
// Messages in:   {type:"init", modelUrls, modelBytes, keepUrls, vectorsUrl, metaUrl, nCtx, nThreads}
//                {type:"generate", id, request, steering}   request = {messages, think, temperature, ...}
//                {type:"abort"}
//                {type:"count", id, messages}
// Messages out:  {type:"status", text} | {type:"progress", loaded, total, cached}
//                {type:"ready", info, meta} | {type:"fatal", error}
//                {type:"prefill", id, done, total} | {type:"token", id, th, co}
//                {type:"done", id, reason, stats} | {type:"error", id, error, overflow}
//                {type:"count", id, tokens}
"use strict";

// (engine/emotion.js is already loaded by worker.js)

const CACHE = "emotion-web-models-v1";
let M = null;          // Emscripten module
let api = null;
let abortFlag = false;
let busy = false;
const queue = [];

const post = (m) => self.postMessage(m);
const status = (text) => post({ type: "status", text });

// zero-delay yield so "abort" messages are handled between steps
const chan = new MessageChannel();
let wake = null;
chan.port1.onmessage = () => { const w = wake; wake = null; if (w) w(); };
const yieldNow = () => new Promise((r) => { wake = r; chan.port2.postMessage(0); });

// Downloads the model's files (one, or the parts of a split model) into Cache Storage, streaming
// straight to disk, and returns them as disk-backed Blobs. Cached files of models not in `keep` are
// deleted to free the space.
async function getModelBlobs(urls, keep, totalBytes) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch (e) { /* no Cache API (e.g. private mode) */ }
  if (cache) {
    for (const req of await cache.keys()) if (req.url.endsWith(".gguf") && !keep.includes(req.url)) await cache.delete(req);
  }
  const blobs = new Array(urls.length);
  const todo = [];
  for (let i = 0; i < urls.length; i++) {
    const hit = cache && (await cache.match(urls[i]));
    if (hit) blobs[i] = await hit.blob(); else todo.push(i);
  }
  if (!todo.length) { post({ type: "progress", loaded: 1, total: 1, cached: true }); return blobs; }

  let loaded = 0, last = 0;
  for (let i = 0; i < urls.length; i++) if (blobs[i]) loaded += blobs[i].size;
  const tick = (n) => {
    loaded += n;
    const now = performance.now();
    if (now - last > 150) { last = now; post({ type: "progress", loaded, total: totalBytes, cached: false }); }
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  let cacheFailed = false;
  // One part, resilient: a dropped or stalled connection resumes from the last byte received (HTTP
  // Range) instead of failing the whole load. Data is kept in ~32 MB Blobs, which the browser can
  // page to disk, so several large parts in flight don't fill memory.
  const download = async (url) => {
    const parts = [];
    let pending = [], pendingBytes = 0, got = 0, total = 0;
    const flush = () => { if (pending.length) { parts.push(new Blob(pending)); pending = []; pendingBytes = 0; } };
    for (let attempt = 0; ; attempt++) {
      const ctl = new AbortController();
      let stall = 0;
      const arm = () => { clearTimeout(stall); stall = setTimeout(() => ctl.abort(), 30000); };
      try {
        arm();
        const resp = await fetch(url, { signal: ctl.signal, headers: got ? { Range: `bytes=${got}-` } : {} });
        if (got && resp.status !== 206) {             // the server ignored the range: start this part over
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          tick(-got); parts.length = 0; pending = []; pendingBytes = 0; got = 0;
        }
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        if (!total) total = got + (Number(resp.headers.get("Content-Length")) || 0);
        const reader = resp.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          arm();
          pending.push(value); pendingBytes += value.byteLength; got += value.byteLength;
          tick(value.byteLength);
          if (pendingBytes >= 32 * 1024 * 1024) flush();
        }
        clearTimeout(stall);
        flush();
        if (total && got < total) throw new Error("connection closed early");
        return new Blob(parts, { type: "application/octet-stream" });
      } catch (e) {
        clearTimeout(stall);
        flush();
        if (attempt >= 7) throw new Error(`model download failed (${(e && e.message) || e})`);
        status("Connection interrupted; resuming...");
        await sleep(Math.min(2000 * 2 ** attempt, 20000));
      }
    }
  };
  const fetchOne = async (i) => {
    let blob = await download(urls[i]);
    // store it for next time; if the browser refuses (e.g. disk nearly full), use it from memory now
    if (cache && !cacheFailed) {
      try {
        await cache.put(urls[i], new Response(blob, { headers: { "Content-Length": String(blob.size) } }));
        const hit = await cache.match(urls[i]);
        if (hit) blob = await hit.blob();             // disk-backed copy: frees the in-memory one
      } catch (e) {
        cacheFailed = true;
        status("Could not cache the model (" + e.message + "); it will be downloaded again next time.");
      }
    }
    blobs[i] = blob;
  };
  // several parts at a time: model hosts limit speed per connection, not in total
  const queueIdx = todo.slice();
  await Promise.all(Array.from({ length: 6 }, async () => { while (queueIdx.length) await fetchOne(queueIdx.shift()); }));
  post({ type: "progress", loaded: totalBytes, total: totalBytes, cached: false });
  return blobs;
}

// The WebGPU engine suspends (JSPI) while the GPU works, so its exports return promises.
const GPU = self.EW_ENGINE === "gpu";
function raw(name, ret, args) {
  const types = args.map((a) => (typeof a === "number" ? "number" : "string"));
  return M.ccall(name, ret, types, args, GPU ? { async: true } : undefined);
}
async function call(name, ...args) {
  return JSON.parse(await raw(name, "string", args));
}

async function init(msg) {
  status("Starting engine...");
  // Some browsers (Firefox) offer WebGPU to the page but not to workers: then use the CPU engine instead.
  if (GPU) {
    let adapter = null;
    try { adapter = self.navigator.gpu && await self.navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); } catch (e) {}
    if (!adapter) throw new Error("no-gpu-in-worker");
  }
  M = await createEmotionModule({
    // the engine was loaded from worker.js: emotion.wasm lives in engine/
    locateFile: (p) => new URL("engine/" + p, self.location.href).href,
    print: (t) => console.log(t),
    printErr: (t) => console.warn(t),
  });

  status("Fetching emotion vectors...");
  const [metaResp, vecResp] = await Promise.all([fetch(msg.metaUrl), fetch(msg.vectorsUrl)]);
  if (!metaResp.ok || !vecResp.ok) throw new Error("could not download the emotion vectors");
  const meta = await metaResp.json();
  M.FS.writeFile("/vectors.bin", new Uint8Array(await vecResp.arrayBuffer()));

  status("Downloading model...");
  const blobs = await getModelBlobs(msg.modelUrls, msg.keepUrls || msg.modelUrls, msg.modelBytes);
  const names = msg.modelUrls.map((u) => decodeURIComponent(u.split("/").pop().split("?")[0]));
  M.FS.mkdir("/m");
  M.FS.mount(M.WORKERFS, { blobs: blobs.map((data, i) => ({ name: names[i], data })) }, "/m");

  status("Loading model into memory...");
  await yieldNow();
  const info = await call("ew_load", JSON.stringify(names.map((n) => "/m/" + n)), msg.nCtx, GPU ? 1 : msg.nThreads);
  if (info.error) throw new Error(info.error);
  if (GPU && !info.gpu_devices) throw new Error("no-gpu-in-worker");
  if (info.n_layer !== meta.n_layer || info.n_embd !== meta.n_embd) {
    throw new Error(`vectors are for a different model (${meta.n_layer}x${meta.n_embd}, model is ${info.n_layer}x${info.n_embd})`);
  }
  const vr = await call("ew_load_vectors", "/vectors.bin", JSON.stringify(meta.emotions));
  if (vr.error) throw new Error(vr.error);
  // which device runs it, for the Advanced panel
  info.device = `processor, ${info.n_threads} threads`;
  if (GPU) {
    try {
      const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      const i = ad && ad.info ? ad.info : {};
      const name = [i.vendor, i.architecture, i.description].filter(Boolean).join(" ");
      info.device = name ? name + " graphics" : "graphics card";
    } catch (e) { info.device = "graphics card"; }
  }
  // Some browsers' WebGPU is far slower than their CPU path for this work (Firefox, weak GPUs): time a
  // few tokens so the page can switch engines. The first tokens include shader compilation: skip them.
  if (GPU && msg.benchmark) {
    status("Loading model into memory...");
    await call("ew_set_steering", "{}");
    const st = await call("ew_start", JSON.stringify({ messages: [{ role: "user", content: "Count from one to thirty." }], think: false, temperature: 0, num_predict: 20 }));
    if (!st.error) {
      let n = 0, t0 = 0;
      for (;;) {
        const r = await call("ew_step");
        if (r.error || r.t === "done") break;
        if (r.t === "tok" && ++n === 5) t0 = performance.now();
      }
      if (n > 8) info.bench_tps = (n - 5) / ((performance.now() - t0) / 1000);
    }
    await raw("ew_reset_cache", null, []);
  }
  post({ type: "ready", info, meta });
}

async function generate(msg) {
  const id = msg.id;
  abortFlag = false;
  const st = await call("ew_set_steering", JSON.stringify(msg.steering || {}));
  if (st.error) { post({ type: "error", id, error: st.error }); return; }
  const start = await call("ew_start", JSON.stringify(msg.request));
  if (start.error) { post({ type: "error", id, error: start.error, overflow: !!start.overflow }); return; }
  for (;;) {
    if (abortFlag) { M.ccall("ew_abort", null, [], []); abortFlag = false; }
    const r = await call("ew_step");
    if (r.error) { post({ type: "error", id, error: r.error }); return; }
    if (r.t === "prefill") post({ type: "prefill", id, done: r.done, total: r.total });
    else if (r.t === "tok") post({ type: "token", id, th: r.th, co: r.co });
    else if (r.t === "done") {
      if (r.th || r.co) post({ type: "token", id, th: r.th || "", co: r.co || "" });
      post({ type: "done", id, reason: r.reason, stats: r.stats });
      return;
    }
    await yieldNow();
  }
}

async function pump() {
  if (busy) return;
  busy = true;
  try {
    while (queue.length) {
      const msg = queue.shift();
      try {
        if (msg.type === "init") await init(msg);
        else if (msg.type === "generate") await generate(msg);
        else if (msg.type === "count") {
          post({ type: "count", id: msg.id, tokens: await raw("ew_count_tokens", "number", [JSON.stringify(msg.messages)]) });
        }
      } catch (e) {
        if (msg.type === "init") post({ type: "fatal", error: String(e && e.message || e) });
        else post({ type: "error", id: msg.id, error: String(e && e.message || e) });
      }
    }
  } finally {
    busy = false;
  }
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === "abort") { abortFlag = true; return; }
  queue.push(msg);
  pump();
};
