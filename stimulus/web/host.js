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

// Downloads the model's files (one, or the parts of a split model) into Cache Storage and returns
// them as disk-backed Blobs. Nothing large is ever held in memory: Chrome fails to read big in-memory
// Blobs (~800 MB), so every byte streams straight into the cache. Each part is fetched in 64 MB
// pieces (HTTP Range) stored as separate entries, then a small entry at the part's own URL records
// that it is complete. A dropped or stalled connection only costs the piece it was on, and pieces
// already stored are kept for the next attempt, even after the page is closed.
// Cached files of models not in `keep` are deleted to free the space.
const SEG = 64 * 1024 * 1024;
const segKey = (url, k) => url + (url.includes("?") ? "&" : "?") + "ew-piece=" + k;
const baseUrl = (u) => u.replace(/[?&]ew-piece=\d+$/, "");

async function getModelBlobs(urls, keep, totalBytes, sizes) {
  let cache = null;
  try { cache = await caches.open(CACHE); } catch (e) { /* no Cache API (e.g. private mode) */ }
  if (!cache) throw new Error("this browser won't store the model (private browsing?). Try a normal window");
  for (const req of await cache.keys()) if (!keep.includes(baseUrl(req.url))) await cache.delete(req);

  // a complete part: the whole file at its URL (older pages stored it that way), or a record of its pieces
  const stored = async (url) => {
    const hit = await cache.match(url);
    if (!hit) return null;
    const n = Number(hit.headers.get("X-EW-Pieces"));
    if (!n) return hit.blob();
    const pieces = [];
    for (let k = 0; k < n; k++) {
      const h = await cache.match(segKey(url, k));
      if (!h) { await cache.delete(url); return null; }
      pieces.push(await h.blob());
    }
    return new Blob(pieces, { type: "application/octet-stream" });
  };
  const blobs = new Array(urls.length);
  const todo = [];
  for (let i = 0; i < urls.length; i++) {
    blobs[i] = await stored(urls[i]);
    if (!blobs[i]) todo.push(i);
  }
  if (!todo.length) { post({ type: "progress", loaded: 1, total: 1, cached: true }); return blobs; }

  let loaded = 0, last = 0;
  for (const b of blobs) if (b) loaded += b.size;
  const tick = (n) => {
    loaded += n;
    const now = performance.now();
    if (now - last > 150) { last = now; post({ type: "progress", loaded, total: totalBytes, cached: false }); }
  };
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // Streams one request into the cache under `key`, counting progress; aborts after 30 s without data.
  // Returns the response status and the total size the server reported.
  const fetchInto = async (url, key, range) => {
    const ctl = new AbortController();
    let stall = 0, got = 0;
    const arm = () => { clearTimeout(stall); stall = setTimeout(() => ctl.abort(), 30000); };
    try {
      arm();
      const resp = await fetch(url, { signal: ctl.signal, headers: range ? { Range: range } : {} });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      if (range && resp.status !== 206) { ctl.abort(); return { status: resp.status, size: Number(resp.headers.get("Content-Length")) || 0 }; }
      const cr = /\/(\d+)$/.exec(resp.headers.get("Content-Range") || "");
      const len = Number(resp.headers.get("Content-Length")) || 0;
      const body = resp.body.pipeThrough(new TransformStream({
        transform(chunk, out) { arm(); got += chunk.byteLength; tick(chunk.byteLength); out.enqueue(chunk); },
      }));
      const headers = {};
      if (len) headers["Content-Length"] = String(len);
      if (cr) headers["X-EW-Size"] = cr[1];           // the whole part's size, kept with its first piece
      await cache.put(key, new Response(body, { headers }));
      if (len && got !== len) throw new Error("connection closed early");
      return { status: resp.status, size: cr ? Number(cr[1]) : len, ranged: !!cr, got };
    } catch (e) {
      tick(-got);                                     // that piece starts over
      await cache.delete(key).catch(() => {});
      if (/quota/i.test(e && (e.name + e.message))) e.fatal = true;
      throw e;
    } finally {
      clearTimeout(stall);
    }
  };
  // retries one step: a lost connection is retried with growing pauses (about 2 minutes in all)
  const retry = async (fn) => {
    for (let attempt = 0; ; attempt++) {
      try { return await fn(); } catch (e) {
        if (e.fatal) throw new Error("there isn't enough free space on this device for the model");
        if (attempt >= 7) throw new Error(`model download failed (${(e && e.message) || e})`);
        status("Connection interrupted; resuming...");
        await sleep(Math.min(2000 * 2 ** attempt, 20000));
      }
    }
  };

  const fetchOne = async (i) => {
    const url = urls[i];
    // the first piece also tells the part's size, and whether the server can send pieces at all
    // (a first piece kept from an interrupted visit is used as it is)
    const kept = await cache.match(segKey(url, 0));
    let first;
    const knownSize = (sizes && sizes[i]) || (kept && Number(kept.headers.get("X-EW-Size")));
    if (kept && knownSize) {
      first = { status: 206, size: knownSize };
      tick((await kept.blob()).size);
    } else first = await retry(() => fetchInto(url, segKey(url, 0), `bytes=0-${SEG - 1}`));
    // the size from the manifest: another domain's Content-Range header is hidden from the page unless
    // its CORS policy exposes it
    if (sizes && sizes[i]) first.size = sizes[i];
    else if (first.status === 206 && !first.ranged) {
      const h = await fetch(url, { method: "HEAD" });
      first.size = Number(h.headers.get("Content-Length")) || first.size;
    }
    if (first.status !== 206) {
      // no range support (e.g. a plain local server): the whole part in one request
      await retry(() => fetchInto(url, url));
      blobs[i] = await (await cache.match(url)).blob();
      return;
    }
    const n = Math.ceil(first.size / SEG);
    for (let k = 1; k < n; k++) {
      const have = await cache.match(segKey(url, k));
      if (have) { tick((await have.blob()).size); continue; }
      await retry(() => fetchInto(url, segKey(url, k), `bytes=${k * SEG}-${Math.min(first.size, (k + 1) * SEG) - 1}`));
    }
    await cache.put(url, new Response("", { headers: { "X-EW-Pieces": String(n), "X-EW-Size": String(first.size) } }));
    blobs[i] = await stored(url);
    if (!blobs[i] || blobs[i].size !== first.size) throw new Error("model download failed (incomplete file)");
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
  const blobs = await getModelBlobs(msg.modelUrls, msg.keepUrls || msg.modelUrls, msg.modelBytes, msg.modelSizes);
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
