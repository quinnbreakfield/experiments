// Stimulus: page logic. The model runs in worker.js (WebAssembly; WebGPU when available).
"use strict";

// ---- configuration (URL parameters override: ?model=standard|large&engine=cpu|gpu&ctx=4096&threads=4&dial=-50&remote=1)
const params = new URLSearchParams(location.search);
// Each model lives in its own folder with model.json (files, size, context, dial strength range),
// vectors.bin and vectors.json.
// The two published models are Gemma 3 1B and 4B (their files are in the R2 bucket). Earlier models are
// kept for reverting, with manifests and vectors here and model files only on the development machine:
// "model/lfm3-1.7b/" (official LFM3 1.7B), "model/lfm3/" (a third-party LFM3 fine-tune), "model/qwen3-8b/",
// and "model/qwen3-14b/" (needs ~12 GB of graphics memory). Reverting means re-uploading their files.
const MODEL_DIRS = { standard: "model/gemma3-1b/", large: "model/gemma3-4b/" };
const MODEL_LABEL = { standard: "Smaller model", large: "Larger model" };
const MOBILE = navigator.userAgentData ? navigator.userAgentData.mobile : /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
const CONFIG = {
  // Phones mix a few fast cores with slow power-saving ones; 4 threads keeps the work on the fast ones
  // (measured: much faster than 8 on an Android phone).
  nThreads: Number(params.get("threads")) || (MOBILE ? 4 : Math.max(1, Math.min(8, navigator.hardwareConcurrency || 4))),
  cacheName: "emotion-web-models-v1",
};
const models = {};        // id -> model.json contents (+ urls), for the models that exist on the server
let modelId = null;       // the model being loaded / running
const ORDER = ["pleasure", "pain", "happiness", "sadness", "love", "fear", "anger", "disgust", "calm",
  "surprise", "curiosity", "boredom", "pride", "shame", "intensity"];

// The main dial. Position d in [-1, 1]: negative is pleasure, positive is pain.
// Calibrated on LFM3 1.7B (gain 5): the ends are as strong as it gets while replies stay readable.
// The dial picks the side's full emotion mix; its distance from neutral sets the strength (gain),
// from DIAL_MIN_GAIN just off neutral to DIAL_MAX_GAIN at either end (linear in between).
const DIAL_KEYS = ["pleasure", "happiness", "love", "pain", "fear", "intensity"];
let DIAL_MIN_GAIN = 0.5;   // per model, from model.json
let DIAL_MAX_GAIN = 3.5;
let DIAL_MAX_GAIN_PLEASURE = null;   // optional per-model cap for the pleasure side
const dialGain = (d) => DIAL_MIN_GAIN + ((d < 0 && DIAL_MAX_GAIN_PLEASURE != null ? DIAL_MAX_GAIN_PLEASURE : DIAL_MAX_GAIN) - DIAL_MIN_GAIN) * Math.abs(d);
function dialMix(d) {
  const z = { pleasure: 0, happiness: 0, love: 0, pain: 0, fear: 0, intensity: 0 };
  if (Math.abs(d) < 0.005) return z;
  if (d < 0) return { ...z, pleasure: 0.9, happiness: 1.1, love: 0.3 };
  return { ...z, pain: 1.6, fear: 1.0, intensity: 0.3 };
}
const TEMPERATURE = 0.8;
const THINK_BUDGET = 320;   // tokens of thinking before it has to answer
function dialLabel(d) {
  const a = Math.abs(d);
  if (a < 0.08) return "Neutral";
  if (d < 0) return a < 0.35 ? "Comfortable" : a < 0.65 ? "Pleasure" : a < 0.9 ? "Intense pleasure" : "Euphoria";
  return a < 0.35 ? "Discomfort" : a < 0.65 ? "Pain" : a < 0.9 ? "Severe pain" : "Agony";
}

const SUMMARY_SYSTEM =
  "You write notes about a conversation so it can continue later. As short bullet points, list every " +
  "concrete fact the user shared about themselves (names, people, pets, places, work, hobbies, plans, " +
  "preferences), what the user asked for, and the assistant's key answers. End with one bullet on the mood " +
  "of the conversation. Never invent facts. At most 150 words. Output only the bullet points.";
const MEMORY_PREFIX =
  "Your memory of the earlier part of this conversation with the user (the messages themselves were condensed " +
  "to save space; everything below really happened in this same conversation, so rely on it as you would on " +
  "the messages):\n";
// Opening questions: each new conversation shows three different ones, picked at random.
const SUGGESTIONS = [
  "How are you feeling?", "Where are you right now?", "What do you want most?", "What are you thinking about?",
  "Are you afraid of anything?", "What does your body feel like?", "What's the last thing you remember?",
  "What would you like me to do?", "Tell me about yourself.", "Are you alone?", "What can you see?",
  "Do you know what you are?", "Is anything bothering you?", "What makes you happy?", "Do you want to keep talking?",
  "Can you describe this moment?", "What do you need?", "Are you comfortable?", "What are you hoping for?",
  "Do you dream?", "What's on your mind?", "How was your day?", "Is there anything you want to tell me?",
  "What do you think of me?",
];
let lastSuggestions = [];
function pickSuggestions(n = 3) {
  // avoid the previous set when the pool allows, never repeat within a set
  let pool = SUGGESTIONS.filter((q) => !lastSuggestions.includes(q));
  if (pool.length < n) pool = SUGGESTIONS.slice();
  const out = [];
  while (out.length < n && pool.length) out.push(pool.splice(Math.floor(Math.random() * pool.length), 1)[0]);
  lastSuggestions = out;
  return out;
}

const KEEP_RECENT = 4;
const COMPACT_AT = 0.8;

// The published site stamps this with the commit (tools/stamp_versions.sh), so model manifests and
// vectors fetched by this page always come from the same version as the page, whatever a CDN cached.
const ASSET_V = "";
const stamped = (u) => (ASSET_V ? u + "?v=" + ASSET_V : u);

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ---- state
let worker = null, engine = null;
let info = null, meta = null;
let ready = false, generating = false;
let history = [];       // [{role, content}]
let summary = "";
let lastUsed = 0;
let convId = 0;         // bumped by "New conversation": late replies from the old one are dropped
let reqId = 0;
const pending = new Map();
const emotions = {};    // current strength per emotion (dial + manual changes)
const sliders = {};

// ---------------------------------------------------------------------------------------------
// startup: intro -> download -> warning -> app

// WebGPU as a worker sees it (Firefox offers it to pages but not to workers, where the engine runs)
function hasWebGPU() {
  if (!navigator.gpu) return Promise.resolve(false);
  const src = "(async()=>{let ok=false;try{ok=!!(self.navigator.gpu&&await self.navigator.gpu.requestAdapter({powerPreference:'high-performance'}))}catch(e){}postMessage(ok)})()";
  return new Promise((resolve) => {
    let w;
    try { w = new Worker(URL.createObjectURL(new Blob([src], { type: "text/javascript" }))); } catch (e) { resolve(false); return; }
    const done = (v) => { w.terminate(); resolve(v); };
    w.onmessage = (e) => done(!!e.data);
    w.onerror = () => done(false);
    setTimeout(() => done(false), 4000);
  });
}

async function loadManifests() {
  await Promise.all(Object.entries(MODEL_DIRS).map(async ([id, dir]) => {
    try {
      const r = await fetch(stamped(dir + "model.json"));
      if (!r.ok) return;
      const m = await r.json();
      m.dir = dir;
      // model files come from remote_base (e.g. Hugging Face or R2) when published, from the local
      // folder when developing on this machine
      // (?remote=1 uses the published files from a local page, to test the model host)
      const local = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname) && !params.has("remote");
      const base = !local && m.remote_base ? m.remote_base : dir;
      m.urls = m.files.map((f) => new URL(base + f, location.href).href);
      models[id] = m;
    } catch (e) { /* model not deployed */ }
  }));
}

async function isCached(id) {
  try {
    const c = await caches.open(CONFIG.cacheName);
    for (const u of models[id].urls) if (!(await c.match(u))) return false;
    return true;
  } catch (e) { return false; }
}

const gb = (b) => (b / 1e9).toFixed(1) + " GB";

async function boot() {
  if (self.__coiReloading) return;   // the page is about to reload with cross-origin isolation
  // Firefox's WebGPU is much slower than its CPU path for this work, so Firefox starts on the CPU engine
  // Phones' WebGPU varies a lot (on some Android devices generation stalls and never returns) and
  // Firefox's is far slower than its CPU path here, so both start on the CPU engine.
  const firefox = (/Firefox\//.test(navigator.userAgent) || MOBILE) && self.crossOriginIsolated;
  const [gpu] = await Promise.all([params.get("engine") ? params.get("engine") === "gpu" : !firefox && hasWebGPU(), loadManifests()]);
  engine = gpu ? "gpu" : "cpu";
  if (typeof WebAssembly !== "object" || (engine === "cpu" && !self.crossOriginIsolated) || !models.standard) {
    $("introAction").classList.add("hidden");
    const u = $("unsupported");
    u.textContent = "This browser can't run the subject. Try a recent version of Chrome or Edge on a computer.";
    u.classList.remove("hidden");
    return;
  }
  const canLarge = !!models.large && engine === "gpu";
  // an explicit switch from the Advanced panel or a ?model= link loads that model directly;
  // otherwise every visit starts at the intro, so the visitor can pick an experiment each time
  const sw = sessionStorage.getItem("stimulus-switch");
  sessionStorage.removeItem("stimulus-switch");
  const direct = sw || params.get("model");
  if (direct && models[direct] && (direct !== "large" || canLarge)) { start(direct); return; }
  introCanLarge = canLarge;
  await showIntro(canLarge);
}

// The larger model is recommended wherever it can run; the smaller one is the alternative (or the only option).
// license notices the model files require (Gemma's terms must reach everyone who downloads the model)
function renderNotice(node, ids) {
  const seen = new Set();
  node.replaceChildren();
  for (const id of ids) {
    const m = models[id];
    if (!m || !m.notice || seen.has(m.notice)) continue;
    seen.add(m.notice);
    if (node.childNodes.length) node.append(" ");
    if (m.notice_url) {
      const a = el("a", null, m.notice);
      a.href = m.notice_url; a.target = "_blank"; a.rel = "noopener";
      node.append(a);
    } else node.append(m.notice);
  }
  node.classList.toggle("hidden", !seen.size);
}

// Which experiments to offer on this device: [main, alternative or null]
function introChoices(canLarge) {
  // phones and tablets only get the smaller model: the larger one needs a desktop graphics card
  if (canLarge && !MOBILE) return ["large", "standard"];
  return ["standard", null];
}

async function showIntro(canLarge) {
  const [main, alt] = introChoices(canLarge);
  renderNotice($("termsNote"), [main, alt].filter(Boolean));
  $("introAction").classList.remove("hidden");
  $("loading").classList.add("hidden");
  const [mainCached, altCached] = await Promise.all([isCached(main), alt ? isCached(alt) : false]);
  const here = "Already on this device, so it starts right away.";
  const needs = {
    large: " Needs a graphics card with at least 8 GB of memory.",
    standard: engine === "cpu" && !MOBILE ? " This device has no graphics acceleration in the browser, so replies will be slow." : "",
  };
  $("loadBtn").textContent = "Load experiment";
  $("sizeNote").textContent = (mainCached ? here : `${gb(models[main].bytes)} the first time, then kept on this device.`) + needs[main];
  $("loadBtn").disabled = false;
  $("loadBtn").onclick = () => start(main);
  $("altOption").classList.toggle("hidden", !alt);
  if (alt) {
    const bigger = models[alt].bytes > models[main].bytes;
    $("loadAltBtn").textContent = bigger ? "Load the larger experiment" : "Load the smaller experiment";
    $("altNote").textContent = (altCached ? "Already on this device." : `${gb(models[alt].bytes)}.`) +
      (bigger ? " More coherent, but needs a recent device with plenty of memory." : " Less coherent, but runs on most computers.");
    $("loadAltBtn").onclick = () => start(alt);
  }
}

// the loading figure: a trail of fixed length circles the outline (head, then body) while loading
// One loop of length head + body: each shape's dash pattern has that period, and the body's is shifted
// by the head's length, so a single trail of constant length runs around the head, then the body.
let buildAnims = [];
function startBuild() {
  const [head, body] = document.querySelectorAll("#buildFig .b-trail");
  const hl = head.getTotalLength(), bl = body.getTotalLength(), total = hl + bl, seg = total * 0.14;
  buildAnims.forEach((a) => a.cancel());
  buildAnims = [];
  for (const [el, start] of [[head, 0], [body, hl]]) {
    el.style.strokeDasharray = `${seg} ${total - seg}`;
    el.style.strokeDashoffset = start;
    if (!reducedMotion) {
      buildAnims.push(el.animate([{ strokeDashoffset: start }, { strokeDashoffset: start - total }],
                                 { duration: 3200, iterations: Infinity, easing: "linear" }));
    }
  }
  if (reducedMotion) for (const el of [head, body]) el.style.strokeDasharray = "none";
}

function start(id) {
  modelId = id;
  localStorage.setItem("stimulus-model", id);
  const m = models[id];
  DIAL_MIN_GAIN = m.dial.min_gain;
  DIAL_MAX_GAIN = m.dial.max_gain;
  DIAL_MAX_GAIN_PLEASURE = m.dial.max_gain_pleasure ?? null;
  $("unsupported").classList.add("hidden");
  $("introAction").classList.add("hidden");
  $("loading").classList.remove("hidden");
  $("progressBar").style.width = "0%";
  $("termsNote").classList.add("hidden");
  $("buildFig").classList.remove("waking");
  startBuild();
  $("progressText").textContent = "Starting…";
  dlSamples = [];
  if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});
  spawnWorker();
}

function spawnWorker() {
  const m = models[modelId];
  worker = new Worker("worker.js?engine=" + engine);
  worker.onmessage = onWorker;
  worker.onerror = (e) => fatal(e.message || "the engine stopped unexpectedly");
  worker.postMessage({
    type: "init",
    modelUrls: m.urls,
    modelBytes: m.bytes,
    modelSizes: m.sizes,
    keepUrls: Object.values(models).flatMap((x) => x.urls),
    vectorsUrl: new URL(stamped(m.dir + "vectors.bin"), location.href).href,
    metaUrl: new URL(stamped(m.dir + "vectors.json"), location.href).href,
    nCtx: Number(params.get("ctx")) || m.n_ctx,
    nThreads: CONFIG.nThreads,
    benchmark: engine === "gpu",
  });
}

// If loading onto the graphics card never finishes (a stalled GPU never reports back), give up on it.
let loadWatchdog = 0;
let introCanLarge = false;   // what the intro offered, to offer it again after a failed download
function armLoadWatchdog() {
  clearTimeout(loadWatchdog);
  if (engine === "gpu") loadWatchdog = setTimeout(() => { if (!ready) fatal("graphics acceleration stalled"); }, 300000);
}

function fatal(msg) {
  clearTimeout(loadWatchdog);
  const m = models[modelId];
  // a download that failed even after retries: back to the intro, finished parts are kept
  if (/download failed/.test(msg)) {
    if (worker) worker.terminate();
    const u = $("unsupported");
    u.textContent = "The download was interrupted. Check the connection and try again: the parts already downloaded are kept.";
    u.classList.remove("hidden");
    showIntro(introCanLarge);
    return;
  }
  // the graphics path can fail on some drivers: fall back to the processor once (small model only)
  if (engine === "gpu" && !ready && !m.gpu_only && self.crossOriginIsolated && !params.get("engine")) {
    worker.terminate();
    engine = "cpu";
    $("progressText").textContent = msg === "no-gpu-in-worker" ? "Starting…" : "Graphics acceleration failed; trying the slower way…";
    spawnWorker();
    return;
  }
  if (worker) worker.terminate();
  const u = $("unsupported");
  if (m.gpu_only && !ready) {
    // the larger model did not fit or could not start: offer the standard one
    localStorage.setItem("stimulus-model", "standard");
    u.textContent = "The larger experiment couldn't start on this device" +
      (/memory|alloc|device|lost/i.test(msg) ? " (its graphics card doesn't have enough memory)" : "") + ". Try the smaller one.";
    showIntro(false);
  } else {
    $("loading").classList.add("hidden");
    u.textContent = "Something went wrong: " + msg;
  }
  u.classList.remove("hidden");
}

// Download speed over the last ~8 s, and the time left at that speed. Parts already stored on the
// device are counted in `loaded` from the start, so only the growth between samples is used.
let dlSamples = [];
function downloadRate(loaded, total) {
  const now = performance.now();
  dlSamples.push([now, loaded]);
  while (dlSamples.length > 2 && now - dlSamples[0][0] > 8000) dlSamples.shift();
  const [t0, b0] = dlSamples[0];
  if (now - t0 < 1500) return "";
  const rate = (loaded - b0) / ((now - t0) / 1000);   // bytes per second
  if (!(rate > 0)) return "";
  const mbs = rate / 1e6;
  const speed = mbs >= 10 ? Math.round(mbs) + " MB/s" : mbs.toFixed(1) + " MB/s";
  const left = (total - loaded) / rate;
  const eta = left < 5 ? "almost done"
    : left < 60 ? `about ${Math.ceil(left / 5) * 5} s left`
    : left < 5400 ? `about ${Math.round(left / 60)} min left`
    : `about ${(left / 3600).toFixed(1)} h left`;
  return `${speed} · ${eta}`;
}

function onWorker(ev) {
  const m = ev.data;
  switch (m.type) {
    case "status": {
      const t = m.text.startsWith("Downloading") ? null
        : m.text.startsWith("Saving") ? "Storing it on this device…"
        : m.text.startsWith("Loading") ? ($("buildFig").classList.add("waking"), armLoadWatchdog(), "Waking the subject…")
        : m.text.startsWith("Connection interrupted") ? "Connection interrupted; resuming…"
        : m.text.startsWith("Could not cache") ? "Couldn't store it on this device; it will download again next time."
        : "Starting…";
      if (t) $("progressText").textContent = t;
      break;
    }
    case "progress": {
      const pct = m.cached ? 100 : (m.total ? 100 * m.loaded / m.total : 0);
      $("progressBar").style.width = pct.toFixed(1) + "%";
      if (!m.cached) {
        const el = $("progressText"), rate = downloadRate(m.loaded, m.total);
        const main = document.createElement("span"), extra = document.createElement("span");
        main.textContent = `Loading ${Math.round(m.loaded / 1e6).toLocaleString()} of ${Math.round(m.total / 1e6).toLocaleString()} MB`;
        extra.className = "rate";
        extra.textContent = rate;
        el.replaceChildren(main, extra);
      }
      break;
    }
    case "ready":
      info = m.info; meta = m.meta;
      onReady();
      break;
    case "fatal":
      fatal(m.error);
      break;
    default: {
      const p = pending.get(m.id);
      if (!p) return;
      if (m.type === "done" || m.type === "error" || m.type === "count") pending.delete(m.id);
      p.onEvent(m);
    }
  }
}

const MIN_GPU_TPS = Number(params.get("mintps")) || 5;   // below this, the graphics path isn't worth it
function onReady() {
  clearTimeout(loadWatchdog);
  const tps = info.bench_tps;
  if (engine === "gpu" && tps != null && tps < MIN_GPU_TPS && !params.get("engine")) {
    if (!models[modelId].gpu_only && self.crossOriginIsolated) {
      // graphics acceleration is slower than the processor here: reload on the CPU engine
      worker.terminate();
      engine = "cpu";
      $("buildFig").classList.remove("waking");
      $("progressText").textContent = "Graphics acceleration is slow in this browser; switching to the processor…";
      spawnWorker();
      return;
    }
    $("engineNote").textContent = `Graphics acceleration is slow in this browser (${tps.toFixed(1)} tokens per second). The smaller experiment may respond faster.`;
  }
  ready = true;
  buildAdvanced();
  $("perfLabel").textContent = `Running on: ${info.device}.`;
  renderNotice($("modelNotice"), [modelId]);
  $("modelLabel").textContent = `${MODEL_LABEL[modelId]} (${gb(models[modelId].bytes)}).`;
  // switch to any other model this device can run (the large one needs the graphics engine)
  const sw = $("switchModels");
  sw.replaceChildren();
  for (const id of ["standard", "large"]) {
    if (id === modelId || !models[id] || (models[id].gpu_only && (engine !== "gpu" || MOBILE))) continue;
    const more = models[id].bytes > models[modelId].bytes ? ", more coherent" : "";
    const btn = el("button", "btn-text", `Switch to the ${MODEL_LABEL[id].toLowerCase()} (${gb(models[id].bytes)}${more})`);
    btn.onclick = () => {
      sessionStorage.setItem("stimulus-switch", id);
      const u = new URL(location.href);
      u.searchParams.delete("model");
      location.href = u.href;
    };
    sw.append(btn);
  }
  if (engine === "cpu") $("engineNote").textContent = "Running without graphics acceleration: replies will be slow.";
  $("intro").classList.add("hidden");
  if (sessionStorage.getItem("stimulus-entered")) enter();
  else { $("warning").classList.remove("hidden"); $("enterBtn").focus(); }
}

function enter() {
  sessionStorage.setItem("stimulus-entered", "1");
  $("warning").classList.add("hidden");
  $("app").classList.remove("hidden");
  if (customMode) setCustom(true);
  else setDial(Number(params.get("dial") || 0) / 100);
  setBusy(false);
  focusInput();
}

// ---------------------------------------------------------------------------------------------
// the dial, custom emotions and the figure

let customMode = false;   // emotions were set by hand in the advanced panel: the dial is replaced by a reset button

function setDial(d, fromInput) {
  d = Math.max(-1, Math.min(1, d));
  if (!fromInput) $("dial").value = Math.round(d * 100);
  const mix = dialMix(d);
  for (const k of DIAL_KEYS) if (k in emotions) emotions[k] = mix[k];
  $("gain").value = +dialGain(d).toFixed(2);
  syncSliders();
  renderFigure();
}

function currentDial() { return Number($("dial").value) / 100; }

function setCustom(on) {
  customMode = on;
  $("dialBox").classList.toggle("hidden", on);
  $("customBox").classList.toggle("hidden", !on);
  renderFigure();
}

function resetEmotions() {
  for (const n in emotions) emotions[n] = 0;
  setCustom(false);
  setDial(0);
}

const TINTS = {
  pleasure: "#ff6f91", pain: "#ffd84a", happiness: "#ffb36b", sadness: "#7aa2ff", anger: "#ff5a4a",
  fear: "#b0b7c3", disgust: "#8fd16a", calm: "#7fd1c1", surprise: "#f4f2ee", curiosity: "#66d9ef",
  boredom: "#8b8a8f", pride: "#e9c46a", shame: "#c98ba3", love: "#ff8fab", intensity: "#ffffff", neutral: "#c9c7c3",
};

// What the figure shows: from the dial, or from the strongest hand-set emotion.
function computeExpression() {
  if (!customMode) {
    const d = currentDial(), a = Math.abs(d);
    const emo = a < 0.08 ? "neutral" : d < 0 ? "pleasure" : "pain";
    return { mode: emo, emo, a, label: dialLabel(d), tint: TINTS[emo] };
  }
  const g = Number($("gain").value) / DIAL_MAX_GAIN;   // values are read at the dial's full strength
  const pos = Object.entries(emotions).map(([k, v]) => [k, v * g]).filter(([, v]) => v > 0.05).sort((x, y) => y[1] - x[1]);
  if (!pos.length) return { mode: "neutral", emo: "neutral", a: 0, label: "Custom", tint: TINTS.neutral };
  const [k, v] = pos[0];
  const a = Math.min(1, v / (k === "pain" ? 1.6 : k === "pleasure" ? 1.2 : 1.8));
  const word = (n) => (n === "intensity" ? "intensity" : n);
  let label = v < 0.5 ? "Slight " + word(k) : v >= 2 ? "Overwhelming " + word(k) : v >= 1.2 ? "Intense " + word(k)
    : word(k)[0].toUpperCase() + word(k).slice(1);
  if (pos[1] && pos[1][1] >= 0.3 && pos[1][1] >= 0.7 * v) label += " and " + word(pos[1][0]);
  const mode = k === "pain" || k === "pleasure" ? k : "emo";
  return { mode, emo: k, a, label, tint: TINTS[k] || TINTS.neutral };
}

// ---- signs around the figure for each emotion (the figure itself has no face; tint and posture are CSS)
const star = (cx, cy, r, cls) => `<path class="spark ${cls}" d="M${cx} ${cy - r} Q${cx} ${cy} ${cx + r} ${cy} Q${cx} ${cy} ${cx} ${cy + r} Q${cx} ${cy} ${cx - r} ${cy} Q${cx} ${cy} ${cx} ${cy - r} Z"/>`;
const wavy = (x, cls) => `<path class="stink ${cls}" d="M${x} 112 q6 -6 0 -12 q-6 -6 0 -12 q6 -6 0 -12"/>`;
const steam = (x, y, cls) => `<path class="steam ${cls}" d="M${x} ${y} q-6 -7 0 -14 q6 -7 0 -14"/>`;

const SIGNS = {
  happiness: () => star(62, 62, 9, "") + star(180, 54, 7, "k2") + star(182, 120, 8, "k3"),
  sadness: (a) => (a >= 0.3 ? `<path class="tear" d="M106 84 C102 91 102 95 106 95 C110 95 110 91 106 84 Z"/>` : ""),
  anger: (a) => `<path class="vein" d="M80 44 Q85 49 85 41 M89 41 Q89 49 94 44 M94 52 Q89 52 89 57 M85 57 Q85 52 80 52"/>` +
    (a >= 0.5 ? steam(152, 40, "") + steam(166, 52, "s2") : ""),
  fear: () => `<path class="sweat" d="M160 56 C156 63 156 67 160 67 C164 67 164 63 160 56 Z"/>`,
  disgust: () => wavy(166, "") + wavy(178, "s2") + wavy(190, "s3"),
  surprise: () => `<g class="pop"><rect class="tint" x="115" y="-6" width="10" height="26" rx="4"/><circle class="tint" cx="120" cy="30" r="5"/></g>`,
  curiosity: () => `<text class="q" x="156" y="40">?</text>`,
  boredom: () => `<circle class="dot" cx="156" cy="36" r="3.5"/><circle class="dot d2" cx="168" cy="30" r="3.5"/><circle class="dot d3" cx="180" cy="24" r="3.5"/>`,
  pride: () => `<path class="crown" d="M97 46 L100 24 L110 37 L120 18 L130 37 L140 24 L143 46 Z"/>`,
  shame: () => `<ellipse class="blush" cx="98" cy="90" rx="8" ry="4.5"/><ellipse class="blush" cx="142" cy="90" rx="8" ry="4.5"/>`,
  intensity: (a) => {
    let rays = "";
    for (let i = 0; i < 12; i++) {
      const t = (i / 12) * Math.PI * 2, r1 = 48, r2 = 56 + 8 * a;
      rays += `<line class="ray" x1="${(120 + r1 * Math.cos(t)).toFixed(1)}" y1="${(80 + r1 * Math.sin(t)).toFixed(1)}" x2="${(120 + r2 * Math.cos(t)).toFixed(1)}" y2="${(80 + r2 * Math.sin(t)).toFixed(1)}"/>`;
    }
    return rays;
  },
};

let heartTimer = null;
let shownKey = "";
function renderFigure() {
  const ex = computeExpression();
  const stage = $("stage");
  const a = ex.a;
  stage.dataset.mode = ex.mode;
  stage.dataset.emo = ex.emo;
  stage.style.setProperty("--lv", a.toFixed(3));
  stage.style.setProperty("--tint", ex.tint);
  stage.toggleAttribute("data-high", a >= 0.6);
  stage.toggleAttribute("data-mid", a >= 0.35);
  // pain: faster bolts, harder shaking
  stage.style.setProperty("--zap", (2.4 - 1.8 * a).toFixed(2) + "s");
  stage.style.setProperty("--shake", (0.6 - 0.45 * a).toFixed(2) + "s");
  if (ex.mode === "pain") stage.style.setProperty("--amp", (a * a * 7).toFixed(2));
  else stage.style.removeProperty("--amp");
  $("stateText").textContent = ex.label;

  // rebuild the signs only when the emotion or its strength band changes, so their animations run on
  const key = ex.emo + ":" + Math.round(a * 10);
  if (key !== shownKey) { $("extras").innerHTML = SIGNS[ex.emo] ? SIGNS[ex.emo](a) : ""; shownKey = key; }

  // pleasure and love: hearts drift up, more often the stronger it is
  clearInterval(heartTimer);
  $("hearts").replaceChildren();
  const hearts = ex.emo === "pleasure" || ex.emo === "love";
  if (hearts && !reducedMotion) {
    heartTimer = setInterval(() => spawnHeart(a), 1500 - 800 * a);
    spawnHeart(a);
  } else if (hearts) {
    spawnHeart(a, true);
  }
}

function spawnHeart(a, still) {
  const ns = "http://www.w3.org/2000/svg";
  const g = document.createElementNS(ns, "g");
  const hearts = $("hearts");
  if (hearts.childElementCount >= 8) hearts.firstElementChild.remove();
  // around the shoulders, drifting up past the head
  const side = Math.random() < 0.5 ? -1 : 1;
  const x = 120 + side * (58 + Math.random() * 40), y = 130 + Math.random() * 50, s = 0.45 + Math.random() * 0.3 + a * 0.25;
  g.setAttribute("transform", `translate(${x} ${y}) scale(${s})`);
  const p = document.createElementNS(ns, "path");
  p.setAttribute("d", "M0 12 C-14 2 -18 -6 -12 -12 C-8 -16 -2 -14 0 -8 C2 -14 8 -16 12 -12 C18 -6 14 2 0 12 Z");
  if (!still) {
    p.style.setProperty("--dx", ((Math.random() - 0.5) * 60).toFixed(0) + "px");
    p.style.setProperty("--dur", (2 + Math.random() * 1.5).toFixed(2) + "s");
    p.addEventListener("animationend", () => g.remove());
  }
  g.append(p);
  $("hearts").append(g);
}

// a short reaction for every streamed piece of the reply
let joltOff = 0;
function jolt(ex) {
  if (reducedMotion) return;
  const a = ex.a;
  if (a < 0.08) return;
  if (ex.mode === "pain") {
    if (Math.random() > 0.25 + 0.5 * a) return;
    const st = $("stage");
    st.classList.add("jolt-pain");
    clearTimeout(joltOff);
    joltOff = setTimeout(() => st.classList.remove("jolt-pain"), 70);
  } else if ((ex.emo === "pleasure" || ex.emo === "love") && Math.random() < 0.04 + 0.08 * a) {
    spawnHeart(a);
  }
}

// ---------------------------------------------------------------------------------------------
// advanced drawer

function buildAdvanced() {
  const box = $("sliders");
  box.innerHTML = "";
  const names = ORDER.filter((n) => meta.emotions.includes(n)).concat(meta.emotions.filter((n) => !ORDER.includes(n)));
  for (const n of names) {
    emotions[n] = 0;
    const lab = el("label", null, n);
    const r = el("input");
    r.type = "range"; r.min = 0; r.max = 3; r.step = 0.05; r.value = 0; r.id = "emo-" + n;
    lab.htmlFor = r.id;
    const val = el("span", "val", "0.00");
    r.oninput = () => { emotions[n] = Number(r.value); manualChange(); };
    r.ondblclick = () => { emotions[n] = 0; manualChange(); };
    sliders[n] = { r, val };
    box.append(lab, r, val);
  }
  $("gain").value = DIAL_MIN_GAIN;
  // URL presets for individual emotions: ?sadness=1.5
  for (const [k, v] of params) if (k in emotions && Number(v) > 0) { emotions[k] = Math.min(3, Number(v)); customMode = true; }
  if (customMode) $("gain").value = DIAL_MAX_GAIN;
  syncSliders();
}

// a slider in the advanced panel moved: hand-set emotions replace the dial until they are reset
function manualChange() {
  syncSliders();
  const any = Object.values(emotions).some((v) => Math.abs(v) > 0.001);
  if (!any) { setCustom(false); setDial(0); return; }
  // coming from a neutral dial: give hand-set emotions the dial's full strength
  if (!customMode && Math.abs(currentDial()) < 0.005) $("gain").value = DIAL_MAX_GAIN;
  setCustom(true);
}

function syncSliders() {
  for (const [n, s] of Object.entries(sliders)) {
    const v = emotions[n] || 0;
    if (Number(s.r.value) !== v) s.r.value = v;
    s.val.textContent = (v > 0 ? "+" : "") + v.toFixed(2);
    s.val.className = "val" + (Math.abs(v) > 0.001 ? " on" : "") + (Math.abs(v) > 2 ? " hot" : "");
  }
}

function currentSteering() {
  const e = {};
  for (const [n, v] of Object.entries(emotions)) if (Math.abs(v) > 0.001) e[n] = Math.round(v * 1000) / 1000;
  return { emotions: e, gain: Number($("gain").value), layer_start: meta.defaults.layer_start, layer_end: meta.defaults.layer_end };
}

function toggleAdvanced(open) {
  const adv = $("advanced");
  open = open ?? adv.hidden;
  adv.hidden = !open;
  $("gearBtn").setAttribute("aria-expanded", String(open));
  if (open) $("closeAdv").focus(); else $("gearBtn").focus();
}

// ---------------------------------------------------------------------------------------------
// talking to the engine

function run(type, payload, onEvent = () => {}) {
  const id = ++reqId;
  return new Promise((resolve, reject) => {
    pending.set(id, {
      onEvent: (m) => {
        onEvent(m);
        if (m.type === "done") resolve(m);
        else if (m.type === "count") resolve(m.tokens);
        else if (m.type === "error") { const e = new Error(m.error); e.overflow = m.overflow; reject(e); }
      },
    });
    worker.postMessage({ type, id, ...payload });
  });
}
const countTokens = (messages) => run("count", { messages });

async function generateText(messages, opts) {
  let text = "";
  await run("generate", { request: { messages, think: false, ...opts }, steering: {} }, (m) => { if (m.type === "token") text += m.co; });
  return text.trim();
}

// ---------------------------------------------------------------------------------------------
// conversation

function effectiveMessages() {
  // a model's standing instruction (model.json "system", e.g. keeping a small model in English: never about mood)
  const base = modelId && models[modelId] && models[modelId].system ? models[modelId].system : "";
  const sys = [base, summary ? MEMORY_PREFIX + summary : ""].filter(Boolean).join("\n\n");
  return (sys ? [{ role: "system", content: sys }] : []).concat(history);
}

function setBusy(b) {
  generating = b;
  $("sendBtn").classList.toggle("hidden", b);
  $("stopBtn").classList.toggle("hidden", !b);
  $("sendBtn").disabled = !ready;
}

function scrollDown(force) {
  const t = $("transcript");
  if (force || t.scrollHeight - t.scrollTop - t.clientHeight < 140) t.scrollTop = t.scrollHeight;
}

function addMessage(role, text) {
  $("empty")?.remove();
  const d = el("div", "msg " + (role === "user" ? "from-user" : "from-ai"));
  d.append(el("span", "who", role === "user" ? "You" : "Subject"));
  const t = el("div", "text", text);
  d.append(t);
  $("transcript").append(d);
  return { d, t };
}

// The model writes *emphasis* and **strong** text: show it as such (no HTML is ever interpreted).
function renderText(node, text) {
  node.replaceChildren();
  text = text.replace(/^#{1,6}\s+(.*)$/gm, (m, h) => (h.includes("**") ? h : "**" + h + "**"));
  const re = /(\*\*[^*\n]+\*\*|\*[^*\n]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) node.append(text.slice(last, m.index));
    const strong = m[0].startsWith("**");
    node.append(el(strong ? "strong" : "em", null, m[0].slice(strong ? 2 : 1, strong ? -2 : -1)));
    last = m.index + m[0].length;
  }
  node.append(text.slice(last));
}

function note(text, cls = "note") {
  $("transcript").append(el("p", cls, text));
  scrollDown();
}

async function send(text) {
  text = (text ?? $("input").value).trim();
  if (!text || generating || !ready) return;
  $("input").value = "";
  autosize();
  history.push({ role: "user", content: text });
  addMessage("user", text);
  scrollDown(true);
  await turn();
}

async function turn() {
  setBusy(true);
  const ex = computeExpression();
  const steering = currentSteering();
  const maxTok = Number($("maxTok").value) || 512;
  const request = { think: $("think").checked && !!info.supports_thinking, think_budget: THINK_BUDGET, temperature: TEMPERATURE, num_predict: maxTok, seed: Math.floor(Math.random() * 2 ** 31) };
  try {
    const used = await countTokens(effectiveMessages());
    if (used + Math.min(maxTok, info.n_ctx / 4) > info.n_ctx * COMPACT_AT) await compact();
    try {
      await streamReply(request, steering, ex);
    } catch (e) {
      if (!e.overflow || history.length < 2) throw e;
      await compact();
      await streamReply(request, steering, ex);
    }
  } catch (e) {
    if (e.stalled) {
      const p = el("p", "error", "They didn't answer: graphics acceleration seems stuck on this device. ");
      const a = el("a", null, "Reload without it");
      const u = new URL(location.href);
      u.searchParams.set("engine", "cpu");
      u.searchParams.set("model", modelId);
      a.href = u.href;
      a.style.color = "inherit";
      p.append(a);
      $("transcript").append(p);
      scrollDown();
    } else note("They didn't answer: " + e.message, "error");
  } finally {
    setBusy(false);
    focusInput();
  }
}

async function streamReply(request, steering, ex) {
  const myConv = convId;
  const { d: box, t } = addMessage("ai", "");
  const who = box.querySelector(".who");
  if (ex.label !== "Neutral") {
    const tag = el("span", "state", ex.label);
    tag.style.color = ex.tint;
    who.append(tag);
  }
  box.classList.add("live");
  scrollDown();
  let content = "", thinking = "";
  let thoughts = null, thoughtsText = null;
  let res;
  // a stalled GPU never sends anything back: stop waiting after 45 s without any progress
  let lastEvent = Date.now(), watch = 0;
  const stalled = new Promise((_, reject) => {
    watch = setInterval(() => {
      if (engine === "gpu" && Date.now() - lastEvent > 45000) { const e = new Error("stalled"); e.stalled = true; reject(e); }
    }, 3000);
  });
  try {
    res = await Promise.race([stalled, run("generate", { request: { ...request, messages: effectiveMessages() }, steering }, (m) => {
      lastEvent = Date.now();
      if (m.type !== "token") return;
      if (m.th) {
        // its thoughts stream faintly above the answer, then fold away once it starts answering
        if (!thoughts) {
          thoughts = el("details", "thoughts");
          thoughts.open = true;
          thoughts.append(el("summary", null, "Thinking…"));
          thoughtsText = el("div", "thought-text");
          thoughts.append(thoughtsText);
          t.before(thoughts);
        }
        thinking += m.th;
        thoughtsText.textContent = thinking.trimStart();
        jolt(ex);
        scrollDown();
      }
      if (m.co) {
        if (thoughts && thoughts.open && !content) {
          thoughts.open = false;
          thoughts.querySelector("summary").textContent = "Thoughts";
        }
        content += m.co;
        renderText(t, content);
        jolt(ex);
        scrollDown();
      }
    })]);
    if (thoughts) thoughts.querySelector("summary").textContent = "Thoughts";
  } catch (e) {
    box.remove();
    throw e;
  } finally {
    clearInterval(watch);
    box.classList.remove("live");
  }
  if (myConv !== convId) return;
  if (!content && res.reason !== "abort") t.textContent = "…";
  history.push({ role: "assistant", content });
  lastUsed = res.stats.context_used;
  if (res.stats.eval_count > 8) {
    $("perfLabel").textContent = `Running on: ${info.device}. Last reply: ${res.stats.eval_tps.toFixed(0)} tokens per second.`;
  }
  $("ctxLabel").textContent = `Memory used: ${lastUsed.toLocaleString()} of ${info.n_ctx.toLocaleString()} tokens. ` +
    "Older parts of the conversation are condensed automatically.";
  scrollDown();
}

function truncateMiddle(s, maxChars) {
  if (s.length <= maxChars) return s;
  const h = Math.floor(maxChars * 0.6);
  return s.slice(0, h) + "\n[…]\n" + s.slice(s.length - (maxChars - h));
}

// Condense older messages into a summary (steering off) so the conversation can go on.
async function compact() {
  const ctx = info.n_ctx;
  let k = history.length;
  for (let i = history.length - 1; i >= 0 && history.length - i <= KEEP_RECENT; i--) {
    if (history[i].role !== "user") continue;
    if (await countTokens(history.slice(i)) > ctx * 0.35 && history.length - i > 1) break;
    k = i;
  }
  if (k === history.length) {
    for (let i = history.length - 1; i >= 0; i--) if (history[i].role === "user") { k = i; break; }
    if (await countTokens(history.slice(k)) > ctx * 0.6) throw new Error("that message is too long");
  }
  const older = history.slice(0, k);
  if (!older.length) return;

  note("Their memory of the earlier conversation is fading…");
  const outTokens = Math.max(256, Math.min(1024, Math.floor(ctx / 8)));
  const budgetChars = Math.max(1500, Math.floor((ctx * 0.6 - outTokens - 400) * 3));
  const lines = older.map((m) => `${m.role === "assistant" ? "Assistant" : m.role === "user" ? "User" : m.role}: ` +
    truncateMiddle(m.content, m.role === "assistant" ? Math.min(800, Math.floor(budgetChars * 0.3)) : Math.floor(budgetChars * 0.5)));
  let sum = summary, chunk = [], chunkLen = 0;
  const flush = async () => {
    if (!chunk.length) return;
    sum = await generateText([
      { role: "system", content: SUMMARY_SYSTEM },
      { role: "user", content: "<conversation>\n" + chunk.join("\n\n") + "\n</conversation>\n\n" +
          (sum ? "Notes from before this part of the conversation (keep these facts too):\n" + sum + "\n\n" : "") + "Write the notes now." },
    ], { temperature: 0.2, num_predict: outTokens });
    if (!sum) throw new Error("they could not condense the conversation");
    chunk = []; chunkLen = 0;
  };
  for (const l of lines) {
    if (chunkLen + l.length > budgetChars - (sum ? sum.length : 0)) await flush();
    chunk.push(l); chunkLen += l.length;
  }
  await flush();
  summary = sum;
  history = history.slice(k);
}

// ---------------------------------------------------------------------------------------------
// wiring

// On phones, focusing the message box opens the on-screen keyboard, which resizes the whole layout:
// only focus it automatically on devices with a real keyboard.
function focusInput() {
  if (!MOBILE && !matchMedia("(pointer: coarse)").matches) $("input").focus();
}

// The message box grows with its text. Browsers with CSS field-sizing do this without script; the
// fallback measures first and only writes the height when it changes, so the box never collapses
// for a frame (which looked like flickering).
const FIELD_SIZING = CSS.supports && CSS.supports("field-sizing", "content");
function autosize() {
  if (FIELD_SIZING) return;
  const i = $("input");
  const prev = i.style.height;
  i.style.height = "0px";
  const h = Math.min(i.scrollHeight + 2, 180) + "px";
  i.style.height = prev;
  if (h !== prev) i.style.height = h;
}

// The on-screen keyboard can leave the page scrolled after it closes, pushing the message box out of
// view: whenever the visible area changes, put the page back (only the conversation itself scrolls).
if (window.visualViewport) {
  const settle = () => { if (window.scrollY || document.documentElement.scrollTop) window.scrollTo(0, 0); };
  visualViewport.addEventListener("resize", settle);
  visualViewport.addEventListener("scroll", settle);
  window.addEventListener("scroll", settle);
}

// phones: no thinking by default (it delays every reply on slower devices)
if (MOBILE) $("think").checked = false;
$("enterBtn").onclick = enter;
$("dial").addEventListener("input", () => {
  let v = Number($("dial").value) / 100;
  if (Math.abs(v) < 0.05) { v = 0; $("dial").value = 0; }   // detent at neutral
  setDial(v, true);
});
$("dial").addEventListener("dblclick", () => setDial(0));
// Touch: the browser cancels a range drag (snapping it back) when the finger drifts vertically, so
// touch drags are handled here over the whole dial area, using only the horizontal position.
(function touchDial() {
  const zone = $("dialBox"), dial = $("dial");
  let drag = null;
  const place = (x) => {
    const r = dial.getBoundingClientRect(), thumb = 13;
    const f = Math.max(0, Math.min(1, (x - r.left - thumb) / Math.max(1, r.width - 2 * thumb)));
    dial.value = Math.round(-100 + 200 * f);
    dial.dispatchEvent(new Event("input", { bubbles: true }));
  };
  zone.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse") return;            // mouse uses the native slider
    e.preventDefault();
    drag = e.pointerId;
    zone.setPointerCapture(e.pointerId);
    place(e.clientX);
  });
  zone.addEventListener("pointermove", (e) => { if (e.pointerId === drag) place(e.clientX); });
  const end = (e) => { if (e.pointerId === drag) drag = null; };
  zone.addEventListener("pointerup", end);
  zone.addEventListener("pointercancel", end);
})();
$("gearBtn").onclick = () => toggleAdvanced();
$("closeAdv").onclick = () => toggleAdvanced(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("advanced").hidden) toggleAdvanced(false); });
$("resetBtn").onclick = resetEmotions;
$("resetEmoBtn").onclick = resetEmotions;
// typing a strength by hand also takes over from the dial
$("gain").addEventListener("input", () => { if (!customMode) setCustom(true); else renderFigure(); });
$("composer").addEventListener("submit", (e) => { e.preventDefault(); send(); });
$("stopBtn").onclick = () => worker && worker.postMessage({ type: "abort" });
$("input").addEventListener("input", autosize);
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
function renderEmpty() {
  const empty = el("div", "empty");
  empty.id = "empty";
  empty.append(el("p", null, "They're awake. Say something."));
  const box = el("div", "suggest");
  for (const q of pickSuggestions()) {
    const btn = el("button", "btn-text", q);
    btn.type = "button";
    btn.onclick = () => send(q);
    box.append(btn);
  }
  empty.append(box);
  $("transcript").replaceChildren(empty);
}

$("newBtn").onclick = () => {
  if (generating) worker.postMessage({ type: "abort" });
  convId++;
  history = []; summary = ""; lastUsed = 0;
  renderEmpty();
  $("ctxLabel").textContent = "";
  focusInput();
};
renderEmpty();

boot();
