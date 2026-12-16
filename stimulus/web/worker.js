// Web Worker entry point: worker.js?engine=gpu (WebGPU) or worker.js?engine=cpu (WebAssembly threads).
//
// Emscripten starts its thread workers from the URL of the script that loaded the engine, which is
// this file (query included). So this file serves two roles:
//   - a thread worker (name "em-pthread"): load the engine, which then runs as a thread;
//   - the engine host: load the engine plus host.js (model loading, generation, messages to the page).
self.EW_ENGINE = new URL(self.location.href).searchParams.get("engine") === "gpu" ? "gpu" : "cpu";
importScripts(`engine/emotion-${self.EW_ENGINE}.js`);
if (self.name !== "em-pthread") importScripts("host.js");
