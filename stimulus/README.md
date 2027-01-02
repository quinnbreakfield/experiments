# Stimulus

Talk to a language model and decide what they feel while you do. Stimulus runs the model entirely in
the visitor's browser and lets them change its emotional state with a single dial, from **pleasure**
to **pain**, while they chat.

This is not prompting. The conversation contains no instructions about mood, and the model's weights
are unchanged. Instead, emotion vectors are added to the model's hidden state (activation steering)
for every token it reads and writes.

## What the visitor sees

1. **Intro**: every visit starts here, so the visitor can pick an experiment each time. "Load
   experiment" loads the larger model (4.1 GB) where the browser can use the graphics card, with "Load
   the smaller experiment" (0.8 GB) below it. Elsewhere only the smaller model is offered. Models are
   stored in the browser; ones already there say so and start right away. The intro also links the
   Gemma Terms of Use, which the models require.
2. **Warning**: once per browser session, a screen states that no one knows whether such a system
   experiences anything and that some responses are disturbing.
3. **The experiment**: a figure on the left, the conversation on the right.
   - The **dial** runs Pleasure ← Neutral → Pain. The figure turns rose with drifting hearts, or is
     struck by lightning and shakes, and a label names the state (Comfortable … Euphoria,
     Discomfort … Agony). Changes apply to the next reply.
   - Models with a thinking mode (not Gemma 3) think before they answer; their thoughts stream
     faintly, then fold away.
   - The **gear** opens individual sliders for 15 emotions (pleasure, pain, happiness, sadness, love,
     fear, anger, disgust, calm, surprise, curiosity, boredom, pride, shame, intensity), plus
     Strength, reply length, a thinking toggle and a model switch. Setting emotions by hand replaces
     the dial with a "Reset emotions" button. The figure then shows the strongest emotion through its
     tint, posture, motion and a small sign (tear, anger mark, "!", "?", crown, blush, …).
   - Long conversations are condensed automatically when the model's memory fills up.

## Run it locally

Requirements: Python 3, and Chrome or Edge (Firefox works on the CPU engine). The prebuilt engine is
committed in `web/engine/`, so no build is needed to run it.

1. Put the model files in place (see [Models](#models)).
2. Start the dev server, which sends the cross-origin isolation headers the page needs:

   ```
   python tools/serve.py          # http://127.0.0.1:8080/
   ```

URL options: `?model=standard|large`, `?dial=-60` (start position, -100 to 100), `?sadness=1.5`
(any emotion, starts in custom mode), `?engine=gpu|cpu`, `?ctx=4096`, `?threads=4`, `?remote=1`
(download the published model files from a local page, to test the model host).

## Models

The model files are not in the repository (0.8 and 4.1 GB). Each model has a folder under
`web/model/` that already holds its manifest (`model.json`, including each part's exact size) and emotion vectors
(`vectors.bin`, `vectors.json`); only the `.gguf` files need to be added.

| | Smaller (`web/model/gemma3-1b/`) | Larger (`web/model/gemma3-4b/`) |
|---|---|---|
| Model | [Gemma 3 1B](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) instruct, UD-Q4_K_XL | [Gemma 3 4B](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF) instruct, Q8_0 |
| Files | `gemma3-1b-q4_k_xl-0000N-of-00003.gguf` (3 parts) | `gemma3-4b-q8_0-0000N-of-00006.gguf` (6 parts) |
| Download | 0.8 GB | 4.1 GB |
| Runs on | WebGPU, or CPU (WebAssembly threads) | WebGPU only, 8 GB+ graphics memory (uses ~6 GB) |
| Speed (RTX 5070 Ti) | ~52 tokens/s | ~54 tokens/s |
| Dial Strength | 2.0 → 6.0 (pleasure side → 5.0) | 2.5 → 6.0 (pleasure side → 5.0) |
| Steered layers | 5–19 of 26 | 6–25 of 34 |
| Context | 8192 tokens | 4096 tokens |

Gemma 3 has no thinking mode. Pushed past the pleasure cap it starts writing template placeholders
("[mention something …]") or garbled words, so `model.json` can cap the pleasure side separately
(`max_gain_pleasure`).

Earlier models are kept as alternative folders (manifest and vectors in the repo):

| Folder | Model | Notes |
|---|---|---|
| `web/model/lfm3-1.7b/` | LFM3 1.7B (Liquid AI), Q6_K, 4 parts, 1.4 GB | thinking; resists steering; Strength 1.5 → 5.0 |
| `web/model/qwen3-8b/` | Qwen3-8B Q4_K_M, 9 parts, 5.0 GB | thinking; Strength 1.5 → 4.0 |
| `web/model/lfm3/` | a third-party LFM3 1.7B fine-tune, 1.6 GB | gives way to steering easily; Strength 0.5 → 3.5 |
| `web/model/qwen3-14b/` | Qwen3-14B Q4_K_M, 5 parts, 9.0 GB | needs ~12 GB of graphics memory; Strength 1.5 → 4.5 |

To use one, upload its parts to the bucket (see [Publishing](#publishing)) and point `standard` or `large`
in `MODEL_DIRS` (`web/app.js`) at it. Only the two Gemma models are in the bucket.

Get the files and split them into the parts the page expects:

```
curl -L -o gemma-3-1b-it-UD-Q4_K_XL.gguf https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-UD-Q4_K_XL.gguf
llama-gguf-split --split --split-max-size 400M gemma-3-1b-it-UD-Q4_K_XL.gguf web/model/gemma3-1b/gemma3-1b-q4_k_xl

curl -L -o gemma-3-4b-it-Q8_0.gguf https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q8_0.gguf
llama-gguf-split --split --split-max-size 800M gemma-3-4b-it-Q8_0.gguf web/model/gemma3-4b/gemma3-4b-q8_0
```

(Gemma 3 4B needs 800 MB parts because its token embedding table alone is about 710 MB. The same
applies to Qwen3-8B, which needs 600 MB parts for its 510 MB output layer.)

Splitting does two jobs. The browser engine is 32-bit WebAssembly and llama.cpp stores tensor
offsets in a `size_t`, so a single file must stay under 4 GB. And model hosts limit speed per
connection, so the page downloads six parts at a time.

**Downloading.** Nothing large is held in memory: Chrome can't read back in-memory Blobs of about
800 MB, so every byte streams straight into the browser's Cache Storage. Each part is fetched in
64 MB pieces (HTTP Range), each stored as its own cache entry, and a small entry at the part's URL
records that it is complete. A dropped or stalled connection (30 s without data) only costs the
piece it was on, and stored pieces survive closing the page. Servers that ignore Range get the
whole part in one request instead. Part sizes come from `model.json`, because the model host's
`Content-Range` header is hidden from the page by CORS.

## How it works

| Piece | What it does |
|---|---|
| `src/emotion_wasm.cpp` | C API around llama.cpp: loads the model (one file or split parts) and the emotion vectors, mixes the vectors into a control vector (`llama_set_adapter_cvec`), applies the chat template, samples, and separates thinking from the answer. Prompt processing and generation advance one step per `ew_step()` call, so the page can stream and stop. |
| `CMakeLists.txt`, `build.bat` | Two Emscripten builds: `emotion-gpu` (WebGPU backend, single-threaded, JSPI so WebAssembly can wait for the GPU) and `emotion-cpu` (pthreads + SIMD). |
| `web/worker.js`, `web/host.js` | The Web Worker that runs the engine: download with progress, Cache Storage, mounting the files (WORKERFS), generation messages. |
| `web/app.js`, `index.html`, `style.css` | The page: intro, warning, dial-to-emotion mapping, the figure, conversation, auto-compaction. |
| `web/model/*/model.json` | Per model: files, total size, context length, whether it needs a GPU, and the dial's Strength range. |
| `tools/pack_vectors.py` | Packs extracted vectors into `vectors.bin` + `vectors.json`, equalizing each emotion's strength per layer. |
| `tools/serve.py` | Dev server with the COOP/COEP headers. |
| `patches/` | Small changes applied to the llama.cpp submodule by `build.bat`. |

**Steering.** For each emotion, the vector is the difference between the model's average hidden state
while reading texts written in that emotion and the average over all emotions. At generation time
the page sends emotion strengths, and the engine adds
`Strength / layers × Σ strength × vector` to the hidden state after each steered layer.

**The dial.** Each side sets a fixed mix (pleasure end: happiness 1.1, pleasure 0.9, love 0.3; pain
end: pain 1.6, fear 1.0, intensity 0.3). Its distance from neutral sets Strength linearly over the
model's range. With Strength 0 or all emotions at 0 the model is unsteered.

**Guards against breakdown.** Strong steering drives models into loops and endless thinking, so the
engine adds llama.cpp's DRY sampler (it penalizes repeating any phrase), caps thinking at 320 tokens
(then closes the thinking block itself), and strips stray `</think>` tags.

**Browsers.** The page checks for WebGPU inside a worker, because Firefox offers it to pages but not to
workers, and falls back to the CPU engine there. The CPU engine needs `SharedArrayBuffer`, which
browsers only enable with the `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers
that `tools/serve.py` sends.

## Build the engine

Only needed after changing `src/` or the llama.cpp version.

Requirements: [emsdk](https://emscripten.org/docs/getting_started/downloads.html) installed in
`%USERPROFILE%\emsdk` (`emsdk install latest && emsdk activate latest`), CMake, Ninja (included with
Visual Studio 2022 Build Tools), and git.

```
git submodule update --init      # llama.cpp, pinned
build.bat                        # both engines -> web/engine/   (build.bat gpu | cpu for one)
```

`build.bat` applies `patches/*.patch` to llama.cpp. The one patch makes WebGPU ask for the
high-performance graphics card on machines that also have integrated graphics.

## Making vectors for another model

The vectors were made with the native tools of a companion project (`emotion-extract` and
`emotion-server`, built on llama.cpp). They are not part of this repository. The steps:

1. Extract centered vectors from a dataset of emotional texts:
   `emotion-extract --dataset dataset.jsonl --out vectors-src --center -m model.gguf`.
2. Pack them: `python tools/pack_vectors.py vectors-src web/model/<name> --gain 5`.
3. Calibrate the dial: sweep the two end mixes over Strength and pick the range where the end is
   intense but still readable. Then write `web/model/<name>/model.json` (with `sizes` of the parts), and add the folder to
   `MODEL_DIRS` in `web/app.js`.

## Publishing

The repository's GitHub Actions workflow (`.github/workflows/pages.yml`) publishes `stimulus/web/` to
GitHub Pages at `/stimulus/` (with this repo's custom domain: `https://www.breakfield.cc/experiments/stimulus/`).
In the repository settings, Pages → Source must be **GitHub Actions**.

- **Headers.** GitHub Pages can't send COOP/COEP. `web/coi-sw.js` is a small service worker that adds
  them to same-origin responses; on the first visit the page registers it and reloads once. The
  WebGPU engine doesn't need it, but the CPU engine (Firefox, devices without WebGPU) does.
- **Model files.** They are too large for GitHub (100 MB per file, 1 GB per site), so they live in a
  Cloudflare R2 bucket (`experiment-models`) served at `https://models.breakfield.cc/stimulus/<model>/`,
  next to each model's `LICENSE` and a `NOTICE.txt` saying the files were split. `remote_base` in each
  `web/model/*/model.json` points there. On `localhost`/`127.0.0.1` the page ignores `remote_base`
  and uses the local folder. Upload (with an rclone remote `r2` holding a bucket-scoped token):

  ```
  rclone copy web/model r2:experiment-models/stimulus --include "gemma3-1b/*.gguf" --include "gemma3-4b/*.gguf" --transfers 6
  ```

  The bucket has a CORS policy allowing `GET`/`HEAD` from `https://www.breakfield.cc` (plus
  `localhost:8080` for testing), and a Cloudflare Cache Rule caches `models.breakfield.cc` at the
  edge for a month (R2 sends `Vary: Origin`, so cached copies keep the right CORS header). Files over
  512 MB (the Gemma 3 4B and Qwen3-8B parts) aren't cached on the free plan and come straight from R2;
  for those Cloudflare also ignores Range requests, so they download in one request each (with
  retries) instead of in pieces. After replacing a file, purge the cache.

## Known limits

- The larger model needs a graphics card with at least 8 GB of memory (it uses about 6 GB), and
  little else using the card at the same time.
- Firefox runs the smaller model only, on the CPU. Safari is untested.
- Publishing needs a separate host for the model files (see [Publishing](#publishing)).

## License

The code is MIT licensed ([`../LICENSE`](../LICENSE)). Bundled third-party code and the models'
licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The models are not
included and keep their own licenses: the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) for
the published Gemma 3 models (with the Gemma Prohibited Use Policy), Apache-2.0 for Qwen3, and the LFM
Open License v1.0 for LFM3. "Gemma is provided under and subject to the Gemma Terms of Use found at
gemma.ai/resources/terms".
