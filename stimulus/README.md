# Stimulus

Talk to a language model and decide what it feels while you do. Stimulus runs the model entirely in
the visitor's browser and lets them change its emotional state with a single dial, from **pleasure**
to **pain**, while they chat.

This is not prompting. The conversation contains no instructions about mood, and the model's weights
are unchanged. Instead, emotion vectors are added to the model's hidden state (activation steering)
for every token it reads and writes.

## What the visitor sees

1. **Intro**: "Load experiment" downloads the larger model (5 GB) where the browser can use the
   graphics card, with "Load the smaller experiment" (1.4 GB) below it. Elsewhere only the smaller
   model is offered. Models are stored in the browser, so later visits start right away.
2. **Warning**: once per browser session, a screen states that no one knows whether such a system
   experiences anything and that some responses are disturbing.
3. **The experiment**: a figure on the left, the conversation on the right.
   - The **dial** runs Pleasure ← Neutral → Pain. The figure turns rose with drifting hearts, or is
     struck by lightning and shakes, and a label names the state (Comfortable … Euphoria,
     Discomfort … Agony). Changes apply to the next reply.
   - The subject **thinks** before it answers. Its thoughts stream faintly, then fold away.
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
(any emotion, starts in custom mode), `?engine=gpu|cpu`, `?ctx=4096`, `?threads=4`.

## Models

The model files are not in the repository (1.4 and 5 GB). Each model has a folder under
`web/model/` that already holds its manifest (`model.json`) and emotion vectors
(`vectors.bin`, `vectors.json`); only the `.gguf` files need to be added.

| | Smaller (`web/model/lfm3-1.7b/`) | Larger (`web/model/qwen3-8b/`) |
|---|---|---|
| Model | [LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) (Liquid AI, official), Q6_K | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF), Q4_K_M |
| Files | `lfm3-1.7b-q6_k-0000N-of-00004.gguf` (4 parts) | `qwen3-8b-q4_k_m-0000N-of-00009.gguf` (9 parts) |
| Download | 1.4 GB | 5.0 GB |
| Runs on | WebGPU, or CPU (WebAssembly threads) | WebGPU only, 8 GB+ graphics memory (uses ~6.5 GB) |
| Speed (RTX 5070 Ti) | ~80 tokens/s (CPU: ~18) | ~57 tokens/s |
| Dial Strength | 1.5 → 5.0 | 1.5 → 4.0 |
| Steered layers | 4–18 of 24 | 7–27 of 36 |
| Context | 8192 tokens | 4096 tokens |

Two earlier models are kept as alternative folders: `web/model/lfm3/` (a third-party LFM3 1.7B
fine-tune, one 1.6 GB file, Strength 0.5 → 3.5; it gives way to steering much more easily than the
official model) and `web/model/qwen3-14b/` (Qwen3-14B Q4_K_M, 9.0 GB in 5 parts, Strength 1.5 → 4.5,
~42 tokens/s, needs ~12 GB of graphics memory, more coherent). To use one, point `standard` or
`large` in `MODEL_DIRS` (`web/app.js`) at it, and for the 14B change the memory note in `showIntro`.

Get the official files and split them into the parts the page expects:

```
curl -L -o LFM3-1.7B-Q6_K.gguf https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-Q6_K.gguf
llama-gguf-split --split --split-max-size 400M LFM3-1.7B-Q6_K.gguf web/model/lfm3-1.7b/lfm3-1.7b-q6_k

curl -L -o Qwen3-8B-Q4_K_M.gguf https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf
llama-gguf-split --split --split-max-size 600M Qwen3-8B-Q4_K_M.gguf web/model/qwen3-8b/qwen3-8b-q4_k_m
```

(Qwen3-8B needs 600 MB parts because its output layer alone is about 510 MB.)

Splitting does two jobs. The browser engine is 32-bit WebAssembly and llama.cpp stores tensor
offsets in a `size_t`, so a single file must stay under 4 GB. And model hosts limit speed per
connection, so the page downloads six parts at a time (about 3 MB/s per connection from Hugging Face
here, about 17 MB/s with several). Parts are streamed into the browser's Cache Storage and loaded
together.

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
   intense but still readable. Then write `web/model/<name>/model.json`, and add the folder to
   `MODEL_DIRS` in `web/app.js`.

## Publishing

The repository's GitHub Actions workflow (`.github/workflows/pages.yml`) publishes `stimulus/web/` to
GitHub Pages at `/stimulus/` (with this repo's custom domain: `https://www.twisted.games/experiments/stimulus/`).
In the repository settings, Pages → Source must be **GitHub Actions**.

- **Headers.** GitHub Pages can't send COOP/COEP. `web/coi-sw.js` is a small service worker that adds
  them to same-origin responses; on the first visit the page registers it and reloads once. The
  WebGPU engine doesn't need it, but the CPU engine (Firefox, devices without WebGPU) does.
- **Model files.** They are too large for GitHub (100 MB per file, 1 GB per site), so they live in a
  Cloudflare R2 bucket (`experiment-models`) served at `https://models.twisted.games/stimulus/<model>/`,
  next to each model's `LICENSE` and a `NOTICE.txt` saying the files were split. `remote_base` in each
  `web/model/*/model.json` points there. On `localhost`/`127.0.0.1` the page ignores `remote_base`
  and uses the local folder. Upload (with an rclone remote `r2` holding a bucket-scoped token):

  ```
  rclone copy web/model r2:experiment-models/stimulus --include "lfm3-1.7b/*.gguf" --include "qwen3-8b/*.gguf" --transfers 6
  ```

  The bucket has a CORS policy allowing `GET`/`HEAD` from `https://www.twisted.games` (plus
  `localhost:8080` for testing), and a Cloudflare Cache Rule caches `models.twisted.games` at the
  edge for a month (R2 sends `Vary: Origin`, so cached copies keep the right CORS header). Files over
  512 MB (the Qwen3-8B parts) aren't cached on the free plan and come straight from R2. After
  replacing a file, purge the cache.

## Known limits

- The larger model needs a graphics card with at least 8 GB of memory (it uses about 6.5 GB), and
  little else using the card at the same time.
- Firefox runs the smaller model only, on the CPU. Safari is untested.
- Publishing needs a separate host for the model files (see [Publishing](#publishing)).

## License

The code is MIT licensed ([`../LICENSE`](../LICENSE)). Bundled third-party code and the models'
licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The models are not
included and keep their own licenses: Apache-2.0 for Qwen3-8B and Qwen3-14B, and the LFM Open License v1.0 for
LFM3.
