# Third-party notices

Stimulus's own code (everything in this folder except what is listed below) is under the MIT
license in [`../LICENSE`](../LICENSE).

## Code compiled into or used by the engine

The prebuilt engine in `web/engine/` (`emotion-gpu.*`, `emotion-cpu.*`) is compiled from the
following, each under its own license:

| Component | Use | License |
|---|---|---|
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | inference engine (git submodule `llama.cpp/`, plus `patches/`) | MIT |
| [nlohmann/json](https://github.com/nlohmann/json) | JSON in the engine API (vendored in llama.cpp) | MIT |
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | linked through llama.cpp's common library (vendored in llama.cpp) | MIT |
| [Emscripten](https://emscripten.org) runtime and system libraries (musl libc) | WebAssembly runtime, `emotion-*.js` glue | MIT / University of Illinois NCSA (Emscripten); MIT (musl) |
| [LLVM libc++, libc++abi, libunwind](https://llvm.org) | C++ standard library | Apache-2.0 WITH LLVM-exception |
| [Dawn emdawnwebgpu](https://dawn.googlesource.com/dawn) | WebGPU bindings in the GPU engine | BSD-3-Clause |

The license texts are in the respective projects (for llama.cpp: `llama.cpp/LICENSE` once the
submodule is checked out).

## Models (not included in this repository)

The page downloads one of these model files to the visitor's device. They are not part of this
repository and keep their own licenses; anyone hosting them must follow those terms.

| Model | Folder | License |
|---|---|---|
| [Gemma 3 1B instruct](https://huggingface.co/unsloth/gemma-3-1b-it-GGUF) (Google), UD-Q4_K_XL | `web/model/gemma3-1b/` | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) |
| [Gemma 3 4B instruct](https://huggingface.co/unsloth/gemma-3-4b-it-GGUF) (Google), Q8_0 | `web/model/gemma3-4b/` | Gemma Terms of Use and Prohibited Use Policy |
| [Liquid AI LFM3 1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), Q6_K (alternative) | `web/model/lfm3-1.7b/` | LFM Open License v1.0 (Liquid AI) |
| A third-party fine-tune of LFM3 1.7B, Q6_K (alternative) | `web/model/lfm3/` | LFM Open License v1.0 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF), Q4_K_M (alternative) | `web/model/qwen3-8b/` | Apache-2.0 |
| [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B-GGUF), Q4_K_M (alternative) | `web/model/qwen3-14b/` | Apache-2.0 |

Gemma is provided under and subject to the Gemma Terms of Use found at gemma.ai/resources/terms.

The published model files are hosted at `https://models.twisted.games/stimulus/<model>/`, each folder with
the model's license (`LICENSE`) and a `NOTICE.txt` stating where the files come from and that they were
split into parts (the weights are unchanged). The page links the Gemma Terms of Use on its intro and in
the Advanced panel, since every visitor's browser downloads the model.

## Emotion vectors

`web/model/*/vectors.bin` are steering vectors computed from each model's activations on a dataset of
emotional texts. They are derived from the models above, so treat them under the same model licenses.
