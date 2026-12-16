// emotion_wasm: llama.cpp + emotion activation steering, compiled to WebAssembly.
//
// Runs inside a Web Worker. The JS side calls these functions with ccall/cwrap:
//
//   ew_load(paths_json, n_ctx, n_threads)        -> JSON {ok, n_layer, n_embd, n_ctx, ...} | {error}
//        paths_json = ["/m/model.gguf"] or the parts of a split model in order (each part must stay
//        under 4 GB: tensor offsets are size_t, 32-bit in wasm32)
//   ew_load_vectors(bin_path, names_json)        -> JSON {ok, n} | {error}
//        bin = float32 [n_emotions][n_layer-1][n_embd], already per-layer norm-equalized
//   ew_set_steering(json)                        -> JSON {ok, signature} | {error}
//        {"emotions": {"happiness": 1.2, ...}, "layer_start": 4, "layer_end": 18, "gain": 5}
//        v[il] = gain / n_band * sum_e strength_e * emotion_e[il]   (same formula as emotion-server)
//   ew_start(request_json)                       -> JSON {ok, n_prompt, n_reused} | {error}
//        {"messages": [{role, content}], "think": false, "temperature": 0.7, "top_p": 0.9,
//         "top_k": 40, "min_p": 0, "repeat_penalty": 1.05, "seed": 1234, "num_predict": 512}
//   ew_step()                                    -> JSON, one of
//        {"t":"prefill","done":n,"total":m}      prompt chunk processed
//        {"t":"tok","th":"...","co":"..."}       thinking / content text (complete UTF-8)
//        {"t":"done","reason":"stop|length|abort","stats":{...}}
//   ew_abort()                                   ends the current generation at the next step
//   ew_count_tokens(messages_json)               -> rendered prompt length in tokens
//
// The prompt is processed in chunks across ew_step calls so the page stays responsive and can
// show progress / abort. Steering never touches the model weights: llama_set_adapter_cvec adds
// the mixed vector to the residual stream after each selected layer, for every token.

#include "chat.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <emscripten/emscripten.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;
using clk  = std::chrono::steady_clock;

// ------------------------------------------------------------------------------------------
// state

static llama_model *          g_model = nullptr;
static llama_context *        g_ctx   = nullptr;
static const llama_vocab *    g_vocab = nullptr;
static common_chat_templates_ptr g_tmpls;
static int g_n_layer = 0, g_n_embd = 0, g_n_ctx = 0, g_n_batch = 256;

struct emotion_vec {
    std::string        name;
    std::vector<float> data;  // n_embd * (n_layer - 1), slot il-1 holds layer il
};
static std::vector<emotion_vec> g_emotions;

static std::string              g_steer_sig     = "off";  // currently installed steering
static std::string              g_cached_sig    = "off";  // steering the KV cache was computed with
static std::vector<llama_token> g_cached_tokens;           // tokens currently in the KV cache

static std::string g_ret;  // backing storage for returned C strings

static const char * ret(const json & j) {
    g_ret = j.dump(-1, ' ', false, json::error_handler_t::replace);
    return g_ret.c_str();
}
static const char * err(const std::string & m) { return ret(json{ { "error", m } }); }

// ------------------------------------------------------------------------------------------
// output routing (same logic as emotion-server): thinking vs content, stop strings, UTF-8

static size_t utf8_complete_prefix(const std::string & s) {
    size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; back++) {
        unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue;
        size_t need = (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return back >= need ? n : n - back;
    }
    return n;
}

struct router {
    std::string              start_tag;
    std::vector<std::string> end_tags;
    std::vector<std::string> stops;
    bool                     thinking    = false;
    bool                     any_content = false;
    bool                     stopped     = false;
    std::string              pending;

    static size_t hold_back(const std::string & s, const std::vector<std::string> & tags) {
        size_t keep = 0;
        for (auto & t : tags) {
            for (size_t k = std::min(t.size() - 1, s.size()); k > keep; k--) {
                if (s.compare(s.size() - k, k, t, 0, k) == 0) { keep = k; break; }
            }
        }
        return keep;
    }

    std::pair<std::string, std::string> feed(const std::string & piece, bool flush) {
        pending += piece;
        std::string th, co;
        for (;;) {
            if (thinking) {
                size_t best = std::string::npos, blen = 0;
                for (auto & t : end_tags) {
                    size_t p = pending.find(t);
                    if (p != std::string::npos && p < best) { best = p; blen = t.size(); }
                }
                if (best != std::string::npos) {
                    th += pending.substr(0, best);
                    pending.erase(0, best + blen);
                    thinking = false;
                    continue;
                }
                size_t keep = flush ? 0 : hold_back(pending, end_tags);
                th += pending.substr(0, pending.size() - keep);
                pending.erase(0, pending.size() - keep);
                break;
            }
            if (!any_content) {
                size_t ws = pending.find_first_not_of(" \n\r\t");
                if (ws == std::string::npos) { if (flush) pending.clear(); break; }
                std::string rest = pending.substr(ws);
                if (!start_tag.empty()) {
                    if (rest.rfind(start_tag, 0) == 0) {
                        pending  = rest.substr(start_tag.size());
                        thinking = true;
                        continue;
                    }
                    if (!flush && start_tag.rfind(rest, 0) == 0) break;  // could still become <think>
                }
                pending = rest;
            }
            // small models sometimes close a thinking block they never opened: drop stray end tags
            for (auto & t : end_tags) {
                for (size_t p; (p = pending.find(t)) != std::string::npos;) pending.erase(p, t.size());
            }
            size_t best = std::string::npos;
            for (auto & s : stops) {
                size_t p = pending.find(s);
                if (p != std::string::npos && p < best) best = p;
            }
            if (best != std::string::npos) {
                co += pending.substr(0, best);
                pending.clear();
                stopped = true;
                break;
            }
            size_t keep = flush ? 0 : std::max(hold_back(pending, stops), hold_back(pending, end_tags));
            co += pending.substr(0, pending.size() - keep);
            pending.erase(0, pending.size() - keep);
            break;
        }
        if (!flush) {
            size_t ok = utf8_complete_prefix(th);
            if (ok < th.size()) { pending.insert(0, th.substr(ok)); th.resize(ok); }
            ok = utf8_complete_prefix(co);
            if (ok < co.size()) { pending.insert(0, co.substr(ok)); co.resize(ok); }
        } else {
            th.resize(utf8_complete_prefix(th));
            co.resize(utf8_complete_prefix(co));
        }
        if (!co.empty()) any_content = true;
        return { th, co };
    }
};

// ------------------------------------------------------------------------------------------
// generation state machine

struct generation {
    bool                     active = false;
    bool                     abort  = false;
    std::vector<llama_token> toks;        // full prompt
    size_t                   prefilled = 0;
    size_t                   reused    = 0;
    llama_sampler *          smpl      = nullptr;
    router                   rt;
    int                      limit = 512, n_gen = 0;
    int                      think_budget = 0, n_think = 0;  // 0 = unlimited
    clk::time_point          t0, t1;
    bool                     prefill_done = false;
};
static generation g_gen;

static void gen_reset() {
    if (g_gen.smpl) llama_sampler_free(g_gen.smpl);
    g_gen = generation{};
}

static std::vector<common_chat_msg> parse_messages(const json & arr) {
    std::vector<common_chat_msg> msgs;
    for (auto & m : arr) {
        common_chat_msg cm;
        cm.role    = m.value("role", "user");
        cm.content = m.value("content", "");
        msgs.push_back(std::move(cm));
    }
    return msgs;
}

static common_chat_params render(const std::vector<common_chat_msg> & msgs, bool think) {
    common_chat_templates_inputs in;
    in.messages              = msgs;
    in.add_generation_prompt = true;
    in.use_jinja             = true;
    in.enable_thinking       = think;
    in.chat_template_kwargs["enable_thinking"] = think ? "true" : "false";
    return common_chat_templates_apply(g_tmpls.get(), in);
}

static bool decode(const llama_token * t, int n) {
    common_batch b = common_batch_get_one(g_ctx, const_cast<llama_token *>(t), n);
    return llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0;
}

// ------------------------------------------------------------------------------------------
// exported API

extern "C" {

EMSCRIPTEN_KEEPALIVE const char * ew_load(const char * paths_json, int n_ctx, int n_threads) {
    try {
        if (g_model) return err("model already loaded");
        llama_backend_init();
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
        }, nullptr);

        auto mp       = llama_model_default_params();
        mp.load_mode  = LLAMA_LOAD_MODE_NONE;
        mp.lazy_mode  = LLAMA_LAZY_MODE_OFF;
#ifdef EW_WEBGPU
        mp.n_gpu_layers = 999;  // everything on the WebGPU device
#else
        mp.n_gpu_layers = 0;
#endif
        std::vector<std::string> paths = json::parse(paths_json).get<std::vector<std::string>>();
        if (paths.empty()) return err("no model files");
        if (paths.size() == 1) {
            g_model = llama_model_load_from_file(paths[0].c_str(), mp);
        } else {
            std::vector<const char *> cp;
            for (auto & p : paths) cp.push_back(p.c_str());
            g_model = llama_model_load_from_splits(cp.data(), cp.size(), mp);
        }
        if (!g_model) return err("failed to load model");
        g_vocab = llama_model_get_vocab(g_model);

        auto cp           = llama_context_default_params();
        cp.n_ctx          = n_ctx;
        cp.n_batch        = g_n_batch;
        cp.n_ubatch       = g_n_batch;
        cp.n_threads      = n_threads;
        cp.n_threads_batch = n_threads;
        cp.no_perf        = true;
        g_ctx = llama_init_from_model(g_model, cp);
        if (!g_ctx) return err("failed to create context");

        g_tmpls   = common_chat_templates_init(g_model, "");
        g_n_layer = llama_model_n_layer(g_model);
        g_n_embd  = llama_model_n_embd(g_model);
        g_n_ctx   = (int) llama_n_ctx(g_ctx);

        char desc[256];
        llama_model_desc(g_model, desc, sizeof(desc));
        // how many GPU devices llama.cpp actually got (the WebGPU build quietly runs on one CPU thread without one)
        int n_gpu = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) n_gpu++;
        }
        return ret({ { "ok", true }, { "desc", desc }, { "n_layer", g_n_layer }, { "n_embd", g_n_embd },
                     { "n_ctx", g_n_ctx }, { "n_threads", n_threads }, { "gpu_devices", n_gpu },
#ifdef EW_WEBGPU
                     { "backend", "webgpu" },
#else
                     { "backend", "cpu" },
#endif
                     { "supports_thinking", common_chat_templates_support_enable_thinking(g_tmpls.get()) } });
    } catch (const std::exception & e) {
        return err(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE const char * ew_load_vectors(const char * path, const char * names_json) {
    try {
        if (!g_model) return err("load the model first");
        json names = json::parse(names_json);
        const size_t per = (size_t) g_n_embd * (g_n_layer - 1);
        FILE * f = fopen(path, "rb");
        if (!f) return err("cannot open vectors file");
        g_emotions.clear();
        for (auto & n : names) {
            emotion_vec e;
            e.name = n.get<std::string>();
            e.data.resize(per);
            if (fread(e.data.data(), sizeof(float), per, f) != per) {
                fclose(f);
                g_emotions.clear();
                return err("vectors file is too short for this model (n_embd/n_layer mismatch?)");
            }
            g_emotions.push_back(std::move(e));
        }
        fclose(f);
        return ret({ { "ok", true }, { "n", g_emotions.size() } });
    } catch (const std::exception & e) {
        return err(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE const char * ew_set_steering(const char * steering_json) {
    try {
        if (!g_ctx) return err("load the model first");
        json s = json::parse(steering_json);
        int   ls   = s.value("layer_start", g_n_layer / 5);
        int   le   = s.value("layer_end", g_n_layer * 3 / 4);
        float gain = s.value("gain", 5.0f);
        ls = std::max(1, std::min(ls, g_n_layer - 1));
        le = std::max(ls, std::min(le, g_n_layer - 1));

        std::map<std::string, float> str;
        if (s.contains("emotions")) {
            for (auto & [k, v] : s["emotions"].items()) {
                bool known = false;
                for (auto & e : g_emotions) known |= e.name == k;
                if (!known) return err("unknown emotion '" + k + "'");
                float f = v.get<float>();
                if (f != 0.0f) str[k] = f;
            }
        }
        std::string sig = "off";
        if (!str.empty() && gain != 0.0f) {
            char buf[64];
            snprintf(buf, sizeof(buf), "%d-%dx%g", ls, le, gain);
            sig = buf;
            for (auto & [k, v] : str) {
                snprintf(buf, sizeof(buf), "|%s=%g", k.c_str(), v);
                sig += buf;
            }
        }
        if (sig != g_steer_sig) {
            if (sig == "off") {
                llama_set_adapter_cvec(g_ctx, nullptr, 0, g_n_embd, 0, 0);
            } else {
                const float        scale = gain / (float) (le - ls + 1);
                std::vector<float> mix((size_t) g_n_embd * (g_n_layer - 1), 0.0f);
                for (auto & e : g_emotions) {
                    auto it = str.find(e.name);
                    if (it == str.end()) continue;
                    const float w = it->second * scale;
                    for (int il = ls; il <= le; il++) {
                        const size_t off = (size_t) g_n_embd * (il - 1);
                        for (int c = 0; c < g_n_embd; c++) mix[off + c] += w * e.data[off + c];
                    }
                }
                if (llama_set_adapter_cvec(g_ctx, mix.data(), mix.size(), g_n_embd, ls, le) != 0) {
                    return err("failed to apply control vector");
                }
            }
            g_steer_sig = sig;
        }
        return ret({ { "ok", true }, { "signature", sig } });
    } catch (const std::exception & e) {
        return err(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE int ew_count_tokens(const char * messages_json) {
    try {
        if (!g_ctx) return -1;
        auto chat = render(parse_messages(json::parse(messages_json)), false);
        return (int) common_tokenize(g_vocab, chat.prompt.str(), true, true).size();
    } catch (...) {
        return -1;
    }
}

EMSCRIPTEN_KEEPALIVE const char * ew_start(const char * request_json) {
    try {
        if (!g_ctx) return err("load the model first");
        gen_reset();
        json rq    = json::parse(request_json);
        bool think = rq.value("think", false);

        auto chat = render(parse_messages(rq.at("messages")), think);
        const std::string prompt = chat.prompt.str();
        g_gen.toks = common_tokenize(g_vocab, prompt, true, true);
        if ((int) g_gen.toks.size() >= g_n_ctx - 8) {
            return ret({ { "error", "prompt is " + std::to_string(g_gen.toks.size()) + " tokens, context is " +
                                        std::to_string(g_n_ctx) },
                         { "overflow", true } });
        }

        // reuse the KV cache only if it was computed under the same steering and is a strict prefix
        size_t reuse = 0;
        if (g_cached_sig == g_steer_sig && !g_cached_tokens.empty() && g_cached_tokens.size() < g_gen.toks.size() &&
            std::equal(g_cached_tokens.begin(), g_cached_tokens.end(), g_gen.toks.begin())) {
            reuse = g_cached_tokens.size();
        } else {
            llama_memory_clear(llama_get_memory(g_ctx), true);
            g_cached_tokens.clear();
        }
        g_cached_sig  = g_steer_sig;
        g_gen.reused    = reuse;
        g_gen.prefilled = reuse;

        // sampler
        float temp = rq.value("temperature", 0.7f), top_p = rq.value("top_p", 0.9f), min_p = rq.value("min_p", 0.0f);
        int   top_k = rq.value("top_k", 40);
        float rep   = rq.value("repeat_penalty", 1.05f);
        llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (rep != 1.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_penalties(llama_vocab_n_tokens(g_vocab), 64, rep, 0.0f, 0.0f));
        }
        // DRY: penalizes extending any phrase that already occurred, which stops the "I can't. I can't. ..."
        // loops strong steering pushes models into
        const float dry = rq.value("dry_multiplier", 0.8f);
        if (dry > 0.0f) {
            static const char * breakers[] = { "\n", ":", "\"", "*" };
            llama_sampler_chain_add(smpl, llama_sampler_init_dry(g_vocab, dry, rq.value("dry_base", 1.75f), rq.value("dry_allowed_length", 2),
                                                                 rq.value("dry_last_n", 512), breakers, 4));
        }
        if (temp <= 0.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        } else {
            if (top_k > 0) llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
            if (top_p < 1.0f) llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
            if (min_p > 0.0f) llama_sampler_chain_add(smpl, llama_sampler_init_min_p(min_p, 1));
            llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
            llama_sampler_chain_add(smpl, llama_sampler_init_dist(rq.value("seed", (uint32_t) LLAMA_DEFAULT_SEED)));
        }
        g_gen.smpl = smpl;

        router & rt = g_gen.rt;
        rt.start_tag = chat.supports_thinking ? (chat.thinking_start_tag.empty() ? "<think>" : chat.thinking_start_tag) : "";
        rt.end_tags  = chat.thinking_end_tags;
        if (rt.end_tags.empty()) rt.end_tags.push_back("</think>");
        for (auto & s : chat.additional_stops) rt.stops.push_back(s);
        if (think && !rt.start_tag.empty()) {
            std::string tr = prompt;
            while (!tr.empty() && isspace((unsigned char) tr.back())) tr.pop_back();
            if (tr.size() >= rt.start_tag.size() &&
                tr.compare(tr.size() - rt.start_tag.size(), rt.start_tag.size(), rt.start_tag) == 0) {
                rt.thinking = true;
            }
        }

        int np      = rq.value("num_predict", 512);
        g_gen.limit = np < 0 ? g_n_ctx : np;
        g_gen.think_budget = rq.value("think_budget", 0);
        g_gen.t0    = clk::now();
        g_gen.active = true;
        return ret({ { "ok", true }, { "n_prompt", g_gen.toks.size() }, { "n_reused", reuse } });
    } catch (const std::exception & e) {
        return err(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE void ew_abort() { g_gen.abort = true; }

static const char * finish(const std::string & reason) {
    json out = { { "t", "done" }, { "reason", reason } };
    if (reason != "abort") {
        auto [th, co] = g_gen.rt.feed("", true);
        out["th"] = th;
        out["co"] = co;
    }
    const auto  t2     = clk::now();
    const double pre_s = std::chrono::duration<double>(g_gen.t1 - g_gen.t0).count();
    const double gen_s = std::chrono::duration<double>(t2 - g_gen.t1).count();
    out["stats"] = { { "prompt_eval_count", g_gen.toks.size() - g_gen.reused },
                     { "prompt_eval_cached_count", g_gen.reused },
                     { "eval_count", g_gen.n_gen },
                     { "prompt_tps", (g_gen.toks.size() - g_gen.reused) / (pre_s + 1e-9) },
                     { "eval_tps", g_gen.n_gen / (gen_s + 1e-9) },
                     { "context_used", g_cached_tokens.size() } };
    if (g_gen.smpl) llama_sampler_free(g_gen.smpl);
    g_gen.smpl   = nullptr;
    g_gen.active = false;
    return ret(out);
}

EMSCRIPTEN_KEEPALIVE const char * ew_step() {
    try {
        if (!g_gen.active) return err("no generation in progress");
        if (g_gen.abort) {
            if (!g_gen.prefill_done) {
                // half-filled cache: keep only what was fully decoded
                g_cached_tokens.assign(g_gen.toks.begin(), g_gen.toks.begin() + g_gen.prefilled);
            }
            return finish("abort");
        }

        // prompt processing, one batch per step
        if (!g_gen.prefill_done) {
            const size_t n = std::min<size_t>(g_n_batch, g_gen.toks.size() - g_gen.prefilled);
            if (n > 0) {
                if (!decode(g_gen.toks.data() + g_gen.prefilled, (int) n)) {
                    llama_memory_clear(llama_get_memory(g_ctx), true);
                    g_cached_tokens.clear();
                    g_gen.active = false;
                    return err("prompt decode failed");
                }
                g_gen.prefilled += n;
            }
            if (g_gen.prefilled >= g_gen.toks.size()) {
                g_gen.prefill_done = true;
                g_cached_tokens    = g_gen.toks;
                g_gen.t1           = clk::now();
            }
            return ret({ { "t", "prefill" }, { "done", g_gen.prefilled }, { "total", g_gen.toks.size() } });
        }

        // generate one token (may produce no visible text yet; loop until text or end)
        for (;;) {
            if (g_gen.n_gen >= g_gen.limit || (int) g_cached_tokens.size() >= g_n_ctx - 1) return finish("length");
            const llama_token id = llama_sampler_sample(g_gen.smpl, g_ctx, -1);
            if (llama_vocab_is_eog(g_vocab, id)) return finish("stop");
            g_gen.n_gen++;
            auto [th, co] = g_gen.rt.feed(common_token_to_piece(g_vocab, id, false), false);
            if (g_gen.rt.stopped) {
                json out = json::parse(finish("stop"));
                out["th"] = th + out.value("th", "");
                out["co"] = co + out.value("co", "");
                return ret(out);
            }
            if (!decode(&id, 1)) {
                g_gen.active = false;
                return err("decode failed");
            }
            g_cached_tokens.push_back(id);
            // thinking budget: past it, close the thinking block for the model so it has to answer
            if (g_gen.rt.thinking && g_gen.think_budget > 0 && ++g_gen.n_think >= g_gen.think_budget &&
                !g_gen.rt.end_tags.empty()) {
                const std::string        tag  = "\n" + g_gen.rt.end_tags[0] + "\n\n";
                std::vector<llama_token> ttok = common_tokenize(g_vocab, tag, false, true);
                if (!ttok.empty() && (int) g_cached_tokens.size() + (int) ttok.size() < g_n_ctx - 1) {
                    if (!decode(ttok.data(), (int) ttok.size())) {
                        g_gen.active = false;
                        return err("decode failed");
                    }
                    g_cached_tokens.insert(g_cached_tokens.end(), ttok.begin(), ttok.end());
                    g_gen.n_gen += (int) ttok.size();
                    auto [th2, co2] = g_gen.rt.feed(tag, false);
                    th += th2;
                    co += co2;
                }
            }
            if (!th.empty() || !co.empty()) return ret({ { "t", "tok" }, { "th", th }, { "co", co } });
        }
    } catch (const std::exception & e) {
        g_gen.active = false;
        return err(e.what());
    }
}

EMSCRIPTEN_KEEPALIVE void ew_reset_cache() {
    if (!g_ctx) return;
    llama_memory_clear(llama_get_memory(g_ctx), true);
    g_cached_tokens.clear();
}

}  // extern "C"
