// Dumps the Looped Qwen4 hyper-connection tensors of a real forward pass.
//
// Every tensor named "loop_*" by the graph builder is written as raw f32 plus a
// manifest, so tools/loop_parity.py can recompute the loop maths from the
// adapter weights and compare. Also dumps the final logits.
//
// With --ops-only the base model is not loaded: the same loop op helpers run on
// synthetic inputs against the adapter GGUF, so a parity iteration takes
// seconds instead of a full forward pass.

#include "common.h"
#include "llama.h"
#include "arg.h"

#include "ggml-cpu.h"
#include "gguf.h"

#include "../../src/models/loop_ops.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>

struct dump_ctx {
    std::string dir;
    FILE * manifest = nullptr;
    int    idx      = 0;
    bool   first    = true;
    int    eval     = 0;
    std::set<std::string> seen;
    std::vector<int>      eval_counts;
};

static void dump_tensor(dump_ctx & d, const ggml_tensor * t) {
    const std::string name = t->name[0] ? std::string(t->name) : std::string("<unnamed>");
    if (name.rfind("loop_", 0) != 0) {
        return;
    }
    // only f32 is dumped: the element-wise path below assumes float elements.
    if (t->type != GGML_TYPE_F32) {
        fprintf(stderr, "warning: skipping %s: unsupported dtype %s\n", name.c_str(), ggml_type_name(t->type));
        return;
    }
    // a repeated name means the graph was evaluated again: same-named tensors
    // from different evals must not be mixed in the dump.
    if (!d.seen.insert(name).second) {
        d.eval++;
        d.seen.clear();
        d.seen.insert(name);
    }
    while ((int) d.eval_counts.size() <= d.eval) {
        d.eval_counts.push_back(0);
    }
    d.eval_counts[d.eval]++;

    const int idx = d.idx++;
    char file[64];
    snprintf(file, sizeof(file), "%04d.bin", idx);
    const std::string path = d.dir + "/" + file;

    std::vector<float> buf(ggml_nelements(t));
    if (ggml_is_contiguous(t)) {
        // plain ggml contexts have no backend buffer; read their host memory directly
        if (t->buffer || (t->view_src && t->view_src->buffer)) {
            ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
        } else {
            memcpy(buf.data(), t->data, buf.size() * sizeof(float));
        }
    } else {
        // non-contiguous view: read one element at a time honoring the strides.
        // the CPU backend keeps t->data in host memory.
        const char * base = static_cast<const char *>(t->data);
        size_t n = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
            for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
                for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                        const size_t off = i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                        memcpy(&buf[n++], base + off, sizeof(float));
                    }
                }
            }
        }
    }
    FILE * f = fopen(path.c_str(), "wb");
    fwrite(buf.data(), sizeof(float), buf.size(), f);
    fclose(f);

    fprintf(d.manifest, "%s{\"name\": \"%s#%d\", \"shape\": [%lld, %lld, %lld], \"file\": \"%s\", \"eval\": %d}",
            d.first ? "" : ",\n  ", name.c_str(), idx,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], file, d.eval);
    d.first = false;
}

// The common args of this example do not register -o/--output, so the dump
// directory is taken from the first positional argument. Strip it from argv
// before the common parser, which rejects unknown positional arguments.
// --ops-only is handled here too: it is local to this tool.
static std::string take_dump_dir(int & argc, char ** argv, common_params & params, bool & ops_only) {
    common_params_context ctx = common_params_parser_init(params, LLAMA_EXAMPLE_COMMON);

    std::map<std::string, int> n_values;
    for (const auto & opt : ctx.options) {
        const int n = opt.handler_str_str ? 2 : (opt.handler_int || opt.handler_string) ? 1 : 0;
        for (const char * a : opt.args) {
            n_values[a] = n;
        }
        for (const char * a : opt.args_neg) {
            n_values[a] = 0;
        }
    }

    std::string dir;
    std::vector<char *> filtered;
    filtered.push_back(argv[0]);
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg.rfind("--", 0) == 0) {
            std::replace(arg.begin(), arg.end(), '_', '-');
        }
        if (arg == "--ops-only") {
            ops_only = true;
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            filtered.push_back(argv[i]);
            const auto it = n_values.find(arg);
            const int n = it == n_values.end() ? 0 : it->second;
            for (int k = 0; k < n && i + 1 < argc; k++) {
                filtered.push_back(argv[++i]);
            }
        } else if (dir.empty()) {
            dir = argv[i];
        } else {
            filtered.push_back(argv[i]);
        }
    }

    argc = (int) filtered.size();
    for (int i = 0; i < argc; i++) {
        argv[i] = filtered[i];
    }
    return dir;
}

// Deterministic pseudo-random fill, reproduced element-for-element by
// tools/loop_parity.py. Top 24 bits of an LCG step, mapped to [-1, 1).
static constexpr uint32_t SYNTH_MUL  = 1664525u;
static constexpr uint32_t SYNTH_ADD  = 1013904223u;
static constexpr uint32_t SYNTH_SALT = 2654435761u;

static float synth_value(uint64_t i, uint32_t salt) {
    const uint32_t x = (uint32_t) i * SYNTH_MUL + SYNTH_ADD + salt * SYNTH_SALT;
    const uint32_t m = x >> 8;
    return (float) m * (1.0f / 8388608.0f) - 1.0f;
}

static ggml_tensor * synth_tensor(
        ggml_context * ctx, int64_t d, int64_t hc, int64_t nt, uint32_t salt, const char * name) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, hc, nt);
    float * data = (float *) t->data;
    for (int64_t i = 0; i < ggml_nelements(t); i++) {
        data[i] = synth_value((uint64_t) i, salt);
    }
    ggml_set_name(t, name);
    return t;
}

static uint32_t synth_salt_mixer_in (int p, int il) { return 1000u * (uint32_t) p + 100u + (uint32_t) il; }
static uint32_t synth_salt_mixer_msg(int p, int il) { return 1000u * (uint32_t) p + 200u + (uint32_t) il; }

struct ops_mixer {
    ggml_tensor * norm = nullptr;
    ggml_tensor * a    = nullptr;
    ggml_tensor * b    = nullptr;
    std::map<uint32_t, ggml_tensor *> gamma;
    std::map<uint32_t, ggml_tensor *> dkappa;
};

struct ops_adapter {
    ggml_context * ctx = nullptr;
    int64_t d  = 0;
    int64_t hc = 0;
    int64_t nt = 3;
    float   eps   = 1e-6f;
    uint32_t n_passes   = 1;
    uint32_t core_start = 0;
    std::vector<int> mixer_layers;
    ggml_tensor * we_norm_s = nullptr;
    ggml_tensor * we_norm_a = nullptr;
    ggml_tensor * we_a      = nullptr;
    ggml_tensor * we_b      = nullptr;
    std::map<uint32_t, ggml_tensor *> we_gs;
    std::map<uint32_t, ggml_tensor *> we_gm;
    std::map<int, ops_mixer> mixers;
};

static bool gguf_get_u32(gguf_context * g, const std::string & key, uint32_t & out) {
    const int k = gguf_find_key(g, key.c_str());
    if (k < 0) {
        return false;
    }
    switch (gguf_get_kv_type(g, k)) {
        case GGUF_TYPE_UINT32: out = gguf_get_val_u32(g, k); return true;
        case GGUF_TYPE_INT32: {
            const int32_t v = gguf_get_val_i32(g, k);
            if (v < 0) {
                return false;
            }
            out = (uint32_t) v;
            return true;
        }
        default:
            return false;
    }
}

static bool load_ops_adapter(const std::string & path, ops_adapter & o) {
    ggml_context * wctx = nullptr;
    gguf_init_params ip = { /*.no_alloc =*/ false, /*.ctx =*/ &wctx };
    gguf_context * g = gguf_init_from_file(path.c_str(), ip);
    if (!g) {
        fprintf(stderr, "cannot load adapter %s\n", path.c_str());
        return false;
    }

    bool ok = true;
    const int ka = gguf_find_key(g, "general.architecture");
    if (ka < 0 || gguf_get_kv_type(g, ka) != GGUF_TYPE_STRING) {
        fprintf(stderr, "adapter %s: missing general.architecture\n", path.c_str());
        ok = false;
    }
    const std::string arch = ok ? gguf_get_val_str(g, ka) : "";
    auto key = [&](const char * suffix) { return arch + "." + suffix; };

    uint32_t d = 0, n_passes = 0, core_start = 0;
    if (ok && (!gguf_get_u32(g, key("embedding_length"), d) ||
               !gguf_get_u32(g, key("loop.n_passes"),    n_passes) ||
               !gguf_get_u32(g, key("loop.core_start"),  core_start))) {
        fprintf(stderr, "adapter %s: missing loop metadata\n", path.c_str());
        ok = false;
    }
    o.d          = d;
    o.n_passes   = n_passes;
    o.core_start = core_start;

    const int km = gguf_find_key(g, key("loop.mixer_layers").c_str());
    if (ok && (km < 0 || gguf_get_kv_type(g, km) != GGUF_TYPE_ARRAY ||
               gguf_get_arr_type(g, km) != GGUF_TYPE_INT32)) {
        fprintf(stderr, "adapter %s: missing loop.mixer_layers\n", path.c_str());
        ok = false;
    }
    if (ok) {
        const uint32_t n = gguf_get_arr_n(g, km);
        const int32_t * layers = (const int32_t *) gguf_get_arr_data(g, km);
        for (uint32_t i = 0; i < n; i++) {
            o.mixer_layers.push_back(layers[i]);
        }
    }

    auto src = [&](const std::string & name) -> ggml_tensor * {
        return ggml_get_tensor(wctx, name.c_str());
    };
    auto take = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * s = src(name);
        if (!s || s->type != GGML_TYPE_F32) {
            fprintf(stderr, "adapter %s: missing f32 tensor %s\n", path.c_str(), name.c_str());
            ok = false;
            return nullptr;
        }
        ggml_tensor * t = ggml_new_tensor(o.ctx, s->type, GGML_MAX_DIMS, s->ne);
        memcpy(t->data, s->data, ggml_nbytes(s));
        return t;
    };

    if (ok) {
        ggml_tensor * ns = src("blk." + std::to_string(core_start) + ".loop_we.norm_s.weight");
        if (!ns || ns->type != GGML_TYPE_F32 || ns->ne[0] % d != 0) {
            fprintf(stderr, "adapter %s: bad loop_we.norm_s.weight\n", path.c_str());
            ok = false;
        } else {
            o.hc = ns->ne[0] / d;
        }
    }

    if (ok) {
        const std::string we = "blk." + std::to_string(core_start) + ".loop_we.";
        o.we_norm_s = take(we + "norm_s.weight");
        o.we_norm_a = take(we + "norm_a.weight");
        o.we_a      = take(we + "a.weight");
        o.we_b      = take(we + "b.weight");
        for (uint32_t p = 1; p < o.n_passes; p++) {
            o.we_gs[p] = take(we + "gs.p" + std::to_string(p));
            o.we_gm[p] = take(we + "gm.p" + std::to_string(p));
        }
        for (int il : o.mixer_layers) {
            const std::string mx = "blk." + std::to_string(il) + ".loop_mixer.";
            ops_mixer m;
            m.norm = take(mx + "norm.weight");
            m.a    = take(mx + "a.weight");
            m.b    = take(mx + "b.weight");
            for (uint32_t p = 1; p < o.n_passes; p++) {
                m.gamma[p]  = take(mx + "gamma.p"  + std::to_string(p));
                m.dkappa[p] = take(mx + "dkappa.p" + std::to_string(p));
            }
            o.mixers[il] = std::move(m);
        }

        // the loader stores the vector weights as [n_embd, hc]; the GGUF keeps
        // them flat, so restore the stream layout before ggml_repeat sees them.
        auto to_streams = [&](ggml_tensor * t) {
            return t ? ggml_reshape_2d(o.ctx, t, d, o.hc) : nullptr;
        };
        o.we_norm_s = to_streams(o.we_norm_s);
        o.we_norm_a = to_streams(o.we_norm_a);
        for (auto & kv : o.we_gs) {
            kv.second = to_streams(kv.second);
        }
        for (auto & kv : o.we_gm) {
            kv.second = to_streams(kv.second);
        }
        for (auto & kv : o.mixers) {
            kv.second.norm = to_streams(kv.second.norm);
            for (auto & g : kv.second.gamma) {
                g.second = to_streams(g.second);
            }
            for (auto & g : kv.second.dkappa) {
                g.second = to_streams(g.second);
            }
        }
    }

    gguf_free(g);
    ggml_free(wctx);
    return ok;
}

static int run_ops_only(const std::string & adapter_path, const std::string & dir, int n_threads) {
    dump_ctx d;
    d.dir = dir;
    d.manifest = fopen((dir + "/manifest.json").c_str(), "w");
    if (!d.manifest) {
        fprintf(stderr, "cannot write to %s\n", dir.c_str());
        return 1;
    }
    fprintf(d.manifest, "{\"tensors\": [\n  ");

    ggml_init_params ip = {
        /*.mem_size   =*/ 256ull * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(ip);

    ops_adapter o;
    o.ctx = ctx;
    int ret = 0;
    if (!load_ops_adapter(adapter_path, o)) {
        ret = 1;
    } else {
        const int64_t dim = o.d, hc = o.hc, nt = o.nt;

        ggml_tensor * anchor = synth_tensor(ctx, dim, hc, nt, 11, "loop_we_anchor.p0");
        ggml_tensor * prev   = synth_tensor(ctx, dim, hc, nt, 12, "loop_we_prev.p0");

        std::vector<ggml_tensor *> dump;
        std::vector<ggml_tensor *> roots;
        dump.push_back(anchor);
        dump.push_back(prev);

        ggml_tensor * we_prev = prev;
        for (uint32_t p = 1; p < o.n_passes; p++) {
            const loop_we_tensors w = {
                o.we_norm_s, o.we_norm_a, o.we_a, o.we_b, o.we_gs[p], o.we_gm[p],
            };
            loop_we_ops ops = loop_ops_build_we(ctx, anchor, we_prev, w, dim, hc, nt, o.eps);
            ggml_format_name(ops.ns,      "loop_we_ns.p%u", p);
            ggml_format_name(ops.na,      "loop_we_na.p%u", p);
            ggml_format_name(ops.s_hat,   "loop_we_shat.p%u", p);
            ggml_format_name(ops.cat,     "loop_we_cat.p%u", p);
            ggml_format_name(ops.delta,   "loop_we_delta.p%u", p);
            ggml_format_name(ops.delta_s, "loop_we_delta_s.p%u", p);
            ggml_format_name(ops.out,     "loop_we_out.p%u", p);
            dump.push_back(ops.ns);
            dump.push_back(ops.na);
            dump.push_back(ops.s_hat);
            dump.push_back(ops.cat);
            dump.push_back(ops.delta);
            dump.push_back(ops.delta_s);
            dump.push_back(ops.out);
            roots.push_back(ops.out);
            we_prev = ops.out;
        }

        for (uint32_t p = 1; p < o.n_passes; p++) {
            for (int il : o.mixer_layers) {
                ggml_tensor * x = synth_tensor(ctx, dim, hc, nt, synth_salt_mixer_in(p, il),
                        ("loop_mixer_in.p" + std::to_string(p) + "-" + std::to_string(il)).c_str());
                ggml_tensor * m = synth_tensor(ctx, dim, hc, nt, synth_salt_mixer_msg(p, il),
                        ("loop_mixer_prev.p" + std::to_string(p) + "-" + std::to_string(il)).c_str());

                const ops_mixer & mw = o.mixers[il];
                const loop_mixer_tensors w = {
                    mw.norm, mw.a, mw.b, mw.gamma.at(p), mw.dkappa.at(p),
                };
                loop_mixer_ops ops = loop_ops_build_mixer(ctx, x, m, w, dim, hc, nt, o.eps);
                ggml_format_name(ops.u,       "loop_mixer_u.p%u-%d", p, il);
                ggml_format_name(ops.delta,   "loop_mixer_delta.p%u-%d", p, il);
                ggml_format_name(ops.delta_s, "loop_mixer_delta_s.p%u-%d", p, il);
                ggml_format_name(ops.out,     "loop_mixer.p%u-%d", p, il);
                dump.push_back(x);
                dump.push_back(m);
                dump.push_back(ops.u);
                dump.push_back(ops.delta);
                dump.push_back(ops.delta_s);
                dump.push_back(ops.out);
                roots.push_back(ops.out);
            }
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        for (ggml_tensor * t : roots) {
            ggml_build_forward_expand(gf, t);
        }
        if (ggml_graph_compute_with_ctx(ctx, gf, n_threads) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "ops graph failed\n");
            ret = 1;
        } else {
            for (ggml_tensor * t : dump) {
                dump_tensor(d, t);
            }
        }
    }

    fprintf(d.manifest, "\n]}\n");
    fclose(d.manifest);
    ggml_free(ctx);
    printf("dumped %d loop tensors to %s\n", d.idx, dir.c_str());
    return ret;
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_predict = 0;
    bool ops_only = false;
    std::string dir = take_dump_dir(argc, argv, params, ops_only);
    if (ops_only) {
        std::string adapter;
        for (int i = 1; i < argc; i++) {
            std::string arg = argv[i];
            std::replace(arg.begin(), arg.end(), '_', '-');
            if (arg == "--loop-adapter" && i + 1 < argc) {
                adapter = argv[++i];
            }
        }
        if (dir.empty() || adapter.empty()) {
            fprintf(stderr, "usage: %s --loop-adapter a.gguf --ops-only dump-dir\n", argv[0]);
            return 1;
        }
        if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
            fprintf(stderr, "cannot create %s: %s\n", dir.c_str(), strerror(errno));
            return 1;
        }
        common_init();
        const int n_threads = params.cpuparams.n_threads > 0 ? params.cpuparams.n_threads : 4;
        return run_ops_only(adapter, dir, n_threads);
    }

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (dir.empty()) {
        dir = params.out_file;
    }

    if (dir.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf --loop-adapter a.gguf -p prompt dump-dir\n", argv[0]);
        return 1;
    }
    if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "cannot create %s: %s\n", dir.c_str(), strerror(errno));
        return 1;
    }
    common_init();

    dump_ctx d;
    d.dir = dir;
    d.manifest = fopen((dir + "/manifest.json").c_str(), "w");
    if (!d.manifest) {
        fprintf(stderr, "cannot write to %s\n", dir.c_str());
        return 1;
    }
    fprintf(d.manifest, "{\"tensors\": [\n  ");

    params.cb_eval = [](ggml_tensor * t, bool ask, void * ud) -> bool {
        auto & d = *static_cast<dump_ctx *>(ud);
        if (!ask) {
            dump_tensor(d, t);
        }
        return true;
    };
    params.cb_eval_user_data = &d;

    llama_backend_init();
    llama_model_params mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }
    llama_context_params cparams = common_context_params_to_llama(params);
    cparams.n_ctx = 512;
    llama_context * ctx = llama_init_from_model(model, cparams);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(vocab, params.prompt, true, true);
    llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
    if (llama_decode(ctx, batch) != 0) {
        fprintf(stderr, "decode failed\n");
        return 1;
    }

    const float * logits = llama_get_logits_ith(ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    FILE * lf = fopen((dir + "/logits.bin").c_str(), "wb");
    fwrite(logits, sizeof(float), n_vocab, lf);
    fclose(lf);

    fprintf(d.manifest, "\n]}\n");
    fclose(d.manifest);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    printf("dumped %d loop tensors to %s\n", d.idx, dir.c_str());
    fprintf(stderr, "loop dump: %d evals, tensors per eval:", (int) d.eval_counts.size());
    for (size_t i = 0; i < d.eval_counts.size(); i++) {
        fprintf(stderr, " %d:%d", (int) i, d.eval_counts[i]);
    }
    fprintf(stderr, "\n");
    return 0;
}
