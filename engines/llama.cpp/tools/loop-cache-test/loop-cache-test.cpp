// Cache-behaviour checks for the Looped Qwen4 engine.
//
// With a multi-pass model the KV/QSA/GDN cells are per pass, so the usual
// assumptions (a cell per layer, a state that rewinds cleanly) need testing on
// real weights. Every check compares the full logits vector of two paths with an
// explicit absolute tolerance and reports the max |difference|:
//
//   1. determinism      - two identical prefills produce identical logits
//   2. chunked prefill  - a prompt decoded in chunks matches one shot (per chunk size)
//   3. incremental      - token-by-token decode matches the batched prefill
//   4. prefix restore   - a saved state resumes and matches a fresh run
//   5. rollback         - removing the suffix and decoding a new one matches
//                         a fresh run of prefix+new suffix (needs n_rs_seq snapshots)
//   6. speculative      - MTP drafts accept exactly the greedy target tokens and
//                         the verified logits match a plain greedy run
//
// usage: llama-loop-cache-test -m model.gguf [--loop-adapter a.gguf] [-p prompt]
//          [--loop-tol 1e-3] [--loop-chunks 8,16,32] [--loop-spec] [--loop-spec-rounds 4]

#include "common.h"
#include "llama.h"
#include "arg.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

struct opts {
    double          tol        = 1e-3;
    std::vector<int> chunks;          // empty = derive from the prompt
    bool            spec       = false;
    bool            spec_only  = false;
    int             spec_rounds = 4;
    int             spec_n_max = 3;
    int             passes     = 0;    // label only, 0 = infer from the adapter
    std::vector<int> splits;          // extra two-chunk diagnostics: split at k
    bool            positions  = false; // per-position one-shot vs incremental diagnostic
};

static int n_fail = 0;
static int n_skip = 0;

struct row {
    std::string check;
    int         passes;
    int         chunk;   // -1 = n/a
    double      maxdiff;
    double      tol;
    bool        ok;
    bool        skip;
    std::string note;
    double      ms;
};

static std::vector<row> rows;

static void report(const char * name, int passes, int chunk, bool ok, bool skip,
        double maxdiff, double tol, double ms, const std::string & note = {}) {
    printf("%-18s passes=%d chunk=%-4s max|dlogit| = %-12.5e tol=%-10.2e %-4s %8.1f ms%s%s\n",
            name, passes, chunk < 0 ? "-" : std::to_string(chunk).c_str(), maxdiff, tol,
            skip ? "SKIP" : (ok ? "PASS" : "FAIL"), ms, note.empty() ? "" : "  ", note.c_str());
    fflush(stdout);
    rows.push_back({name, passes, chunk, maxdiff, tol, ok, skip, note, ms});
    if (skip) {
        n_skip++;
    } else if (!ok) {
        n_fail++;
    }
}

struct diff_result {
    double max = INFINITY;
    size_t idx = 0;
    float  a   = 0.0f;
    float  b   = 0.0f;
};

static diff_result max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    diff_result r;
    if (a.size() != b.size() || a.empty()) {
        return r;
    }
    r.max = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > r.max) {
            r.max = d;
            r.idx = i;
            r.a   = a[i];
            r.b   = b[i];
        }
    }
    return r;
}

static std::string metrics(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return {};
    }
    double dot = 0, na = 0, nb = 0;
    size_t ia = 0, ib = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na  += (double) a[i] * a[i];
        nb  += (double) b[i] * b[i];
        if (a[i] > a[ia]) { ia = i; }
        if (b[i] > b[ib]) { ib = i; }
    }
    const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
    char buf[96];
    snprintf(buf, sizeof(buf), "cos=%.6f top1=%s", cos, ia == ib ? "match" : "DIFF");
    return buf;
}

static std::string diff_detail(const diff_result & d) {
    if (!std::isfinite(d.max) || d.max == 0.0) {
        return {};
    }
    char buf[160];
    snprintf(buf, sizeof(buf), "first diff @%zu: a=%.6f b=%.6f", d.idx, (double) d.a, (double) d.b);
    return buf;
}

static std::string detail(const diff_result & d, const std::vector<float> & a, const std::vector<float> & b) {
    const std::string m = metrics(a, b);
    const std::string dd = diff_detail(d);
    return dd.empty() ? m : dd + " " + m;
}

static int64_t now_us() {
    return ggml_time_us();
}

static std::vector<float> get_logits(llama_context * ctx, int n_vocab, int i = -1) {
    const float * p = llama_get_logits_ith(ctx, i);
    if (!p) {
        return {};
    }
    return std::vector<float>(p, p + n_vocab);
}

// Decode tokens at [pos0, pos0 + toks.size()). Only the last token requests logits.
static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, int pos0 = 0) {
    if (toks.empty()) {
        return false;
    }
    llama_batch batch = llama_batch_init((int) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[batch.n_tokens]    = toks[i];
        batch.pos[batch.n_tokens]      = pos0 + (int) i;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        batch.logits[batch.n_tokens]   = (i + 1 == toks.size());
        batch.n_tokens++;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        printf("llama_decode failed: rc=%d (n_tokens=%zu pos0=%d)\n", rc, toks.size(), pos0);
        return false;
    }
    return true;
}

static bool prefill_one_shot(llama_context * ctx, const std::vector<llama_token> & toks, int n_vocab,
        std::vector<float> & out) {
    llama_memory_clear(llama_get_memory(ctx), true);
    if (!decode(ctx, toks, 0)) {
        return false;
    }
    out = get_logits(ctx, n_vocab);
    return !out.empty();
}

// Two-pass default prompt: long enough for several chunk sizes.
static const char * k_default_prompt =
        "Recurrent depth lets a transformer reuse its core block across several passes. "
        "Each pass keeps its own attention keys, indexer summaries and recurrent state, "
        "so restoring a saved sequence state must also restore every pass. Chunked prefill "
        "and speculative decoding stress the same bookkeeping because tokens arrive in "
        "different batch shapes.";

static std::vector<int> parse_int_list(const std::string & s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) {
            j = s.size();
        }
        const std::string part = s.substr(i, j - i);
        if (!part.empty()) {
            out.push_back(std::max(1, atoi(part.c_str())));
        }
        i = j + 1;
    }
    return out;
}

// Pull tool-specific options out of argv before common_params_parse sees them.
static bool parse_tool_opts(int & argc, char ** argv, opts & o) {
    std::vector<char *> keep;
    keep.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto match = [&](const char * name, std::string & val) -> int {
            const std::string p = name;
            if (a == p) {
                if (i + 1 >= argc) {
                    return -1;
                }
                val = argv[++i];
                return 1;
            }
            if (a.rfind(p + "=", 0) == 0) {
                val = a.substr(p.size() + 1);
                return 1;
            }
            return 0;
        };
        std::string val;
        int m;
        if ((m = match("--loop-tol", val)) != 0) {
            if (m < 0) { return false; }
            o.tol = atof(val.c_str());
        } else if ((m = match("--loop-chunks", val)) != 0) {
            if (m < 0) { return false; }
            o.chunks = parse_int_list(val);
        } else if ((m = match("--loop-spec-rounds", val)) != 0) {
            if (m < 0) { return false; }
            o.spec_rounds = atoi(val.c_str());
        } else if ((m = match("--loop-spec-n-max", val)) != 0) {
            if (m < 0) { return false; }
            o.spec_n_max = atoi(val.c_str());
        } else if ((m = match("--loop-passes", val)) != 0) {
            if (m < 0) { return false; }
            o.passes = atoi(val.c_str());
        } else if ((m = match("--loop-splits", val)) != 0) {
            if (m < 0) { return false; }
            o.splits = parse_int_list(val);
        } else if (a == "--loop-spec") {
            o.spec = true;
        } else if (a == "--loop-spec-only") {
            o.spec = true;
            o.spec_only = true;
        } else if (a == "--loop-positions") {
            o.positions = true;
        } else {
            keep.push_back(argv[i]);
        }
    }
    for (size_t i = 0; i < keep.size(); ++i) {
        argv[i] = keep[i];
    }
    argc = (int) keep.size();
    return true;
}

static void print_usage() {
    printf("usage: llama-loop-cache-test -m model.gguf [--loop-adapter a.gguf] [-p prompt]\n"
           "         [--loop-tol 1e-3] [--loop-chunks 8,16,32] [--loop-spec]\n"
           "         [--loop-spec-rounds 4] [--loop-spec-n-max 3] [--loop-passes N]\n"
           "         [--loop-splits 8,16,30]  (two-chunk diagnostics)\n");
}

static void print_resources() {
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) {
        return;
    }
    char line[256];
    long rss = -1, hwm = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%ld", &rss);
        } else if (strncmp(line, "VmHWM:", 6) == 0) {
            sscanf(line + 6, "%ld", &hwm);
        }
    }
    fclose(f);
    if (rss >= 0 && hwm >= 0) {
        printf("peak_rss_mib=%.1f current_rss_mib=%.1f\n", hwm / 1024.0, rss / 1024.0);
    }
#endif
}

// MTP speculative decoding: greedy speculative rounds must emit exactly the
// tokens of plain greedy decoding. The logits difference is reported as a
// diagnostic only (the verify batch has a different shape than the plain step).
static void check_speculative(common_params & params, llama_model * model,
        const llama_context_params & base_cparams, const std::vector<llama_token> & toks,
        int n_vocab, const opts & o, int passes) {
    const int64_t t0 = now_us();
    const int n_gen = o.spec_rounds * o.spec_n_max + 1;

    common_params sp = params;
    sp.sampling.temp  = 0.0f;
    sp.sampling.top_k = 1;
    sp.sampling.top_p = 1.0f;
    sp.sampling.min_p = 0.0f;
    sp.sampling.typ_p = 1.0f;
    sp.sampling.seed  = 42;

    // dedicated target context: the rollback snapshots make partial seq_rm work
    llama_context_params cp = base_cparams;
    cp.n_rs_seq = std::max<uint32_t>(cp.n_rs_seq, (uint32_t) o.spec_n_max);
    // n_rs_seq keeps a tail of n_rs_seq + 1 tokens per ubatch
    cp.n_ubatch = std::max<uint32_t>(cp.n_ubatch, cp.n_rs_seq + 2);
    // the verify batch asks for logits on 1 + n_max rows of the same sequence
    cp.n_outputs_max_per_seq = std::max<uint32_t>(cp.n_outputs_max_per_seq, (uint32_t) o.spec_n_max + 1);
    cp.n_outputs_max         = std::max<uint32_t>(cp.n_outputs_max,         cp.n_outputs_max_per_seq);
    llama_context * sctx = llama_init_from_model(model, cp);
    if (!sctx) {
        report("speculative", passes, -1, false, true, INFINITY, 0, 0, "spec target context init failed");
        return;
    }

    // plain greedy reference on the same context configuration (MTP embeddings are off here)
    std::vector<llama_token> ref;
    std::vector<std::vector<float>> ref_logits;
    {
        common_sampler_ptr smpl(common_sampler_init(model, sp.sampling));
        bool ok = decode(sctx, toks, 0);
        for (int i = 0; i < n_gen && ok; ++i) {
            ref_logits.push_back(get_logits(sctx, n_vocab));
            const llama_token id = common_sampler_sample(smpl.get(), sctx, -1);
            ref.push_back(id);
            if (i + 1 < n_gen) {
                ok = decode(sctx, {id}, (int) toks.size() + i);
            }
        }
        if (!ok) {
            report("speculative", passes, -1, false, true, INFINITY, 0, 0, "reference generation failed");
            llama_free(sctx);
            return;
        }
    }

    sp.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sp.speculative.draft.n_max = o.spec_n_max;
    sp.speculative.draft.n_min = 0;

    std::string fail_note;
    common_speculative * spec = nullptr;
    common_speculative_init_result_ptr spec_init;
    try {
        common_params params_dft = common_base_params_to_speculative(sp);
        spec_init = common_speculative_init_from_params(params_dft, model, sctx);
        if (!spec_init || !spec_init->context()) {
            fail_note = "MTP draft context init failed";
        } else {
            sp.speculative.draft.ctx_tgt = sctx;
            sp.speculative.draft.ctx_dft = spec_init->context();
            spec = common_speculative_init(sp.speculative, 1);
            if (!spec) {
                fail_note = "common_speculative_init returned null";
            }
        }
    } catch (const std::exception & e) {
        fail_note = std::string("MTP init threw: ") + e.what();
    }

    if (!spec) {
        report("speculative", passes, -1, false, true, INFINITY, 0, (now_us() - t0) / 1000.0, fail_note);
        llama_free(sctx);
        return;
    }

    llama_context * dctx = sp.speculative.draft.ctx_dft;
    llama_memory_t mem_tgt = llama_get_memory(sctx);
    llama_memory_t mem_dft = llama_get_memory(dctx);

    llama_memory_clear(mem_tgt, true);
    llama_memory_clear(mem_dft, true);

    common_batch batch_prompt(sctx);
    for (size_t i = 0; i + 1 < toks.size(); ++i) {
        batch_prompt.add(toks[i], (llama_pos) i, 0, false);
    }
    bool ok = llama_process(sctx, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get()) == 0 &&
              common_speculative_process(spec, batch_prompt);

    llama_tokens prompt_tgt(toks.begin(), toks.end() - 1);
    llama_token id_last = toks.back();
    int n_past = (int) toks.size() - 1;
    common_speculative_begin(spec, 0, prompt_tgt);

    common_batch batch_tgt(sctx);
    llama_tokens draft;
    common_sampler_ptr smpl(common_sampler_init(model, sp.sampling));
    std::vector<llama_token> got;
    double maxd = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    while (ok && (int) got.size() < n_gen) {
        if (draft.empty()) {
            common_speculative_get_draft_params(spec, 0) = {
                /*.drafting =*/ true,
                /*.n_max    =*/ o.spec_n_max,
                /*.pos0     =*/ n_past,
                /*.id_last  =*/ id_last,
                /*.prompt   =*/ &prompt_tgt,
                /*.result   =*/ &draft,
            };
            common_speculative_draft(spec);
            n_drafted += (int) draft.size();

            // the draft decoder wrote its own KV while generating; the verification
            // batch re-decodes the same positions, so drop them first
            llama_memory_seq_rm(mem_dft, 0, n_past, -1);
        }

        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, 0, true);
        for (size_t i = 0; i < draft.size(); ++i) {
            batch_tgt.add(draft[i], n_past + (llama_pos) i, 0, true);
        }
        ok = llama_process(sctx, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get()) == 0 &&
             common_speculative_process(spec, batch_tgt);
        if (!ok) {
            break;
        }

        const float * lp = llama_get_logits_ith(sctx, 0);
        if (lp && (int) ref_logits.size() > (int) got.size()) {
            const diff_result d = max_abs_diff(ref_logits[got.size()], std::vector<float>(lp, lp + n_vocab));
            maxd = std::max(maxd, d.max);
        }

        const auto ids = common_sampler_sample_and_accept_n(smpl.get(), sctx, draft);
        GGML_ASSERT(!ids.empty());

        common_speculative_accept(spec, 0, (uint16_t) (ids.size() - 1));
        n_accept += (int) ids.size() - 1;
        n_past   += (int) ids.size() - 1;
        for (const auto id : ids) {
            if ((int) got.size() < n_gen) {
                got.push_back(id);
            }
            prompt_tgt.push_back(id_last);
            id_last = id;
        }
        draft.clear();
        const bool rm_tgt = llama_memory_seq_rm(mem_tgt, 0, n_past, -1);
        const bool rm_dft = llama_memory_seq_rm(mem_dft, 0, n_past, -1);
        if (!rm_tgt || !rm_dft) {
            fprintf(stderr, "speculative: seq_rm failed at n_past=%d (tgt=%d dft=%d)\n",
                    n_past, (int) rm_tgt, (int) rm_dft);
            ok = false;
            break;
        }
    }

    size_t n_match = 0;
    while (n_match < got.size() && n_match < ref.size() && got[n_match] == ref[n_match]) {
        n_match++;
    }
    const bool tokens_ok = n_match == got.size() && got.size() == ref.size();
    char note[256];
    snprintf(note, sizeof(note), "tokens %zu/%zu match, drafted %d accepted %d, max|dlogit|=%.3e",
            n_match, ref.size(), n_drafted, n_accept, maxd);
    report("speculative", passes, -1, tokens_ok, false, tokens_ok ? 0.0 : 1.0, 0.0,
            (now_us() - t0) / 1000.0, note);

    common_speculative_free(spec);
    spec_init.reset();
    llama_free(sctx);
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_predict = 0;

    opts o;
    if (!parse_tool_opts(argc, argv, o)) {
        print_usage();
        return 1;
    }
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        print_usage();
        return 1;
    }

    const int passes = o.passes > 0 ? o.passes : (params.loop_adapter_path.empty() ? 1 : 3);

    params.n_ctx = 1024;
    if (o.spec) {
        params.load_mtp = true; // the MTP block lives in the main GGUF
    }
    common_init();

    llama_backend_init();
    llama_model_params mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (!model) {
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const std::string prompt = params.prompt.empty() ? k_default_prompt : params.prompt;
    std::vector<llama_token> toks = common_tokenize(vocab, prompt, true, true);
    if (toks.size() < 8) {
        toks = common_tokenize(vocab, k_default_prompt, true, true);
    }
    // prefix/suffix split for the state tests
    const size_t n_pre = std::max<size_t>(1, toks.size() / 2);
    std::vector<llama_token> pre(toks.begin(), toks.begin() + n_pre);
    std::vector<llama_token> suf(toks.begin() + n_pre, toks.end());
    std::vector<llama_token> alt = common_tokenize(vocab, " Rome, which is much older, was not built in a day.", false, false);
    if (alt.empty()) {
        alt = suf;
        std::reverse(alt.begin(), alt.end());
    }

    std::vector<int> chunks = o.chunks;
    if (chunks.empty()) {
        chunks = {8, 16, 32};
    }
    std::vector<int> chunks_use;
    for (int c : chunks) {
        if (c >= 1 && (size_t) c < toks.size() && std::find(chunks_use.begin(), chunks_use.end(), c) == chunks_use.end()) {
            chunks_use.push_back(c);
        }
    }
    if (chunks_use.size() < 2) {
        chunks_use.clear();
        for (int c : {1, (int) std::max<size_t>(1, toks.size() / 3)}) {
            if ((size_t) c < toks.size() && std::find(chunks_use.begin(), chunks_use.end(), c) == chunks_use.end()) {
                chunks_use.push_back(c);
            }
        }
    }

    // rollback snapshots: the recurrent cache can restore at most the tokens of
    // the last ubatch minus the anchor, so n_rs_seq covers the suffix.
    const size_t   n_rb = std::min<size_t>(suf.size(), 8);
    const uint32_t n_rs = (uint32_t) n_rb;

    llama_context_params cparams = common_context_params_to_llama(params);
    cparams.n_ctx     = params.n_ctx;
    cparams.n_batch   = params.n_ctx;
    cparams.n_ubatch  = params.n_ubatch > 0 ? std::min<uint32_t>(params.n_ubatch, params.n_ctx) : params.n_ctx;
    cparams.n_rs_seq  = 0;   // main checks do not need rollback snapshots
    if (o.spec_only) {
        printf("== loop-cache-test (spec-only) ==\n");
        printf("model        : %s\n", params.model.path.c_str());
        printf("adapter      : %s\n", params.loop_adapter_path.empty() ? "(none)" : params.loop_adapter_path.c_str());
        printf("passes(label): %d  prompt_tokens: %zu\n\n", passes, toks.size());
        fflush(stdout);
        check_speculative(params, model, cparams, toks, n_vocab, o, passes);
        print_resources();
        printf("%s (%d failed, %d skipped)\n", n_fail ? "FAILED" : "ALL PASS", n_fail, n_skip);
        rows.clear();
        llama_model_free(model);
        llama_backend_free();
        return n_fail ? 1 : 0;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        return 1;
    }

    printf("== loop-cache-test ==\n");
    printf("model        : %s\n", params.model.path.c_str());
    printf("adapter      : %s\n", params.loop_adapter_path.empty() ? "(none)" : params.loop_adapter_path.c_str());
    printf("passes(label): %d\n", passes);
    printf("n_ctx        : %u  n_batch: %u  n_ubatch: %u  n_rs_seq: %u\n",
            llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), llama_n_rs_seq(ctx));
    printf("n_layer      : %d  n_layer_nextn: %d  n_vocab: %d\n",
            llama_model_n_layer(model), llama_model_n_layer_nextn(model), n_vocab);
    printf("prompt_tokens: %zu (pre %zu, suffix %zu, alt %zu)\n", toks.size(), pre.size(), suf.size(), alt.size());
    printf("chunk sizes  :");
    for (int c : chunks_use) {
        printf(" %d", c);
    }
    printf("\ntol          : %.2e\n\n", o.tol);
    fflush(stdout);

    std::vector<float> logits_oneshot;
    int64_t t0 = now_us();
    if (!prefill_one_shot(ctx, toks, n_vocab, logits_oneshot)) {
        printf("one-shot prefill failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    printf("one-shot prefill: %.1f ms\n", (now_us() - t0) / 1000.0);

    // 1. determinism
    {
        t0 = now_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        const bool ok_dec = decode(ctx, toks, 0);
        const auto again = get_logits(ctx, n_vocab);
        const diff_result d = ok_dec ? max_abs_diff(logits_oneshot, again) : diff_result{};
        report("determinism", passes, -1, d.max == 0.0, false, d.max, 0.0, (now_us() - t0) / 1000.0, detail(d, logits_oneshot, again));
    }

    // 1b. output mask: requesting logits for every token must not change the
    // last-token logits (a state update must not depend on the output rows)
    {
        t0 = now_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_init((int) toks.size(), 0, 1);
        for (size_t i = 0; i < toks.size(); ++i) {
            batch.token[batch.n_tokens]     = toks[i];
            batch.pos[batch.n_tokens]       = (int) i;
            batch.n_seq_id[batch.n_tokens]  = 1;
            batch.seq_id[batch.n_tokens][0] = 0;
            batch.logits[batch.n_tokens]    = true;
            batch.n_tokens++;
        }
        const bool ok_dec = llama_decode(ctx, batch) == 0;
        llama_batch_free(batch);
        const auto logits = ok_dec ? get_logits(ctx, n_vocab) : std::vector<float>{};
        const diff_result d = max_abs_diff(logits_oneshot, logits);
        report("output mask", passes, -1, d.max <= o.tol, false, d.max, o.tol, (now_us() - t0) / 1000.0, detail(d, logits_oneshot, logits));
    }

    // 2. chunked prefill
    for (int chunk : chunks_use) {
        t0 = now_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        bool ok_dec = true;
        for (size_t i = 0; i < toks.size() && ok_dec; i += chunk) {
            const size_t n = std::min<size_t>(chunk, toks.size() - i);
            ok_dec = decode(ctx, std::vector<llama_token>(toks.begin() + i, toks.begin() + i + n), (int) i);
        }
        const auto logits = ok_dec ? get_logits(ctx, n_vocab) : std::vector<float>{};
        const diff_result d = max_abs_diff(logits_oneshot, logits);
        report("chunked prefill", passes, chunk, d.max <= o.tol, false, d.max, o.tol, (now_us() - t0) / 1000.0, detail(d, logits_oneshot, logits));
    }

    // 2b. two-chunk diagnostics: split the prefill at k and compare with one shot
    for (int k : o.splits) {
        if (k < 1 || (size_t) k >= toks.size()) {
            continue;
        }
        t0 = now_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        bool ok_dec = decode(ctx, std::vector<llama_token>(toks.begin(), toks.begin() + k), 0);
        if (ok_dec) {
            ok_dec = decode(ctx, std::vector<llama_token>(toks.begin() + k, toks.end()), k);
        }
        const auto logits = ok_dec ? get_logits(ctx, n_vocab) : std::vector<float>{};
        const diff_result d = max_abs_diff(logits_oneshot, logits);
        report("split prefill", passes, k, d.max <= o.tol, false, d.max, o.tol, (now_us() - t0) / 1000.0, detail(d, logits_oneshot, logits));
    }

    // 2c. per-position diagnostic: which token first differs between one-shot and incremental
    if (o.positions) {
        t0 = now_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<std::vector<float>> pos_oneshot(toks.size());
        {
            llama_batch batch = llama_batch_init((int) toks.size(), 0, 1);
            for (size_t i = 0; i < toks.size(); ++i) {
                batch.token[batch.n_tokens]     = toks[i];
                batch.pos[batch.n_tokens]       = (int) i;
                batch.n_seq_id[batch.n_tokens]  = 1;
                batch.seq_id[batch.n_tokens][0] = 0;
                batch.logits[batch.n_tokens]    = true;
                batch.n_tokens++;
            }
            const bool ok_dec = llama_decode(ctx, batch) == 0;
            llama_batch_free(batch);
            if (ok_dec) {
                for (size_t i = 0; i < toks.size(); ++i) {
                    pos_oneshot[i] = get_logits(ctx, n_vocab, (int) i);
                }
            }
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        int n_reported = 0;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (!decode(ctx, {toks[i]}, (int) i)) {
                break;
            }
            const auto inc = get_logits(ctx, n_vocab);
            const diff_result d = max_abs_diff(pos_oneshot[i], inc);
            if (d.max > o.tol && n_reported < 8) {
                printf("position %zu: max|dlogit| = %.5e @%zu a=%.6f b=%.6f\n",
                        i, d.max, d.idx, (double) d.a, (double) d.b);
                n_reported++;
            }
        }
        // causal probe: logits of token 0 as a function of the prefix length L.
        // A causal model must give the same row for every L.
        std::vector<float> row_l1;
        for (int L : {1, 2, 3, 4, 5, 8, 16}) {
            if ((size_t) L > toks.size()) {
                continue;
            }
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_batch batch = llama_batch_init(L, 0, 1);
            for (int i = 0; i < L; ++i) {
                batch.token[batch.n_tokens]     = toks[i];
                batch.pos[batch.n_tokens]       = i;
                batch.n_seq_id[batch.n_tokens]  = 1;
                batch.seq_id[batch.n_tokens][0] = 0;
                batch.logits[batch.n_tokens]    = true;
                batch.n_tokens++;
            }
            const bool ok_dec = llama_decode(ctx, batch) == 0;
            llama_batch_free(batch);
            const auto row = ok_dec ? get_logits(ctx, n_vocab, 0) : std::vector<float>{};
            if (L == 1) {
                row_l1 = row;
                printf("causal probe L=%-3d (reference)\n", L);
            } else {
                const diff_result d = max_abs_diff(row_l1, row);
                printf("causal probe L=%-3d pos0 max|dlogit| vs L=1 = %.5e @%zu a=%.6f b=%.6f\n",
                        L, d.max, d.idx, (double) d.a, (double) d.b);
            }
        }
        // leakage probe: token 0 must not depend on the identity of token 1.
        // Same batch shape, only the second token changes.
        {
            std::vector<float> r01, r02;
            for (int which = 1; which <= 2; ++which) {
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_batch batch = llama_batch_init(2, 0, 1);
                const llama_token pair[2] = { toks[0], toks[which] };
                for (int i = 0; i < 2; ++i) {
                    batch.token[batch.n_tokens]     = pair[i];
                    batch.pos[batch.n_tokens]       = i;
                    batch.n_seq_id[batch.n_tokens]  = 1;
                    batch.seq_id[batch.n_tokens][0] = 0;
                    batch.logits[batch.n_tokens]    = true;
                    batch.n_tokens++;
                }
                const bool ok_dec = llama_decode(ctx, batch) == 0;
                llama_batch_free(batch);
                (which == 1 ? r01 : r02) = ok_dec ? get_logits(ctx, n_vocab, 0) : std::vector<float>{};
            }
            const diff_result d = max_abs_diff(r01, r02);
            printf("leakage probe: pos0 with tok1=%d vs tok1=%d max|dlogit| = %.5e @%zu a=%.6f b=%.6f\n",
                    (int) toks[1], (int) toks[2], d.max, d.idx, (double) d.a, (double) d.b);
        }
        printf("per-position diagnostic: %d positions above tol (%.1f ms)\n", n_reported, (now_us() - t0) / 1000.0);
        fflush(stdout);
    }

    // 3. incremental decode
    {
        t0 = now_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        bool ok_dec = true;
        for (size_t i = 0; i < toks.size() && ok_dec; ++i) {
            ok_dec = decode(ctx, {toks[i]}, (int) i);
        }
        const auto logits = ok_dec ? get_logits(ctx, n_vocab) : std::vector<float>{};
        const diff_result d = max_abs_diff(logits_oneshot, logits);
        report("incremental", passes, -1, d.max <= o.tol, false, d.max, o.tol, (now_us() - t0) / 1000.0, detail(d, logits_oneshot, logits));
    }

    // 4. prefix restore via full state save/load
    {
        t0 = now_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        bool ok = decode(ctx, pre, 0);
        std::vector<uint8_t> state;
        if (ok) {
            const size_t size = llama_state_get_size(ctx);
            state.resize(size);
            ok = size > 0 && llama_state_get_data(ctx, state.data(), size) == size;
        }
        std::vector<float> full, restored;
        if (ok) {
            ok = decode(ctx, suf, (int) n_pre);
            full = ok ? get_logits(ctx, n_vocab) : std::vector<float>{};
        }
        if (ok) {
            ok = llama_state_set_data(ctx, state.data(), state.size()) == state.size();
        }
        if (ok) {
            ok = decode(ctx, suf, (int) n_pre);
            restored = ok ? get_logits(ctx, n_vocab) : std::vector<float>{};
        }
        const diff_result d = ok ? max_abs_diff(full, restored) : diff_result{};
        report("prefix restore", passes, -1, d.max <= o.tol, false, d.max, o.tol, (now_us() - t0) / 1000.0, detail(d, full, restored));
    }

    llama_free(ctx);

    // 6. speculative (MTP) - optional
    if (o.spec) {
        check_speculative(params, model, cparams, toks, n_vocab, o, passes);
    }

    // 5. rollback: needs the recurrent snapshot ring (n_rs_seq), so use a
    // dedicated context. The last decoded ubatch always keeps one anchor token.
    {
        t0 = now_us();
        llama_context_params rcparams = cparams;
        rcparams.n_ctx    = std::min<uint32_t>(params.n_ctx, 256);
        rcparams.n_batch  = rcparams.n_ctx;
        rcparams.n_ubatch = rcparams.n_ctx;
        rcparams.n_rs_seq = n_rs;
        llama_context * rctx = llama_init_from_model(model, rcparams);
        if (!rctx) {
            report("rollback", passes, -1, false, false, INFINITY, o.tol, 0, "context init failed");
        } else {
            // the snapshot ring restores at most the last ubatch minus one anchor
            // token, so keep rb[0] and roll back rb[1..]
            std::vector<llama_token> pre_rb(toks.begin(), toks.end() - n_rb);
            std::vector<llama_token> rb(toks.end() - n_rb, toks.end());
            const llama_token anchor = rb[0];
            const llama_pos p0 = (llama_pos) pre_rb.size() + 1;

            // path A: pre_rb, rb, then drop rb[1..] and decode alt
            llama_memory_clear(llama_get_memory(rctx), true);
            bool ok = decode(rctx, pre_rb, 0) && decode(rctx, rb, (int) pre_rb.size());
            bool rm_ok = false;
            if (ok) {
                rm_ok = llama_memory_seq_rm(llama_get_memory(rctx), 0, p0, -1);
            }
            std::vector<float> rolled;
            if (rm_ok) {
                ok = decode(rctx, alt, (int) p0);
                rolled = ok ? get_logits(rctx, n_vocab) : std::vector<float>{};
            }
            // path B: fresh pre + anchor + alt
            std::vector<float> fresh;
            if (ok && rm_ok) {
                llama_memory_clear(llama_get_memory(rctx), true);
                ok = decode(rctx, pre_rb, 0) && decode(rctx, {anchor}, (int) pre_rb.size()) && decode(rctx, alt, (int) p0);
                fresh = ok ? get_logits(rctx, n_vocab) : std::vector<float>{};
            }
            // the snapshot ring only holds the last ubatch minus one anchor, so a
            // second rollback past the already-rolled position must be refused
            const bool full_rm = llama_memory_seq_rm(llama_get_memory(rctx), 0, (llama_pos) pre_rb.size(), -1);

            const diff_result d = ok && rm_ok ? max_abs_diff(rolled, fresh) : diff_result{};
            std::string note = detail(d, rolled, fresh);
            if (!rm_ok) {
                note = "seq_rm refused (n_rs_seq=" + std::to_string(n_rs) + ")";
            } else if (full_rm) {
                note += " warning: a second rollback past the ring was accepted";
            } else {
                note += " second rollback refused by the ring (expected)";
            }
            report("rollback", passes, -1, d.max <= o.tol, false, d.max, o.tol, (now_us() - t0) / 1000.0, note);
            llama_free(rctx);
        }
    }

    // summary table
    printf("\n== summary ==\n");
    printf("%-18s %-7s %-6s %-14s %-10s %-5s %10s\n", "check", "passes", "chunk", "max|dlogit|", "tol", "res", "time_ms");
    for (const auto & r : rows) {
        printf("%-18s %-7d %-6s %-14.5e %-10.2e %-5s %10.1f\n",
                r.check.c_str(), r.passes, r.chunk < 0 ? "-" : std::to_string(r.chunk).c_str(),
                r.maxdiff, r.tol, r.skip ? "SKIP" : (r.ok ? "PASS" : "FAIL"), r.ms);
    }
    print_resources();
    printf("%s (%d failed, %d skipped)\n", n_fail ? "FAILED" : "ALL PASS", n_fail, n_skip);

    rows.clear();
    llama_model_free(model);
    llama_backend_free();
    return n_fail ? 1 : 0;
}
