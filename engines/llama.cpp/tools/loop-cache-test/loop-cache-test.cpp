// Cache-behaviour checks for the Looped Qwen4 engine.
//
// With a multi-pass model the KV/QSA/GDN cells are per pass, so the usual
// assumptions (a cell per layer, a state that rewinds cleanly) need testing on
// real weights:
//   1. determinism      - two identical prefills produce identical logits
//   2. chunked prefill  - a prompt decoded in chunks matches one shot
//   3. incremental      - token-by-token decode matches the batched prefill
//   4. prefix restore   - a saved state resumes and matches a fresh run
//   5. rollback         - removing the suffix and decoding a new one matches
//                         a fresh run of prefix+new suffix
//
// usage: llama-loop-cache-test -m model.gguf --loop-adapter a.gguf

#include "common.h"
#include "llama.h"
#include "arg.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int n_fail = 0;

static void report(const char * name, bool ok, double maxdiff, double tol) {
    printf("%-18s %s  max|dlogit| = %.3e (tol %.1e)\n", name, ok ? "PASS" : "FAIL", maxdiff, tol);
    if (!ok) {
        n_fail++;
    }
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) {
        return INFINITY;
    }
    double m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, (double) std::fabs(a[i] - b[i]));
    }
    return m;
}

static std::vector<float> last_logits(llama_context * ctx, int n_vocab) {
    const float * p = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(p, p + n_vocab);
}

static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, int pos0 = 0, int n_predict = 0) {
    llama_batch batch = llama_batch_init((int) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[batch.n_tokens] = toks[i];
        batch.pos[batch.n_tokens] = pos0 + (int) i;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        // only the last token needs logits
        batch.logits[batch.n_tokens] = (n_predict == 0 ? (i + 1 == toks.size()) : true);
        batch.n_tokens++;
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_predict = 0;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    params.n_ctx = 1024;
    common_init();

    llama_backend_init();
    llama_model_params mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (!model) {
        return 1;
    }
    llama_context_params cparams = common_context_params_to_llama(params);
    cparams.n_ctx = params.n_ctx;
    cparams.n_batch = params.n_ctx;
    llama_context * ctx = llama_init_from_model(model, cparams);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> toks = common_tokenize(vocab, params.prompt, true, true);
    if (toks.size() < 8) {
        toks = common_tokenize(vocab, "The capital of France is Paris, and the capital of Italy is", true, true);
    }
    // prefix/suffix split for the state tests
    const size_t n_pre = toks.size() / 2;
    std::vector<llama_token> pre(toks.begin(), toks.begin() + n_pre);
    std::vector<llama_token> suf(toks.begin() + n_pre, toks.end());
    std::vector<llama_token> alt = common_tokenize(vocab, " Rome, which is much older.", false, false);

    // 1+3. one-shot prefill vs token-by-token
    std::vector<float> logits_oneshot;
    {
        llama_memory_clear(llama_get_memory(ctx), true);
        decode(ctx, toks);
        logits_oneshot = last_logits(ctx, n_vocab);
    }
    {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<float> step;
        for (size_t i = 0; i < toks.size(); ++i) {
            decode(ctx, {toks[i]}, (int) i);
            if (i + 1 == toks.size()) {
                step = last_logits(ctx, n_vocab);
            }
        }
        report("incremental", max_abs_diff(logits_oneshot, step) < 1e-3, max_abs_diff(logits_oneshot, step), 1e-3);
    }

    // 1. determinism
    {
        llama_memory_clear(llama_get_memory(ctx), true);
        decode(ctx, toks);
        const auto again = last_logits(ctx, n_vocab);
        report("determinism", max_abs_diff(logits_oneshot, again) == 0, max_abs_diff(logits_oneshot, again), 0);
    }

    // 2. chunked prefill
    {
        llama_memory_clear(llama_get_memory(ctx), true);
        const size_t chunk = std::max<size_t>(1, toks.size() / 3);
        for (size_t i = 0; i < toks.size(); i += chunk) {
            const size_t n = std::min(chunk, toks.size() - i);
            decode(ctx, std::vector<llama_token>(toks.begin() + i, toks.begin() + i + n), (int) i);
        }
        const auto logits = last_logits(ctx, n_vocab);
        report("chunked prefill", max_abs_diff(logits_oneshot, logits) < 1e-3, max_abs_diff(logits_oneshot, logits), 1e-3);
    }

    // 4. prefix restore
    std::vector<uint8_t> state;
    {
        llama_memory_clear(llama_get_memory(ctx), true);
        decode(ctx, pre);
        const size_t size = llama_state_get_size(ctx);
        state.resize(size);
        llama_state_get_data(ctx, state.data(), size);
        decode(ctx, suf, (int) n_pre);
        const auto full = last_logits(ctx, n_vocab);

        llama_state_set_data(ctx, state.data(), size);
        decode(ctx, suf, (int) n_pre);
        const auto restored = last_logits(ctx, n_vocab);
        report("prefix restore", max_abs_diff(full, restored) < 1e-3, max_abs_diff(full, restored), 1e-3);
    }

    // 5. rollback: drop the suffix, decode a different one
    {
        llama_memory_clear(llama_get_memory(ctx), true);
        decode(ctx, pre);
        decode(ctx, suf, (int) n_pre);
        llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) n_pre, -1);
        decode(ctx, alt, (int) n_pre);
        const auto rolled = last_logits(ctx, n_vocab);

        llama_memory_clear(llama_get_memory(ctx), true);
        decode(ctx, pre);
        decode(ctx, alt, (int) n_pre);
        const auto fresh = last_logits(ctx, n_vocab);
        report("rollback", max_abs_diff(rolled, fresh) < 1e-3, max_abs_diff(rolled, fresh), 1e-3);
    }

    printf("%s\n", n_fail ? "FAILED" : "ALL PASS");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return n_fail ? 1 : 0;
}
