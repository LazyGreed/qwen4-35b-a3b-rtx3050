#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// heuristics of the MoE expert prefetch, kept free of any model state so that they can be tested on their own
namespace moe_prefetch {

// byte budget of the prefetch: a cap per ubatch and a token bucket per second
struct budget {
    int64_t ubatch_cap  = 0;
    int64_t second_cap  = 0;
    int64_t ubatch_left = 0;
    double  second_left = 0.0;
    int64_t last_ms     = -1;

    void configure(int64_t ubatch_bytes, int64_t second_bytes) {
        ubatch_cap  = ubatch_bytes;
        second_cap  = second_bytes;
        ubatch_left = ubatch_bytes;
        second_left = (double) second_bytes;
        last_ms     = -1;
    }

    // add the bytes earned since the last call to the per-second bucket
    void refill(int64_t now_ms) {
        if (last_ms < 0) {
            last_ms = now_ms;
            return;
        }
        const int64_t dt = now_ms - last_ms;
        if (dt <= 0) {
            return;
        }
        second_left = std::min<double>((double) second_cap, second_left + (double) second_cap*dt/1000.0);
        last_ms = now_ms;
    }

    void begin_ubatch(int64_t now_ms) {
        refill(now_ms);
        ubatch_left = ubatch_cap;
    }

    int64_t available() const {
        return std::max<int64_t>(0, std::min<int64_t>(ubatch_left, (int64_t) second_left));
    }

    // spend up to want bytes, returns the bytes granted
    int64_t take(int64_t want) {
        const int64_t grant = std::min(std::max<int64_t>(want, 0), available());
        ubatch_left -= grant;
        second_left -= (double) grant;
        return grant;
    }
};

// one predicted expert and the bytes needed to warm it
struct candidate {
    int32_t expert;
    float   confidence;
    int64_t bytes;
};

// keep the most confident candidates that fit in budget, the others are dropped
// returns the kept experts in confidence order (ties keep the input order)
inline std::vector<int32_t> pick_within_budget(std::vector<candidate> cands, int64_t budget,
        size_t * n_dropped = nullptr, int64_t * dropped_bytes = nullptr) {
    std::stable_sort(cands.begin(), cands.end(), [](const candidate & a, const candidate & b) {
        return a.confidence > b.confidence;
    });
    std::vector<int32_t> kept;
    int64_t used_bytes = 0;
    size_t  dropped    = 0;
    int64_t dropped_b  = 0;
    for (const candidate & c : cands) {
        const int64_t bytes = std::max<int64_t>(c.bytes, 0);
        if (used_bytes + bytes <= budget) {
            kept.push_back(c.expert);
            used_bytes += bytes;
        } else {
            dropped++;
            dropped_b += bytes;
        }
    }
    if (n_dropped != nullptr) {
        *n_dropped = dropped;
    }
    if (dropped_bytes != nullptr) {
        *dropped_bytes = dropped_b;
    }
    return kept;
}

// adaptive lookahead: a ring of per-layer hit counts, the depth grows while the predictions pay off
struct depth_control {
    static constexpr int ring = 32;

    uint32_t prefetched[ring] = {};
    uint32_t used[ring]       = {};
    int head  = 0;
    int count = 0;
    int depth = 0;
    int max_depth = 4;
    float grow_above   = 0.5f;
    float shrink_below = 0.2f;

    void record(uint32_t n_prefetched, uint32_t n_used) {
        prefetched[head] = n_prefetched;
        used[head]       = n_used;
        head = (head + 1) % ring;
        if (count < ring) {
            count++;
        }
    }

    // used / prefetched over the ring, 1 if nothing was predicted yet
    float hit_rate() const {
        uint64_t pf = 0;
        uint64_t us = 0;
        for (int i = 0; i < count; ++i) {
            pf += prefetched[i];
            us += used[i];
        }
        return pf == 0 ? 1.0f : (float) ((double) us/(double) pf);
    }

    // needs a quarter of the ring of evidence before it moves
    int update() {
        if (count < ring/4) {
            return depth;
        }
        const float rate = hit_rate();
        // never below one while enabled: a disabled prefetch records no new evidence and could not recover
        if (rate < shrink_below && depth > 1) {
            depth--;
        } else if (rate > grow_above && depth < max_depth) {
            depth++;
        }
        return depth;
    }
};

// Lightcone-MoE: compact fixed-width cross-layer co-activation table
// maps (il, e_prev) -> top-8 (e_next, EMA score) in ~670 KiB host RAM, zero VRAM
struct lightcone_coact {
    static constexpr int   top_k     = 8;
    static constexpr float ema_decay = 0.96f;

    struct entry {
        int32_t expert = -1;
        float   score  = 0.0f;
    };

    int32_t n_layer  = 0;
    int32_t n_expert = 0;
    std::vector<entry>   table;        // [n_layer * n_expert * top_k]
    std::vector<float>   pred_scores;  // [n_expert]
    std::vector<int32_t> pred_touched;

    void init(int32_t n_l, int32_t n_e) {
        n_layer  = n_l;
        n_expert = n_e;
        table.assign((size_t) n_layer * (size_t) n_expert * top_k, entry{});
        pred_scores.assign((size_t) n_expert, 0.0f);
        pred_touched.clear();
        pred_touched.reserve(n_expert);
    }

    void update(int32_t prev_il, const std::vector<int32_t> & prev_uniq, const std::vector<int32_t> & cur_uniq) {
        if (prev_il < 0 || prev_il >= n_layer || prev_uniq.empty() || cur_uniq.empty()) {
            return;
        }
        const size_t layer_base = (size_t) prev_il * (size_t) n_expert * top_k;
        for (int32_t ep : prev_uniq) {
            if (ep < 0 || ep >= n_expert) {
                continue;
            }
            entry * row = table.data() + layer_base + (size_t) ep * top_k;
            for (int k = 0; k < top_k; ++k) {
                if (row[k].expert >= 0) {
                    row[k].score *= ema_decay;
                }
            }
            for (int32_t en : cur_uniq) {
                if (en < 0 || en >= n_expert) {
                    continue;
                }
                int found = -1;
                int empty = -1;
                int min_i = 0;
                for (int k = 0; k < top_k; ++k) {
                    if (row[k].expert == en) {
                        found = k;
                        break;
                    }
                    if (row[k].expert < 0 && empty < 0) {
                        empty = k;
                    }
                    if (row[k].score < row[min_i].score) {
                        min_i = k;
                    }
                }
                if (found >= 0) {
                    row[found].score += 1.0f;
                } else if (empty >= 0) {
                    row[empty] = { en, 1.0f };
                } else if (1.0f >= row[min_i].score) {
                    row[min_i] = { en, 1.0f };
                }
            }
        }
    }

    void predict(int32_t il, const std::vector<int32_t> & cur_uniq, int32_t n_expert_used,
            std::vector<entry> & out, int32_t max_out = 12) {
        out.clear();
        if (il < 0 || il >= n_layer || cur_uniq.empty()) {
            return;
        }
        const size_t layer_base = (size_t) il * (size_t) n_expert * top_k;
        pred_touched.clear();
        for (int32_t ec : cur_uniq) {
            if (ec < 0 || ec >= n_expert) {
                continue;
            }
            const entry * row = table.data() + layer_base + (size_t) ec * top_k;
            for (int k = 0; k < top_k; ++k) {
                const int32_t en = row[k].expert;
                if (en < 0 || en >= n_expert || row[k].score <= 0.0f) {
                    continue;
                }
                if (pred_scores[en] == 0.0f) {
                    pred_touched.push_back(en);
                }
                pred_scores[en] += row[k].score;
            }
        }
        const float norm = std::max(1.0f, (float) cur_uniq.size() / (float) std::max(1, n_expert_used));
        const float inv_norm = 1.0f / norm;
        out.reserve(pred_touched.size());
        for (int32_t en : pred_touched) {
            out.push_back({ en, pred_scores[en] * inv_norm });
            pred_scores[en] = 0.0f;
        }
        auto cmp = [](const entry & a, const entry & b) {
            return a.score != b.score ? a.score > b.score : a.expert < b.expert;
        };
        if ((int32_t) out.size() > max_out) {
            std::partial_sort(out.begin(), out.begin() + max_out, out.end(), cmp);
            out.resize(max_out);
        } else {
            std::sort(out.begin(), out.end(), cmp);
        }
    }
};

}

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // prefetch_depth warms the page cache of the experts that the next layers are likely to select during decode, 0 = disabled
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t prefetch_depth);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
