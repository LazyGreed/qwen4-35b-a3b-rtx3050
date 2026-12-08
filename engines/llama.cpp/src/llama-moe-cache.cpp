#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> hits;  // [n_expert] occurrence count of expert e in the current plan()
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // Lightcone-MoE future-cone eviction protection
    std::vector<uint32_t> future_pin; // [n_layer * n_expert]
    uint32_t future_pin_gen = 0;
    float    lc_pin_scale   = 1.0f;
    bool     lc_enabled     = false;
    mutable uint64_t lc_pin_saves = 0;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        hits.assign(n_expert, 0);
        future_pin.assign((size_t) n_layer*n_expert, 0);
        future_pin_gen = 0;
        lc_pin_saves = 0;
    }

    void clear_future_pins() {
        if (++future_pin_gen == 0) {
            std::fill(future_pin.begin(), future_pin.end(), 0);
            future_pin_gen = 1;
        }
    }

    void set_future_pins(int32_t il_next, const std::vector<moe_prefetch::lightcone_coact::entry> & preds) {
        clear_future_pins();
        if (il_next < 0 || il_next >= (int32_t) slot_map.size()) {
            return;
        }
        for (const auto & p : preds) {
            if (p.expert >= 0 && p.expert < n_expert) {
                future_pin[make_key(il_next, p.expert)] = future_pin_gen;
            }
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // move slot s to the least recently used end of list c (S3-FIFO cold-miss quick demotion)
    void move_head(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == head[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = -1;
        next[s] = head[c];
        if (head[c] >= 0) {
            prev[head[c]] = s;
        } else {
            tail[c] = s;
        }
        head[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets n_hits because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key, int32_t n_hits = 1) {
        crf[key]      = decayed_crf(il, key) + (float) n_hits;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res     = -1;
        double res_score = -1.0;
        int32_t raw_res = -1;
        double raw_best = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age       = clock[key_layer(key)] - last_use[key];
            const double  raw_score = std::ldexp((double) age, -c); // age/2^class
            double        score     = raw_score;
            if (lc_enabled && future_pin[key] == future_pin_gen) {
                score *= (double) lc_pin_scale;
            }
            if (raw_score > raw_best) {
                raw_res  = s;
                raw_best = raw_score;
            }
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        if (lc_enabled && res != raw_res && raw_res >= 0) {
            const int32_t rk = key_of[raw_res];
            if (rk >= 0 && future_pin[rk] == future_pin_gen) {
                lc_pin_saves++;
            }
        }
        return res;
    }

    // safe victim for proactive H2D prefetch: never evicts il_active's selected experts or future_pin'd experts
    int32_t victim_for_prefetch(int32_t il_active) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            int32_t s = -1;
            for (int32_t cur = head[c]; cur >= 0; cur = next[cur]) {
                const int32_t k = key_of[cur];
                if (k < 0) {
                    return cur; // unused slot
                }
                if (il_active >= 0 && is_selected(il_active, k)) {
                    continue;
                }
                if (future_pin[k] == future_pin_gen) {
                    continue;
                }
                s = cur;
                break;
            }
            if (s < 0) {
                continue;
            }
            const int32_t key   = key_of[s];
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c);
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                hits[ids[i]] = 1;
                uniq.push_back(ids[i]);
            } else {
                hits[ids[i]]++;
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key, hits[e]);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    using set_copy_stream_fn = void (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t);
    using moe_h2d_mark_fn    = void (*)(ggml_backend_t, bool);
    using sync_stream_fn     = void (*)(ggml_backend_t);

    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        ggml_backend_buffer_type_t host_buft = nullptr; // device-pinned host buffer type (e.g. CUDA_Host)
        set_copy_stream_fn set_copy_stream     = nullptr;
        moe_h2d_mark_fn    moe_h2d_mark        = nullptr;
        sync_stream_fn     sync_compute_stream = nullptr;
        sync_stream_fn     sync_copy_stream    = nullptr;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // pinned host staging ring for unpinned (mmap / CPU) expert weights; unused when weights are already pinned (dio)
        ggml_backend_buffer_ptr stage_buf;
        uint8_t * stage_ptr  = nullptr;
        size_t    stage_size = 0;
        size_t    stage_off  = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                      // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;     // I32 [1, n_expert] in host memory (backing g.lru.slot_map[il])
        ggml_tensor * slots_host = nullptr;   // I32 [n_expert_used, max_batch] in host memory, filled with mapped slots in copy()
        ggml_tensor * slots_host_cpu = nullptr; // used in place of slots_host by graphs with a CPU part, if cpu_share > 0
        ggml_tensor * cpu_map  = nullptr;     // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;     // experts set in cpu_map
        uint32_t cpu_acc = 0;                 // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                   // experts selected per token by the graph, set by build_lookup
        const ggml_tensor * sel = nullptr;    // selected_experts tensor from build_lookup (fallback when cross-backend)
        std::vector<ggml_tensor *> experts;   // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t calls  = 0;
        int64_t sync_us   = 0;
        int64_t plan_us   = 0;
        int64_t upload_us = 0;
    };
    bool centurion_prof = std::getenv("LLAMA_CENTURION_PROFILE") != nullptr;
    bool centurion_layers = false;
    uint64_t centurion_layers_interval = 500;
    size_t n_cached_layers = 0;
    std::vector<uint64_t> hits_l;
    std::vector<uint64_t> misses_l;
    std::vector<uint64_t> miss_bytes_l;

    // Lightcone-MoE (L2): env-gated cross-layer co-activation, future-cone eviction protection, async VRAM H2D prefetch
    bool    lc_enabled   = false;
    float   lc_pin_scale = 0.25f;
    bool    lc_h2d       = false;
    int32_t lc_h2d_k     = 2;
    float   lc_min_conf  = 2.0f;
    moe_prefetch::lightcone_coact lc_coact;
    int32_t lc_prev_il = -1;
    std::vector<int32_t> lc_prev_uniq;
    std::vector<int32_t> lc_cur_uniq;
    std::vector<uint32_t> lc_seen;
    uint32_t lc_seen_gen = 0;
    std::vector<moe_prefetch::lightcone_coact::entry> lc_next_preds;
    std::vector<uint8_t> lc_h2d_prefetched;             // [n_layer]
    std::vector<std::vector<int32_t>> lc_h2d_issued_ex; // [n_layer] experts prefetched for layer il
    uint64_t lc_h2d_issued = 0;
    uint64_t lc_h2d_hits   = 0;

    static constexpr int64_t max_batch = 32;
    static constexpr size_t  max_history = 64; // experts per layer kept for prefetch, bounds the madvise calls
    static constexpr int64_t prefetch_max_tokens = 8; // decode + DFlash2 verify ubatches (up to 8 tokens): a prefill would evict the pages it still reads
    static constexpr size_t  stage_bytes         = 32u << 20; // 32 MiB pinned staging ring for unpinned (mmap) expert weights
    static constexpr size_t  prefetch_max_bytes  = 64u << 20; // address range warmed per layer request, hard cap
    static constexpr size_t  prefetch_max_ranges = 4096;      // remembered ranges, bounds the memory of the worker
    static constexpr int64_t prefetch_ubatch_bytes = 16u << 20; // warmed per ubatch, a pathological routing cannot storm the page cache
    static constexpr int64_t prefetch_second_bytes = 128u << 20; // token bucket, leaves most of the disk bandwidth to the real reads

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    // pinned host buffer for router-selected expert indices (D2H target), with safe fallback to pageable vector
    struct pinned_i32_buf {
        ggml_backend_buffer_type_t host_buft  = nullptr;
        ggml_backend_buffer_ptr    buf;
        int32_t *                  pinned_ptr = nullptr;
        size_t                     pinned_cap = 0;
        size_t                     len        = 0;
        std::vector<int32_t>       fallback;

        void init(ggml_backend_buffer_type_t buft, size_t init_cap) {
            host_buft = buft;
            if (host_buft != nullptr && init_cap > 0) {
                alloc_pinned(init_cap);
            }
        }

        void alloc_pinned(size_t cap) {
            if (host_buft == nullptr) {
                return;
            }
            const size_t nbytes = cap * sizeof(int32_t);
            ggml_backend_buffer_ptr next_buf(ggml_backend_buft_alloc_buffer(host_buft, nbytes));
            if (next_buf && ggml_backend_buffer_get_type(next_buf.get()) == host_buft) {
                buf        = std::move(next_buf);
                pinned_ptr = (int32_t *) ggml_backend_buffer_get_base(buf.get());
                pinned_cap = ggml_backend_buffer_get_size(buf.get()) / sizeof(int32_t);
            }
        }

        void resize(size_t n) {
            len = n;
            if (pinned_ptr != nullptr && n <= pinned_cap) {
                return;
            }
            if (host_buft != nullptr && n > pinned_cap) {
                alloc_pinned(n);
                if (pinned_ptr != nullptr && n <= pinned_cap) {
                    return;
                }
            }
            buf.reset();
            pinned_ptr = nullptr;
            pinned_cap = 0;
            fallback.resize(n);
        }

        int32_t *       data()       { return pinned_ptr != nullptr ? pinned_ptr : fallback.data(); }
        const int32_t * data() const { return pinned_ptr != nullptr ? pinned_ptr : fallback.data(); }
        size_t          size() const { return len; }
        int32_t &       operator[](size_t i)       { return data()[i]; }
        const int32_t & operator[](size_t i) const { return data()[i]; }
    };

    pinned_i32_buf ids;
    std::vector<uint8_t> sel_raw;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    // [n_layer] distinct experts selected in the last ubatch of each layer, sorted, for prefetch
    std::vector<std::vector<int32_t>> last_ids;

    // prefetch accounting: the copy thread writes the hit counters, the worker the budget and staleness ones
    struct pf_layer {
        uint64_t requested = 0; // experts asked to be warmed
        uint64_t used      = 0; // ... and selected by the next routing of the layer
        uint64_t wasted    = 0;
        std::vector<int32_t> predicted; // the request being evaluated
    };
    std::vector<pf_layer> pf_layers;
    std::unique_ptr<std::atomic<uint64_t>[]> pf_map_gen; // [n_layer] bumped when the slot map of a layer changes
    moe_prefetch::depth_control pf_depth;
    moe_prefetch::budget        pf_budget; // worker only
    std::atomic<uint64_t> pf_ubatch_seq{0}; // bumped by the copy thread at each ubatch, the worker resets its budget
    int32_t pf_last_il = -1; // the layer indices grow within a ubatch, a wrap starts a new budget
    std::atomic<uint64_t> pf_dropped{0}; // requests the budget refused
    std::atomic<uint64_t> pf_stale{0};   // requests dropped because the address history no longer matched
    std::atomic<uint64_t> pf_bytes{0};
    std::atomic<uint64_t> pf_ranges{0};
    std::atomic<uint64_t> pf_pages{0};

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group
    int32_t  prefetch_depth = 0;

#if defined(__linux__)
    // a request to warm the experts of layer j, made from the routing of the last ubatch
    struct pf_request {
        uint64_t gen     = 0; // superseded by a newer request for the same layer
        uint64_t token   = 0; // identity of the expert tensors and slot map when the request was made
        uint64_t map_gen = 0; // slot map generation of the layer when the request was made
        std::vector<moe_prefetch::candidate> experts; // confidence order
    };

    // the prefetch worker: the copy callback only enqueues, the madvise calls run here
    // one request per layer, a newer request replaces the older one
    std::thread             pf_thread;
    std::mutex              pf_mutex;
    std::condition_variable pf_cv;
    std::map<int32_t, pf_request> pf_pending;
    std::vector<uint64_t>   pf_gen; // [n_layer] bumped on each enqueue
    uint64_t                pf_ubatch_seen = 0; // worker only
    bool                    pf_stop = false;

    // worker only: the ranges already requested, skipped until evicted
    std::set<std::pair<uintptr_t, uintptr_t>>   pf_done;
    std::deque<std::pair<uintptr_t, uintptr_t>> pf_done_order;
#endif

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    std::unique_ptr<FILE, decltype(&fclose)> trace{ nullptr, &fclose };

    // Basalt #7: 40x256 MoE expert heat profile live export & warm-start (opt-in, zero overhead when unset)
    int32_t               profile_n_layer  = 0;
    int32_t               profile_n_expert = 0;
    std::string           profile_save_path;
    std::vector<uint64_t> profile_counts; // [n_layer * n_expert], allocated only when LLAMA_MOE_PROFILE_SAVE is set
    uint64_t              profile_total_selections = 0;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t prefetch_depth) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            prefetch_depth(std::clamp(prefetch_depth, 0, 4)) {
        last_ids.resize(model.layers.size());
        profile_n_layer  = (int32_t) model.layers.size();
        profile_n_expert = (int32_t) model.hparams.n_expert;
        if (!no_alloc && profile_n_layer > 0 && profile_n_expert > 0) {
            if (const char * save_env = std::getenv("LLAMA_MOE_PROFILE_SAVE"); save_env != nullptr && *save_env != '\0') {
                profile_save_path = save_env;
                profile_counts.assign((size_t) profile_n_layer * (size_t) profile_n_expert, 0);
                LLAMA_LOG_INFO("[MOE_PROFILE] live export enabled (%dx%d -> %s)\n",
                    profile_n_layer, profile_n_expert, profile_save_path.c_str());
            }
        }
        if (const char * env = std::getenv("LLAMA_CENTURION_MOE_LAYERS"); env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0) {
            centurion_layers = true;
            char * end = nullptr;
            const long long val = std::strtoll(env, &end, 10);
            if (end != env && val > 1) {
                centurion_layers_interval = (uint64_t) val;
            }
            hits_l.assign(model.layers.size(), 0);
            misses_l.assign(model.layers.size(), 0);
            miss_bytes_l.assign(model.layers.size(), 0);
        }
        if (const char * env = std::getenv("LLAMA_LIGHTCONE_MOE"); env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0) {
            lc_enabled = true;
            if (const char * ps = std::getenv("LLAMA_LIGHTCONE_MOE_PIN_SCALE"); ps != nullptr && *ps != '\0') {
                char * end = nullptr;
                const float v = std::strtof(ps, &end);
                if (end != ps && std::isfinite(v) && v >= 0.0f && v <= 1.0f) {
                    lc_pin_scale = v;
                }
            }
            if (const char * h2d = std::getenv("LLAMA_LIGHTCONE_MOE_H2D"); h2d != nullptr && *h2d != '\0' && std::strcmp(h2d, "0") != 0) {
                lc_h2d = true;
            }
            if (const char * hk = std::getenv("LLAMA_LIGHTCONE_MOE_H2D_K"); hk != nullptr && *hk != '\0') {
                char * end = nullptr;
                const long v = std::strtol(hk, &end, 10);
                if (end != hk && v >= 0 && v <= 12) {
                    lc_h2d_k = (int32_t) v;
                }
            }
            if (const char * mc = std::getenv("LLAMA_LIGHTCONE_MOE_MIN_CONF"); mc != nullptr && *mc != '\0') {
                char * end = nullptr;
                const float v = std::strtof(mc, &end);
                if (end != mc && std::isfinite(v) && v >= 0.0f) {
                    lc_min_conf = v;
                }
            }
            lc_coact.init((int32_t) model.layers.size(), (int32_t) model.hparams.n_expert);
            lc_seen.assign(model.hparams.n_expert, 0);
            lc_h2d_prefetched.assign(model.layers.size(), 0);
            lc_h2d_issued_ex.resize(model.layers.size());
            LLAMA_LOG_INFO("[LIGHTCONE_MOE] enabled: pin_scale=%.2f h2d=%d h2d_k=%d min_conf=%.2f table=%.1f KiB\n",
                lc_pin_scale, lc_h2d ? 1 : 0, lc_h2d_k, lc_min_conf,
                (double) (lc_coact.table.size() * sizeof(moe_prefetch::lightcone_coact::entry)) / 1024.0);
        }
        if (prefetch_depth > 0) {
            pf_layers.resize(model.layers.size());
            pf_map_gen.reset(new std::atomic<uint64_t>[model.layers.size()]());
            pf_depth.max_depth = prefetch_depth;
            pf_depth.depth     = prefetch_depth;
            pf_budget.configure(prefetch_ubatch_bytes, prefetch_second_bytes);
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
            const auto dev_type = ggml_backend_dev_type(dev);
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend   = backends[i];
                d.buft      = bufts[i];
                d.host_buft = ggml_backend_dev_host_buffer_type(dev);
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                if (reg != nullptr) {
                    d.set_copy_stream     = (set_copy_stream_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_tensor_async_copy_stream");
                    d.moe_h2d_mark        = (moe_h2d_mark_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_h2d_mark");
                    d.sync_compute_stream = (sync_stream_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sync_compute_stream");
                    d.sync_copy_stream    = (sync_stream_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_sync_copy_stream");
                }
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace.reset(fopen(path, "wb"));
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // optional per-group/per-layer VRAM budget weighting:
        // default (and LLAMA_MOE_EQUAL_SLOTS=1): weight = g.host_bytes -> equal fraction of experts (equal slots/layer across quant groups)
        // LLAMA_MOE_EQUAL_BYTES=1 (or LLAMA_MOE_EQUAL_SLOTS=0): weight = g.layers.size() -> uniform VRAM bytes/layer (more slots to smaller-quant groups)
        // LLAMA_MOE_CACHE_WEIGHTS=w0,w1,...: explicit positive VRAM-byte weights (len == groups.size() per-group, or len == n_layer summed per group)
        std::vector<double> group_weight(groups.size(), 0.0);
        const char * alloc_mode = "equal-slots";
        bool custom_weights = false;
        if (const char * w_env = std::getenv("LLAMA_MOE_CACHE_WEIGHTS"); w_env != nullptr && *w_env != '\0') {
            std::vector<double> parsed;
            const char * p = w_env;
            bool ok = true;
            while (*p != '\0') {
                while (*p == ' ' || *p == '\t' || *p == ',') {
                    ++p;
                }
                if (*p == '\0') {
                    break;
                }
                char * end = nullptr;
                const double v = std::strtod(p, &end);
                if (end == p || !(v > 0.0) || !std::isfinite(v)) {
                    ok = false;
                    break;
                }
                parsed.push_back(v);
                p = end;
            }
            if (ok && parsed.size() == groups.size()) {
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    group_weight[ig] = parsed[ig];
                }
                custom_weights = true;
                alloc_mode = "custom-group-weights";
            } else if (ok && parsed.size() == model.layers.size()) {
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    double sum_w = 0.0;
                    for (int32_t il : groups[ig].layers) {
                        sum_w += parsed[il];
                    }
                    group_weight[ig] = sum_w;
                }
                custom_weights = true;
                alloc_mode = "custom-layer-weights";
            } else {
                LLAMA_LOG_WARN("%s: ignoring invalid LLAMA_MOE_CACHE_WEIGHTS='%s' (expected %zu group or %zu layer positive floats)\n",
                    __func__, w_env, groups.size(), model.layers.size());
            }
        }
        if (!custom_weights) {
            bool equal_bytes = false;
            if (const char * es_env = std::getenv("LLAMA_MOE_EQUAL_SLOTS"); es_env != nullptr && *es_env != '\0') {
                equal_bytes = std::strcmp(es_env, "0") == 0;
            } else if (const char * eb_env = std::getenv("LLAMA_MOE_EQUAL_BYTES"); eb_env != nullptr && *eb_env != '\0') {
                equal_bytes = std::strcmp(eb_env, "0") != 0;
            }
            alloc_mode = equal_bytes ? "equal-bytes" : "equal-slots";
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group_weight[ig] = equal_bytes ? (double) groups[ig].layers.size() : (double) groups[ig].host_bytes;
            }
        }
        std::vector<double> dev_weight_sum(devices.size(), 0.0);
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            dev_weight_sum[groups[ig].id] += group_weight[ig];
        }

        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const double  dev_budget = (double) size*d.split/split_sum;
            const size_t  budget    = dev_weight_sum[g.id] > 0.0
                ? (size_t) (dev_budget * group_weight[ig] / dev_weight_sum[g.id])
                : (size_t) (dev_budget * g.host_bytes / d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            n_cached_layers += g.layers.size();
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            g.lru.lc_enabled   = lc_enabled;
            g.lru.lc_pin_scale = lc_pin_scale;
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 4 : 2); // slot_map, slots_host, and (if n_zero > 0) slots_host_cpu + cpu_map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = nullptr;
        for (const device & d : devices) {
            if (d.host_bytes > 0) {
                buft_host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
                if (buft_host != nullptr) {
                    break;
                }
            }
        }
        if (buft_host == nullptr) {
            buft_host = ggml_backend_cpu_buffer_type();
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);

                l.slots_host = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, n_expert_used, max_batch);
                ggml_format_name(l.slots_host, "moe_cache.slots_host-%d", il);
                layer_of[l.slots_host] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slots_host), alignment_host);

                if (n_zero > 0) {
                    l.slots_host_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, n_expert_used, max_batch);
                    ggml_format_name(l.slots_host_cpu, "moe_cache.slots_host_cpu-%d", il);
                    layer_of[l.slots_host_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slots_host_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
                // allocate a pinned staging ring only if any cached expert weight on this device is NOT host-pinned (e.g. mmap)
                if (d.host_buft != nullptr) {
                    bool has_unpinned = false;
                    for (const group & g : groups) {
                        if (g.id != (int32_t) id || g.n_slots == 0) {
                            continue;
                        }
                        for (int32_t il : g.layers) {
                            for (const ggml_tensor * w : layers[il].experts) {
                                if (w != nullptr && w->buffer != nullptr && ggml_backend_buffer_get_type(w->buffer) != d.host_buft) {
                                    has_unpinned = true;
                                    break;
                                }
                            }
                            if (has_unpinned) {
                                break;
                            }
                        }
                        if (has_unpinned) {
                            break;
                        }
                    }
                    if (has_unpinned) {
                        d.stage_buf.reset(ggml_backend_buft_alloc_buffer(d.host_buft, stage_bytes));
                        if (d.stage_buf && ggml_backend_buffer_get_type(d.stage_buf.get()) == d.host_buft) {
                            d.stage_ptr  = (uint8_t *) ggml_backend_buffer_get_base(d.stage_buf.get());
                            d.stage_size = ggml_backend_buffer_get_size(d.stage_buf.get());
                        } else {
                            d.stage_buf.reset();
                        }
                    }
                }
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            ggml_backend_buffer_type_t ids_host_buft = nullptr;
            for (const device & d : devices) {
                if (d.host_bytes > 0 && d.host_buft != nullptr) {
                    ids_host_buft = d.host_buft;
                    break;
                }
            }
            ids.init(ids_host_buft, (size_t) max_batch * (size_t) n_expert_used);

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (!no_alloc) {
            if (const char * load_env = std::getenv("LLAMA_MOE_PROFILE_LOAD"); load_env != nullptr && *load_env != '\0') {
                warm_start_from_profile(load_env);
            }
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            if (d.stage_ptr != nullptr) {
                LLAMA_LOG_INFO("%s: %10s MoE cache pinned staging ring = %.2f MiB (unpinned host weights)\n", __func__,
                    ggml_backend_buft_name(d.host_buft), d.stage_size/1024.0/1024.0);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f/lyr, %.1f%%, %.1f tokens worth, %.1f MiB, mode=%s)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots,
                        (double) g.n_slots/g.layers.size(),
                        100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used),
                        alloc_size(g, g.n_slots)/1024.0/1024.0, alloc_mode);
                }
            }
        }

#if defined(__linux__)
        if (prefetch_depth > 0) {
            pf_gen.assign(layers.size(), 0);
            pf_thread = std::thread(&impl::prefetch_main, this);
        }
#else
        if (prefetch_depth > 0) {
            LLAMA_LOG_WARN("%s: MoE prefetch is only implemented on Linux\n", __func__);
        }
#endif
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace.get()); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace.get()); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace.get()); };
        fwrite("MCT1", 1, 4, trace.get());
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace.get());
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace.get());
    }

    void print_layer_stats(uint64_t cycle) const {
        std::vector<int32_t> live_slots(layers.size(), 0);
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            for (int32_t s = 0; s < g.n_slots; ++s) {
                const int32_t key = g.lru.key_of[s];
                if (key >= 0) {
                    const int32_t il = g.lru.key_layer(key);
                    if (il >= 0 && il < (int32_t) live_slots.size()) {
                        live_slots[il]++;
                    }
                }
            }
        }
        std::fprintf(stderr, "[CENTURION_MOE_LYR] === cycle=%" PRIu64 " ===\n", cycle);
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig < 0) {
                continue;
            }
            const uint64_t h = hits_l[il];
            const uint64_t m = misses_l[il];
            const double hit_pct = 100.0 * (double) h / std::max(1.0, (double) (h + m));
            const double mb = (double) miss_bytes_l[il] / (1024.0 * 1024.0);
            std::fprintf(stderr, "[CENTURION_MOE_LYR] il=%02zu hit=%5.2f%% miss=%" PRIu64 " mb=%.2f slots=%d\n",
                il, hit_pct, m, mb, live_slots[il]);
        }
    }

    void print_lightcone_stats(uint64_t cycle, bool is_final = false) const {
        uint64_t pin_saves = 0;
        for (const group & g : groups) {
            pin_saves += g.lru.lc_pin_saves;
        }
        const double hit_rate = lc_h2d_issued > 0 ? 100.0 * (double) lc_h2d_hits / (double) lc_h2d_issued : 0.0;
        std::fprintf(stderr, "[LIGHTCONE_MOE] %scycles=%" PRIu64 " pin_saves=%" PRIu64 " h2d_issued=%" PRIu64 " h2d_hits=%" PRIu64 " h2d_hit_rate=%.2f%%\n",
            is_final ? "final " : "", cycle, pin_saves, lc_h2d_issued, lc_h2d_hits, hit_rate);
    }

    void warm_start_from_profile(const char * load_path) {
        if (load_path == nullptr || *load_path == '\0' || profile_n_layer <= 0 || profile_n_expert <= 0) {
            return;
        }
        const int64_t t0 = ggml_time_us();
        std::ifstream ifs(load_path);
        if (!ifs.is_open()) {
            LLAMA_LOG_WARN("[MOE_PROFILE] failed to open '%s' for warm-start, continuing cold\n", load_path);
            return;
        }
        std::vector<uint64_t> counts((size_t) profile_n_layer * (size_t) profile_n_expert, 0);
        size_t parsed_entries = 0;
        std::string line;
        while (std::getline(ifs, line)) {
            const char * p = line.c_str();
            while (*p == ' ' || *p == '\t' || *p == '\r') {
                ++p;
            }
            if (*p == '\0' || *p == '#' || !std::isdigit((unsigned char) *p)) {
                continue;
            }
            int32_t  il  = -1;
            int32_t  e   = -1;
            uint64_t cnt = 0;
            if (std::sscanf(p, "%d , %d , %" SCNu64, &il, &e, &cnt) != 3 &&
                std::sscanf(p, "%d %d %" SCNu64, &il, &e, &cnt) != 3) {
                continue;
            }
            if (il >= 0 && il < profile_n_layer && e >= 0 && e < profile_n_expert && cnt > 0) {
                counts[(size_t) il * (size_t) profile_n_expert + (size_t) e] += cnt;
                parsed_entries++;
            }
        }
        if (parsed_entries == 0) {
            LLAMA_LOG_WARN("[MOE_PROFILE] no valid entries in '%s', continuing cold\n", load_path);
            return;
        }
        struct heat_entry {
            int32_t  il;
            int32_t  e;
            uint64_t cnt;
        };
        size_t total_loaded = 0;
        size_t total_slots  = 0;
        size_t total_bytes  = 0;
        std::vector<bool> dev_dirty(devices.size(), false);
        for (group & g : groups) {
            if (g.n_slots <= 0) {
                continue;
            }
            total_slots += (size_t) g.n_slots;
            std::vector<heat_entry> cands;
            cands.reserve(g.layers.size() * (size_t) g.lru.n_expert);
            for (int32_t il : g.layers) {
                if (il < 0 || il >= profile_n_layer || layers[il].slot_map == nullptr) {
                    continue;
                }
                const size_t base = (size_t) il * (size_t) profile_n_expert;
                const int32_t n_e = std::min(g.lru.n_expert, profile_n_expert);
                for (int32_t e = 0; e < n_e; ++e) {
                    const uint64_t cnt = counts[base + (size_t) e];
                    if (cnt > 0) {
                        cands.push_back({ il, e, cnt });
                    }
                }
            }
            if (cands.empty()) {
                continue;
            }
            std::sort(cands.begin(), cands.end(), [](const heat_entry & a, const heat_entry & b) {
                if (a.cnt != b.cnt) {
                    return a.cnt > b.cnt;
                }
                return a.il != b.il ? a.il < b.il : a.e < b.e;
            });
            const size_t k_load = std::min<size_t>(cands.size(), (size_t) g.n_slots);
            cands.resize(k_load);
            const uint64_t max_cnt = cands.front().cnt;
            // sort by (il, e) so consecutive experts of a layer land in consecutive slots for coalesced H2D
            std::sort(cands.begin(), cands.end(), [](const heat_entry & a, const heat_entry & b) {
                return a.il != b.il ? a.il < b.il : a.e < b.e;
            });
            std::vector<std::pair<uint64_t, int32_t>> order_by_heat;
            order_by_heat.reserve(k_load);
            for (size_t idx = 0; idx < k_load; ++idx) {
                const int32_t  s   = (int32_t) idx;
                const int32_t  il  = cands[idx].il;
                const int32_t  e   = cands[idx].e;
                const uint64_t cnt = cands[idx].cnt;
                const int32_t  key = g.lru.make_key(il, e);
                g.lru.key_of[s]       = key;
                g.lru.slot_map[il][e] = s;
                const double norm     = max_cnt > 1 ? std::log1p((double) cnt) / std::log1p((double) max_cnt) : 1.0;
                const float  init_crf = std::exp2(1.0f + 3.0f * (float) std::clamp(norm, 0.0, 1.0)); // classes 1..4
                g.lru.crf[key]        = init_crf;
                g.lru.last_use[key]   = 0;
                g.lru.n_filled++;
                order_by_heat.emplace_back(cnt, s);
            }
            for (int32_t il : g.layers) {
                g.lru.clock[il] = 1;
            }
            // move coldest first so hottest experts sit at the MRU tail of each warm class
            std::sort(order_by_heat.begin(), order_by_heat.end());
            for (const auto & item : order_by_heat) {
                const int32_t s = item.second;
                g.lru.move(s, g.lru.class_of(g.lru.key_of[s]));
            }
            device & d = devices[g.id];
            ggml_backend_t dev_backend = d.backend;
            dev_dirty[g.id] = true;
            for (size_t i = 0; i < k_load; ) {
                const int32_t il = cands[i].il;
                const int32_t e0 = cands[i].e;
                const int32_t s0 = (int32_t) i;
                size_t n = 1;
                while (i + n < k_load && cands[i + n].il == il && cands[i + n].e == e0 + (int32_t) n) {
                    n++;
                }
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    const size_t expert_size = w->nb[2];
                    const bool w_pinned = d.stage_ptr == nullptr || w->buffer == nullptr ||
                        ggml_backend_buffer_get_type(w->buffer) == d.host_buft;
                    const uint8_t * src_ptr  = (const uint8_t *) w->data + (size_t) e0 * expert_size;
                    const size_t    dst_off  = (size_t) s0 * expert_size;
                    const size_t    total_sz = n * expert_size;
                    if (w_pinned) {
                        ggml_backend_tensor_set_async(dev_backend, bank, src_ptr, dst_off, total_sz);
                    } else {
                        size_t copied = 0;
                        while (copied < total_sz) {
                            const size_t chunk = std::min(total_sz - copied, d.stage_size);
                            if (d.stage_off + chunk > d.stage_size) {
                                ggml_backend_synchronize(dev_backend);
                                d.stage_off = 0;
                            }
                            uint8_t * dst_stage = d.stage_ptr + d.stage_off;
                            std::memcpy(dst_stage, src_ptr + copied, chunk);
                            ggml_backend_tensor_set_async(dev_backend, bank, dst_stage, dst_off + copied, chunk);
                            d.stage_off += GGML_PAD(chunk, 256);
                            copied += chunk;
                        }
                    }
                    total_bytes += total_sz;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = (size_t) rows * sizeof(float);
                            ggml_backend_tensor_set_async(dev_backend, scale_bank,
                                l.scales[ip][k].data() + (size_t) e0 * rows,
                                (size_t) s0 * scale_size, n * scale_size);
                            total_bytes += n * scale_size;
                        }
                    }
                }
                i += n;
            }
            total_loaded += k_load;
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (dev_dirty[id]) {
                ggml_backend_synchronize(devices[id].backend);
                devices[id].stage_off = 0;
            }
        }
        const double elapsed_ms = (double) (ggml_time_us() - t0) / 1000.0;
        std::fprintf(stderr, "[MOE_PROFILE] warm-started %zu/%zu slots (%.2f MiB H2D in %.1f ms) from %s\n",
            total_loaded, total_slots, (double) total_bytes / (1024.0 * 1024.0), elapsed_ms, load_path);
    }

    void save_profile() const {
        if (profile_save_path.empty() || profile_counts.empty() || profile_total_selections == 0) {
            return;
        }
        std::ofstream ofs(profile_save_path, std::ios::out | std::ios::trunc);
        if (!ofs.is_open()) {
            LLAMA_LOG_WARN("[MOE_PROFILE] failed to open '%s' for saving profile\n", profile_save_path.c_str());
            return;
        }
        ofs << "# llama_moe_profile v1 n_layer=" << profile_n_layer << " n_expert=" << profile_n_expert
            << " total_selections=" << profile_total_selections << "\n";
        ofs << "layer,expert,count\n";
        size_t n_nonzero = 0;
        for (int32_t il = 0; il < profile_n_layer; ++il) {
            const size_t base = (size_t) il * (size_t) profile_n_expert;
            for (int32_t e = 0; e < profile_n_expert; ++e) {
                const uint64_t cnt = profile_counts[base + (size_t) e];
                if (cnt > 0) {
                    ofs << il << ',' << e << ',' << cnt << '\n';
                    n_nonzero++;
                }
            }
        }
        ofs.flush();
        if (!ofs.good()) {
            LLAMA_LOG_WARN("[MOE_PROFILE] write error while saving profile to '%s'\n", profile_save_path.c_str());
            return;
        }
        std::fprintf(stderr, "[MOE_PROFILE] saved %zu non-zero entries (total_selections=%" PRIu64 ") to %s\n",
            n_nonzero, profile_total_selections, profile_save_path.c_str());
    }

    ~impl() {
#if defined(__linux__)
        if (pf_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mutex);
                pf_stop = true;
                pf_pending.clear();
            }
            pf_cv.notify_all();
            pf_thread.join();
        }
#endif
        save_profile();
        log_stats();
        if (lc_enabled && stats_small.calls > 0 && n_cached_layers > 0) {
            print_lightcone_stats(stats_small.calls / n_cached_layers, true);
        }
        if (centurion_layers && stats_small.calls > 0 && n_cached_layers > 0) {
            const uint64_t period = n_cached_layers * centurion_layers_interval;
            if (stats_small.calls % period != 0) {
                print_layer_stats(stats_small.calls / n_cached_layers);
            }
        }
    }

    // the host slots buffer of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slots_host(int32_t il, int64_t n_tokens, int64_t n_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || n_used <= 0 || n_used > n_expert_used ||
                std::min(n_tokens*n_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slots_host_cpu != nullptr);
        return cpu_part ? l.slots_host_cpu : l.slots_host;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            // view of slots_host / slots_host_cpu created by build_lookup for MUL_MAT_ID:
            // slots_src (the base tensor) already ran first in this split and filled src->data with mapped slots
            if (src->view_src != nullptr) {
                const auto it_v = layer_of.find(src->view_src);
                if (it_v != layer_of.end()) {
                    const int32_t il = it_v->second.first;
                    const layer & l = layers[il];
                    const group & g = groups[l.ig];
                    GGML_ASSERT(backend == devices[g.id].backend);
                    ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(dst));
                    return true;
                }
            }
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the empty get_rows trigger that starts this split and keeps selected_experts alive
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // lookup->src[1] is empty_sel = ggml_view_1d(ctx0, selected_experts, 0, 0), so lookup->src[1]->src[0] is selected_experts
        // if selected_experts was on another backend, the scheduler replaced lookup->src[1] with a copy (src[0] == nullptr), so fall back to l.sel
        const ggml_tensor * sel = (lookup->src[1] != nullptr && lookup->src[1]->src[0] != nullptr) ? lookup->src[1]->src[0] : l.sel;
        GGML_ASSERT(sel != nullptr && sel->type == GGML_TYPE_I32);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || (sel->view_src != nullptr && node == sel->view_src)) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }

        const int32_t n_used   = (int32_t) sel->ne[0];
        const int64_t n_tokens = sel->ne[1];
        GGML_ASSERT(n_used > 0 && n_tokens > 0 && sel->ne[2] == 1 && sel->ne[3] == 1);
        GGML_ASSERT(n_used == l.n_used);

        const size_t n_ids = (size_t) (n_tokens * n_used);
        ids.resize(n_ids);

        const ggml_backend_buffer_t sel_buf = sel->view_src ? sel->view_src->buffer : sel->buffer;
        const bool sel_on_backend = sel_buf != nullptr && ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(sel_buf));
        const bool sel_is_host    = sel_buf != nullptr && ggml_backend_buffer_is_host(sel_buf);
        const bool sel_dense      = ggml_is_contiguous(sel) || (n_tokens == 1 && sel->nb[0] == sizeof(int32_t));

        device & d = devices[g.id];
        auto sync_compute = [&]() {
            if (d.sync_compute_stream != nullptr) {
                d.sync_compute_stream(backend);
            } else {
                ggml_backend_synchronize(backend);
            }
        };

        const int64_t t_s0 = centurion_prof ? ggml_time_us() : 0;
        if (sel_dense) {
            const size_t nbytes = n_ids * sizeof(int32_t);
            if (sel_on_backend) {
                ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, nbytes);
                sync_compute();
            } else if (sel_is_host) {
                sync_compute();
                std::memcpy(ids.data(), sel->data, nbytes);
            } else {
                ggml_backend_tensor_get(sel, ids.data(), 0, nbytes);
                sync_compute();
            }
        } else {
            const size_t raw_bytes = ggml_nbytes(sel);
            const uint8_t * raw_ptr = nullptr;
            if (sel_is_host) {
                sync_compute();
                raw_ptr = (const uint8_t *) sel->data;
            } else {
                sel_raw.resize(raw_bytes);
                if (sel_on_backend) {
                    ggml_backend_tensor_get_async(backend, sel, sel_raw.data(), 0, raw_bytes);
                    sync_compute();
                } else {
                    ggml_backend_tensor_get(sel, sel_raw.data(), 0, raw_bytes);
                    sync_compute();
                }
                raw_ptr = sel_raw.data();
            }
            for (int64_t i1 = 0; i1 < n_tokens; ++i1) {
                for (int64_t i0 = 0; i0 < n_used; ++i0) {
                    int32_t id;
                    std::memcpy(&id, raw_ptr + i1*sel->nb[1] + i0*sel->nb[0], sizeof(int32_t));
                    ids[(size_t) (i1*n_used + i0)] = id;
                }
            }
        }
        const int64_t t_s1 = centurion_prof ? ggml_time_us() : 0;

        if (trace != nullptr) {
            write_trace(il, n_used);
        }
        if (!profile_counts.empty() && il >= 0 && il < profile_n_layer) {
            const size_t base = (size_t) il * (size_t) profile_n_expert;
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t e = ids[i];
                if (e >= 0 && e < profile_n_expert) {
                    profile_counts[base + (size_t) e]++;
                    profile_total_selections++;
                }
            }
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        const int64_t t_p0 = centurion_prof ? ggml_time_us() : 0;
        const bool was_h2d_prefetched = lc_enabled && lc_h2d_prefetched[il] != 0;
        if (lc_enabled) {
            lc_h2d_prefetched[il] = 0;
            if (n_tokens <= prefetch_max_tokens) {
                if (++lc_seen_gen == 0) {
                    std::fill(lc_seen.begin(), lc_seen.end(), 0);
                    lc_seen_gen = 1;
                }
                lc_cur_uniq.clear();
                const int32_t n_exp = (int32_t) lc_seen.size();
                for (size_t i = 0; i < ids.size(); ++i) {
                    const int32_t e = ids[i];
                    if (e >= 0 && e < n_exp && lc_seen[e] != lc_seen_gen) {
                        lc_seen[e] = lc_seen_gen;
                        lc_cur_uniq.push_back(e);
                    }
                }
                // score any proactive H2D prefetches issued for this layer by il - 1
                if (!lc_h2d_issued_ex[il].empty()) {
                    for (int32_t pe : lc_h2d_issued_ex[il]) {
                        if (pe >= 0 && pe < n_exp && lc_seen[pe] == lc_seen_gen) {
                            lc_h2d_hits++;
                        }
                    }
                    lc_h2d_issued_ex[il].clear();
                }
                // update online cross-layer co-activation table: (il - 1, prev_uniq) -> (il, cur_uniq)
                if (lc_prev_il >= 0 && il == lc_prev_il + 1) {
                    lc_coact.update(lc_prev_il, lc_prev_uniq, lc_cur_uniq);
                }
                // predict top-12 experts for il + 1 and tag future_pin BEFORE g.lru.plan(il) so victim(il) protects them
                const int32_t il_next = il + 1;
                if (il_next < (int32_t) layers.size() && layers[il_next].ig >= 0) {
                    lc_coact.predict(il, lc_cur_uniq, n_expert_used, lc_next_preds, 12);
                    groups[layers[il_next].ig].lru.set_future_pins(il_next, lc_next_preds);
                } else {
                    lc_next_preds.clear();
                    g.lru.clear_future_pins();
                }
                lc_prev_il = il;
                lc_prev_uniq = lc_cur_uniq;
            } else {
                lc_h2d_issued_ex[il].clear();
                lc_next_preds.clear();
                g.lru.clear_future_pins();
                lc_prev_il = -1;
            }
        }
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (prefetch_depth > 0 && !fills.empty()) {
            // the cached set of this layer changed: a request made from the older slot map is no longer trustworthy
            pf_map_gen[il].fetch_add(1, std::memory_order_relaxed);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        const bool use_copy_stream = d.set_copy_stream != nullptr && d.moe_h2d_mark != nullptr;
        auto upload_async = [&](ggml_tensor * t, const void * src_data, size_t off, size_t sz) {
            if (use_copy_stream) {
                d.set_copy_stream(backend, t, src_data, off, sz);
            } else {
                ggml_backend_tensor_set_async(backend, t, src_data, off, sz);
            }
        };

        const int64_t t_u0 = centurion_prof ? ggml_time_us() : 0;
        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool w_pinned = d.stage_ptr == nullptr || w->buffer == nullptr ||
                ggml_backend_buffer_get_type(w->buffer) == d.host_buft;
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src_ptr  = (const uint8_t *) w->data + fills[i].expert*expert_size;
                const size_t    dst_off  = fills[i].slot*expert_size;
                const size_t    total_sz = n*expert_size;
                if (w_pinned) {
                    upload_async(bank, src_ptr, dst_off, total_sz);
                } else {
                    size_t copied = 0;
                    while (copied < total_sz) {
                        const size_t chunk = std::min(total_sz - copied, d.stage_size);
                        if (d.stage_off + chunk > d.stage_size) {
                            if (use_copy_stream && d.sync_copy_stream != nullptr) {
                                d.sync_copy_stream(backend);
                            } else if (!use_copy_stream && d.sync_compute_stream != nullptr) {
                                d.sync_compute_stream(backend);
                            } else {
                                ggml_backend_synchronize(backend);
                            }
                            d.stage_off = 0;
                        }
                        uint8_t * dst_stage = d.stage_ptr + d.stage_off;
                        std::memcpy(dst_stage, src_ptr + copied, chunk);
                        upload_async(bank, dst_stage, dst_off + copied, chunk);
                        d.stage_off += GGML_PAD(chunk, 256);
                        copied += chunk;
                    }
                }
                bytes += total_sz;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        upload_async(scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }
        if (use_copy_stream) {
            d.moe_h2d_mark(backend, !fills.empty() || was_h2d_prefetched);
        }

        // Lightcone-MoE proactive async VRAM H2D prefetch for layer il + 1 on copy stream,
        // overlapping layer il FFN + layer il + 1 attention without blocking stream 0
        if (lc_enabled && lc_h2d && lc_h2d_k > 0 && use_copy_stream && n_tokens <= prefetch_max_tokens &&
                !lc_next_preds.empty() && il + 1 < (int32_t) layers.size()) {
            const int32_t il_next = il + 1;
            layer & l_next = layers[il_next];
            if (l_next.ig >= 0 && groups[l_next.ig].id == g.id) {
                group & g_next = groups[l_next.ig];
                int32_t * next_slots = g_next.lru.slot_map[il_next];
                const int32_t il_active_guard = (l_next.ig == l.ig) ? il : -1;
                int32_t issued = 0;
                lc_h2d_issued_ex[il_next].clear();
                for (const auto & cand : lc_next_preds) {
                    if (issued >= lc_h2d_k || cand.score < lc_min_conf) {
                        break;
                    }
                    const int32_t e_next = cand.expert;
                    if (next_slots == nullptr || e_next < 0 || e_next >= g_next.lru.n_expert || next_slots[e_next] < g_next.n_slots) {
                        continue; // already cached in VRAM
                    }
                    // verify pinned staging ring has enough room without overwriting in-flight layer-il copies
                    if (d.stage_ptr != nullptr) {
                        size_t need_stage = 0;
                        for (size_t ip = 0; ip < l_next.experts.size(); ++ip) {
                            const ggml_tensor * w = l_next.experts[ip];
                            const bool w_pinned = w->buffer == nullptr ||
                                ggml_backend_buffer_get_type(w->buffer) == d.host_buft;
                            if (!w_pinned) {
                                need_stage += GGML_PAD(w->nb[2], 256);
                            }
                        }
                        if (d.stage_off + need_stage > d.stage_size) {
                            break;
                        }
                    }
                    const int32_t s = g_next.lru.victim_for_prefetch(il_active_guard);
                    if (s < 0) {
                        break;
                    }
                    if (g_next.lru.key_of[s] >= 0) {
                        const int32_t old_key = g_next.lru.key_of[s];
                        const int32_t old_il  = g_next.lru.key_layer(old_key);
                        g_next.lru.slot_map[old_il][g_next.lru.key_expert(old_key)] = g_next.lru.empty;
                        if (prefetch_depth > 0) {
                            pf_map_gen[old_il].fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        g_next.lru.n_filled++;
                    }
                    const int32_t key_next = g_next.lru.make_key(il_next, e_next);
                    g_next.lru.key_of[s] = key_next;
                    next_slots[e_next]   = s;
                    g_next.lru.move(s, g_next.lru.class_of(key_next));
                    if (prefetch_depth > 0) {
                        pf_map_gen[il_next].fetch_add(1, std::memory_order_relaxed);
                    }
                    for (size_t ip = 0; ip < l_next.experts.size(); ++ip) {
                        const ggml_tensor * w    = l_next.experts[ip];
                        ggml_tensor       * bank = g_next.banks[ip];
                        const size_t expert_size = w->nb[2];
                        const bool w_pinned = d.stage_ptr == nullptr || w->buffer == nullptr ||
                            ggml_backend_buffer_get_type(w->buffer) == d.host_buft;
                        const uint8_t * src_ptr = (const uint8_t *) w->data + (size_t) e_next * expert_size;
                        const size_t    dst_off = (size_t) s * expert_size;
                        if (w_pinned) {
                            d.set_copy_stream(backend, bank, src_ptr, dst_off, expert_size);
                        } else {
                            uint8_t * dst_stage = d.stage_ptr + d.stage_off;
                            std::memcpy(dst_stage, src_ptr, expert_size);
                            d.set_copy_stream(backend, bank, dst_stage, dst_off, expert_size);
                            d.stage_off += GGML_PAD(expert_size, 256);
                        }
                        bytes += expert_size;
                        for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                            if (ggml_tensor * scale_bank = g_next.scale_banks[ip][k]) {
                                const int64_t rows = g_next.scale_rows[ip][k];
                                const size_t scale_size = rows * sizeof(float);
                                d.set_copy_stream(backend, scale_bank, l_next.scales[ip][k].data() + e_next * rows, (size_t) s * scale_size, scale_size);
                                bytes += scale_size;
                            }
                        }
                    }
                    lc_h2d_prefetched[il_next] = 1;
                    lc_h2d_issued_ex[il_next].push_back(e_next);
                    lc_h2d_issued++;
                    issued++;
                }
            }
        }

        const int64_t t_u1 = centurion_prof ? ggml_time_us() : 0;
        const bool is_small = ids.size() <= (size_t) 8*n_expert_used;
        stats & st = is_small ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        st.calls  += 1;
        if (centurion_layers && is_small) {
            hits_l[il]       += n_hit;
            misses_l[il]     += fills.size() + cpu.size();
            miss_bytes_l[il] += bytes;
            const uint64_t denom  = std::max<size_t>(1, n_cached_layers);
            const uint64_t period = denom * centurion_layers_interval;
            if (st.calls % period == 0) {
                print_layer_stats(st.calls / denom);
            }
        }
        if (lc_enabled && is_small && n_cached_layers > 0) {
            const uint64_t denom  = std::max<size_t>(1, n_cached_layers);
            const uint64_t period = denom * 500;
            if (st.calls % period == 0) {
                print_lightcone_stats(st.calls / denom, false);
            }
        }
        if (centurion_prof) {
            st.sync_us   += (t_s1 - t_s0);
            st.plan_us   += (t_u0 - t_p0);
            st.upload_us += (t_u1 - t_u0);
            if (is_small && st.calls % 400 == 0) {
                const double n_tot = (double) (st.hits + st.misses);
                const double cycles = st.calls / 40.0;
                const double mb_cyc = (st.bytes / (1024.0 * 1024.0)) / cycles;
                const double sy_ms  = (st.sync_us / 1000.0) / cycles;
                const double up_ms  = (st.upload_us / 1000.0) / cycles;
                const double pl_ms  = (st.plan_us / 1000.0) / cycles;
                std::fprintf(stderr, "[CENTURION_MOE] cycles=%.0f hit=%.2f%% miss/lyr=%.2f mb/cyc=%.2f sync_wait=%.2fms plan=%.2fms upload_api=%.2fms eff_bw=%.2fGB/s\n",
                    cycles, 100.0 * st.hits / std::max(1.0, n_tot), st.misses / (double) st.calls, mb_cyc, sy_ms, pl_ms, up_ms,
                    up_ms > 0.001 ? (mb_cyc / 1024.0) / (up_ms / 1000.0) : 0.0);
            }
        }

        // compute mapped cache slots directly on CPU into src->data (slots_host / slots_host_cpu);
        // the downstream view input in this split will H2D-upload them to MUL_MAT_ID's GPU slots buffer on stream 0
        const int32_t * slot_map = (const int32_t *) l.slot_map->data;
        int32_t       * mapped   = (int32_t *) src->data;
        const int32_t   n_expert = (int32_t) l.slot_map->ne[1];
        GGML_ASSERT(ids.size() <= (size_t) ggml_nelements(src));
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t e = ids[i];
            GGML_ASSERT(e >= 0 && e < n_expert);
            mapped[i] = slot_map[e];
        }

        if (prefetch_depth > 0) {
            std::vector<int32_t> & hist = last_ids[il];
            hist.assign(g.lru.uniq.begin(), g.lru.uniq.end());
            if (hist.size() > max_history) {
                hist.resize(max_history);
            }
            std::sort(hist.begin(), hist.end());

            // score the request made for this layer from the routing of the last ubatch
            pf_layer & p = pf_layers[il];
            if (!p.predicted.empty()) {
                uint32_t n_used = 0;
                for (int32_t e : p.predicted) {
                    n_used += std::binary_search(hist.begin(), hist.end(), e) ? 1 : 0;
                }
                p.used   += n_used;
                p.wasted += p.predicted.size() - n_used;
                p.requested += p.predicted.size();
                pf_depth.record((uint32_t) p.predicted.size(), n_used);
                p.predicted.clear();
            }

            // decode only: during a long prefill the requests would storm the page cache
            if (n_tokens <= prefetch_max_tokens) {
                prefetch_enqueue(il);
            }
        }

        return true;
    }

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // the host mapping is still the one the request was made from: a reload or a freed buffer invalidates it
    static bool range_valid(const ggml_tensor * w) {
        if (w->data == nullptr || w->buffer == nullptr || !ggml_backend_buffer_is_host(w->buffer)) {
            return false;
        }
        if (ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return false;
        }
        const char * base = (const char *) ggml_backend_buffer_get_base(w->buffer);
        const char * last = base + ggml_backend_buffer_get_size(w->buffer);
        const char * data = (const char *) w->data;
        return data >= base && data + ggml_nbytes(w) <= last;
    }

    // identity of everything the prefetch of layer j relies on: the experts, their mapping and the slot map
    uint64_t prefetch_token(int32_t j) const {
        uint64_t h = 1469598103934665603ull; // FNV-1a
        auto mix = [&](uint64_t v) {
            h = (h ^ v)*1099511628211ull;
        };
        const layer & l = layers[j];
        mix((uint64_t) l.ig);
        if (l.ig >= 0) {
            mix((uint64_t) (uintptr_t) groups[l.ig].lru.slot_map[j]);
        }
        for (const ggml_tensor * w : l.experts) {
            mix((uint64_t) (uintptr_t) w->data);
            mix((uint64_t) (uintptr_t) w->buffer);
            mix((uint64_t) w->nb[2]);
        }
        return h;
    }

    // warm the page cache of the experts that the next layers are likely to select
    // the routing of adjacent tokens is stable, so the last ubatch is a cheap predictor
    // the copy callback only enqueues here: the madvise calls run on the prefetch worker
    void prefetch_enqueue(int32_t il) {
#if defined(__linux__)
        // the layer indices grow within a ubatch: a wrap starts a new budget and re-tunes the depth
        if (il <= pf_last_il) {
            pf_ubatch_seq.fetch_add(1, std::memory_order_relaxed);
            pf_depth.update();
        }
        pf_last_il = il;

        const int32_t depth = std::min<int32_t>(pf_depth.depth, prefetch_depth);
        const int32_t last  = std::min<int32_t>(il + depth, (int32_t) layers.size() - 1);
        if (depth <= 0 || il >= last) {
            return;
        }
        std::lock_guard<std::mutex> lk(pf_mutex);
        if (pf_stop) {
            return;
        }
        for (int32_t j = il + 1; j <= last; ++j) {
            const layer & l = layers[j];
            const bool has_lc = lc_enabled && j == il + 1 && !lc_next_preds.empty();
            if (l.ig < 0 || (last_ids[j].empty() && !has_lc)) {
                continue;
            }
            // the slot map and the routing statistics are read here, on the copy thread: the worker never touches them
            const group & g = groups[l.ig];
            const int32_t * slots = g.lru.slot_map[j];
            pf_request req;
            req.gen     = ++pf_gen[j];
            req.token   = prefetch_token(j);
            req.map_gen = pf_map_gen[j].load(std::memory_order_relaxed);
            req.experts.reserve(last_ids[j].size() + (has_lc ? lc_next_preds.size() : 0));
            for (int32_t e : last_ids[j]) {
                if (slots != nullptr && slots[e] < g.n_slots) {
                    continue; // already in the MoE cache
                }
                req.experts.push_back({ e, g.lru.decayed_crf(j, g.lru.make_key(j, e)), 0 });
            }
            if (has_lc) {
                for (const auto & cand : lc_next_preds) {
                    const int32_t e = cand.expert;
                    if (slots != nullptr && slots[e] < g.n_slots) {
                        continue;
                    }
                    bool found = false;
                    for (auto & existing : req.experts) {
                        if (existing.expert == e) {
                            existing.confidence += cand.score;
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        req.experts.push_back({ e, cand.score, 0 });
                    }
                }
            }
            // the most likely experts first: the worker spends the budget in this order
            std::stable_sort(req.experts.begin(), req.experts.end(), [](const moe_prefetch::candidate & a, const moe_prefetch::candidate & b) {
                return a.confidence > b.confidence;
            });
            pf_layers[j].predicted.assign(req.experts.size(), 0);
            for (size_t i = 0; i < req.experts.size(); ++i) {
                pf_layers[j].predicted[i] = req.experts[i].expert;
            }
            if (req.experts.empty()) {
                pf_pending.erase(j); // nothing left to warm, drop the older request
            } else {
                pf_pending[j] = std::move(req); // newest request replaces the older one
            }
        }
        pf_cv.notify_one();
#else
        GGML_UNUSED(il);
#endif
    }

#if defined(__linux__)
    void prefetch_main() {
        for (;;) {
            std::unique_lock<std::mutex> lk(pf_mutex);
            pf_cv.wait(lk, [&] { return pf_stop || !pf_pending.empty(); });
            if (pf_stop) {
                return;
            }
            // the next layer first: it is needed soonest
            auto it = pf_pending.begin();
            const int32_t j = it->first;
            pf_request req = std::move(it->second);
            pf_pending.erase(it);
            lk.unlock();
            prefetch_layer(j, req);
        }
    }

    void prefetch_remember(uintptr_t begin, uintptr_t end) {
        if (pf_done.insert({ begin, end }).second) {
            pf_done_order.emplace_back(begin, end);
            if (pf_done_order.size() > prefetch_max_ranges) {
                pf_done.erase(pf_done_order.front());
                pf_done_order.pop_front();
            }
        }
    }

    void prefetch_layer(int32_t j, const pf_request & req) {
        const layer & l = layers[j];
        if (l.ig < 0) {
            return;
        }
        // revalidate the address history before touching any page: a reload or a context recreate
        // changes the tensors, an eviction changes the slot map of the layer
        if (prefetch_token(j) != req.token || pf_map_gen[j].load(std::memory_order_relaxed) != req.map_gen) {
            pf_stale.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
        size_t budget = prefetch_max_bytes;
        const uint64_t seq = pf_ubatch_seq.load(std::memory_order_relaxed);
        if (seq != pf_ubatch_seen) {
            pf_ubatch_seen = seq;
            pf_budget.begin_ubatch(now_ms());
        }
        pf_budget.refill(now_ms());
        for (ggml_tensor * w : l.experts) {
            {
                std::lock_guard<std::mutex> lk(pf_mutex);
                if (pf_stop || pf_gen[j] != req.gen) {
                    return; // a newer request superseded this one
                }
            }
            if (budget == 0) {
                return;
            }
            if (!range_valid(w)) {
                pf_stale.fetch_add(1, std::memory_order_relaxed);
                continue; // a device tensor has no host pages to warm
            }
            const size_t expert_size = w->nb[2];

            // page-aligned cost of each candidate, the budget keeps the most confident ones
            std::vector<moe_prefetch::candidate> cands;
            cands.reserve(req.experts.size());
            for (const auto & c : req.experts) {
                const uintptr_t addr = (uintptr_t) w->data + (size_t) c.expert*expert_size;
                const uintptr_t s = addr & ~(page - 1);
                const uintptr_t t = (addr + expert_size + page - 1) & ~(page - 1);
                cands.push_back({ c.expert, c.confidence, (int64_t) (t - s) });
            }
            size_t  n_dropped = 0;
            const int64_t avail = std::min<int64_t>((int64_t) budget, pf_budget.available());
            std::vector<int32_t> kept = moe_prefetch::pick_within_budget(std::move(cands), avail, &n_dropped);
            pf_dropped.fetch_add(n_dropped, std::memory_order_relaxed);
            std::sort(kept.begin(), kept.end()); // expert order, to merge the adjacent ranges

            uintptr_t begin = 0;
            uintptr_t end   = 0;
            auto issue = [&](uintptr_t s, uintptr_t t) {
                if (s >= t) {
                    return;
                }
                if (pf_done.count({ s, t })) {
                    return;
                }
                const int64_t want  = (int64_t) (t - s);
                const int64_t grant = pf_budget.take(std::min<int64_t>(want, (int64_t) budget));
                if (grant < want) {
                    pf_dropped.fetch_add(1, std::memory_order_relaxed);
                    return; // the budget ran out mid-range, the rest is dropped
                }
                posix_madvise((void *) s, t - s, POSIX_MADV_WILLNEED);
                budget -= t - s;
                pf_bytes.fetch_add(t - s, std::memory_order_relaxed);
                pf_ranges.fetch_add(1, std::memory_order_relaxed);
                pf_pages.fetch_add((t - s)/page, std::memory_order_relaxed);
                prefetch_remember(s, t);
            };
            for (int32_t e : kept) {
                const uintptr_t addr = (uintptr_t) w->data + (size_t) e*expert_size;
                const uintptr_t s = addr & ~(page - 1);
                const uintptr_t t = (addr + expert_size + page - 1) & ~(page - 1);
                if (s <= end) {
                    end = std::max(end, t); // consecutive experts share pages
                    continue;
                }
                issue(begin, end);
                begin = s;
                end   = t;
            }
            issue(begin, end);
        }
    }
#endif

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        // opt-in: LLAMA_MOE_PREFETCH_STATS=1 reports how much of the prefetch was actually used
        if (prefetch_depth > 0 && getenv("LLAMA_MOE_PREFETCH_STATS") != nullptr) {
            uint64_t requested = 0;
            uint64_t used      = 0;
            uint64_t wasted    = 0;
            int32_t  best_layer = -1;
            uint64_t best_used  = 0;
            for (size_t il = 0; il < pf_layers.size(); ++il) {
                const pf_layer & p = pf_layers[il];
                requested += p.requested;
                used      += p.used;
                wasted    += p.wasted;
                if (p.used > best_used) {
                    best_used  = p.used;
                    best_layer = (int32_t) il;
                }
            }
            const double rate = requested > 0 ? 100.0*(double) used/(double) requested : 0.0;
            LLAMA_LOG_INFO("llama_moe_cache: prefetch: requested = %" PRIu64 ", used = %" PRIu64 ", wasted = %" PRIu64
                ", useful rate = %.2f%%, dropped = %" PRIu64 ", stale = %" PRIu64 ", warmed = %" PRIu64 " pages in %" PRIu64 " ranges, %.2f MiB, depth = %d (max %d), best layer = %d (%" PRIu64 " used)\n",
                requested, used, wasted, rate,
                pf_dropped.load(std::memory_order_relaxed), pf_stale.load(std::memory_order_relaxed),
                pf_pages.load(std::memory_order_relaxed), pf_ranges.load(std::memory_order_relaxed),
                pf_bytes.load(std::memory_order_relaxed)/1024.0/1024.0,
                pf_depth.depth, prefetch_depth, best_layer, best_used);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t prefetch_depth) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, prefetch_depth)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map   = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slots_src = pimpl->get_slots_host(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slots_src == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    const int64_t n_used   = selected_experts->ne[0];
    const int64_t n_tokens = selected_experts->ne[1];

    // empty get_rows (0 elements, skipped by all backends -> zero kernels launched):
    // 1. reads host weight slots_src, forcing the scheduler to start a new split right here
    //    (before any shared expert pre_experts_node or Hadamard transform) and invoke copy()
    // 2. keeps selected_experts alive in ggml_gallocr until this split starts
    ggml_tensor * empty_sel = ggml_view_1d(ctx0, selected_experts, 0, 0);
    ggml_tensor * trigger   = ggml_get_rows(ctx0, slots_src, empty_sel); // [n_expert_used, 0]
    if (!ggml_backend_supports_op(pimpl->backend(il), trigger)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, trigger, pimpl->backend(il));
    g.cb(trigger, "ffn_moe_slots_trigger", il);

    pimpl->layers[il].n_used = (int32_t) n_used;
    pimpl->layers[il].sel    = selected_experts;

    // add the trigger now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, trigger);

    // view of slots_src with the exact [n_used, n_tokens] I32 shape expected by build_moe_ffn / MUL_MAT_ID:
    // buffer is NULL during split_graph so downstream MUL_MAT_IDs share this split with zero extra splits;
    // ggml_gallocr then attaches buf_host so copy() H2D-uploads the CPU-mapped slots directly on stream 0
    ggml_tensor * slots = ggml_view_2d(ctx0, slots_src, n_used, n_tokens, n_used * sizeof(int32_t), 0);
    g.cb(slots, "ffn_moe_slots", il);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, n_used, n_tokens);
    }

    return { il, slots, cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
