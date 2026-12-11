#pragma once
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <cstdio>

namespace bw_contract {

// Centralizes hardware budget invariants (single source of truth for caps & residency accounting).
struct MemoryBudgetContract {
    static constexpr int MAX_CPU_THREADS_HARD = 8;
    static constexpr int MAX_RAM_CAP_MB_HARD  = 10000; // < 10 GiB (10240 MiB)
    static constexpr int MAX_VRAM_CAP_MB_HARD = 5050;  // < 5 GiB (5120 MiB)

    int vram_cap_mb   = MAX_VRAM_CAP_MB_HARD;
    int ram_cap_mb    = MAX_RAM_CAP_MB_HARD;
    int cpu_threads   = MAX_CPU_THREADS_HARD;
    int gpu_cold_pct  = 0;

    int total_experts      = 0;
    int vram_experts       = 0;
    int stage_pool_experts = 0;

    void enforce_caps() {
        if (cpu_threads > MAX_CPU_THREADS_HARD) {
            fprintf(stderr, "[contract] Clamping cpu_threads %d -> %d\n", cpu_threads, MAX_CPU_THREADS_HARD);
            cpu_threads = MAX_CPU_THREADS_HARD;
        }
        if (cpu_threads < 1) cpu_threads = 1;
        if (ram_cap_mb > MAX_RAM_CAP_MB_HARD) {
            fprintf(stderr, "[contract] Clamping ram_cap_mb %d -> %d\n", ram_cap_mb, MAX_RAM_CAP_MB_HARD);
            ram_cap_mb = MAX_RAM_CAP_MB_HARD;
        }
        if (vram_cap_mb > MAX_VRAM_CAP_MB_HARD) {
            fprintf(stderr, "[contract] Clamping vram_cap_mb %d -> %d\n", vram_cap_mb, MAX_VRAM_CAP_MB_HARD);
            vram_cap_mb = MAX_VRAM_CAP_MB_HARD;
        }
        if (vram_cap_mb < 1024) vram_cap_mb = 1024;
        if (gpu_cold_pct < 0) gpu_cold_pct = 0;
        if (gpu_cold_pct > 100) gpu_cold_pct = 100;
    }

    bool validate_residency(int observed_vram_experts, int observed_total_experts) {
        total_experts = observed_total_experts;
        vram_experts  = observed_vram_experts;
        if (vram_experts < 0 || vram_experts > total_experts) {
            fprintf(stderr, "[contract] ERROR: invalid residency vram_experts=%d total=%d\n",
                    vram_experts, total_experts);
            return false;
        }
        return true;
    }
};

// Explicit committed vs speculative verify epoch guard: rejected drafts cannot mutate committed_pos.
struct SpeculativeStateGuard {
    int  committed_pos   = 0;
    bool in_verify_epoch = false;
    int  verify_depth    = 0;

    void reset(int pos = 0) {
        committed_pos   = pos;
        in_verify_epoch = false;
        verify_depth    = 0;
    }

    void advance_committed(int delta) {
        assert(!in_verify_epoch && "Cannot advance committed state during active speculative verify epoch");
        committed_pos += delta;
    }

    void begin_verify(int cur_pos, int depth) {
        assert(!in_verify_epoch && "Nested speculative verify epoch not allowed");
        assert(cur_pos == committed_pos && "Speculative verify must start from committed_pos");
        in_verify_epoch = true;
        verify_depth    = depth;
    }

    void commit_verify(int accepted) {
        assert(in_verify_epoch && "commit_verify called outside verify epoch");
        assert(accepted >= 1 && accepted <= verify_depth && "accepted count out of bounds");
        committed_pos  += accepted;
        in_verify_epoch = false;
        verify_depth    = 0;
    }

    void abort_verify() {
        in_verify_epoch = false;
        verify_depth    = 0;
    }
};

// Canonical Wave 108 confidence-gated speculative verify-width policy over T in {4, 6, 8}.
// Uses exact post-selector top-16 softmax probabilities for the current draft block plus
// online-calibrated temperature exponent (q_s = p_s^gamma) and per-width step latency EMAs.
struct ConfidenceVerifyPolicy {
    static constexpr int NUM_WIDTHS = 4;
    static constexpr int T_GRID[NUM_WIDTHS] = {2, 4, 6, 8};

    // Ampere RTX 3050 6GB + NVMe Tier-4 realistic initial step latencies (ms)
    float lat_ms[NUM_WIDTHS] = {115.0f, 175.0f, 240.0f, 300.0f};
    float gamma = 1.15f; // >1 softens overconfident top-16 probs while preserving p=0 and p=1

    void reset() {
        lat_ms[0] = 115.0f;
        lat_ms[1] = 175.0f;
        lat_ms[2] = 240.0f;
        lat_ms[3] = 300.0f;
        gamma = 1.15f;
    }

    static int width_to_index(int vt) {
        if (vt <= 2) return 0;
        if (vt <= 4) return 1;
        if (vt <= 6) return 2;
        return 3;
    }

    float expected_accepted(const float probs[7], int vt) const {
        int drafts = std::max(0, std::min(7, vt - 1));
        float ea = 1.0f;
        float surv = 1.0f;
        for (int s = 0; s < drafts; ++s) {
            float p = probs[s];
            if (p < 1e-4f) p = 1e-4f;
            if (p > 0.9995f) p = 0.9995f;
            float q = powf(p, gamma);
            if (q < 0.005f) q = 0.005f;
            if (q > 0.999f) q = 0.999f;
            surv *= q;
            ea += surv;
        }
        return ea;
    }

    int select_verify_width(const float probs[7]) const {
        int best_T = T_GRID[0];
        float best_tps = -1.0f;
        for (int i = 0; i < NUM_WIDTHS; ++i) {
            int cand_T = T_GRID[i];
            float ea = expected_accepted(probs, cand_T);
            float el = std::max(5.0f, lat_ms[i]);
            float tps = ea / el;
            if (tps > best_tps) {
                best_tps = tps;
                best_T = cand_T;
            }
        }
        return best_T;
    }

    void observe_step(int used_vt, int n_acc, float step_ms, const float probs[7]) {
        float clamped_ms = std::max(5.0f, std::min(1000.0f, step_ms));
        int idx = width_to_index(used_vt);
        lat_ms[idx] = 0.82f * lat_ms[idx] + 0.18f * clamped_ms;
        // Preserve soft monotonicity across {2, 4, 6, 8} so unvisited widths stay well-ordered.
        for (int i = 1; i < NUM_WIDTHS; ++i) {
            if (lat_ms[i] < lat_ms[i - 1] + 0.25f) lat_ms[i] = lat_ms[i - 1] + 0.25f;
        }

        if (used_vt > 1 && n_acc >= 1) {
            float pred_acc = expected_accepted(probs, used_vt);
            float err = (float)n_acc - pred_acc; // negative = overconfident -> increase gamma
            gamma -= 0.04f * err;
            if (gamma < 0.50f) gamma = 0.50f;
            if (gamma > 3.00f) gamma = 3.00f;
        }
    }
};

// Canonical Wave 109 heterogeneous (8P+4E) cold-MoE scheduling policy.
// Uses LPT (Longest-Processing-Time-First, descending token count M) ordering and
// zero-barrier pipelined 16-tile GU->DN work-stealing across all multi-thread layers
// to eliminate E-core coarse-expert straggler tails while preserving bit-identical FP32 math.
struct ColdSchedulePolicy {
    static constexpr int MAX_PIPELINED_GROUPS = 128;
    bool enabled = true; // BW_COLD_SCHED_LPT=1 default (=0 restores Wave 108 mode-0 cutoff)

    bool use_pipelined_tiles(int n_groups, int n_threads) const {
        if (n_groups <= 0 || n_threads <= 1) return false;
        if (!enabled) return (n_groups < n_threads);
        return (n_groups <= MAX_PIPELINED_GROUPS);
    }

    template <typename GroupT>
    void order_groups(GroupT* groups, int n_groups) const {
        if (!enabled || groups == nullptr || n_groups <= 1) return;
        std::stable_sort(groups, groups + n_groups,
                         [](const GroupT& a, const GroupT& b) { return a.count > b.count; });
    }
};

} // namespace bw_contract
