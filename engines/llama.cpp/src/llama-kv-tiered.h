#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

class llama_kv_cache;
struct llama_model;

// Telemetry counters for Tiered QSA KV Residency (Phase 3A).
struct llama_kv_tiered_stats {
    uint64_t cold_misses     = 0;   // 4-token blocks fetched from Tier 1/2 into Tier 0 VRAM
    uint64_t hot_hits        = 0;   // 4-token blocks already resident in Tier 0 VRAM
    uint64_t evictions       = 0;   // CLOCK second-chance evictions from Tier 0 VRAM
    uint64_t writes_mirrored = 0;   // 4-token blocks mirrored to Tier 1/2 backing
    double   kv_h2d_mb       = 0.0; // cumulative MiB uploaded H2D from Tier 1/2 to Tier 0
    double   kv_h2d_ms       = 0.0; // cumulative ms spent staging + uploading
};

// Manages 3-tier 4-token QSA KV block residency (2.25 KiB/block/layer in Q4_0) across:
//   - Tier 0 (VRAM): hot resident pool of W_res cells (8K..64K via LLAMA_KV_RESIDENT)
//     with per-layer CLOCK / second-chance page table:
//       block_to_vram[n_blocks_max] + vram_to_block[n_vram_blocks].
//   - Tier 1 (Host RAM): authoritative per-layer K/V backing + 16 MiB pinned bounce ring (host_buft).
//   - Tier 2 (Optional NVMe MAP_SHARED file): when LLAMA_KV_SPILL_DIR is set, backs cold KV
//     with a sparse fallocate file qsa_kv_<n_ctx>.bin (MADV_RANDOM / MADV_WILLNEED) so
//     RssAnon = 0 and persistent conversation-state spill/restore is instant.
class llama_kv_tiered {
public:
    static constexpr size_t   BOUNCE_RING_BYTES = 16u * 1024u * 1024u; // 16 MiB pinned bounce ring
    static constexpr uint32_t MAX_STAGE_TOKENS  = 512u;

    llama_kv_tiered(
            const llama_model & model,
            uint32_t            n_ctx,
            uint32_t            n_resident_cells,
            ggml_type           type_k,
            ggml_type           type_v,
            bool                   offload,
            const std::string    & spill_dir  = "",
            uint32_t               block_size = 4,
            const llama_kv_cache * mem_attn   = nullptr);

    ~llama_kv_tiered();

    llama_kv_tiered(const llama_kv_tiered &) = delete;
    llama_kv_tiered & operator=(const llama_kv_tiered &) = delete;

    // Layout & backing accessors
    uint32_t get_n_ctx()            const { return n_ctx; }
    uint32_t get_n_resident_cells() const { return n_resident_cells; }
    uint32_t get_block_size()       const { return block_size; }
    uint32_t get_n_blocks_max()     const { return n_blocks_max; }
    uint32_t get_n_vram_blocks()    const { return n_vram_blocks; }
    bool     is_nvme_backed()       const { return nvme_fd >= 0 && nvme_map != nullptr; }
    bool     has_spilled()          const { return spilled; }
    const std::string & get_spill_path() const { return spill_path; }

    // One-time spill transition from GPU-direct identity fast-path (n_kv <= W_res) into tiered mode:
    // copies [0..min(W_res, max_cells)) from k_vram/v_vram -> k_backing/v_backing and seeds page tables.
    void ensure_spilled_from_vram(ggml_backend_t backend, uint32_t max_cells = UINT32_MAX);

    bool          has_layer(int32_t il) const;
    ggml_tensor * get_k_vram(int32_t il) const;
    ggml_tensor * get_v_vram(int32_t il) const;
    ggml_tensor * get_k_stage(int32_t il) const;
    ggml_tensor * get_v_stage(int32_t il) const;
    ggml_tensor * get_rows_host(int32_t il) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // Register a per-layer host staging tensor (qsa_kv_rows_host) and optional top_k/k_idxs tensors
    // so the scheduler copy callback (sched_copy_experts) can dispatch directly to stage_qsa_layer.
    void register_layer_staging(
            int32_t             il,
            ggml_tensor       * qsa_kv_rows_host,
            const ggml_tensor * top_k_tensor     = nullptr,
            const ggml_tensor * k_idxs_tensor    = nullptr,
            bool                gpu_staged       = false,
            const ggml_tensor * pool_idxs_tensor = nullptr,
            const ggml_tensor * tail_idxs_tensor = nullptr,
            ggml_tensor       * sel_tensor       = nullptr,
            uint32_t            n_kv             = 0);

    // D2Hs top_k into pinned host memory, deduplicates selected 4-token pool IDs, gathers any
    // cold misses from Tier 1/2 into the 16 MiB pinned bounce ring, uploads them into
    // CLOCK-evicted VRAM slots, and writes exact physical VRAM cell indices into qsa_kv_rows_host.
    bool stage_qsa_layer(
            ggml_backend_t      backend,
            int32_t             il,
            const ggml_tensor * top_k_tensor,
            ggml_tensor       * qsa_kv_rows_host,
            int64_t             n_tokens);

    // Scheduler copy-callback dispatch: intercepts copies from a registered qsa_kv_rows_host
    // tensor, runs stage_qsa_layer, and H2D-uploads the populated physical VRAM cell indices.
    bool dispatch_copy(
            ggml_backend_t      backend,
            const ggml_tensor * src,
            ggml_tensor       * dst,
            ggml_cgraph       * graph);

    // Mirrors newly written K/V cells for layer `il` into Tier 1/2 authoritative backing and
    // updates Tier 0 VRAM residency metadata.
    void mirror_written_blocks(
            ggml_backend_t      backend,
            int32_t             il,
            const ggml_tensor * k_src,
            const ggml_tensor * v_src,
            const uint32_t    * cell_ids,
            size_t              n_cells,
            bool                src_is_contiguous_batch = false);

    // Invalidates logical cells in [cell_begin, cell_end) across all layers (evicting affected
    // 4-token blocks from Tier 0 page tables).
    void invalidate_cells(uint32_t cell_begin, uint32_t cell_end = UINT32_MAX);

    // Invalidates an explicit list of logical cell indices across all layers.
    void invalidate_cells(const std::vector<uint32_t> & cell_ids);

    llama_kv_tiered_stats get_stats() const { return stats; }
    void                  reset_stats()     { stats = {}; }

private:
    struct layer_state {
        int32_t  il            = -1;
        uint32_t n_embd_k_gqa  = 0;
        uint32_t n_embd_v_gqa  = 0;
        size_t   k_row_bytes   = 0;
        size_t   v_row_bytes   = 0;
        size_t   k_block_bytes = 0; // block_size * k_row_bytes (1.125 KiB in Q4_0 for Qwen4)
        size_t   v_block_bytes = 0; // block_size * v_row_bytes (1.125 KiB in Q4_0 for Qwen4)

        // Tier 0 (VRAM) hot resident pool + GPU staging buffers for spilled writes
        ggml_tensor * k_vram  = nullptr;
        ggml_tensor * v_vram  = nullptr;
        ggml_tensor * k_stage = nullptr;
        ggml_tensor * v_stage = nullptr;

        // Tier 1 (Host RAM) or Tier 2 (NVMe MAP_SHARED) authoritative backing
        uint8_t * k_backing = nullptr;
        uint8_t * v_backing = nullptr;

        // Optional direct view of mem_attn's host K/V tensors (eliminates duplicate RAM & syncs cpy_k/cpy_v)
        ggml_tensor * k_mem = nullptr;
        ggml_tensor * v_mem = nullptr;

        // CLOCK / second-chance page table
        std::vector<int32_t> block_to_vram; // [n_blocks_max], -1 = cold
        std::vector<int32_t> vram_to_block; // [n_vram_blocks], -1 = free
        std::vector<uint8_t> ref_bit;       // [n_vram_blocks]
        std::vector<uint8_t> step_pinned;   // [n_vram_blocks], pinned during active stage_qsa_layer
        uint32_t             clock_hand = 0;

        // Staging bindings for scheduler copy-callback dispatch
        ggml_tensor       * rows_host      = nullptr;
        const ggml_tensor * last_top_k     = nullptr;
        const ggml_tensor * last_k_idxs    = nullptr;
        const ggml_tensor * last_pool_idxs = nullptr;
        const ggml_tensor * last_tail_idxs = nullptr;
        ggml_tensor       * last_sel       = nullptr;
        uint32_t            last_n_kv      = 0;
        bool                gpu_staged     = false;
    };

    const llama_kv_cache * mem_attn = nullptr;
    uint32_t  n_ctx            = 0;
    uint32_t  n_resident_cells = 0;
    uint32_t  block_size       = 4;
    uint32_t  n_blocks_max     = 0;
    uint32_t  n_vram_blocks    = 0;
    ggml_type type_k           = GGML_TYPE_F16;
    ggml_type type_v           = GGML_TYPE_F16;
    bool      spilled          = false;

    std::vector<layer_state>              layers;
    std::unordered_map<int32_t, size_t>   map_layer_ids;
    std::unordered_map<const ggml_tensor *, int32_t> rows_host_to_layer;

    // Tier 0 ggml contexts and device buffers (grouped by buffer type)
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr>        vram_ctxs;
    std::map<ggml_backend_buffer_type_t, ggml_backend_buffer_ptr> vram_bufs;

    // Tier 1 (Host RAM) backing allocation (used when Tier 2 NVMe is disabled or unavailable)
    std::vector<uint8_t> ram_backing;

    // Tier 2 (Optional NVMe MAP_SHARED) file backing
    std::string spill_path;
    int         nvme_fd         = -1;
    void      * nvme_map        = nullptr;
    size_t      nvme_map_bytes  = 0;
    size_t      page_size       = 4096;

    // Tier 1 pinned bounce ring (16 MiB via host_buft) + pinned top_k D2H buffer
    ggml_backend_buffer_type_t host_buft      = nullptr;
    ggml_backend_buffer_ptr    bounce_buf;
    uint8_t                  * bounce_ptr     = nullptr;
    size_t                     bounce_size    = 0;
    size_t                     bounce_offset  = 0;

    ggml_backend_buffer_ptr    topk_host_buf;
    int32_t                  * topk_host_ptr  = nullptr;
    size_t                     topk_host_cap  = 0; // in int32_t elements
    std::vector<uint8_t>       topk_raw_scratch;

    // Persistent WEIGHTS host buffer holding one [row_width, max_tokens] I32 rows_host tensor per QSA layer
    ggml_context_ptr           rows_host_ctx;
    ggml_backend_buffer_ptr    rows_host_buf;

    // Reusable per-step deduplication scratch (O(1) generation reset)
    std::vector<uint32_t> seen_gen;
    uint32_t              cur_gen = 0;
    std::vector<int32_t>  unique_pools;
    std::vector<int32_t>  cold_pools;
    std::vector<std::pair<int32_t, int32_t>> cold_assignments; // (vram_slot, block_id)
    std::vector<size_t>      unstaged_mask_positions;
    std::vector<ggml_fp16_t> sel_patch_scratch;

    llama_kv_tiered_stats stats;

    // Internal helpers
    void    ensure_topk_host(size_t n_elems);
    uint8_t * alloc_bounce(ggml_backend_t backend, size_t nbytes);
    int32_t alloc_clock_slot(layer_state & l);
    void    advise_willneed(const void * ptr, size_t len) const;
    bool    init_nvme_backing(const std::string & spill_dir, size_t total_bytes);
};
