#include "llama-kv-tiered.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

constexpr size_t BOUNCE_ALIGN = 256;

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

bool parse_rows_host_layer_name(const char * name, int32_t & il_out) {
    if (name == nullptr) {
        return false;
    }
    static constexpr const char * kPrefix = "qsa_kv_rows_host_l";
    const size_t prefix_len = std::strlen(kPrefix);
    if (std::strncmp(name, kPrefix, prefix_len) != 0) {
        return false;
    }
    const char * p = name + prefix_len;
    if (*p < '0' || *p > '9') {
        return false;
    }
    char * end = nullptr;
    const long val = std::strtol(p, &end, 10);
    if (end == p || val < 0 || val > 100000) {
        return false;
    }
    il_out = (int32_t) val;
    return true;
}

} // namespace

llama_kv_tiered::llama_kv_tiered(
        const llama_model & model,
        uint32_t            n_ctx_in,
        uint32_t            n_resident_in,
        ggml_type           type_k_in,
        ggml_type           type_v_in,
        bool                   offload,
        const std::string    & spill_dir,
        uint32_t               block_size_in,
        const llama_kv_cache * mem_attn_in) :
    mem_attn(mem_attn_in),
    block_size(std::max<uint32_t>(1u, block_size_in)),
    type_k(type_k_in),
    type_v(type_v_in) {
    const auto & hparams = model.hparams;

    if (hparams.indexer_kpool > 0) {
        block_size = hparams.indexer_kpool;
    }

    n_ctx            = align_up(std::max<uint32_t>(n_ctx_in, block_size), block_size);
    const uint32_t w = std::min<uint32_t>(std::max<uint32_t>(n_resident_in, block_size), n_ctx);
    n_resident_cells = (w / block_size) * block_size;
    n_blocks_max     = n_ctx / block_size;
    n_vram_blocks    = n_resident_cells / block_size;

#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    const long ps = sysconf(_SC_PAGESIZE);
    if (ps > 0) {
        page_size = (size_t) ps;
    }
#endif

    // Collect full-attention (QSA) layers that carry KV cache
    const uint32_t n_layer = hparams.n_layer_cache();
    struct layer_spec {
        int32_t                    il;
        uint32_t                   n_embd_k;
        uint32_t                   n_embd_v;
        ggml_backend_buffer_type_t buft;
    };
    std::vector<layer_spec> specs;
    std::map<ggml_backend_buffer_type_t, size_t> buft_tensor_counts;

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!hparams.has_kv(il) || hparams.is_recr(il)) {
            continue;
        }
        // Only trunk layers (skip MTP/NextN unless they share the cache range)
        if (il >= hparams.n_layer() && hparams.n_layer_cache() == hparams.n_layer_all) {
            continue;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        if (offload) {
            auto * dev = model.dev_layer(hparams.cache_layer_to_model(il));
            if (dev != nullptr) {
                buft = ggml_backend_dev_buffer_type(dev);
                if (host_buft == nullptr) {
                    host_buft = ggml_backend_dev_host_buffer_type(dev);
                }
            }
        }

        specs.push_back({
            (int32_t) il,
            hparams.n_embd_k_gqa(il),
            hparams.n_embd_v_gqa(il),
            buft,
        });
        buft_tensor_counts[buft] += 4; // k_vram + v_vram + k_stage + v_stage
    }

    if (host_buft == nullptr && !model.devices.empty()) {
        host_buft = ggml_backend_dev_host_buffer_type(model.devices[0].dev);
    }
    if (host_buft == nullptr) {
        host_buft = ggml_backend_cpu_buffer_type();
    }

    // Create Tier 0 ggml contexts (one per unique buffer type)
    for (const auto & [buft, n_tensors] : buft_tensor_counts) {
        struct ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() * n_tensors,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            throw std::runtime_error("llama_kv_tiered: failed to create ggml context for Tier 0 VRAM pool");
        }
        vram_ctxs.emplace(buft, ggml_context_ptr(ctx));
    }

    // Compute Tier 1/2 total backing size (page-aligned per layer K and V regions)
    size_t total_backing_bytes = 0;
    layers.reserve(specs.size());

    for (const auto & sp : specs) {
        layer_state l;
        l.il            = sp.il;
        l.n_embd_k_gqa  = sp.n_embd_k;
        l.n_embd_v_gqa  = sp.n_embd_v;
        l.k_row_bytes   = ggml_row_size(type_k, sp.n_embd_k);
        l.v_row_bytes   = ggml_row_size(type_v, sp.n_embd_v);
        l.k_block_bytes = l.k_row_bytes * block_size;
        l.v_block_bytes = l.v_row_bytes * block_size;
        if (mem_attn != nullptr) {
            l.k_mem = mem_attn->get_k_storage(sp.il);
            l.v_mem = mem_attn->get_v_storage(sp.il);
        }

        ggml_context * ctx = vram_ctxs.at(sp.buft).get();
        l.k_vram  = ggml_new_tensor_2d(ctx, type_k, sp.n_embd_k, n_resident_cells);
        l.v_vram  = ggml_new_tensor_2d(ctx, type_v, sp.n_embd_v, n_resident_cells);
        l.k_stage = ggml_new_tensor_2d(ctx, type_k, sp.n_embd_k, MAX_STAGE_TOKENS);
        l.v_stage = ggml_new_tensor_2d(ctx, type_v, sp.n_embd_v, MAX_STAGE_TOKENS);
        ggml_format_name(l.k_vram,  "tiered_k_l%d", sp.il);
        ggml_format_name(l.v_vram,  "tiered_v_l%d", sp.il);
        ggml_format_name(l.k_stage, "tiered_k_stage_l%d", sp.il);
        ggml_format_name(l.v_stage, "tiered_v_stage_l%d", sp.il);

        l.block_to_vram.assign(n_blocks_max, -1);
        l.vram_to_block.assign(n_vram_blocks, -1);
        l.ref_bit.assign(n_vram_blocks, 0);
        l.step_pinned.assign(n_vram_blocks, 0);
        l.clock_hand = 0;

        total_backing_bytes += align_up((size_t) n_blocks_max * l.k_block_bytes, page_size);
        total_backing_bytes += align_up((size_t) n_blocks_max * l.v_block_bytes, page_size);

        map_layer_ids[sp.il] = layers.size();
        layers.push_back(std::move(l));
    }

    // Allocate Tier 0 VRAM backend buffers
    size_t total_vram_bytes = 0;
    for (auto & [buft, ctx] : vram_ctxs) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        if (!buf) {
            throw std::runtime_error("llama_kv_tiered: failed to allocate Tier 0 VRAM buffer");
        }
        ggml_backend_buffer_clear(buf, 0);
        total_vram_bytes += ggml_backend_buffer_get_size(buf);
        vram_bufs.emplace(buft, ggml_backend_buffer_ptr(buf));
    }

    // Allocate 16 MiB pinned bounce ring via host_buft
    bounce_buf.reset(ggml_backend_buft_alloc_buffer(host_buft, BOUNCE_RING_BYTES));
    if (!bounce_buf && host_buft != ggml_backend_cpu_buffer_type()) {
        host_buft = ggml_backend_cpu_buffer_type();
        bounce_buf.reset(ggml_backend_buft_alloc_buffer(host_buft, BOUNCE_RING_BYTES));
    }
    if (!bounce_buf) {
        throw std::runtime_error("llama_kv_tiered: failed to allocate 16 MiB pinned bounce ring");
    }
    bounce_ptr    = static_cast<uint8_t *>(ggml_backend_buffer_get_base(bounce_buf.get()));
    bounce_size   = ggml_backend_buffer_get_size(bounce_buf.get());
    bounce_offset = 0;

    // Pre-allocate initial pinned host buffer for top_k D2H (16K int32 entries = 64 KiB)
    ensure_topk_host(16384);

    // Allocate persistent USAGE_WEIGHTS host buffer for per-layer qsa_kv_rows_host tensors
    // (ggml_backend_sched only invokes callback_copy when ggml_backend_sched_is_host_weight(input) is true)
    size_t rows_host_bytes = 0;
    if (!layers.empty()) {
        static constexpr uint32_t MAX_ROWS_HOST_TOKENS = 512u;
        const uint32_t n_top_pool_max = hparams.indexer_top_k > 0
            ? std::max<uint32_t>(1u, hparams.indexer_top_k / block_size)
            : 64u;
        const uint32_t rows_host_width = block_size * n_top_pool_max + (block_size - 1u);

        struct ggml_init_params rparams = {
            /*.mem_size   =*/ ggml_tensor_overhead() * layers.size(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        rows_host_ctx.reset(ggml_init(rparams));
        if (!rows_host_ctx) {
            throw std::runtime_error("llama_kv_tiered: failed to create ggml context for rows_host");
        }
        for (auto & l : layers) {
            l.rows_host = ggml_new_tensor_2d(rows_host_ctx.get(), GGML_TYPE_I32, rows_host_width, MAX_ROWS_HOST_TOKENS);
            ggml_format_name(l.rows_host, "qsa_kv_rows_host_l%d", l.il);
        }

        ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rows_host_ctx.get(), host_buft);
        if (!rbuf && host_buft != ggml_backend_cpu_buffer_type()) {
            rbuf = ggml_backend_alloc_ctx_tensors_from_buft(rows_host_ctx.get(), ggml_backend_cpu_buffer_type());
        }
        if (!rbuf) {
            throw std::runtime_error("llama_kv_tiered: failed to allocate persistent rows_host buffer");
        }
        rows_host_buf.reset(rbuf);
        ggml_backend_buffer_set_usage(rows_host_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_buffer_clear(rows_host_buf.get(), 0);
        rows_host_bytes = ggml_backend_buffer_get_size(rows_host_buf.get());

        for (const auto & l : layers) {
            rows_host_to_layer[l.rows_host] = l.il;
        }
    }

    seen_gen.assign(n_blocks_max, 0);
    unique_pools.reserve(1024);
    cold_pools.reserve(1024);
    cold_assignments.reserve(1024);

    // Allocate Tier 2 (NVMe MAP_SHARED) if LLAMA_KV_SPILL_DIR is set, else alias mem_attn's host RAM (or allocate Tier 1 RAM)
    // Placed last in the constructor so any throwing allocation above never leaks nvme_fd / nvme_map.
    uint8_t * backing_base = nullptr;
    bool alias_mem_attn = false;
    if (total_backing_bytes > 0) {
        if (!spill_dir.empty() && init_nvme_backing(spill_dir, total_backing_bytes)) {
            backing_base = static_cast<uint8_t *>(nvme_map);
        } else {
            alias_mem_attn = !layers.empty();
            for (const auto & l : layers) {
                if (l.k_mem == nullptr || l.k_mem->data == nullptr ||
                    l.v_mem == nullptr || l.v_mem->data == nullptr ||
                    l.k_mem->type != type_k || l.v_mem->type != type_v ||
                    l.k_mem->ne[0] != (int64_t) l.n_embd_k_gqa || l.k_mem->ne[1] < (int64_t) n_ctx || l.k_mem->nb[1] != l.k_row_bytes ||
                    l.v_mem->ne[0] != (int64_t) l.n_embd_v_gqa || l.v_mem->ne[1] < (int64_t) n_ctx || l.v_mem->nb[1] != l.v_row_bytes ||
                    l.k_mem->buffer == nullptr || !ggml_backend_buffer_is_host(l.k_mem->buffer) ||
                    l.v_mem->buffer == nullptr || !ggml_backend_buffer_is_host(l.v_mem->buffer)) {
                    alias_mem_attn = false;
                    break;
                }
            }
            if (!alias_mem_attn) {
                ram_backing.assign(total_backing_bytes, 0);
                backing_base = ram_backing.data();
            }
        }

        size_t off = 0;
        for (auto & l : layers) {
            if (alias_mem_attn) {
                l.k_backing = static_cast<uint8_t *>(l.k_mem->data);
                l.v_backing = static_cast<uint8_t *>(l.v_mem->data);
            } else {
                const size_t k_region = align_up((size_t) n_blocks_max * l.k_block_bytes, page_size);
                const size_t v_region = align_up((size_t) n_blocks_max * l.v_block_bytes, page_size);
                l.k_backing = backing_base + off;
                off += k_region;
                l.v_backing = backing_base + off;
                off += v_region;
            }
        }
    }

    LLAMA_LOG_INFO(
        "%s: initialized %zu QSA layers, n_ctx=%u, W_res=%u (%u/%u blocks, kpool=%u), "
        "Tier0=%.2f MiB, Tier%d=%.2f MiB (%s), bounce=%.2f MiB, rows_host=%.2f MiB (%s)\n",
        __func__,
        layers.size(),
        n_ctx,
        n_resident_cells,
        n_vram_blocks,
        n_blocks_max,
        block_size,
        total_vram_bytes / (1024.0 * 1024.0),
        is_nvme_backed() ? 2 : 1,
        (alias_mem_attn ? 0.0 : total_backing_bytes) / (1024.0 * 1024.0),
        is_nvme_backed() ? spill_path.c_str() : (alias_mem_attn ? "Host RAM (mem_attn alias)" : "Host RAM"),
        bounce_size / (1024.0 * 1024.0),
        rows_host_bytes / (1024.0 * 1024.0),
        ggml_backend_buft_name(host_buft));
}

llama_kv_tiered::~llama_kv_tiered() {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (nvme_map != nullptr && nvme_map != MAP_FAILED) {
        munmap(nvme_map, nvme_map_bytes);
        nvme_map = nullptr;
    }
    if (nvme_fd >= 0) {
        close(nvme_fd);
        nvme_fd = -1;
    }
#endif
}

bool llama_kv_tiered::init_nvme_backing(const std::string & spill_dir, size_t total_bytes) {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    std::string dir = spill_dir;
    while (dir.size() > 1 && dir.back() == '/') {
        dir.pop_back();
    }

    // Best-effort create spill_dir if absent
    struct stat st = {};
    if (stat(dir.c_str(), &st) != 0) {
        if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
            LLAMA_LOG_WARN("%s: failed to create spill dir '%s': %s (falling back to Tier 1 RAM)\n",
                __func__, dir.c_str(), std::strerror(errno));
            return false;
        }
    }

    spill_path = dir + "/qsa_kv_" + std::to_string(n_ctx) + ".bin";
    const int fd = open(spill_path.c_str(), O_RDWR | O_CREAT, 0600);
    if (fd < 0) {
        LLAMA_LOG_WARN("%s: failed to open NVMe spill file '%s': %s (falling back to Tier 1 RAM)\n",
            __func__, spill_path.c_str(), std::strerror(errno));
        spill_path.clear();
        return false;
    }

    bool sized = false;
#if defined(__linux__)
    if (fallocate(fd, 0, 0, (off_t) total_bytes) == 0) {
        sized = true;
    } else if (errno == EOPNOTSUPP || errno == ENOSYS || errno == EINVAL) {
        sized = (ftruncate(fd, (off_t) total_bytes) == 0);
    }
#else
    sized = (ftruncate(fd, (off_t) total_bytes) == 0);
#endif
    if (!sized) {
        LLAMA_LOG_WARN("%s: failed to size NVMe spill file '%s' to %zu bytes: %s (falling back to Tier 1 RAM)\n",
            __func__, spill_path.c_str(), total_bytes, std::strerror(errno));
        unlink(spill_path.c_str());
        close(fd);
        spill_path.clear();
        return false;
    }

    void * ptr = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        LLAMA_LOG_WARN("%s: mmap(MAP_SHARED) failed for '%s': %s (falling back to Tier 1 RAM)\n",
            __func__, spill_path.c_str(), std::strerror(errno));
        unlink(spill_path.c_str());
        close(fd);
        spill_path.clear();
        return false;
    }

    // Unlink immediately after mmap so the kernel auto-reclaims the spill file even on crash/SIGKILL.
    unlink(spill_path.c_str());

    (void) madvise(ptr, total_bytes, MADV_RANDOM);

    nvme_fd        = fd;
    nvme_map       = ptr;
    nvme_map_bytes = total_bytes;
    return true;
#else
    (void) spill_dir;
    (void) total_bytes;
    LLAMA_LOG_WARN("%s: NVMe MAP_SHARED spill not supported on this platform (falling back to Tier 1 RAM)\n", __func__);
    return false;
#endif
}

void llama_kv_tiered::advise_willneed(const void * ptr, size_t len) const {
#if defined(__linux__) || defined(__unix__) || defined(__APPLE__)
    if (!is_nvme_backed() || ptr == nullptr || len == 0) {
        return;
    }
    const uintptr_t addr         = (uintptr_t) ptr;
    const uintptr_t aligned_addr = addr & ~(uintptr_t) (page_size - 1);
    const size_t    aligned_len  = align_up((size_t) (addr - aligned_addr) + len, page_size);
    (void) madvise((void *) aligned_addr, aligned_len, MADV_WILLNEED);
#else
    (void) ptr;
    (void) len;
#endif
}

bool llama_kv_tiered::has_layer(int32_t il) const {
    return map_layer_ids.find(il) != map_layer_ids.end();
}

ggml_tensor * llama_kv_tiered::get_k_vram(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return it == map_layer_ids.end() ? nullptr : layers[it->second].k_vram;
}

ggml_tensor * llama_kv_tiered::get_v_vram(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return it == map_layer_ids.end() ? nullptr : layers[it->second].v_vram;
}

ggml_tensor * llama_kv_tiered::get_k_stage(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return it == map_layer_ids.end() ? nullptr : layers[it->second].k_stage;
}

ggml_tensor * llama_kv_tiered::get_v_stage(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return it == map_layer_ids.end() ? nullptr : layers[it->second].v_stage;
}

ggml_tensor * llama_kv_tiered::get_rows_host(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    return it == map_layer_ids.end() ? nullptr : layers[it->second].rows_host;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_tiered::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb;
    for (const auto & [buft, buf] : vram_bufs) {
        if (buf) {
            mb[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    if (bounce_buf) {
        mb[ggml_backend_buffer_get_type(bounce_buf.get())] += ggml_backend_buffer_get_size(bounce_buf.get());
    }
    if (topk_host_buf) {
        mb[ggml_backend_buffer_get_type(topk_host_buf.get())] += ggml_backend_buffer_get_size(topk_host_buf.get());
    }
    if (rows_host_buf) {
        mb[ggml_backend_buffer_get_type(rows_host_buf.get())] += ggml_backend_buffer_get_size(rows_host_buf.get());
    }
    return mb;
}

void llama_kv_tiered::register_layer_staging(
        int32_t             il,
        ggml_tensor       * qsa_kv_rows_host,
        const ggml_tensor * top_k_tensor,
        const ggml_tensor * k_idxs_tensor,
        bool                gpu_staged,
        const ggml_tensor * pool_idxs_tensor,
        const ggml_tensor * tail_idxs_tensor,
        ggml_tensor       * sel_tensor,
        uint32_t            n_kv) {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return;
    }
    layer_state & l = layers[it->second];
    if (qsa_kv_rows_host != nullptr && l.rows_host != qsa_kv_rows_host) {
        if (l.rows_host != nullptr) {
            rows_host_to_layer.erase(l.rows_host);
        }
        l.rows_host = qsa_kv_rows_host;
    }
    l.last_top_k     = top_k_tensor;
    l.last_k_idxs    = k_idxs_tensor;
    l.last_pool_idxs = pool_idxs_tensor;
    l.last_tail_idxs = tail_idxs_tensor;
    l.last_sel       = sel_tensor;
    l.last_n_kv      = n_kv;
    l.gpu_staged     = gpu_staged;
    if (l.rows_host != nullptr) {
        rows_host_to_layer[l.rows_host] = il;
    }
}

void llama_kv_tiered::ensure_topk_host(size_t n_elems) {
    if (n_elems <= topk_host_cap && topk_host_ptr != nullptr) {
        return;
    }
    const size_t new_cap   = std::max<size_t>(n_elems, std::max<size_t>(16384, topk_host_cap * 2));
    const size_t new_bytes = align_up(new_cap * sizeof(int32_t), BOUNCE_ALIGN);
    ggml_backend_buffer_ptr next(ggml_backend_buft_alloc_buffer(host_buft, new_bytes));
    if (!next) {
        next.reset(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), new_bytes));
    }
    if (!next) {
        throw std::runtime_error("llama_kv_tiered: failed to allocate pinned top_k host buffer");
    }
    topk_host_buf = std::move(next);
    topk_host_ptr = static_cast<int32_t *>(ggml_backend_buffer_get_base(topk_host_buf.get()));
    topk_host_cap = ggml_backend_buffer_get_size(topk_host_buf.get()) / sizeof(int32_t);
}

uint8_t * llama_kv_tiered::alloc_bounce(ggml_backend_t backend, size_t nbytes) {
    const size_t aligned = align_up(nbytes, BOUNCE_ALIGN);
    GGML_ASSERT(aligned <= bounce_size);
    if (bounce_offset + aligned > bounce_size) {
        // Synchronize before wrapping so in-flight async H2D transfers finish cleanly
        if (backend != nullptr) {
            ggml_backend_synchronize(backend);
        }
        bounce_offset = 0;
    }
    uint8_t * ptr = bounce_ptr + bounce_offset;
    bounce_offset += aligned;
    return ptr;
}

int32_t llama_kv_tiered::alloc_clock_slot(layer_state & l) {
    // Pass 1..2: CLOCK second-chance sweep skipping step_pinned slots
    const uint32_t max_steps = 2u * n_vram_blocks + 1u;
    for (uint32_t step = 0; step < max_steps; ++step) {
        const uint32_t slot = l.clock_hand;
        l.clock_hand = (l.clock_hand + 1u) % n_vram_blocks;

        const int32_t cur_block = l.vram_to_block[slot];
        if (cur_block < 0) {
            return (int32_t) slot; // free slot
        }
        if (l.step_pinned[slot]) {
            continue;
        }
        if (l.ref_bit[slot] != 0) {
            l.ref_bit[slot] = 0;
            continue;
        }

        // Evict cur_block (Tier 1/2 is always authoritative, so eviction is clean & zero-D2H)
        l.block_to_vram[cur_block] = -1;
        l.vram_to_block[slot]      = -1;
        stats.evictions++;
        return (int32_t) slot;
    }

    // Never evict a step_pinned slot; return -1 so stage_qsa_layer masks unstaged entries to -INFINITY.
    return -1;
}

void llama_kv_tiered::ensure_spilled_from_vram(ggml_backend_t backend, uint32_t max_cells) {
    if (spilled) {
        return;
    }

    const uint32_t spill_cells  = std::min<uint32_t>(n_resident_cells, max_cells);
    const uint32_t spill_blocks = spill_cells / block_size;

    if (spill_cells > 0) {
        if (backend != nullptr) {
            ggml_backend_synchronize(backend);
        }

        const int64_t t0 = ggml_time_us();
        size_t total_d2h_bytes = 0;

        for (auto & l : layers) {
            if (l.k_vram != nullptr && l.k_backing != nullptr) {
                const size_t k_bytes = (size_t) spill_cells * l.k_row_bytes;
                ggml_backend_tensor_get(l.k_vram, l.k_backing, 0, k_bytes);
                total_d2h_bytes += k_bytes;

                // Keep partial tail block consistent if NVMe backing is separate from mem_attn host RAM
                const uint32_t rem = spill_cells % block_size;
                if (rem > 0 && l.k_mem != nullptr && l.k_mem->data != nullptr &&
                    static_cast<uint8_t *>(l.k_mem->data) != l.k_backing) {
                    const size_t off = (size_t) (spill_blocks * block_size) * l.k_row_bytes;
                    std::memcpy(static_cast<uint8_t *>(l.k_mem->data) + off,
                                l.k_backing + off,
                                (size_t) rem * l.k_row_bytes);
                }
            }
            if (l.v_vram != nullptr && l.v_backing != nullptr) {
                const size_t v_bytes = (size_t) spill_cells * l.v_row_bytes;
                ggml_backend_tensor_get(l.v_vram, l.v_backing, 0, v_bytes);
                total_d2h_bytes += v_bytes;

                const uint32_t rem = spill_cells % block_size;
                if (rem > 0 && l.v_mem != nullptr && l.v_mem->data != nullptr &&
                    static_cast<uint8_t *>(l.v_mem->data) != l.v_backing) {
                    const size_t off = (size_t) (spill_blocks * block_size) * l.v_row_bytes;
                    std::memcpy(static_cast<uint8_t *>(l.v_mem->data) + off,
                                l.v_backing + off,
                                (size_t) rem * l.v_row_bytes);
                }
            }

            std::fill(l.block_to_vram.begin(), l.block_to_vram.end(), -1);
            std::fill(l.vram_to_block.begin(), l.vram_to_block.end(), -1);
            std::fill(l.ref_bit.begin(),       l.ref_bit.end(),       0);
            std::fill(l.step_pinned.begin(),   l.step_pinned.end(),   0);
            l.clock_hand = 0;

            for (uint32_t b = 0; b < spill_blocks && b < n_vram_blocks; ++b) {
                l.block_to_vram[b] = (int32_t) b;
                l.vram_to_block[b] = (int32_t) b;
                l.ref_bit[b]       = 1;
            }
        }

        const double dt_ms = (double) (ggml_time_us() - t0) / 1000.0;
        LLAMA_LOG_INFO(
            "%s: [CENTURION_TIERED_KV] spilled %u cells (%u blocks) across %zu layers (%.2f MiB D2H in %.2f ms)\n",
            __func__, spill_cells, spill_blocks, layers.size(),
            total_d2h_bytes / (1024.0 * 1024.0), dt_ms);
    }

    spilled = true;
}

bool llama_kv_tiered::stage_qsa_layer(
        ggml_backend_t      backend,
        int32_t             il,
        const ggml_tensor * top_k_tensor,
        ggml_tensor       * qsa_kv_rows_host,
        int64_t             n_tokens) {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end() || top_k_tensor == nullptr || qsa_kv_rows_host == nullptr || n_tokens <= 0) {
        return false;
    }

    layer_state & l = layers[it->second];
    const int64_t t0 = ggml_time_us();

    GGML_ASSERT(top_k_tensor->type == GGML_TYPE_I32);
    GGML_ASSERT(qsa_kv_rows_host->type == GGML_TYPE_I32);
    GGML_ASSERT(qsa_kv_rows_host->data != nullptr);

    const int64_t n_top_pool = top_k_tensor->ne[0];
    const int64_t nt         = std::min<int64_t>({n_tokens, top_k_tensor->ne[1], qsa_kv_rows_host->ne[1]});
    if (n_top_pool <= 0 || nt <= 0) {
        return true;
    }

    // One-time spill from GPU-direct identity fast-path when n_kv first exceeds W_res
    if (!spilled) {
        uint32_t spill_limit = n_resident_cells;
        if (mem_attn != nullptr) {
            const uint32_t used_p1 = mem_attn->get_cells(0).used_max_p1();
            if (used_p1 > 0) {
                const uint32_t c_end = std::min<uint32_t>(used_p1, n_ctx);
                const uint32_t c_beg = (uint32_t) nt < c_end ? c_end - (uint32_t) nt : 0u;
                spill_limit = std::min<uint32_t>(n_resident_cells, c_beg);
            } else {
                spill_limit = 0;
            }
        }
        ensure_spilled_from_vram(backend, spill_limit);
    }

    const size_t n_ids  = (size_t) (n_top_pool * nt);
    const size_t nbytes = n_ids * sizeof(int32_t);
    ensure_topk_host(n_ids);

    // Queue GPU-staged K/V D2H before the single backend synchronize below so top_k + k_stage + v_stage
    // complete in one sync per QSA layer (zero extra CUDA0->CPU stalls).
    const bool do_gpu_stage_d2h = l.gpu_staged &&
        l.k_stage != nullptr && l.v_stage != nullptr &&
        l.k_backing != nullptr && l.v_backing != nullptr &&
        nt <= (int64_t) MAX_STAGE_TOKENS;
    uint8_t * k_stage_tmp = nullptr;
    uint8_t * v_stage_tmp = nullptr;
    if (do_gpu_stage_d2h) {
        const size_t k_bytes = (size_t) nt * l.k_row_bytes;
        const size_t v_bytes = (size_t) nt * l.v_row_bytes;
        uint8_t * kv_tmp = alloc_bounce(backend, k_bytes + v_bytes);
        k_stage_tmp = kv_tmp;
        v_stage_tmp = kv_tmp + k_bytes;
        if (backend != nullptr) {
            ggml_backend_tensor_get_async(backend, l.k_stage, k_stage_tmp, 0, k_bytes);
            ggml_backend_tensor_get_async(backend, l.v_stage, v_stage_tmp, 0, v_bytes);
        } else {
            ggml_backend_tensor_get(l.k_stage, k_stage_tmp, 0, k_bytes);
            ggml_backend_tensor_get(l.v_stage, v_stage_tmp, 0, v_bytes);
        }
    }

    // 1. D2H top_k into pinned host memory
    const ggml_backend_buffer_t topk_buf = top_k_tensor->view_src ? top_k_tensor->view_src->buffer : top_k_tensor->buffer;
    const bool topk_on_backend = topk_buf != nullptr && backend != nullptr &&
                                 ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(topk_buf));
    const bool topk_is_host    = topk_buf != nullptr && ggml_backend_buffer_is_host(topk_buf);
    const bool topk_dense      = ggml_is_contiguous(top_k_tensor) || (nt == 1 && top_k_tensor->nb[0] == sizeof(int32_t));

    if (topk_dense) {
        if (topk_on_backend) {
            ggml_backend_tensor_get_async(backend, top_k_tensor, topk_host_ptr, 0, nbytes);
            ggml_backend_synchronize(backend);
        } else if (topk_is_host) {
            if (backend != nullptr) {
                ggml_backend_synchronize(backend);
            }
            std::memcpy(topk_host_ptr, top_k_tensor->data, nbytes);
        } else {
            ggml_backend_tensor_get(top_k_tensor, topk_host_ptr, 0, nbytes);
            if (backend != nullptr) {
                ggml_backend_synchronize(backend);
            }
        }
    } else {
        const size_t raw_bytes = ggml_nbytes(top_k_tensor);
        const uint8_t * raw_ptr = nullptr;
        if (topk_is_host) {
            if (backend != nullptr) {
                ggml_backend_synchronize(backend);
            }
            raw_ptr = static_cast<const uint8_t *>(top_k_tensor->data);
        } else {
            topk_raw_scratch.resize(raw_bytes);
            if (topk_on_backend) {
                ggml_backend_tensor_get_async(backend, top_k_tensor, topk_raw_scratch.data(), 0, raw_bytes);
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_get(top_k_tensor, topk_raw_scratch.data(), 0, raw_bytes);
                if (backend != nullptr) {
                    ggml_backend_synchronize(backend);
                }
            }
            raw_ptr = topk_raw_scratch.data();
        }
        for (int64_t t = 0; t < nt; ++t) {
            for (int64_t j = 0; j < n_top_pool; ++j) {
                int32_t id = -1;
                std::memcpy(&id, raw_ptr + t * top_k_tensor->nb[1] + j * top_k_tensor->nb[0], sizeof(int32_t));
                topk_host_ptr[(size_t) (t * n_top_pool + j)] = id;
            }
        }
    }

    // 1b. Commit newly written tokens into Tier 1/2 backing and invalidate touched 4-token VRAM blocks
    if (do_gpu_stage_d2h) {
        const int64_t * k_idxs_data = nullptr;
        if (l.last_k_idxs != nullptr && l.last_k_idxs->data != nullptr &&
            l.last_k_idxs->type == GGML_TYPE_I64 && l.last_k_idxs->ne[0] >= nt &&
            l.last_k_idxs->buffer != nullptr && ggml_backend_buffer_is_host(l.last_k_idxs->buffer)) {
            k_idxs_data = static_cast<const int64_t *>(l.last_k_idxs->data);
        }

        const bool mirror_mem = is_nvme_backed() &&
            l.k_mem != nullptr && l.k_mem->data != nullptr && static_cast<uint8_t *>(l.k_mem->data) != l.k_backing &&
            l.v_mem != nullptr && l.v_mem->data != nullptr && static_cast<uint8_t *>(l.v_mem->data) != l.v_backing;

        if (k_idxs_data != nullptr) {
            for (int64_t t = 0; t < nt; ++t) {
                const int64_t cell_i64 = k_idxs_data[t];
                if (cell_i64 < 0 || (uint64_t) cell_i64 >= (uint64_t) n_ctx) {
                    continue;
                }
                const uint32_t c = (uint32_t) cell_i64;
                const uint8_t * k_src_row = k_stage_tmp + (size_t) t * l.k_row_bytes;
                const uint8_t * v_src_row = v_stage_tmp + (size_t) t * l.v_row_bytes;
                std::memcpy(l.k_backing + (size_t) c * l.k_row_bytes, k_src_row, l.k_row_bytes);
                std::memcpy(l.v_backing + (size_t) c * l.v_row_bytes, v_src_row, l.v_row_bytes);
                if (mirror_mem) {
                    std::memcpy(static_cast<uint8_t *>(l.k_mem->data) + (size_t) c * l.k_row_bytes, k_src_row, l.k_row_bytes);
                    std::memcpy(static_cast<uint8_t *>(l.v_mem->data) + (size_t) c * l.v_row_bytes, v_src_row, l.v_row_bytes);
                }
                const uint32_t b = c / block_size;
                if (b < n_blocks_max) {
                    const int32_t old_slot = l.block_to_vram[b];
                    if (old_slot >= 0) {
                        l.vram_to_block[old_slot] = -1;
                        l.ref_bit[old_slot]       = 0;
                        l.step_pinned[old_slot]   = 0;
                        l.block_to_vram[b]        = -1;
                    }
                }
            }
        } else if (mem_attn != nullptr) {
            const uint32_t used_p1 = mem_attn->get_cells(0).used_max_p1();
            if (used_p1 > 0) {
                const uint32_t c_end  = std::min<uint32_t>(used_p1, n_ctx);
                const uint32_t c_beg  = (uint32_t) nt < c_end ? c_end - (uint32_t) nt : 0u;
                const uint32_t n_copy = c_end - c_beg;
                std::memcpy(l.k_backing + (size_t) c_beg * l.k_row_bytes, k_stage_tmp, (size_t) n_copy * l.k_row_bytes);
                std::memcpy(l.v_backing + (size_t) c_beg * l.v_row_bytes, v_stage_tmp, (size_t) n_copy * l.v_row_bytes);
                if (mirror_mem) {
                    std::memcpy(static_cast<uint8_t *>(l.k_mem->data) + (size_t) c_beg * l.k_row_bytes, k_stage_tmp, (size_t) n_copy * l.k_row_bytes);
                    std::memcpy(static_cast<uint8_t *>(l.v_mem->data) + (size_t) c_beg * l.v_row_bytes, v_stage_tmp, (size_t) n_copy * l.v_row_bytes);
                }
                const uint32_t b0 = c_beg / block_size;
                const uint32_t b1 = (c_end - 1u) / block_size;
                for (uint32_t b = b0; b <= b1 && b < n_blocks_max; ++b) {
                    const int32_t old_slot = l.block_to_vram[b];
                    if (old_slot >= 0) {
                        l.vram_to_block[old_slot] = -1;
                        l.ref_bit[old_slot]       = 0;
                        l.step_pinned[old_slot]   = 0;
                        l.block_to_vram[b]        = -1;
                    }
                }
            }
        }
    } else if (mem_attn != nullptr) {
        // Legacy CPU cpy_k/cpy_v path (fallback when n_tokens > MAX_STAGE_TOKENS):
        // Invalidate current write block(s) so newly written tokens from cpy_k/cpy_v are always re-staged to VRAM
        const uint32_t used_p1 = mem_attn->get_cells(0).used_max_p1();
        if (used_p1 > 0) {
            const uint32_t c_end = std::min<uint32_t>(used_p1, n_ctx);
            const uint32_t c_beg = (uint32_t) nt < c_end ? c_end - (uint32_t) nt : 0u;
            const uint32_t b0    = c_beg / block_size;
            const uint32_t b1    = (c_end - 1u) / block_size;
            for (uint32_t b = b0; b <= b1 && b < n_blocks_max; ++b) {
                if (is_nvme_backed() && l.k_mem != nullptr && l.k_mem->data != nullptr &&
                    l.v_mem != nullptr && l.v_mem->data != nullptr) {
                    std::memcpy(l.k_backing + (size_t) b * l.k_block_bytes,
                                static_cast<const uint8_t *>(l.k_mem->data) + (size_t) b * l.k_block_bytes,
                                l.k_block_bytes);
                    std::memcpy(l.v_backing + (size_t) b * l.v_block_bytes,
                                static_cast<const uint8_t *>(l.v_mem->data) + (size_t) b * l.v_block_bytes,
                                l.v_block_bytes);
                }
                const int32_t old_slot = l.block_to_vram[b];
                if (old_slot >= 0) {
                    l.vram_to_block[old_slot] = -1;
                    l.ref_bit[old_slot]       = 0;
                    l.step_pinned[old_slot]   = 0;
                    l.block_to_vram[b]        = -1;
                }
            }
        }
    }

    // Resolve host pool_idxs (pool_id -> physical cells) and tail_idxs (per-token incomplete tail cells)
    const int32_t * pool_idxs_data = nullptr;
    int64_t         n_pool_map     = 0;
    if (l.last_pool_idxs != nullptr && l.last_pool_idxs->data != nullptr &&
        l.last_pool_idxs->type == GGML_TYPE_I32 &&
        l.last_pool_idxs->ne[0] == (int64_t) block_size &&
        l.last_pool_idxs->buffer != nullptr && ggml_backend_buffer_is_host(l.last_pool_idxs->buffer)) {
        pool_idxs_data = static_cast<const int32_t *>(l.last_pool_idxs->data);
        n_pool_map     = l.last_pool_idxs->ne[1];
    }

    const int32_t * tail_idxs_data = nullptr;
    const int64_t   n_tail_expect  = (int64_t) (block_size - 1u);
    if (n_tail_expect > 0 &&
        l.last_tail_idxs != nullptr && l.last_tail_idxs->data != nullptr &&
        l.last_tail_idxs->type == GGML_TYPE_I32 &&
        l.last_tail_idxs->ne[0] == n_tail_expect && l.last_tail_idxs->ne[1] >= nt &&
        l.last_tail_idxs->buffer != nullptr && ggml_backend_buffer_is_host(l.last_tail_idxs->buffer)) {
        tail_idxs_data = static_cast<const int32_t *>(l.last_tail_idxs->data);
    }
    const int64_t  n_tail_cols = tail_idxs_data != nullptr ? n_tail_expect : 0;
    const uint32_t n_kv_limit  = (l.last_n_kv > 0 && l.last_n_kv < n_ctx) ? l.last_n_kv : n_ctx;

    // 2. Deduplicate selected 4-token physical blocks (tail cells first, then top_k pools via pool_idxs)
    if (++cur_gen == 0) {
        std::fill(seen_gen.begin(), seen_gen.end(), 0);
        cur_gen = 1;
    }
    unique_pools.clear();
    cold_pools.clear();

    auto register_cell = [&](int32_t cell_id) {
        if (cell_id < 0 || (uint32_t) cell_id >= n_kv_limit) {
            return;
        }
        const uint32_t block_id = (uint32_t) cell_id / block_size;
        if (block_id >= n_blocks_max) {
            return;
        }
        if (seen_gen[block_id] == cur_gen) {
            return;
        }
        seen_gen[block_id] = cur_gen;
        unique_pools.push_back((int32_t) block_id);

        const int32_t slot = l.block_to_vram[block_id];
        if (slot >= 0) {
            l.ref_bit[slot]     = 1;
            l.step_pinned[slot] = 1;
            stats.hot_hits++;
        } else {
            cold_pools.push_back((int32_t) block_id);
        }
    };

    if (tail_idxs_data != nullptr) {
        const size_t n_tail_ids = (size_t) (nt * n_tail_cols);
        for (size_t i = 0; i < n_tail_ids; ++i) {
            register_cell(tail_idxs_data[i]);
        }
    }

    for (size_t i = 0; i < n_ids; ++i) {
        const int32_t pool_id = topk_host_ptr[i];
        if (pool_idxs_data != nullptr) {
            if (pool_id < 0 || pool_id >= n_pool_map) {
                continue;
            }
            const int32_t * cells = pool_idxs_data + (size_t) pool_id * block_size;
            for (uint32_t k = 0; k < block_size; ++k) {
                register_cell(cells[k]);
            }
        } else {
            if (pool_id < 0 || (uint32_t) pool_id >= n_blocks_max) {
                continue;
            }
            register_cell(pool_id * (int32_t) block_size);
        }
    }

    // 3. CLOCK-evict Tier 0 slots (never evicting step_pinned), prefetch NVMe pages, gather into bounce ring, H2D upload
    if (!cold_pools.empty()) {
        cold_assignments.clear();
        cold_assignments.reserve(cold_pools.size());

        for (const int32_t block_id : cold_pools) {
            const int32_t slot = alloc_clock_slot(l);
            if (slot < 0) {
                break; // All Tier 0 slots are step_pinned; remaining blocks stay cold and are masked to -INFINITY
            }
            l.block_to_vram[block_id] = slot;
            l.vram_to_block[slot]     = block_id;
            l.ref_bit[slot]           = 1;
            l.step_pinned[slot]       = 1;
            cold_assignments.emplace_back(slot, block_id);
        }

        if (is_nvme_backed()) {
            for (const auto & ca : cold_assignments) {
                const int32_t block_id = ca.second;
                advise_willneed(l.k_backing + (size_t) block_id * l.k_block_bytes, l.k_block_bytes);
                advise_willneed(l.v_backing + (size_t) block_id * l.v_block_bytes, l.v_block_bytes);
            }
        }

        // Sort by VRAM slot so contiguous slots coalesce into a single async H2D transfer
        std::sort(cold_assignments.begin(), cold_assignments.end(),
            [](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
                return a.first < b.first;
            });

        const size_t n_cold = cold_assignments.size();
        for (size_t i = 0; i < n_cold; ) {
            size_t run = 1;
            while (i + run < n_cold &&
                   cold_assignments[i + run].first == cold_assignments[i + run - 1].first + 1) {
                // Keep each coalesced chunk within half the bounce ring so K and V fit cleanly
                const size_t run_kv = (run + 1) * (l.k_block_bytes + l.v_block_bytes);
                if (run_kv > bounce_size / 2) {
                    break;
                }
                ++run;
            }

            const size_t k_run_bytes = run * l.k_block_bytes;
            const size_t v_run_bytes = run * l.v_block_bytes;
            uint8_t * k_bounce = alloc_bounce(backend, k_run_bytes);
            uint8_t * v_bounce = alloc_bounce(backend, v_run_bytes);

            for (size_t r = 0; r < run; ++r) {
                const int32_t block_id = cold_assignments[i + r].second;
                std::memcpy(k_bounce + r * l.k_block_bytes,
                            l.k_backing + (size_t) block_id * l.k_block_bytes,
                            l.k_block_bytes);
                std::memcpy(v_bounce + r * l.v_block_bytes,
                            l.v_backing + (size_t) block_id * l.v_block_bytes,
                            l.v_block_bytes);
            }

            const size_t slot0 = (size_t) cold_assignments[i].first;
            if (backend != nullptr) {
                ggml_backend_tensor_set_async(backend, l.k_vram, k_bounce, slot0 * l.k_block_bytes, k_run_bytes);
                ggml_backend_tensor_set_async(backend, l.v_vram, v_bounce, slot0 * l.v_block_bytes, v_run_bytes);
            } else {
                ggml_backend_tensor_set(l.k_vram, k_bounce, slot0 * l.k_block_bytes, k_run_bytes);
                ggml_backend_tensor_set(l.v_vram, v_bounce, slot0 * l.v_block_bytes, v_run_bytes);
            }

            i += run;
        }

        const size_t h2d_bytes = n_cold * (l.k_block_bytes + l.v_block_bytes);
        stats.cold_misses += n_cold;
        stats.kv_h2d_mb   += (double) h2d_bytes / (1024.0 * 1024.0);
    }

    // 4. Write exact physical VRAM cell indices into qsa_kv_rows_host (packed to active row_width)
    const int64_t pool_cols     = n_top_pool * (int64_t) block_size;
    const int64_t row_width     = std::min<int64_t>(qsa_kv_rows_host->ne[0], pool_cols + n_tail_cols);
    const size_t  row_stride_b  = (size_t) row_width * sizeof(int32_t);
    uint8_t     * out_base      = static_cast<uint8_t *>(qsa_kv_rows_host->data);
    const bool    expand_cells  = row_width >= pool_cols;
    const int32_t sentinel_cell = 0;

    unstaged_mask_positions.clear();

    auto map_cell_to_vram = [&](int32_t cell_id, int64_t t, int64_t col) -> int32_t {
        if (cell_id < 0 || (uint32_t) cell_id >= n_kv_limit) {
            return sentinel_cell; // padding/sentinel entry, already masked to -INFINITY in sel_tiered
        }
        const uint32_t block_id = (uint32_t) cell_id / block_size;
        const uint32_t intra    = (uint32_t) cell_id % block_size;
        const int32_t  slot     = block_id < n_blocks_max ? l.block_to_vram[block_id] : -1;
        if (slot >= 0) {
            return slot * (int32_t) block_size + (int32_t) intra;
        }
        unstaged_mask_positions.push_back((size_t) (t * row_width + col));
        return sentinel_cell;
    };

    for (int64_t t = 0; t < nt; ++t) {
        int32_t * row_out = reinterpret_cast<int32_t *>(out_base + (size_t) t * row_stride_b);
        const int32_t * tok_pools = topk_host_ptr + (size_t) (t * n_top_pool);

        if (expand_cells) {
            for (int64_t j = 0; j < n_top_pool; ++j) {
                const int32_t pool_id = tok_pools[j];
                if (pool_idxs_data != nullptr) {
                    const bool valid_pool = pool_id >= 0 && pool_id < n_pool_map;
                    const int32_t * cells = valid_pool ? (pool_idxs_data + (size_t) pool_id * block_size) : nullptr;
                    for (uint32_t k = 0; k < block_size; ++k) {
                        const int64_t col = j * (int64_t) block_size + (int64_t) k;
                        row_out[col] = valid_pool ? map_cell_to_vram(cells[k], t, col) : sentinel_cell;
                    }
                } else {
                    const int32_t slot = (pool_id >= 0 && (uint32_t) pool_id < n_blocks_max)
                        ? l.block_to_vram[pool_id]
                        : -1;
                    if (slot >= 0) {
                        const int32_t cell_base = slot * (int32_t) block_size;
                        for (uint32_t k = 0; k < block_size; ++k) {
                            row_out[j * (int64_t) block_size + (int64_t) k] = cell_base + (int32_t) k;
                        }
                    } else {
                        const bool real_pool = pool_id >= 0 && (uint32_t) pool_id < n_blocks_max;
                        for (uint32_t k = 0; k < block_size; ++k) {
                            const int64_t col = j * (int64_t) block_size + (int64_t) k;
                            row_out[col] = sentinel_cell;
                            if (real_pool) {
                                unstaged_mask_positions.push_back((size_t) (t * row_width + col));
                            }
                        }
                    }
                }
            }
            if (tail_idxs_data != nullptr && row_width >= pool_cols + n_tail_cols) {
                const int32_t * tok_tail = tail_idxs_data + (size_t) (t * n_tail_cols);
                for (int64_t k = 0; k < n_tail_cols; ++k) {
                    const int64_t col = pool_cols + k;
                    row_out[col] = map_cell_to_vram(tok_tail[k], t, col);
                }
            }
        } else {
            const int64_t n_write = std::min<int64_t>(row_width, n_top_pool);
            for (int64_t j = 0; j < n_write; ++j) {
                const int32_t pool_id = tok_pools[j];
                if (pool_idxs_data != nullptr && pool_id >= 0 && pool_id < n_pool_map) {
                    row_out[j] = map_cell_to_vram(pool_idxs_data[(size_t) pool_id * block_size], t, j);
                } else {
                    const int32_t slot = (pool_id >= 0 && (uint32_t) pool_id < n_blocks_max)
                        ? l.block_to_vram[pool_id]
                        : -1;
                    row_out[j] = slot >= 0 ? slot * (int32_t) block_size : sentinel_cell;
                }
            }
        }
    }

    // 4b. If Tier 0 VRAM overflowed (unique blocks > n_vram_blocks), mask unstaged entries to -INFINITY in sel_tiered
    if (!unstaged_mask_positions.empty() && l.last_sel != nullptr &&
        l.last_sel->type == GGML_TYPE_F16 && l.last_sel->ne[0] == row_width &&
        l.last_sel->ne[3] >= nt && ggml_is_contiguous(l.last_sel)) {
        const size_t n_sel_elems = (size_t) (row_width * nt);
        const size_t n_sel_bytes = n_sel_elems * sizeof(ggml_fp16_t);
        const ggml_fp16_t neg_inf_f16 = ggml_fp32_to_fp16(-INFINITY);

        const ggml_backend_buffer_t sel_buf = l.last_sel->view_src ? l.last_sel->view_src->buffer : l.last_sel->buffer;
        const bool sel_is_host = sel_buf != nullptr && ggml_backend_buffer_is_host(sel_buf);

        if (sel_is_host && l.last_sel->data != nullptr) {
            auto * sel_ptr = static_cast<ggml_fp16_t *>(l.last_sel->data);
            for (const size_t idx : unstaged_mask_positions) {
                if (idx < n_sel_elems) {
                    sel_ptr[idx] = neg_inf_f16;
                }
            }
        } else if (sel_buf != nullptr) {
            ggml_fp16_t * sel_tmp = nullptr;
            const bool use_bounce = n_sel_bytes <= bounce_size / 2;
            if (use_bounce) {
                sel_tmp = reinterpret_cast<ggml_fp16_t *>(alloc_bounce(backend, n_sel_bytes));
            } else {
                sel_patch_scratch.resize(n_sel_elems);
                sel_tmp = sel_patch_scratch.data();
            }

            const bool sel_on_backend = backend != nullptr &&
                                        ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(sel_buf));
            if (sel_on_backend) {
                ggml_backend_tensor_get_async(backend, l.last_sel, sel_tmp, 0, n_sel_bytes);
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_get(l.last_sel, sel_tmp, 0, n_sel_bytes);
            }

            for (const size_t idx : unstaged_mask_positions) {
                if (idx < n_sel_elems) {
                    sel_tmp[idx] = neg_inf_f16;
                }
            }

            if (sel_on_backend && use_bounce) {
                ggml_backend_tensor_set_async(backend, l.last_sel, sel_tmp, 0, n_sel_bytes);
            } else {
                ggml_backend_tensor_set(l.last_sel, sel_tmp, 0, n_sel_bytes);
            }
        }

        LLAMA_LOG_WARN(
            "%s: [CENTURION_TIERED_KV] layer %d VRAM pool overflow (%zu unique blocks > %u slots, nt=%lld): "
            "masked %zu unstaged entries to -inf\n",
            __func__, il, unique_pools.size(), n_vram_blocks, (long long) nt, unstaged_mask_positions.size());
    }

    // Clear per-step pins in O(|unique_pools|)
    for (const int32_t block_id : unique_pools) {
        const int32_t slot = l.block_to_vram[block_id];
        if (slot >= 0) {
            l.step_pinned[slot] = 0;
        }
    }

    l.last_top_k     = nullptr;
    l.last_k_idxs    = nullptr;
    l.last_pool_idxs = nullptr;
    l.last_tail_idxs = nullptr;
    l.last_sel       = nullptr;
    l.last_n_kv      = 0;

    stats.kv_h2d_ms += (double) (ggml_time_us() - t0) / 1000.0;
    return true;
}

bool llama_kv_tiered::dispatch_copy(
        ggml_backend_t      backend,
        const ggml_tensor * src,
        ggml_tensor       * dst,
        ggml_cgraph       * graph) {
    if (src == nullptr || dst == nullptr) {
        return false;
    }

    int32_t il = -1;
    const auto it = rows_host_to_layer.find(src);
    if (it != rows_host_to_layer.end()) {
        il = it->second;
    } else if (src->view_src != nullptr) {
        const auto it_v = rows_host_to_layer.find(src->view_src);
        if (it_v != rows_host_to_layer.end()) {
            const auto lit_v = map_layer_ids.find(it_v->second);
            if (lit_v != map_layer_ids.end() && layers[lit_v->second].rows_host != nullptr) {
                const uint8_t * base = static_cast<const uint8_t *>(layers[lit_v->second].rows_host->data);
                ggml_backend_tensor_set_async(backend, dst, base + src->view_offs, 0, ggml_nbytes(dst));
                return true;
            }
        }
    }
    if (il < 0 && !parse_rows_host_layer_name(src->name, il)) {
        return false;
    }

    const auto lit = map_layer_ids.find(il);
    if (lit == map_layer_ids.end()) {
        return false;
    }
    const layer_state & l = layers[lit->second];

    // Locate top_k tensor via the empty GET_ROWS trigger node (same pattern as llama_moe_cache)
    const ggml_tensor * top_k = l.last_top_k;
    if (graph != nullptr) {
        const int n_nodes = ggml_graph_n_nodes(graph);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst &&
                node->src[1] != nullptr && node->src[1]->src[0] != nullptr) {
                top_k = node->src[1]->src[0];
                break;
            }
        }
    }

    if (top_k == nullptr) {
        return false;
    }

    ggml_tensor * host_dst = l.rows_host != nullptr ? l.rows_host : const_cast<ggml_tensor *>(src);
    const int64_t n_tokens = top_k->ne[1];
    const int64_t n_tail_cols = l.last_tail_idxs != nullptr ? (int64_t) (block_size - 1u) : 0;
    if (!stage_qsa_layer(backend, il, top_k, host_dst, n_tokens)) {
        return false;
    }

    // Skip dead-zero full rows_host upload for the 0-element trigger when kv_rows view uploads exact bytes
    const int64_t row_width = std::min<int64_t>(host_dst->ne[0], top_k->ne[0] * (int64_t) block_size + n_tail_cols);
    if (src == l.rows_host && ggml_nbytes(dst) > (size_t) (n_tokens * row_width * sizeof(int32_t))) {
        return true;
    }

    // Upload populated physical VRAM cell indices to device destination tensor
    ggml_backend_tensor_set_async(backend, dst, host_dst->data, 0, ggml_nbytes(dst));
    return true;
}

void llama_kv_tiered::mirror_written_blocks(
        ggml_backend_t      backend,
        int32_t             il,
        const ggml_tensor * k_src,
        const ggml_tensor * v_src,
        const uint32_t    * cell_ids,
        size_t              n_cells,
        bool                src_is_contiguous_batch) {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end() || cell_ids == nullptr || n_cells == 0) {
        return;
    }
    if (k_src == nullptr && v_src == nullptr) {
        return;
    }

    layer_state & l = layers[it->second];

    auto d2h_rows = [&](const ggml_tensor * src_t, size_t src_row, uint8_t * dst_ptr, size_t n_rows, size_t row_bytes) {
        if (src_t == nullptr || dst_ptr == nullptr || n_rows == 0) {
            return;
        }
        const size_t nbytes = n_rows * row_bytes;
        const size_t offset = src_row * src_t->nb[1];
        const ggml_backend_buffer_t buf = src_t->view_src ? src_t->view_src->buffer : src_t->buffer;
        const bool is_host = buf != nullptr && ggml_backend_buffer_is_host(buf);

        if (is_host) {
            if (backend != nullptr) {
                ggml_backend_synchronize(backend);
            }
            if (src_t->nb[1] == row_bytes) {
                std::memcpy(dst_ptr, static_cast<const uint8_t *>(src_t->data) + offset, nbytes);
            } else {
                for (size_t r = 0; r < n_rows; ++r) {
                    std::memcpy(dst_ptr + r * row_bytes,
                                static_cast<const uint8_t *>(src_t->data) + (src_row + r) * src_t->nb[1],
                                row_bytes);
                }
            }
            return;
        }

        if (src_t->nb[1] == row_bytes && nbytes <= bounce_size) {
            uint8_t * tmp = alloc_bounce(backend, nbytes);
            if (backend != nullptr && buf != nullptr && ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(buf))) {
                ggml_backend_tensor_get_async(backend, src_t, tmp, offset, nbytes);
                ggml_backend_synchronize(backend);
            } else {
                ggml_backend_tensor_get(src_t, tmp, offset, nbytes);
            }
            std::memcpy(dst_ptr, tmp, nbytes);
        } else {
            for (size_t r = 0; r < n_rows; ++r) {
                ggml_backend_tensor_get(src_t, dst_ptr + r * row_bytes, (src_row + r) * src_t->nb[1], row_bytes);
            }
        }
    };

    // Coalesce contiguous runs of logical cells
    size_t i = 0;
    while (i < n_cells) {
        const uint32_t c0 = cell_ids[i];
        if (c0 >= n_ctx) {
            ++i;
            continue;
        }
        size_t run = 1;
        while (i + run < n_cells &&
               cell_ids[i + run] == c0 + run &&
               c0 + run < n_ctx) {
            // Keep chunks bounded by bounce ring
            const size_t next_bytes = (run + 1) * std::max(l.k_row_bytes, l.v_row_bytes);
            if (next_bytes > bounce_size / 2) {
                break;
            }
            ++run;
        }

        const size_t src_row0 = src_is_contiguous_batch ? i : (size_t) c0;
        d2h_rows(k_src, src_row0, l.k_backing + (size_t) c0 * l.k_row_bytes, run, l.k_row_bytes);
        d2h_rows(v_src, src_row0, l.v_backing + (size_t) c0 * l.v_row_bytes, run, l.v_row_bytes);

        // Update Tier 0 residency for touched 4-token blocks
        const uint32_t b0 = c0 / block_size;
        const uint32_t b1 = (uint32_t) ((c0 + run - 1) / block_size);
        for (uint32_t b = b0; b <= b1 && b < n_blocks_max; ++b) {
            int32_t slot = l.block_to_vram[b];
            if (slot < 0) {
                slot = alloc_clock_slot(l);
                if (slot < 0) {
                    continue;
                }
                l.block_to_vram[b]    = slot;
                l.vram_to_block[slot] = (int32_t) b;
            }
            l.ref_bit[slot] = 1;

            // Keep Tier 0 coherent if caller wrote to a separate source tensor
            if (k_src != l.k_vram && l.k_vram != nullptr) {
                uint8_t * kb = alloc_bounce(backend, l.k_block_bytes);
                std::memcpy(kb, l.k_backing + (size_t) b * l.k_block_bytes, l.k_block_bytes);
                if (backend != nullptr) {
                    ggml_backend_tensor_set_async(backend, l.k_vram, kb, (size_t) slot * l.k_block_bytes, l.k_block_bytes);
                } else {
                    ggml_backend_tensor_set(l.k_vram, kb, (size_t) slot * l.k_block_bytes, l.k_block_bytes);
                }
            }
            if (v_src != l.v_vram && l.v_vram != nullptr) {
                uint8_t * vb = alloc_bounce(backend, l.v_block_bytes);
                std::memcpy(vb, l.v_backing + (size_t) b * l.v_block_bytes, l.v_block_bytes);
                if (backend != nullptr) {
                    ggml_backend_tensor_set_async(backend, l.v_vram, vb, (size_t) slot * l.v_block_bytes, l.v_block_bytes);
                } else {
                    ggml_backend_tensor_set(l.v_vram, vb, (size_t) slot * l.v_block_bytes, l.v_block_bytes);
                }
            }
            stats.writes_mirrored++;
        }

        i += run;
    }
}

void llama_kv_tiered::invalidate_cells(uint32_t cell_begin, uint32_t cell_end) {
    if (cell_begin >= n_ctx || cell_begin >= cell_end) {
        return;
    }

    if (cell_begin == 0 && cell_end >= n_ctx) {
        for (auto & l : layers) {
            std::fill(l.block_to_vram.begin(), l.block_to_vram.end(), -1);
            std::fill(l.vram_to_block.begin(), l.vram_to_block.end(), -1);
            std::fill(l.ref_bit.begin(),       l.ref_bit.end(),       0);
            std::fill(l.step_pinned.begin(),   l.step_pinned.end(),   0);
            l.clock_hand = 0;
        }
        spilled = false;
        return;
    }

    const uint32_t c_end = std::min<uint32_t>(cell_end, n_ctx);
    const uint32_t b0    = cell_begin / block_size;
    const uint32_t b1    = std::min<uint32_t>(n_blocks_max, (c_end + block_size - 1u) / block_size);

    for (auto & l : layers) {
        for (uint32_t b = b0; b < b1; ++b) {
            const int32_t slot = l.block_to_vram[b];
            if (slot >= 0) {
                l.vram_to_block[slot] = -1;
                l.ref_bit[slot]       = 0;
                l.step_pinned[slot]   = 0;
                l.block_to_vram[b]    = -1;
            }
        }
    }
}

void llama_kv_tiered::invalidate_cells(const std::vector<uint32_t> & cell_ids) {
    if (cell_ids.empty()) {
        return;
    }
    for (auto & l : layers) {
        for (const uint32_t c : cell_ids) {
            if (c >= n_ctx) {
                continue;
            }
            const uint32_t b = c / block_size;
            const int32_t slot = l.block_to_vram[b];
            if (slot >= 0) {
                l.vram_to_block[slot] = -1;
                l.ref_bit[slot]       = 0;
                l.step_pinned[slot]   = 0;
                l.block_to_vram[b]    = -1;
            }
        }
    }
}
