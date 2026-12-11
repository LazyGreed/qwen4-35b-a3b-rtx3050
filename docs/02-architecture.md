# Inside `zako`: Memory, Math, and Contracts

> *How `zako` fits 10,240 MoE experts, 131K context, and speculative decoding into `< 5 GiB` VRAM and `< 10 GiB` combined host RAM—with bit-exact Rotated Trellis CUDA kernels and Design-by-Contract invariants.*

<p align="center">
  <img src="assets/memory-hierarchy.svg" alt="zako 4-tier memory and execution hierarchy" width="100%" />
</p>

---

## 1. Domain-Driven Design & Hardware Contracts

Early prototypes failed because memory limits were treated as "best-effort CLI flags." In `zako`, hardware limits are **first-class domain invariants** enforced in `engines/zako/csrc/engine_contracts.hpp` and regression-tested in `tests/test_contracts.cpp`:

1. **`MemoryBudgetContract`:** Hard-clamps `cpu_threads <= 8` (`MAX_CPU_THREADS_HARD = 8`), `ram_cap_mb <= 10000` (`MAX_RAM_CAP_MB_HARD = 10000`), and `vram_cap_mb <= 5050` before a single byte of expert memory is allocated. Pins worker threads to the exact 8 physical cores (`CPUs=[0,2,4,6,8,9,10,11]`) via `sched_setaffinity`, eliminating SMT contention on the 4 P-cores.
2. **`SpeculativeStateGuard`:** Isolates committed KV positions from speculative verification epochs (`begin_verify` / `commit` / `abort_verify`), guaranteeing zero KV corruption across rollback paths and **128/128 exact greedy parity (`0-DIFF PASS`)** between `nospec` and `hybrid`/`dflash2`.
3. **`ConfidenceVerifyPolicy`:** Dynamically selects verify width $T \in \{2, 4, 6, 8\}$ by maximizing expected accepted tokens per millisecond:

$$T^* = \arg\max_{T \in \{2,4,6,8\}} \frac{\mathbb{E}[\text{accepted}(p_{1..T-1}, \gamma)]}{\hat{L}(T)}$$

Crucially, `zako` initializes **backend-specific latency priors $\hat{L}(T)$**:
- **Cyber-Q4_K_M** (CPU AVX-VNNI + NVMe cold path): $\{115, 175, 240, 300\}\text{ ms}$ ($\gamma = 1.15$), aggressively throttling $T$ when draft confidence drops.
- **Native LAMQ** (`100%` GPU + Expert-Grouped $B > 1$): $\{48, 54, 60, 68\}\text{ ms}$ ($\gamma = 1.05$), reflecting the nearly flat verify latency of grouped GPU execution.

---

## 2. The 4-Tier Memory Hierarchy

Qwen4-35B-A3B has `10,240` experts (`11.852 GiB` in LAMQ `rtr3`/`rtr4`, `~20 GiB` in Cyber `Q4_K_M`). `zako` dynamically measures live `/proc/self/status` `VmRSS` and `cudaMemGetInfo` at startup and partitions experts into four tiers without ever touching swap:

| Tier | Medium | Bandwidth | Capacity (LAMQ `sweetspot`) | Placement Policy |
| :--- | :--- | :---: | :---: | :--- |
| **Tier 1** | GDDR6 VRAM | `~192 GB/s` | `1,426` experts (`1.62 GiB`) | Calibrated `ram_mask` hot experts (first priority) |
| **Tier 2** | DDR5 UVA (`cudaHostAllocMapped`) | `~12–16 GB/s` (PCIe 4.0) | `~6,423` experts (`7.30 GiB`) | Remaining `ram_mask` + warm experts |
| **Tier 3** | 8-Way Clock NVMe Cache (`cudaHostAllocMapped`) | PCIe 4.0 / QD8 `O_DIRECT` | `512` slots (`772 MiB`) | 2-pass batch-pinned Clock (second-chance) eviction |
| **Tier 4** | Samsung PM9A1 NVMe (`O_DIRECT`) | `~3.5–5 GB/s` | `2,391` cold experts | Zero OS page-cache pollution; 4K-aligned `pread()` |

### On-Demand Embeddings & PLE
- **Token Embeddings (`0.95 GiB` BF16):** Served via on-demand `pread()` with a `128.2 MiB` hot-token cache (saves `~0.83 GiB` RAM).
- **Per-Layer Embeddings (`10.73 GiB` IQ4_NL):** Served via `O_DIRECT` with a `160.0 MiB` hot-row cache (saves `10.57 GiB` RAM!).
- **HTTP Server (`serve_zako.py`):** Uses Rust `tokenizers` directly—zero `torch`, zero `transformers`—holding total Python RSS at **`139–142 MiB`**.

---

## 3. Native `sm_86` Rotated Trellis (`rtr3`/`rtr4`) & FWHT Math

Each LAMQ expert compresses its `gate_up` (`1024 × 2048`) and `down` (`2048 × 512`) matrices using **Randomized Hadamard Transforms (RHT)** paired with a **12-bit trellis codebook** (`4,096` FP32 entries, `3` bits/weight for `rtr3` or `4` bits/weight for `rtr4`).

For input $x \in \mathbb{R}^{2048}$, layer-shared input sign vector $s_{\text{in}} \in \{\pm 1\}^{2048}$, and expert-specific output sign vectors $s_{\text{out}}$:

$$\tilde{x} = \text{rev}\!\left(\text{FWHT}(x \odot s_{\text{in}})\right), \qquad y_{\text{rot}} = \left(D_{\text{trellis}}(C) \cdot \tilde{x}\right) \odot \sigma_{\text{row}}$$

$$y = \text{FWHT}(y_{\text{rot}}) \odot s_{\text{out}}$$

where $\text{FWHT}(v) = \frac{1}{\sqrt{N}} H_N v$ is an in-block shared-memory Sylvester Fast Walsh–Hadamard Transform (`d_fwht_smem<512|1024|2048>` in `engines/zako/csrc/kernels_lamq_sm86.cuh`).

### Bit-Exact Verification
Before wiring a single kernel into the engine, we verified our C++/CUDA math bit-for-bit against the official LookAtMyQuant Python reference (`decode_trellis_np` + `unpack_signs_np` + `fwht`) across 8 real `rtr3`/`rtr4` experts:
- **CPU AVX2 vs CUDA `sm_86`:** `max_abs_diff = 2.11e-08`
- **Official Python Reference vs CUDA `sm_86`:** **`max_abs_diff = 2.794e-08`**

### Switchable Routers at Zero Extra VRAM
`lamq_meta.bin` bundles all four calibrated FP32 routers (`stock`, `balanced`, `sweetspot`, `turbo`). At startup, `--router-mode <mode>` overwrites `layers[l].moe_router.ptr` in-place—zero extra VRAM, instant trade-off between stock fidelity and `turbo` routing concentration.

---

## 4. Why GPU-Mapped NVMe Crushed CPU AVX2 Gather by 10×

In Cyber-Q4_K_M, splitting cold experts onto 8 AVX-VNNI CPU cores works well because `vpdpbusd` processes 32 int8×int8 MACs per instruction with sequential cache-line loads.

In LAMQ, **every single weight decode requires a random 12-bit lookup into a `16 KiB` FP32 LUT (`s_lut[4096]`)**. On Intel i5-12450HX, `_mm256_i32gather_ps` stalls catastrophically on L1 port contention:

| Execution Path | Experts / Step | Measured Time / Step | Time / Expert |
| :--- | :---: | :---: | :---: |
| CPU AVX2 Gather (`_mm256_i32gather_ps`, 8 cores) | `29.8` | `103.45 ms` | **`3.47 ms`** (`901 µs` microbench) |
| GPU `sm_86` Shared-Memory LUT (`s_lut[4096]` + PCIe UVA) | `290.2` | `11.47 ms` | **`0.040 ms`** (`~10×–80×` faster!) |

By registering the `772 MiB` NVMe Clock cache with `cudaHostAllocMapped` (`d_nvme_exp_data_dev`) and defaulting `BW_GPU_COLD_PCT=100` for LAMQ, **every single LAMQ expert—whether in VRAM, DDR5 UVA, or the NVMe Clock cache—executes on the GPU's 20 SMs**, collapsing `cold_avx` from `103.45 ms` to **`0.00 ms`**.

---

## 5. CUDA-Graph-Safe Expert-Grouped `B > 1` Dispatch

During `DFlash2` verification (`B = 2..8`) and prefill (`B = 32`), consecutive tokens frequently route to the **same experts**—especially under `sweetspot` and `turbo`. Launching one thread-block grid per `(token, slot)` forces the GPU to stream the same `1.1–1.5 MiB` UVA expert over PCIe multiple times.

`zako` solves this with **zero CPU synchronization** (100% CUDA-Graph-compatible):

1. `k_lamq_group_slots<<<1, 256>>>` maps 1 thread per expert (`e = 0..255`), scans `topk_ids[0..cb*8-1]` in shared memory (`< 0.5 µs`), and emits compact `(grp_eids, grp_counts, grp_slots, num_groups)`.
2. `k_moe_gu_lamq_grouped_sm86` and `k_moe_dn_lamq_grouped_sm86` launch with fixed grid `dim3(rows/32, min(256, cb*8))`, immediately returning if `blockIdx.y >= *num_groups`.
3. Each active block loads `s_lut[4096]` once, reads each packed weight word `w01` from PCIe/VRAM **once**, decodes 8 weights into registers `wv[0..7]` **once**, and FMAs against up to 8 tokens (`acc[0..7]`) simultaneously.

---

*Next: [03 — Benchmarks, Negative Results & Reproduction](03-benchmarks-and-reproduce.md)*
