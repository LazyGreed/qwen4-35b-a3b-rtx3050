# Compact weight formats: where the bits go

> **Centurion Phase 3A/3B status (`HEAD=050ce5f`):** `IQ2_S-Slim2` + Native MTP `shared-Q4_0` (`mc2560`, `LLAMA_KV_RESIDENT=16384`) sets a new `rust_2k` record at **`62.65 tok/s`** (`63.83` `code_edit`), while `Slim2 + DFlash2` Tiered 16K QSA KV + 256K NVMe Spill hits **`71.69 tok/s`** short-prompt `code_edit` and **`39.52 / 38.52 / 36.42 tok/s`** at `35K / 65K / 96K` occupied (`KEY_96K` needle **PASS**). Abliterated **`Heretic-v2-GSQ-RCO-IQ2_S`** (calibrated 41-float `LLAMA_MOE_CACHE_WEIGHTS`) reaches **`56.37 / 70.54 tok/s`** (`DF2 Q4_0 mc2816`, `KV_RES=16K`, `dio`; **`+5.35 tok/s` / `+8.21%`** `code_edit` vs uncal `65.19`, `eff_bw 284.61 GB/s`) / `56.32 / 58.23 tok/s` (`MTP shared-Q2_K mc2304`) with **`6/6` PASS**, **`PPL 1.843`** (beating stock `Slim2` `1.930`), **`0/5` refusal**, and FlashHead `heretic-v2-c1024-m243.fh.gguf` (`4.95 MiB`, `mean_cos=0.5226`).

Status: research note. Sizes and throughput outside the measured rows are
estimates, labelled as such; the kernel and source references are the evidence.

**Resolved:** keep experts at IQ3-class, spend the bit cut on the PLE table
(Q4_0 -> Q2_0 saves ~5.8 GB), keep dense/KV high, and validate with a two-pack
A/B on quality + decode + NVMe bytes.

## 1. What this engine supports on SM 8.6

`ggml/include/ggml.h:220-261` defines the type set. On CUDA:

- MMQ (`ggml/src/ggml-cuda/mmq.cu`, `mmq.cuh:66-99`): Q1_0, Q2_0, Q4_0, Q4_1,
  Q5_0, Q5_1, Q8_0, MXFP4, NVFP4, Q2_K-Q6_K, IQ1_S, IQ2_XXS/XS/S, IQ3_XXS/S,
  IQ4_XS, IQ4_NL.
- MMVQ (`mmvq.cu:38-60`): the same set plus IQ1_M.
- dequantize (`dequantize.cuh`): Q1_0/Q2_0, Q4_0/Q4_1, Q5_0/Q5_1, Q8_0,
  Q2_K-Q6_K, IQ2_XXS/XS/S, IQ3_XXS/S, IQ1_S/M, IQ4_NL/XS, MXFP4. NVFP4 dequant
  is separate.
- No TQ1_0/TQ2_0 kernels.

SM 8.6 is Ampere: dp4a is available, native FP4 MMA is not. `mmq.cu:133` gates
Q4 activation (`prec_src1 == Q4`) for MXFP4/NVFP4 on `blackwell_mma_available`;
on Ampere NVFP4/MXFP4 fall back to the generic Q8 dp4a path (`mmq.cuh:291-296`).
So 4-bit FP4 types save memory but give no tensor-core speedup. K-quants and IQ
quants have full MMQ+MMVQ dp4a paths. This fork already has an FWHT op
(`fwht.cu`, `GGML_HINT_SRC0_IS_HADAMARD` in `ggml.h:285`), the rotation primitive
LMQ/Strata use.

## 2. LookAtMyQuant vs Strata, and what maps

**LookAtMyQuant** (`github.com/ShinMegamiBoson/lookatmyquant`): one scale per row
group, codebook/trellis formats (ht1-3, rtr1-4, Lloyd-Max lm4-8), NVFP4 with a
per-16 E4M3 scale plus a per-expert f32 outer scale (nvfp4/nvfp4r), optional
Hadamard input/output rotations with packed signs. Its own Qwen4 build uses lm8
for dense QKV/out, lm5 for in_proj_z, nvfp4r for a dense mixer, rtr3/rtr4 for
experts. The engram is 7.07 GB for a 20.48 B-parameter table, i.e. ~2.76 bpw.

Mapping: NVFP4 and the rotation already exist as GGUF type + FWHT op.
Trellis/Lloyd-Max codebooks and per-expert format mixes need new kernels/loader.
PLE lazy loading exists (`qwen4exp.cpp:310`, TENSOR_READ_LAZY).

**Strata** (`github.com/Niko1221/Strata`): 256-weight superblocks with 4x64
subgroups (S1_25..S8_K), FWHT rotation, NVFP4/MXFP8/GGUF passthrough, a zstd
manifest + expert directory + VRAM load-order table. Its real value is
residency: router-lookahead prefetch, bounded I/O queue, pinned exchange, K8V4 KV
(K int8, V Hadamard-rotated Q4_0), host KV tier. The mixed-precision allocation
policy is not in the MIT source.

Mapping: rotation maps to FWHT; S_K superblocks would need a new kernel unless
re-expressed as existing K-quants; K8V4 maps onto q8_0 K + q4_0 V only if a
V-rotation is added.

## 3. Where the bits should go

From `docs/lookatmyquant-qwen4.md` and `docs/research-qwen4-looped-mubit.md`:
hidden 2048, 40 layers, 256 experts x 512, 8 active; PLE table
160,003,584 x 128 = 20.48 B parameters.

Computed parameter counts:

- Routed experts: 40 x 256 x 3 x 2048 x 512 = 32.21 B
- PLE: 20.48 B
- Attention (10 full + 30 GDN + indexer): ~1.0 B
- Embeddings/head (vocab ~151k): ~0.62 B
- Shared experts: ~0.13 B

So the 35 B label is the trunk; total is ~55 B including PLE (inference from the
counts). Shares: experts 59%, PLE 37%, attention 2%, embeddings 1%.

The current IQ3 pack is 26.75 GiB documented (`docs/strata-techniques.md`). Its
engram shard is 10.73 GiB = 11.52 GB, exactly 20.48 B x 4.5/8: the PLE is Q4_0,
because its 128-wide rows cannot use 256-element K/IQ blocks. That one tensor is
40% of the pack.

Allocation: dense attention and KV are quality-sensitive and byte-cheap -> keep
Q8. Experts are bandwidth-heavy -> keep IQ3-class. PLE is sparse (16 rows/token),
read lazily and huge -> best place to cut bits. This matches LMQ's own choice
(PLE 2.76 bpw vs experts 3-4 bpw).

## 4. Candidate configurations (estimates)

Bytes = params x bpw / 8, trunk 34 B + PLE 20.48 B; the measured row is the
actual pack. Every other size and decode figure is an estimate, not a
measurement.

| Config | Experts | PLE | Est. size | Est. decode | VRAM/RAM |
| Q4_K_M | 4.8 | 4.8 | 32.7 GB | 12-16 tok/s (thrash) | >20 GB RAM |
| Current IQ3_XXS | ~3.06 mixed | Q4_0 4.5 | 28.7 GB measured | 25.9 tok/s (MoE cache 2G + prefetch 2) | 5.2 GB VRAM, 15.4 GB RSS |
| PLE Q2_0 | 3.06 | 2.25 | 22.9 GB | est. 27-30 tok/s | 5.2 GB VRAM, ~14 GB RSS |
| PLE Q1_0 | 3.06 | 1.125 | 20.0 GB | est. 28-30 tok/s | fits 20 GB |
| Experts IQ2_XXS | 2.06 | 4.5 | 24.7 GB | est. 22-25 tok/s | quality risk on compute |

Bandwidth arithmetic: active expert weights per token = 8/256 x 32.21 B =
1.006 B. If every expert missed, IQ3 = 385 MB/token, IQ2 = 259 MB/token; at
~3 GB/s NVMe that is ~8 vs ~12 tok/s. Measured warm-cache NVMe reads are only
185 MB at 16K (`benchmarks/bench_moecache2g_prefetch2_16k.json`), so the
25.9 tok/s run is mostly compute-bound; RAM residency, not raw bpw, sets the
floor.

KV: 10 full-attention layers x 2 KV heads x 256 dim x 2 (K,V) x 2 B =
20 KiB/token at f16. q8_0 = 10.6 KiB/token = 0.35 GB at 32K, 2.66 GB at 256K;
q4_0 = 0.18/1.41 GB. K8V4-style (q8 K, q4 V) saves ~0.17 GB at 32K but 1.3 GB at
256K. Loop T=3 triples KV, indexer and GDN state (GDN state alone is
30 x 32 x 128 x 128 x 4 B = 63 MB per pass) and disables drafting, so run loops
only for thinking requests.

## 5. Recommended first step

Config "E3-P2-D8-K8V4": experts IQ3_XXS, PLE Q2_0, dense attention/shared/head
Q8_0, KV K q8_0 / V q4_0, `--moe-cache-mib 2048 --moe-prefetch-depth 2`,
`--n-cpu-moe 40`.

Rationale: it cuts the largest byte pool that is least bandwidth-critical
(5.76 GB from PLE alone) while leaving expert and KV quality untouched. It is
implementable today: Q2_0 has MMQ/MMVQ/dequant kernels, and llama-quantize
accepts `--tensor-type per_layer_token_embd.weight=Q2_0`
(`llama-quant.cpp:794-798`).

Smallest confirming experiment: two GGUFs from the same source with identical
settings except PLE type (A: Q4_0, B: Q2_0), serve each, run
`python3 scripts/bench_api.py --runs 3 --condition warm_weights` plus
`python3 scripts/quality_check.py` at 16K and 32K, and once with
`--condition cold_weights`. Measure quality accuracy, continuation perplexity,
decode_tps, pp_tps, nvme_read_mib, server_peak_rss_mib_max, vram_mib_max.

Kill criterion: B loses more than 2% accuracy or adds more than 2% perplexity,
or saves less than 4 GB RSS/NVMe. If B passes, repeat with Q1_0; if it fails,
keep Q4_0 and test KV q4 V instead (next cheapest 0.17-1.3 GB).

Prerequisite gap: requantizing from scratch needs the original checkpoint under `$MODELS`, or `--allow-requantize` for a smoke test only.
