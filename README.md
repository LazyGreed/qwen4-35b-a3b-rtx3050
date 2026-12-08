# Qwen4-35B-A3B on a 6 GB laptop GPU

**A hardware-specific inference research project, not a general-purpose engine.** The question: how much useful Qwen4 inference can fit through the memory hierarchy of one RTX 3050 Laptop GPU?

[Research report](docs/architecture.md) · [Evidence ledger](docs/benchmarking.md) · [Reproduction guide](docs/reproduce.md) · [RTX 5070 Ti companion project](https://github.com/0x1d1e/qwen4-35b-a3b-rtx5070ti)

## What the measurements actually say

| Experiment | Committed decode TPS | Scope |
|---|---:|---|
| MTP, five trials | **59.89** | Median of four warm Rust trials; 128K allocated, ~2.1K occupied at end |
| DFlash2, five trials | **53.78** | Median of four warm edit trials; 128K allocated; only 2/5 heuristic checks passed |
| 32K continuous generation | **49.495** | 32,768 output tokens in 663.07 s; MTP, 128K allocation |
| 128K occupied sweep | **37.63** | 132,865 prompt/cache tokens; 512 generated; recall flag set, excerpt insufficient to confirm |
| Cache-aware tail pruning | **102.77** | Reported short edit result, Slim2; 10/10 smoke cases, changed model computation |
| Aggressive 1-bit frontier | **162.26** | Reported short edit result; math/tool quality failures |

First four rows: archived [integrity summary](benchmarks/p0_p1_p4_verified.json) and [occupied-context sweep](benchmarks/occupied_context_sweep.json). Last two: experiment notes introduced in [6a513d8](https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050/commit/6a513d89410ea0c40ccac79f3e6f742023f3f336), not committed raw per-run receipts. These are different experiments, not a single speedup curve.

![Occupied-context throughput from the archived sweep: 16K through 192K, including the failed 192K needle test](docs/assets/occupied-context.svg)

**Limits:** 256K is supported as a configured capacity, not yet demonstrated as 256K genuinely occupied with validated recall. The archived 192K run failed retrieval; a subsequent overflow fix is documented separately. No claim of full logit parity beyond resident KV, or of lossless tail pruning. The 32K run stayed below 2 GiB anonymous RSS but accumulated swap; that is not a total host-memory guarantee.

## Why this machine is interesting

| Component | Target |
|---|---|
| GPU | RTX 3050 Laptop, 6 GiB nominal, SM 8.6 |
| CPU / RAM | i5-12450HX, 8 cores / 12 logical CPUs, ~19.2 GiB usable system RAM |
| Storage / interconnect | NVMe, PCIe Gen4 x8 target link, Linux / CachyOS |
| Engine | Patched vendored llama.cpp; CUDA, GDN/QSA, MoE, Engram, DFlash2 and MTP |

The model combines a roughly 35B sparse trunk (3B active, as described by the project) and a separate lazy n-gram/Engram table. Rather than fit every expert in VRAM, the engine keeps a hot expert cache on the GPU, streams misses across PCIe, and stages cold QSA KV via host memory or NVMe. Speculation amortizes verification and transfers across committed output tokens.

For this machine, increasing GPU arithmetic throughput alone often does not improve decoding: expert transfer, synchronization, and draft acceptance determine the effective cost per output token. [Mechanisms and negative results →](docs/architecture.md)

## Run it

```bash
git clone https://github.com/LazyGreed/qwen4-35b-a3b-rtx3050.git
cd qwen4-35b-a3b-rtx3050
export QWEN4_ROOT="$HOME/qwen4"
scripts/build.sh
```

Install model and drafter files first: see [checkpoint layout and launch profiles](docs/reproduce.md). Start with an unpruned profile:

```bash
scripts/launch.sh 128k-iq2s-dflash2
# Or, with the correct Slim2 + MTP weights:
scripts/launch.sh mtp-l2a
```

API: `http://127.0.0.1:8080/v1`, model alias `qwen4`. A model loading successfully is not a benchmark result. Run the documented quality and throughput checks before changing cache sizes or enabling approximation.

## Research roadmap

- Establish matched unpruned/pruned quality and latency curves across real coding, reasoning and tool-use workloads.
- Recover a digest-pinned post-fix 192K receipt; test full occupied-context correctness and throughput approaching 256K with explicit output headroom.
- Test sustained 32K generation at each feasible occupied depth; report both anonymous RSS and total cgroup memory/swap.
- Reduce per-layer CUDA graph synchronization after measuring the new low-traffic regime.
- Revisit layer-wise sensitivity-aware quantization (L4) only with matching source weights and calibration.

## Repository map

| Path | Purpose |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Mechanisms, rejected hypotheses, next experiments |
| [docs/benchmarking.md](docs/benchmarking.md) | Claim ledger, archived versus reported results, limits |
| [docs/reproduce.md](docs/reproduce.md) | Build, weights, launch and measurement recipes |
| [benchmarks/](benchmarks/) | Original results, prompts and traces |
| [scripts/](scripts/) | Build, launch, quality and measurement harnesses |
| [profiles/](profiles/) | Expert heat profile |
| [engines/llama.cpp/](engines/llama.cpp/) | Vendored engine and upstream documentation |

## References

[Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [DFlash2 GGUF](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF) · [Strata model](https://modelscope.cn/models/strata-engine/Qwen4-35B-A3B-Strata) · [llama.cpp](https://github.com/ggml-org/llama.cpp)
