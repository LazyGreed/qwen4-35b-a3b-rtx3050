# Reproducing the RTX 3050 6 GB `Qwen4-35B-A3B-Cyber` Setup

Target machine: `NVIDIA GeForce RTX 3050 Laptop 6 GB` (`sm_86`, `5,826 MiB` usable VRAM), `Intel Core i5-12450HX` (`AVX2` + `AVX-VNNI`, `12` threads), `19.2 GiB DDR5`, dual `NVMe` (`nvme0n1` + `nvme1n1`), CUDA 13.5.

## 1. Build the Stripped `tintero` Engine (`sm_86` + `AVX-VNNI`)

```bash
./scripts/build.sh
```

This configures and compiles `engines/tintero/build/tintero` with `-DCMAKE_CUDA_ARCHITECTURES=86-real` and `-mavx2 -mfma -mf16c -mavxvnni` for `ik2_cpu_deep.cpp`.

## 2. Download Pinned Model Weights

```bash
./scripts/download.sh Q4_K_M   # 30.63 GiB, rev 2632aa1e9d49e6f005868d53ce26115cf102750d
```

Fallback (only if `Q4_K_M` memory or sustained TPS is unacceptable):

```bash
./scripts/download.sh IQ4_XS   # 29.70 GiB, rev 2632aa1e9d49e6f005868d53ce26115cf102750d
```

## 3. Launch & Benchmark (Frozen 131,072 Context / 16,384 Max Gen)

```bash
./scripts/launch.sh q4km-dflash2
python3 scripts/bench_cyber_occ.py --url http://127.0.0.1:8080
python3 scripts/quality_check.py --url http://127.0.0.1:8080 --no-thinking
```
