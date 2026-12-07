#!/usr/bin/env python3
"""Build a FlashHead balanced spherical k-means sidecar GGUF from output.weight.

Reads `output.weight` (shape [n_embd, n_vocab], e.g. [2048, 248320]) from a target
GGUF (Q4_K / Q5_K / Q6_K / Q8_0 / F16 / BF16 / F32), runs fast balanced spherical
k-means (C=1024 clusters, M=243 slots/cluster, -1 sentinel padding), and writes
a compact sidecar GGUF containing:
  - flashhead.centroids   (F16, GGUF shape [2048, 1024], ~4.00 MiB)
  - flashhead.cluster_idx (I32, GGUF shape [243, 1024],  ~0.95 MiB)
  - metadata: flashhead.n_clusters, flashhead.cluster_size, flashhead.n_vocab
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

DEFAULT_INPUT = (
    "/nixcord/data/qwen4/models/GSQ-RCO-IQ2_S-Slim2/"
    "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-Slim2-00001-of-00002.gguf"
)
DEFAULT_OUTPUT = "/nixcord/data/qwen4/models/FlashHead/slim2-c1024-m243.fh.gguf"
GGUF_PY_FALLBACK = Path(__file__).resolve().parent.parent / "engines" / "llama.cpp" / "gguf-py"


def _import_gguf():
    try:
        import gguf  # type: ignore
        return gguf
    except ImportError:
        if GGUF_PY_FALLBACK.is_dir():
            sys.path.insert(0, str(GGUF_PY_FALLBACK))
            import gguf  # type: ignore
            return gguf
        raise ImportError(
            f"Could not import `gguf` and fallback path not found: {GGUF_PY_FALLBACK}"
        )


def load_output_weight(gguf_path: str, tensor_name: str = "output.weight", chunk_rows: int = 8192) -> np.ndarray:
    """Load and dequantize `output.weight` into a float32 array of shape [n_vocab, n_embd]."""
    gguf = _import_gguf()
    t0 = time.perf_counter()
    reader = gguf.GGUFReader(gguf_path, "r")

    target = None
    for tensor in reader.tensors:
        if tensor.name == tensor_name:
            target = tensor
            break
    if target is None:
        raise KeyError(f"Tensor '{tensor_name}' not found in {gguf_path}")

    if len(target.shape) != 2:
        raise ValueError(f"Expected 2D tensor for '{tensor_name}', got shape {tuple(target.shape)}")

    n_embd = int(target.shape[0])
    n_vocab = int(target.shape[1])
    qtype = target.tensor_type
    print(
        f"[load] {tensor_name}: gguf_shape=[{n_embd}, {n_vocab}] type={qtype.name} "
        f"({target.n_bytes / 1048576:.2f} MiB)"
    )

    raw = target.data
    if raw.shape[0] != n_vocab:
        raw = raw.reshape(n_vocab, -1)

    from concurrent.futures import ThreadPoolExecutor

    weight = np.empty((n_vocab, n_embd), dtype=np.float32)

    def _deq_chunk(bounds: Tuple[int, int]) -> None:
        start, end = bounds
        chunk = raw[start:end]
        if qtype == gguf.GGMLQuantizationType.F32:
            deq = chunk.astype(np.float32, copy=False)
        elif qtype == gguf.GGMLQuantizationType.F16:
            deq = chunk.astype(np.float32)
        else:
            deq = gguf.quants.dequantize(chunk, qtype).astype(np.float32, copy=False)
        weight[start:end] = deq.reshape(end - start, n_embd)

    ranges = [(s, min(s + chunk_rows, n_vocab)) for s in range(0, n_vocab, chunk_rows)]
    n_workers = min(8, os.cpu_count() or 1, len(ranges))
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            list(pool.map(_deq_chunk, ranges))
    else:
        for r in ranges:
            _deq_chunk(r)

    elapsed = time.perf_counter() - t0
    print(f"[load] Dequantized [{n_vocab}, {n_embd}] float32 in {elapsed:.2f}s")
    return weight


def _normalize_rows_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def _kmeans_pp_init_np(
    w_norm: np.ndarray, n_clusters: int, rng: np.random.Generator
) -> np.ndarray:
    """Fast subsampled spherical k-means++ initialization."""
    n_vocab = w_norm.shape[0]
    sub_n = min(n_vocab, max(n_clusters * 16, 16384))
    sub_idx = rng.choice(n_vocab, size=sub_n, replace=False)
    sub = w_norm[sub_idx]

    centroids = np.empty((n_clusters, w_norm.shape[1]), dtype=np.float32)
    first = int(rng.integers(0, sub_n))
    centroids[0] = sub[first]
    lib = _get_fh_assign_lib()
    if lib is not None:
        sub_c = np.ascontiguousarray(sub, dtype=np.float32)
        f32_p = ctypes.POINTER(ctypes.c_float)
        max_sim = np.empty(sub_n, dtype=np.float32)
        lib.fh_matvec_max(
            sub_c.ctypes.data_as(f32_p),
            centroids[0].ctypes.data_as(f32_p),
            max_sim.ctypes.data_as(f32_p),
            sub_n,
            sub_c.shape[1],
            1,
        )
        for c in range(1, n_clusters):
            dist = np.maximum(1.0 - max_sim, 0.0)
            total = float(dist.sum())
            if total <= 1e-12:
                pick = int(rng.integers(0, sub_n))
            else:
                probs = dist / total
                pick = int(rng.choice(sub_n, p=probs))
            centroids[c] = sub_c[pick]
            lib.fh_matvec_max(
                sub_c.ctypes.data_as(f32_p),
                centroids[c].ctypes.data_as(f32_p),
                max_sim.ctypes.data_as(f32_p),
                sub_n,
                sub_c.shape[1],
                0,
            )
    else:
        max_sim = sub @ centroids[0]
        for c in range(1, n_clusters):
            # Spherical distance proxy: 1 - cos_sim (non-negative)
            dist = np.maximum(1.0 - max_sim, 0.0)
            total = float(dist.sum())
            if total <= 1e-12:
                pick = int(rng.integers(0, sub_n))
            else:
                probs = dist / total
                pick = int(rng.choice(sub_n, p=probs))
            centroids[c] = sub[pick]
            np.maximum(max_sim, sub @ centroids[c], out=max_sim)

    return _normalize_rows_np(centroids)


_FH_ASSIGN_SO = "/tmp/fh_assign.so"
_FH_ASSIGN_LIB = None
_FH_ASSIGN_TRIED = False

_FH_ASSIGN_C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

int32_t fh_greedy_assign(
    const int32_t *token_order,
    const int32_t *top_idx,
    int32_t n_vocab,
    int32_t k,
    int32_t cluster_size,
    int32_t *assignments,
    int32_t *counts,
    int32_t *leftover_out
) {
    int32_t n_left = 0;
    for (int32_t i = 0; i < n_vocab; i++) {
        int32_t tok = token_order[i];
        const int32_t *row = top_idx + (int64_t)tok * k;
        int assigned = 0;
        for (int32_t j = 0; j < k; j++) {
            int32_t c = row[j];
            if (counts[c] < cluster_size) {
                assignments[tok] = c;
                counts[c]++;
                assigned = 1;
                break;
            }
        }
        if (!assigned) {
            leftover_out[n_left++] = tok;
        }
    }
    return n_left;
}

void fh_leftover_assign(
    const int32_t *leftover_arr,
    const int32_t *rem_order,
    const int32_t *open_clusters,
    const float *sims,
    int32_t n_left,
    int32_t n_open,
    int32_t cluster_size,
    int32_t *assignments,
    int32_t *counts
) {
    for (int32_t r = 0; r < n_left; r++) {
        int32_t pos = rem_order[r];
        int32_t tok = leftover_arr[pos];
        const float *row = sims + (int64_t)pos * n_open;
        int32_t best_c = -1;
        float best_s = -1e30f;
        for (int32_t j = 0; j < n_open; j++) {
            int32_t c = open_clusters[j];
            if (counts[c] < cluster_size) {
                float s = row[j];
                if (best_c < 0 || s > best_s) {
                    best_s = s;
                    best_c = c;
                }
            }
        }
        if (best_c >= 0) {
            assignments[tok] = best_c;
            counts[best_c]++;
        }
    }
}

void fh_matvec_max(
    const float *A,
    const float *v,
    float *max_out,
    int32_t M,
    int32_t K,
    int32_t init
) {
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < M; i++) {
        const float *ar = A + (int64_t)i * K;
        float acc = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
        __m256 s0 = _mm256_setzero_ps();
        __m256 s1 = _mm256_setzero_ps();
        int32_t k = 0;
        for (; k + 15 < K; k += 16) {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ar + k), _mm256_loadu_ps(v + k), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(ar + k + 8), _mm256_loadu_ps(v + k + 8), s1);
        }
        s0 = _mm256_add_ps(s0, s1);
        __m128 hi = _mm256_extractf128_ps(s0, 1);
        __m128 lo = _mm256_castps256_ps128(s0);
        __m128 sum4 = _mm_add_ps(lo, hi);
        sum4 = _mm_hadd_ps(sum4, sum4);
        sum4 = _mm_hadd_ps(sum4, sum4);
        acc = _mm_cvtss_f32(sum4);
        for (; k < K; k++) acc += ar[k] * v[k];
#else
        for (int32_t k = 0; k < K; k++) acc += ar[k] * v[k];
#endif
        if (init || acc > max_out[i]) {
            max_out[i] = acc;
        }
    }
}

void fh_scatter_add_f32(
    float *sums,
    const int32_t *labels,
    const float *chunk,
    int32_t n_rows,
    int32_t n_embd
) {
    for (int32_t i = 0; i < n_rows; i++) {
        float *dst = sums + (int64_t)labels[i] * n_embd;
        const float *src = chunk + (int64_t)i * n_embd;
        for (int32_t d = 0; d < n_embd; d++) {
            dst[d] += src[d];
        }
    }
}

/* C[M, N] = A[M, K] @ B[N, K]^T */
void fh_gemm_nt(
    const float *A,
    const float *B,
    float *C,
    int32_t M,
    int32_t N,
    int32_t K
) {
#if defined(__AVX2__) && defined(__FMA__)
    const int32_t N16 = (N / 16) * 16;
    const int32_t BK = 256;
    float *Bp = NULL;
    if (N16 > 0 && posix_memalign((void **)&Bp, 32, (size_t)N16 * (size_t)K * sizeof(float)) == 0) {
        /* Pack B[0..N16, 0..K] into strips of 16 columns: strip s -> Bp[s * K * 16 + k * 16 + r] */
        int32_t n_strips = N16 / 16;
        #pragma omp parallel for schedule(static)
        for (int32_t s = 0; s < n_strips; s++) {
            float *dst_strip = Bp + (int64_t)s * K * 16;
            const float *src_b = B + (int64_t)(s * 16) * K;
            for (int32_t k = 0; k < K; k++) {
                float *dst_k = dst_strip + (int64_t)k * 16;
                for (int32_t r = 0; r < 16; r++) {
                    dst_k[r] = src_b[(int64_t)r * K + k];
                }
            }
        }

        const int32_t M4 = (M / 4) * 4;
        #pragma omp parallel for schedule(static)
        for (int32_t i = 0; i < M4; i += 4) {
            float *c0_row = C + (int64_t)(i + 0) * N;
            float *c1_row = C + (int64_t)(i + 1) * N;
            float *c2_row = C + (int64_t)(i + 2) * N;
            float *c3_row = C + (int64_t)(i + 3) * N;
            memset(c0_row, 0, (size_t)N16 * sizeof(float));
            memset(c1_row, 0, (size_t)N16 * sizeof(float));
            memset(c2_row, 0, (size_t)N16 * sizeof(float));
            memset(c3_row, 0, (size_t)N16 * sizeof(float));

            const float *a0_row = A + (int64_t)(i + 0) * K;
            const float *a1_row = A + (int64_t)(i + 1) * K;
            const float *a2_row = A + (int64_t)(i + 2) * K;
            const float *a3_row = A + (int64_t)(i + 3) * K;

            for (int32_t k0 = 0; k0 < K; k0 += BK) {
                int32_t bk = (k0 + BK <= K) ? BK : (K - k0);
                const float *a0 = a0_row + k0;
                const float *a1 = a1_row + k0;
                const float *a2 = a2_row + k0;
                const float *a3 = a3_row + k0;

                for (int32_t s = 0; s < n_strips; s++) {
                    int32_t j = s * 16;
                    const float *bp = Bp + ((int64_t)s * K + k0) * 16;
                    __m256 c00 = _mm256_loadu_ps(c0_row + j + 0);
                    __m256 c01 = _mm256_loadu_ps(c0_row + j + 8);
                    __m256 c10 = _mm256_loadu_ps(c1_row + j + 0);
                    __m256 c11 = _mm256_loadu_ps(c1_row + j + 8);
                    __m256 c20 = _mm256_loadu_ps(c2_row + j + 0);
                    __m256 c21 = _mm256_loadu_ps(c2_row + j + 8);
                    __m256 c30 = _mm256_loadu_ps(c3_row + j + 0);
                    __m256 c31 = _mm256_loadu_ps(c3_row + j + 8);

                    for (int32_t kk = 0; kk < bk; kk++) {
                        __m256 b0 = _mm256_load_ps(bp + kk * 16 + 0);
                        __m256 b1 = _mm256_load_ps(bp + kk * 16 + 8);
                        __m256 va0 = _mm256_broadcast_ss(a0 + kk);
                        c00 = _mm256_fmadd_ps(va0, b0, c00);
                        c01 = _mm256_fmadd_ps(va0, b1, c01);
                        __m256 va1 = _mm256_broadcast_ss(a1 + kk);
                        c10 = _mm256_fmadd_ps(va1, b0, c10);
                        c11 = _mm256_fmadd_ps(va1, b1, c11);
                        __m256 va2 = _mm256_broadcast_ss(a2 + kk);
                        c20 = _mm256_fmadd_ps(va2, b0, c20);
                        c21 = _mm256_fmadd_ps(va2, b1, c21);
                        __m256 va3 = _mm256_broadcast_ss(a3 + kk);
                        c30 = _mm256_fmadd_ps(va3, b0, c30);
                        c31 = _mm256_fmadd_ps(va3, b1, c31);
                    }

                    _mm256_storeu_ps(c0_row + j + 0, c00);
                    _mm256_storeu_ps(c0_row + j + 8, c01);
                    _mm256_storeu_ps(c1_row + j + 0, c10);
                    _mm256_storeu_ps(c1_row + j + 8, c11);
                    _mm256_storeu_ps(c2_row + j + 0, c20);
                    _mm256_storeu_ps(c2_row + j + 8, c21);
                    _mm256_storeu_ps(c3_row + j + 0, c30);
                    _mm256_storeu_ps(c3_row + j + 8, c31);
                }
            }
        }

        /* Tail rows M4..M for cols 0..N16 */
        for (int32_t i = M4; i < M; i++) {
            const float *ar = A + (int64_t)i * K;
            float *cr = C + (int64_t)i * N;
            for (int32_t j = 0; j < N16; j++) {
                const float *br = B + (int64_t)j * K;
                float acc = 0.0f;
                for (int32_t k = 0; k < K; k++) acc += ar[k] * br[k];
                cr[j] = acc;
            }
        }
        free(Bp);

        /* Tail cols N16..N for all rows */
        if (N16 < N) {
            #pragma omp parallel for schedule(static)
            for (int32_t i = 0; i < M; i++) {
                const float *ar = A + (int64_t)i * K;
                float *cr = C + (int64_t)i * N;
                for (int32_t j = N16; j < N; j++) {
                    const float *br = B + (int64_t)j * K;
                    float acc = 0.0f;
                    for (int32_t k = 0; k < K; k++) acc += ar[k] * br[k];
                    cr[j] = acc;
                }
            }
        }
        return;
    }
#endif
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < M; i++) {
        const float *ar = A + (int64_t)i * K;
        float *cr = C + (int64_t)i * N;
        for (int32_t j = 0; j < N; j++) {
            const float *br = B + (int64_t)j * K;
            float acc = 0.0f;
            for (int32_t k = 0; k < K; k++) acc += ar[k] * br[k];
            cr[j] = acc;
        }
    }
}
"""


def _get_fh_assign_lib():
    """Compile (once) and load /tmp/fh_assign.so via ctypes; return None if gcc unavailable."""
    global _FH_ASSIGN_LIB, _FH_ASSIGN_TRIED
    if _FH_ASSIGN_TRIED:
        return _FH_ASSIGN_LIB
    _FH_ASSIGN_TRIED = True

    gcc = shutil.which("gcc")
    if gcc is None:
        return None

    pid = os.getpid()
    c_path = f"/tmp/fh_assign_{pid}.c"
    tmp_so = f"/tmp/fh_assign_{pid}.so"
    try:
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(_FH_ASSIGN_C_SRC)
        try:
            subprocess.run(
                [gcc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", c_path, "-o", tmp_so],
                check=True,
                capture_output=True,
            )
        except subprocess.CalledProcessError:
            subprocess.run(
                [gcc, "-O3", "-shared", "-fPIC", c_path, "-o", tmp_so],
                check=True,
                capture_output=True,
            )
        os.replace(tmp_so, _FH_ASSIGN_SO)
        lib = ctypes.CDLL(_FH_ASSIGN_SO)

        i32_p = ctypes.POINTER(ctypes.c_int32)
        f32_p = ctypes.POINTER(ctypes.c_float)

        lib.fh_greedy_assign.argtypes = [
            i32_p, i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i32_p, i32_p, i32_p,
        ]
        lib.fh_greedy_assign.restype = ctypes.c_int32

        lib.fh_leftover_assign.argtypes = [
            i32_p, i32_p, i32_p, f32_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            i32_p, i32_p,
        ]
        lib.fh_leftover_assign.restype = None

        lib.fh_scatter_add_f32.argtypes = [
            f32_p, i32_p, f32_p, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.fh_scatter_add_f32.restype = None

        lib.fh_gemm_nt.argtypes = [
            f32_p, f32_p, f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.fh_gemm_nt.restype = None

        lib.fh_matvec_max.argtypes = [
            f32_p, f32_p, f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.fh_matvec_max.restype = None

        _FH_ASSIGN_LIB = lib
    except Exception:
        _FH_ASSIGN_LIB = None
    finally:
        for p in (c_path, tmp_so):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass

    return _FH_ASSIGN_LIB


def _gemm_nt_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute a @ b.T using compiled OpenMP/AVX2 kernel when available."""
    lib = _get_fh_assign_lib()
    if lib is not None:
        a_c = np.ascontiguousarray(a, dtype=np.float32)
        b_c = np.ascontiguousarray(b, dtype=np.float32)
        m, k = a_c.shape
        n = b_c.shape[0]
        out = np.empty((m, n), dtype=np.float32)
        f32_p = ctypes.POINTER(ctypes.c_float)
        lib.fh_gemm_nt(
            a_c.ctypes.data_as(f32_p),
            b_c.ctypes.data_as(f32_p),
            out.ctypes.data_as(f32_p),
            m,
            n,
            k,
        )
        return out
    return a @ b.T


def _balanced_assign_np(
    w_norm: np.ndarray,
    centroids: np.ndarray,
    cluster_size: int,
    top_k: int = 32,
    batch_size: int = 8192,
) -> np.ndarray:
    """Capacity-constrained balanced assignment with margin-priority greedy matching."""
    n_vocab = w_norm.shape[0]
    n_clusters = centroids.shape[0]
    k = min(top_k, n_clusters)

    top_idx = np.empty((n_vocab, k), dtype=np.int32)
    top_sim = np.empty((n_vocab, k), dtype=np.float32)

    for start in range(0, n_vocab, batch_size):
        end = min(start + batch_size, n_vocab)
        sims = _gemm_nt_np(w_norm[start:end], centroids)
        part = np.argpartition(sims, -k, axis=1)[:, -k:]
        part_sims = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-part_sims, axis=1)
        top_idx[start:end] = np.take_along_axis(part, order, axis=1)
        top_sim[start:end] = np.take_along_axis(part_sims, order, axis=1)

    # Sort tokens by descending preference margin (top1 - top2) so sharp tokens lock first.
    margins = top_sim[:, 0] - (top_sim[:, 1] if k > 1 else 0.0)
    token_order = np.ascontiguousarray(np.argsort(-margins), dtype=np.int32)

    assignments = np.full(n_vocab, -1, dtype=np.int32)
    counts = np.zeros(n_clusters, dtype=np.int32)

    lib = _get_fh_assign_lib()
    if lib is not None:
        i32_p = ctypes.POINTER(ctypes.c_int32)
        f32_p = ctypes.POINTER(ctypes.c_float)
        top_idx_c = np.ascontiguousarray(top_idx, dtype=np.int32)
        leftover_buf = np.empty(n_vocab, dtype=np.int32)

        n_left = int(
            lib.fh_greedy_assign(
                token_order.ctypes.data_as(i32_p),
                top_idx_c.ctypes.data_as(i32_p),
                n_vocab,
                k,
                cluster_size,
                assignments.ctypes.data_as(i32_p),
                counts.ctypes.data_as(i32_p),
                leftover_buf.ctypes.data_as(i32_p),
            )
        )

        if n_left > 0:
            open_clusters = np.ascontiguousarray(np.flatnonzero(counts < cluster_size), dtype=np.int32)
            leftover_arr = np.ascontiguousarray(leftover_buf[:n_left], dtype=np.int32)
            sims = np.ascontiguousarray(_gemm_nt_np(w_norm[leftover_arr], centroids[open_clusters]), dtype=np.float32)
            best_open_sim = sims.max(axis=1)
            rem_order = np.ascontiguousarray(np.argsort(-best_open_sim), dtype=np.int32)

            lib.fh_leftover_assign(
                leftover_arr.ctypes.data_as(i32_p),
                rem_order.ctypes.data_as(i32_p),
                open_clusters.ctypes.data_as(i32_p),
                sims.ctypes.data_as(f32_p),
                n_left,
                int(open_clusters.shape[0]),
                cluster_size,
                assignments.ctypes.data_as(i32_p),
                counts.ctypes.data_as(i32_p),
            )
    else:
        leftover = []
        for tok in token_order:
            assigned = False
            cand = top_idx[tok]
            for j in range(k):
                c = int(cand[j])
                if counts[c] < cluster_size:
                    assignments[tok] = c
                    counts[c] += 1
                    assigned = True
                    break
            if not assigned:
                leftover.append(int(tok))

        if leftover:
            open_clusters = np.flatnonzero(counts < cluster_size)
            leftover_arr = np.asarray(leftover, dtype=np.int32)
            open_ct = centroids[open_clusters].T
            sims = w_norm[leftover_arr] @ open_ct
            best_open_sim = sims.max(axis=1)
            rem_order = np.argsort(-best_open_sim)

            for pos in rem_order:
                tok = int(leftover_arr[pos])
                row_sims = sims[pos]
                for local_c in np.argsort(-row_sims):
                    c = int(open_clusters[local_c])
                    if counts[c] < cluster_size:
                        assignments[tok] = c
                        counts[c] += 1
                        break

    if (assignments < 0).any():
        raise RuntimeError("Failed to assign all vocabulary tokens within cluster capacity")

    return assignments


def run_balanced_spherical_kmeans_np(
    weight: np.ndarray,
    n_clusters: int,
    cluster_size: int,
    iters: int,
    batch_size: int,
    top_k_assign: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run balanced spherical k-means on CPU with NumPy."""
    rng = np.random.default_rng(seed)
    n_vocab, n_embd = weight.shape
    w_norm = _normalize_rows_np(weight)

    t0 = time.perf_counter()
    centroids = _kmeans_pp_init_np(w_norm, n_clusters, rng)
    print(f"[kmeans:cpu] Init {n_clusters} centroids in {time.perf_counter() - t0:.2f}s")

    lib = _get_fh_assign_lib()
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)

    # Gentle dual-price bias encourages balanced cluster sizes during Lloyd iterations.
    target = n_vocab / float(n_clusters)
    bias = np.zeros(n_clusters, dtype=np.float32)

    for it in range(iters):
        it_t0 = time.perf_counter()
        sums = np.zeros((n_clusters, n_embd), dtype=np.float32)
        counts = np.zeros(n_clusters, dtype=np.int32)
        total_sim = 0.0
        worst_sim = 2.0
        worst_tok = 0

        for start in range(0, n_vocab, batch_size):
            end = min(start + batch_size, n_vocab)
            chunk = w_norm[start:end]
            sims = _gemm_nt_np(chunk, centroids)
            penalized = sims - bias[None, :]
            labels = np.argmax(penalized, axis=1)
            chosen_sim = sims[np.arange(end - start), labels]
            total_sim += float(chosen_sim.sum())

            min_local = int(np.argmin(chosen_sim))
            if float(chosen_sim[min_local]) < worst_sim:
                worst_sim = float(chosen_sim[min_local])
                worst_tok = start + min_local

            if lib is not None:
                labels_i32 = np.ascontiguousarray(labels, dtype=np.int32)
                chunk_f32 = np.ascontiguousarray(chunk, dtype=np.float32)
                lib.fh_scatter_add_f32(
                    sums.ctypes.data_as(f32_p),
                    labels_i32.ctypes.data_as(i32_p),
                    chunk_f32.ctypes.data_as(f32_p),
                    end - start,
                    n_embd,
                )
            else:
                np.add.at(sums, labels, chunk)
            counts += np.bincount(labels, minlength=n_clusters).astype(np.int32)

        empty = np.flatnonzero(counts == 0)
        for c in empty:
            sums[c] = w_norm[worst_tok]
            counts[c] = 1
            worst_tok = (worst_tok + 1) % n_vocab

        centroids = _normalize_rows_np(sums)
        # Update dual bias softly so clusters stay close to target capacity.
        step = 0.05 / (1.0 + 0.1 * it)
        bias += step * (counts.astype(np.float32) - target) / target
        bias -= float(bias.mean())

        mean_sim = total_sim / n_vocab
        print(
            f"[kmeans:cpu] iter {it + 1:02d}/{iters:02d} mean_cos={mean_sim:.4f} "
            f"min/max_sz={int(counts.min())}/{int(counts.max())} "
            f"({time.perf_counter() - it_t0:.2f}s)"
        )

    t_bal = time.perf_counter()
    assignments = _balanced_assign_np(
        w_norm, centroids, cluster_size=cluster_size, top_k=top_k_assign, batch_size=batch_size
    )
    print(f"[kmeans:cpu] Balanced assignment done in {time.perf_counter() - t_bal:.2f}s")

    return _pack_sidecar_tensors(weight, assignments, n_clusters, cluster_size)


def run_balanced_spherical_kmeans_torch(
    weight: np.ndarray,
    n_clusters: int,
    cluster_size: int,
    iters: int,
    batch_size: int,
    top_k_assign: int,
    seed: int,
    device_str: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run balanced spherical k-means using PyTorch (CPU or CUDA)."""
    import torch  # type: ignore

    device = torch.device(device_str)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n_vocab, n_embd = weight.shape
    w_norm_np = _normalize_rows_np(weight)

    t0 = time.perf_counter()
    init_np = _kmeans_pp_init_np(w_norm_np, n_clusters, rng)
    centroids = torch.from_numpy(init_np).to(device=device, dtype=torch.float32)
    w_norm_t = torch.from_numpy(w_norm_np)
    if device.type == "cuda":
        w_norm_t = w_norm_t.to(device=device, dtype=torch.float16)
    print(f"[kmeans:{device}] Init {n_clusters} centroids in {time.perf_counter() - t0:.2f}s")

    target = n_vocab / float(n_clusters)
    bias = torch.zeros(n_clusters, device=device, dtype=torch.float32)

    with torch.no_grad():
        for it in range(iters):
            it_t0 = time.perf_counter()
            sums = torch.zeros((n_clusters, n_embd), device=device, dtype=torch.float32)
            counts = torch.zeros(n_clusters, device=device, dtype=torch.int64)
            total_sim = 0.0
            worst_sim = 2.0
            worst_tok = 0

            ct = centroids.t().to(w_norm_t.dtype)
            for start in range(0, n_vocab, batch_size):
                end = min(start + batch_size, n_vocab)
                chunk = w_norm_t[start:end]
                sims = (chunk @ ct).float()
                labels = torch.argmax(sims - bias.unsqueeze(0), dim=1)
                chosen_sim = sims.gather(1, labels.unsqueeze(1)).squeeze(1)
                total_sim += float(chosen_sim.sum().item())

                min_val, min_idx = torch.min(chosen_sim, dim=0)
                if float(min_val.item()) < worst_sim:
                    worst_sim = float(min_val.item())
                    worst_tok = start + int(min_idx.item())

                sums.index_add_(0, labels, chunk.float())
                counts += torch.bincount(labels, minlength=n_clusters)

            empty = torch.nonzero(counts == 0, as_tuple=False).flatten()
            for c_t in empty:
                c = int(c_t.item())
                sums[c] = w_norm_t[worst_tok].float()
                counts[c] = 1
                worst_tok = (worst_tok + 1) % n_vocab

            centroids = sums / torch.clamp(sums.norm(dim=1, keepdim=True), min=1e-8)
            step = 0.05 / (1.0 + 0.1 * it)
            bias += step * (counts.float() - target) / target
            bias -= bias.mean()

            mean_sim = total_sim / n_vocab
            print(
                f"[kmeans:{device}] iter {it + 1:02d}/{iters:02d} mean_cos={mean_sim:.4f} "
                f"min/max_sz={int(counts.min().item())}/{int(counts.max().item())} "
                f"({time.perf_counter() - it_t0:.2f}s)"
            )

        centroids_np = centroids.detach().cpu().numpy().astype(np.float32, copy=False)

    t_bal = time.perf_counter()
    assignments = _balanced_assign_np(
        w_norm_np, centroids_np, cluster_size=cluster_size, top_k=top_k_assign, batch_size=batch_size
    )
    print(f"[kmeans:{device}] Balanced assignment done in {time.perf_counter() - t_bal:.2f}s")

    return _pack_sidecar_tensors(weight, assignments, n_clusters, cluster_size)


def _pack_sidecar_tensors(
    weight: np.ndarray,
    assignments: np.ndarray,
    n_clusters: int,
    cluster_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build unnormalized F16 centroids [C, D] and -1-padded I32 cluster_idx [C, M]."""
    n_vocab, n_embd = weight.shape
    cluster_idx = np.full((n_clusters, cluster_size), -1, dtype=np.int32)
    centroids_f32 = np.zeros((n_clusters, n_embd), dtype=np.float32)

    order = np.argsort(assignments, kind="stable")
    sorted_labels = assignments[order]
    boundaries = np.searchsorted(sorted_labels, np.arange(n_clusters + 1))

    for c in range(n_clusters):
        s, e = int(boundaries[c]), int(boundaries[c + 1])
        cnt = e - s
        if cnt > cluster_size:
            raise RuntimeError(f"Cluster {c} overflow: {cnt} > {cluster_size}")
        if cnt > 0:
            toks = order[s:e]
            cluster_idx[c, :cnt] = toks.astype(np.int32)
            centroids_f32[c] = weight[toks].mean(axis=0, dtype=np.float64).astype(np.float32)

    n_empty = int((cluster_idx < 0).sum())
    expected_empty = n_clusters * cluster_size - n_vocab
    if n_empty != expected_empty:
        raise RuntimeError(f"Expected {expected_empty} empty slots, got {n_empty}")

    centroids_f16 = np.ascontiguousarray(centroids_f32.astype(np.float16))
    cluster_idx = np.ascontiguousarray(cluster_idx)
    return centroids_f16, cluster_idx


def write_flashhead_gguf(
    output_path: str,
    centroids_f16: np.ndarray,
    cluster_idx: np.ndarray,
    n_vocab: int,
) -> None:
    """Write FlashHead sidecar GGUF atomically."""
    gguf = _import_gguf()
    n_clusters, n_embd = centroids_f16.shape
    cluster_size = cluster_idx.shape[1]

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    writer = gguf.GGUFWriter(str(tmp_path), arch="flashhead")
    writer.add_uint32("flashhead.n_clusters", int(n_clusters))
    writer.add_uint32("flashhead.cluster_size", int(cluster_size))
    writer.add_uint32("flashhead.n_vocab", int(n_vocab))
    writer.add_uint32("flashhead.n_embd", int(n_embd))

    # Row-major [C, D] -> GGUF ne=[D, C] ([2048, 1024]); [C, M] -> GGUF ne=[M, C] ([243, 1024]).
    writer.add_tensor("flashhead.centroids", centroids_f16)
    writer.add_tensor("flashhead.cluster_idx", cluster_idx)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    os.replace(tmp_path, out_path)
    size_mib = out_path.stat().st_size / 1048576.0
    print(
        f"[write] Saved {out_path} ({size_mib:.2f} MiB) | "
        f"centroids=[{n_embd}, {n_clusters}] F16 ({centroids_f16.nbytes / 1048576:.2f} MiB), "
        f"cluster_idx=[{cluster_size}, {n_clusters}] I32 ({cluster_idx.nbytes / 1048576:.2f} MiB)"
    )


def load_flashhead_gguf(sidecar_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load centroids [C, D] (F16) and cluster_idx [C, M] (I32) from an existing sidecar."""
    gguf = _import_gguf()
    reader = gguf.GGUFReader(sidecar_path, "r")
    tensors = {t.name: t for t in reader.tensors}
    if "flashhead.centroids" not in tensors or "flashhead.cluster_idx" not in tensors:
        raise KeyError(f"Missing flashhead tensors in {sidecar_path}")
    c_t = tensors["flashhead.centroids"]
    i_t = tensors["flashhead.cluster_idx"]
    centroids = c_t.data.view(np.float16).reshape(int(c_t.shape[1]), int(c_t.shape[0])).copy()
    cluster_idx = i_t.data.view(np.int32).reshape(int(i_t.shape[1]), int(i_t.shape[0])).copy()
    return centroids, cluster_idx


def validate_recall(
    weight: np.ndarray,
    centroids_f16: np.ndarray,
    cluster_idx: np.ndarray,
    n_samples: int = 256,
    probes: Sequence[int] = (8, 16, 32),
    seed: int = 1234,
) -> None:
    """Evaluate top-1 and top-10 recall on synthetic hidden vectors vs exact dense output.weight @ h."""
    rng = np.random.default_rng(seed)
    n_vocab, n_embd = weight.shape
    n_clusters = centroids_f16.shape[0]
    centroids_f32 = centroids_f16.astype(np.float32)

    # Synthetic hidden vectors drawn from N(0, I).
    hidden = rng.standard_normal((n_samples, n_embd)).astype(np.float32)

    t0 = time.perf_counter()
    exact_top1 = np.empty(n_samples, dtype=np.int32)
    exact_top10 = np.empty((n_samples, 10), dtype=np.int32)

    # Exact dense logits in small batches to keep memory bounded.
    val_bs = 32
    for start in range(0, n_samples, val_bs):
        end = min(start + val_bs, n_samples)
        logits = _gemm_nt_np(weight, hidden[start:end]).T
        part = np.argpartition(logits, -10, axis=1)[:, -10:]
        part_vals = np.take_along_axis(logits, part, axis=1)
        order = np.argsort(-part_vals, axis=1)
        top10 = np.take_along_axis(part, order, axis=1)
        exact_top10[start:end] = top10
        exact_top1[start:end] = top10[:, 0]

    coarse_scores = hidden @ centroids_f32.T
    print(
        f"[validate] Computed exact dense reference for {n_samples} synthetic vectors "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    for p in probes:
        p_eff = min(int(p), n_clusters)
        top_clusters = np.argpartition(coarse_scores, -p_eff, axis=1)[:, -p_eff:]

        top1_hits = 0
        top10_hits = 0
        for i in range(n_samples):
            cand = cluster_idx[top_clusters[i]].reshape(-1)
            cand = cand[cand >= 0]
            cand_logits = weight[cand] @ hidden[i]
            k_eff = min(10, cand.shape[0])
            part = np.argpartition(cand_logits, -k_eff)[-k_eff:]
            order = part[np.argsort(-cand_logits[part])]
            approx_top10 = cand[order]
            if int(approx_top10[0]) == int(exact_top1[i]):
                top1_hits += 1
            top10_hits += int(np.isin(exact_top10[i], approx_top10).sum())

        r1 = 100.0 * top1_hits / n_samples
        r10 = 100.0 * top10_hits / (n_samples * 10)
        cand_pct = 100.0 * (p_eff * cluster_idx.shape[1]) / n_vocab
        print(
            f"  P={p_eff:2d} (~{cand_pct:4.2f}% vocab) | "
            f"top-1 recall: {r1:6.2f}% ({top1_hits}/{n_samples}) | "
            f"top-10 recall: {r10:6.2f}%"
        )


def _resolve_backend(device_arg: str) -> Tuple[str, str]:
    """Return (backend, resolved_device) where backend is 'numpy' or 'torch'."""
    if device_arg == "cpu":
        return "numpy", "cpu"
    try:
        import torch  # type: ignore

        if device_arg == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is False")
            return "torch", "cuda"
        if device_arg == "auto" and torch.cuda.is_available():
            return "torch", "cuda"
    except ImportError:
        if device_arg == "cuda":
            raise RuntimeError("--device cuda requested, but PyTorch is not installed")
    return "numpy", "cpu"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build FlashHead balanced spherical k-means sidecar GGUF from output.weight."
    )
    p.add_argument("--input", default=DEFAULT_INPUT, help="Source GGUF containing output.weight")
    p.add_argument("--output", default=DEFAULT_OUTPUT, help="Output FlashHead sidecar GGUF path")
    p.add_argument("--tensor-name", default="output.weight", help="Tensor name in source GGUF")
    p.add_argument("-C", "--n-clusters", type=int, default=1024, help="Number of clusters C")
    p.add_argument(
        "-M",
        "--cluster-size",
        type=int,
        default=243,
        help="Slots per cluster M (0 = auto ceil(n_vocab / C))",
    )
    p.add_argument("--iters", type=int, default=20, help="Spherical k-means iterations")
    p.add_argument("--batch-size", type=int, default=8192, help="Row batch size for matmul")
    p.add_argument(
        "--top-k-assign",
        type=int,
        default=32,
        help="Top-K candidate clusters per token during balanced assignment",
    )
    p.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
        help="Compute device (default: cpu via NumPy; optional cuda via PyTorch)",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--validate",
        action="store_true",
        help="Validate recall on synthetic hidden vectors against exact dense output.weight @ h",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip building and validate an existing --output sidecar against --input",
    )
    p.add_argument("--val-samples", type=int, default=256, help="Synthetic validation vectors")
    p.add_argument(
        "--probes",
        default="8,16,32",
        help="Comma-separated probe counts P for validation (default: 8,16,32)",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    probes = [int(x.strip()) for x in args.probes.split(",") if x.strip()]

    weight = load_output_weight(args.input, tensor_name=args.tensor_name)
    n_vocab, _ = weight.shape

    if args.validate_only:
        centroids_f16, cluster_idx = load_flashhead_gguf(args.output)
        validate_recall(
            weight,
            centroids_f16,
            cluster_idx,
            n_samples=args.val_samples,
            probes=probes,
            seed=args.seed + 1000,
        )
        return 0

    cluster_size = args.cluster_size if args.cluster_size > 0 else math.ceil(n_vocab / args.n_clusters)
    if args.n_clusters * cluster_size < n_vocab:
        raise ValueError(
            f"Capacity C*M ({args.n_clusters}*{cluster_size}={args.n_clusters * cluster_size}) "
            f"< n_vocab ({n_vocab})"
        )

    backend, resolved_device = _resolve_backend(args.device)
    print(
        f"[config] C={args.n_clusters}, M={cluster_size}, empty_slots={args.n_clusters * cluster_size - n_vocab}, "
        f"iters={args.iters}, backend={backend}({resolved_device})"
    )

    if backend == "torch":
        centroids_f16, cluster_idx = run_balanced_spherical_kmeans_torch(
            weight=weight,
            n_clusters=args.n_clusters,
            cluster_size=cluster_size,
            iters=args.iters,
            batch_size=args.batch_size,
            top_k_assign=args.top_k_assign,
            seed=args.seed,
            device_str=resolved_device,
        )
    else:
        centroids_f16, cluster_idx = run_balanced_spherical_kmeans_np(
            weight=weight,
            n_clusters=args.n_clusters,
            cluster_size=cluster_size,
            iters=args.iters,
            batch_size=args.batch_size,
            top_k_assign=args.top_k_assign,
            seed=args.seed,
        )

    write_flashhead_gguf(args.output, centroids_f16, cluster_idx, n_vocab=n_vocab)

    if args.validate:
        validate_recall(
            weight,
            centroids_f16,
            cluster_idx,
            n_samples=args.val_samples,
            probes=probes,
            seed=args.seed + 1000,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
