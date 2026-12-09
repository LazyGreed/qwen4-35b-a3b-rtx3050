#include "moe_cpu_avx.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace qwen4 {
namespace {

struct alignas(32) BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

static inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static void quantize_q8k(const float* __restrict__ x, BlockQ8K* __restrict__ out, int n) {
    const int nb = n >> 8;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 8);
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 v128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, _MM_SHUFFLE(2, 3, 0, 1)));
        v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, _MM_SHUFFLE(1, 0, 3, 2)));
        const float amax = _mm_cvtss_f32(v128);
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            std::memset(out[b].qs, 0, 256);
            std::memset(out[b].bsums, 0, 32);
            continue;
        }
        const float iscale = -127.0f / amax;
        out[b].d = -amax / 127.0f;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int g = 0; g < 16; ++g) {
            __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(xb + (g << 4)), vis);
            __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(xb + (g << 4) + 8), vis);
            __m256i i0 = _mm256_cvtps_epi32(v0);
            __m256i i1 = _mm256_cvtps_epi32(v1);
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i p8 = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + (g << 4)), p8);
            // Fast 16x int8 sum using SAD against 0 after adding 128:
            // sum(q_i) = sum((uint8)(q_i + 128)) - 16 * 128
            const __m128i bias = _mm_set1_epi8(static_cast<char>(0x80));
            __m128i u8 = _mm_xor_si128(p8, bias);
            __m128i sad = _mm_sad_epu8(u8, _mm_setzero_si128());
            int sum = _mm_extract_epi16(sad, 0) + _mm_extract_epi16(sad, 4) - 2048;
            out[b].bsums[g] = static_cast<int16_t>(sum);
        }
    }
}

static inline float vec_dot_q4k_q8k(const uint8_t* __restrict__ w_row,
                                    const BlockQ8K* __restrict__ y,
                                    int nb) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + size_t(b) * 144;
        const float d = fp16_to_f32(*reinterpret_cast<const uint16_t*>(blk)) * y[b].d;
        const float dmin = fp16_to_f32(*reinterpret_cast<const uint16_t*>(blk + 2)) * y[b].d;
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;

        int sum_min = 0;
        int sum_dot = 0;
        for (int j = 0; j < 4; ++j) {
            const int g0 = 2 * j;
            const int g1 = 2 * j + 1;
            int s0, m0, s1, m1;
            if (g0 < 4) {
                s0 = sc[g0] & 63; m0 = sc[g0 + 4] & 63;
                s1 = sc[g1] & 63; m1 = sc[g1 + 4] & 63;
            } else {
                s0 = (sc[g0 + 4] & 15) | ((sc[g0 - 4] >> 6) << 4);
                m0 = (sc[g0 + 4] >> 4)  | ((sc[g0] >> 6) << 4);
                s1 = (sc[g1 + 4] & 15) | ((sc[g1 - 4] >> 6) << 4);
                m1 = (sc[g1 + 4] >> 4)  | ((sc[g1] >> 6) << 4);
            }
            sum_min += m0 * (y[b].bsums[2 * g0] + y[b].bsums[2 * g0 + 1])
                     + m1 * (y[b].bsums[2 * g1] + y[b].bsums[2 * g1 + 1]);

            __m256i qbytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + j * 32));
            __m256i q_lo = _mm256_and_si256(qbytes, m4);
            __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), m4);
            __m256i y_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs + j * 64));
            __m256i y_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[b].qs + j * 64 + 32));

            __m256i p_lo = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_lo, y_lo);
            __m256i p_hi = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_hi, y_hi);

            __m128i lo128 = _mm_add_epi32(_mm256_castsi256_si128(p_lo), _mm256_extracti128_si256(p_lo, 1));
            lo128 = _mm_hadd_epi32(lo128, lo128);
            lo128 = _mm_hadd_epi32(lo128, lo128);
            __m128i hi128 = _mm_add_epi32(_mm256_castsi256_si128(p_hi), _mm256_extracti128_si256(p_hi, 1));
            hi128 = _mm_hadd_epi32(hi128, hi128);
            hi128 = _mm_hadd_epi32(hi128, hi128);

            sum_dot += s0 * _mm_cvtsi128_si32(lo128) + s1 * _mm_cvtsi128_si32(hi128);
        }
        sumf += d * float(sum_dot) - dmin * float(sum_min);
    }
    return sumf;
}

} // namespace

void cpu_moe_q4k_forward(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate) {
    if (!accumulate) {
        std::memset(out_host, 0, size_t(M) * width * sizeof(float));
    }

    // Group active CPU slots by unique expert_id so each expert's weights are read once per batch.
    struct UniqueExp {
        int id;
        const uint8_t* ptr;
        int n_tok;
        int tok_idx[8];
        float tok_w[8];
    };
    UniqueExp uniq[64];
    int n_uniq = 0;

    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < k_used; ++s) {
            const int slot = m * k_used + s;
            const uint8_t* ptr = expert_ptrs[slot];
            const float w = exp_w[slot];
            if (!ptr || w == 0.0f) continue;
            const int eid = exp_ids[slot];
            int found = -1;
            for (int u = 0; u < n_uniq; ++u) {
                if (uniq[u].id == eid) { found = u; break; }
            }
            if (found < 0) {
                if (n_uniq >= 64) continue;
                found = n_uniq++;
                uniq[found].id = eid;
                uniq[found].ptr = ptr;
                uniq[found].n_tok = 0;
            }
            if (uniq[found].n_tok < 8) {
                const int idx = uniq[found].n_tok++;
                uniq[found].tok_idx[idx] = m;
                uniq[found].tok_w[idx] = w;
            }
        }
    }
    if (n_uniq == 0) return;

    const int nb_w = width >> 8;
    const int nb_ff = ff_dim >> 8;
    const size_t gate_row_bytes = size_t(nb_w) * 144;
    const size_t down_row_bytes = size_t(nb_ff) * 144;
    const size_t gate_bytes = size_t(ff_dim) * gate_row_bytes;

    // Pre-allocated scratch buffers on caller thread; pass raw pointers into OpenMP!
    struct Scratch {
        std::vector<BlockQ8K> qx;
        std::vector<float> mid_f;
        std::vector<BlockQ8K> qmid;
        std::vector<float> thread_out;
    };
    static thread_local Scratch sc;

    if (sc.qx.size() < size_t(M) * nb_w) sc.qx.resize(size_t(M) * nb_w);
    for (int m = 0; m < M; ++m) {
        quantize_q8k(x_host + size_t(m) * width, sc.qx.data() + size_t(m) * nb_w, width);
    }

    const size_t mid_need = size_t(n_uniq) * M * ff_dim;
    const size_t qmid_need = size_t(n_uniq) * M * nb_ff;
    if (sc.mid_f.size() < mid_need) sc.mid_f.resize(mid_need);
    if (sc.qmid.size() < qmid_need) sc.qmid.resize(qmid_need);

    const int total_gu = n_uniq * ff_dim;
    const int total_dn = n_uniq * width;

    const int n_threads = std::min(16, omp_get_max_threads());
    if (n_uniq > 1) {
        const size_t tout_need = size_t(n_threads) * M * width;
        if (sc.thread_out.size() < tout_need) sc.thread_out.resize(tout_need);
        std::memset(sc.thread_out.data(), 0, tout_need * sizeof(float));
    }
    const BlockQ8K* __restrict__ qx_ptr = sc.qx.data();
    float* __restrict__ mid_ptr = sc.mid_f.data();
    BlockQ8K* __restrict__ qmid_ptr = sc.qmid.data();
    float* __restrict__ tout_ptr = sc.thread_out.data();

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();

        // Phase 1: gate + up + swiglu
        #pragma omp for schedule(guided, 16)
        for (int idx = 0; idx < total_gu; ++idx) {
            const int u = idx / ff_dim;
            const int r = idx - u * ff_dim;
            const uint8_t* w_gate_row = uniq[u].ptr + size_t(r) * gate_row_bytes;
            const uint8_t* w_up_row   = uniq[u].ptr + gate_bytes + size_t(r) * gate_row_bytes;
            for (int ti = 0; ti < uniq[u].n_tok; ++ti) {
                const int m = uniq[u].tok_idx[ti];
                const BlockQ8K* xm = qx_ptr + size_t(m) * nb_w;
                const float g = vec_dot_q4k_q8k(w_gate_row, xm, nb_w);
                const float up = vec_dot_q4k_q8k(w_up_row, xm, nb_w);
                mid_ptr[(size_t(u) * M + ti) * ff_dim + r] = (g / (1.0f + std::exp(-g))) * up;
            }
        }

        // Phase 2: quantize mid_f -> qmid (parallel over u * tok)
        #pragma omp for schedule(static)
        for (int ut = 0; ut < n_uniq * 8; ++ut) {
            const int u = ut >> 3;
            const int ti = ut & 7;
            if (ti < uniq[u].n_tok) {
                quantize_q8k(
                    mid_ptr + (size_t(u) * M + ti) * ff_dim,
                    qmid_ptr + (size_t(u) * M + ti) * nb_ff,
                    ff_dim);
            }
        }

        // Phase 3: down projection
        float* dst_buf = (n_uniq == 1) ? out_host : (tout_ptr + size_t(tid) * M * width);
        #pragma omp for schedule(guided, 16)
        for (int idx = 0; idx < total_dn; ++idx) {
            const int u = idx / width;
            const int r = idx - u * width;
            const uint8_t* w_down_row = uniq[u].ptr + 2 * gate_bytes + size_t(r) * down_row_bytes;
            for (int ti = 0; ti < uniq[u].n_tok; ++ti) {
                const int m = uniq[u].tok_idx[ti];
                const float d = vec_dot_q4k_q8k(w_down_row, qmid_ptr + (size_t(u) * M + ti) * nb_ff, nb_ff);
                dst_buf[size_t(m) * width + r] += d * uniq[u].tok_w[ti];
            }
        }
    }

    if (n_uniq > 1) {
        for (int t = 0; t < n_threads; ++t) {
            const float* src = tout_ptr + size_t(t) * M * width;
            for (int i = 0; i < M * width; ++i) {
                out_host[i] += src[i];
            }
        }
    }
}

} // namespace qwen4
