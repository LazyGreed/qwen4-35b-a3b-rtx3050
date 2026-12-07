#include "flashhead.cuh"
#include "quantize.cuh"
#include "vecdotq.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

static constexpr int FLASHHEAD_MAX_CLUSTERS = 2048;

typedef float (*flashhead_vec_dot_q_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ flashhead_vec_dot_q_t flashhead_get_vec_dot_q(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K: return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K: return vec_dot_q6_K_q8_1;
        case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8_1;
        default:             return nullptr;
    }
}

static constexpr __host__ __device__ int flashhead_get_vdr(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K: return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K: return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0: return VDR_Q8_0_Q8_1_MMVQ;
        default:             return 1;
    }
}

// Stage 1: F16 x F32 centroid matvec [D, C] @ x[D, n_tok] + shared-memory top-P cluster selection.
// Grid: (n_tok, 1, 1), Block: (256, 1, 1) (8 warps per block).
static __global__ void flashhead_stage1_kernel(
        const half  * __restrict__ centroids,
        const float * __restrict__ x,
        int32_t     * __restrict__ top_clusters,
        const int                  D,
        const int                  C,
        const int                  n_probes,
        const int64_t              sc1,
        const int64_t              sx1) {
    constexpr int NWARPS = 8;
    constexpr int NTHREADS = NWARPS * WARP_SIZE;

    __shared__ float s_scores[FLASHHEAD_MAX_CLUSTERS];
    __shared__ float s_warp_val[NWARPS];
    __shared__ int   s_warp_idx[NWARPS];

    const int tok     = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    const float * x_row = x + (int64_t) tok * sx1;

    // 1a. Compute all C centroid dot products (1 warp per centroid)
    for (int c = warp_id; c < C; c += NWARPS) {
        const half * c_row = centroids + (int64_t) c * sc1;
        float sum = 0.0f;

        if ((D & 3) == 0) {
            const half2  * c2 = (const half2  *) c_row;
            const float4 * x4 = (const float4 *) x_row;
            const int n4 = D >> 2;
            for (int i = lane_id; i < n4; i += WARP_SIZE) {
                const float4 xv = x4[i];
                const float2 f0 = __half22float2(c2[2 * i + 0]);
                const float2 f1 = __half22float2(c2[2 * i + 1]);
                sum = fmaf(f0.x, xv.x, sum);
                sum = fmaf(f0.y, xv.y, sum);
                sum = fmaf(f1.x, xv.z, sum);
                sum = fmaf(f1.y, xv.w, sum);
            }
        } else {
            for (int d = lane_id; d < D; d += WARP_SIZE) {
                sum = fmaf(__half2float(c_row[d]), x_row[d], sum);
            }
        }

        sum = warp_reduce_sum<WARP_SIZE>(sum);
        if (lane_id == 0) {
            s_scores[c] = sum;
        }
    }
    __syncthreads();

    // 1b. Exact shared-memory top-P cluster selection
    for (int p = 0; p < n_probes; ++p) {
        float best_val = -INFINITY;
        int   best_idx = -1;

        for (int c = tid; c < C; c += NTHREADS) {
            const float v = s_scores[c];
            if (best_idx < 0 || v > best_val || (v == best_val && c < best_idx)) {
                best_val = v;
                best_idx = c;
            }
        }

#pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
            const float o_val = __shfl_xor_sync(0xffffffff, best_val, offset, WARP_SIZE);
            const int   o_idx = __shfl_xor_sync(0xffffffff, best_idx, offset, WARP_SIZE);
            if (o_idx >= 0 && (best_idx < 0 || o_val > best_val || (o_val == best_val && o_idx < best_idx))) {
                best_val = o_val;
                best_idx = o_idx;
            }
        }

        if (lane_id == 0) {
            s_warp_val[warp_id] = best_val;
            s_warp_idx[warp_id] = best_idx;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w_val = (lane_id < NWARPS) ? s_warp_val[lane_id] : -INFINITY;
            int   w_idx = (lane_id < NWARPS) ? s_warp_idx[lane_id] : -1;

#pragma unroll
            for (int offset = NWARPS / 2; offset > 0; offset >>= 1) {
                const float o_val = __shfl_xor_sync(0xffffffff, w_val, offset, WARP_SIZE);
                const int   o_idx = __shfl_xor_sync(0xffffffff, w_idx, offset, WARP_SIZE);
                if (o_idx >= 0 && (w_idx < 0 || o_val > w_val || (o_val == w_val && o_idx < w_idx))) {
                    w_val = o_val;
                    w_idx = o_idx;
                }
            }

            if (lane_id == 0) {
                top_clusters[(int64_t) tok * n_probes + p] = w_idx;
                if (w_idx >= 0) {
                    s_scores[w_idx] = -INFINITY;
                }
            }
        }
        __syncthreads();
    }
}

// Pre-fill dst[V, n_tok] with -INFINITY.
static __global__ void flashhead_fill_neginf_kernel(
        float * __restrict__ dst,
        const int            V,
        const int            n_tok,
        const int64_t        stride_dst) {
    const int64_t total = (int64_t) V * n_tok;
    const int64_t idx   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t tok = idx / V;
    const int64_t v   = idx - tok * V;
    dst[tok * stride_dst + v] = -INFINITY;
}

// Stage 2 (quantized DP4A): warp-per-row sparse candidate projection over P*M rows.
// Block: (WARP_SIZE, nwarps, 1), Grid: (ceil(P*M / nwarps), n_tok, 1).
template <ggml_type type>
static __global__ void flashhead_stage2_q_kernel(
        const void       * __restrict__ W_out,
        const block_q8_1 * __restrict__ x_q8_1,
        const int32_t    * __restrict__ top_clusters,
        const int32_t    * __restrict__ cluster_idx,
        float            * __restrict__ dst,
        const int                       D,
        const int                       V,
        const int                       M,
        const int                       n_probes,
        const int64_t                   stride_row_x,
        const int64_t                   stride_q8_1,
        const int64_t                   stride_dst) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int bs  = ggml_cuda_type_traits<type>::bs;
    constexpr int vdr = flashhead_get_vdr(type);
    static_assert(qi / vdr <= WARP_SIZE && (vdr * WARP_SIZE) % qi == 0, "unsupported flashhead quant geometry");
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    constexpr flashhead_vec_dot_q_t vec_dot_q = flashhead_get_vec_dot_q(type);

    const int nwarps   = blockDim.y;
    const int cand_idx = blockIdx.x * nwarps + threadIdx.y;
    const int tok      = blockIdx.y;
    if (cand_idx >= n_probes * M) {
        return;
    }

    const int p = cand_idx / M;
    const int m = cand_idx - p * M;
    const int c = top_clusters[(int64_t) tok * n_probes + p];
    if (c < 0) {
        return;
    }

    const int32_t tok_id = cluster_idx[(int64_t) c * M + m];
    if (tok_id < 0 || tok_id >= V) {
        return;
    }

    const int blocks_per_row = D / qk;
    const void * vx_row = (const char *) W_out + (int64_t) tok_id * stride_row_x * bs;
    const block_q8_1 * y = x_q8_1 + (int64_t) tok * stride_q8_1;

    float sum = 0.0f;
    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));
        sum += vec_dot_q(vx_row, &y[kby], kbx, kqs);
    }

    sum = warp_reduce_sum<WARP_SIZE>(sum);
    if (threadIdx.x == 0) {
        dst[(int64_t) tok * stride_dst + tok_id] = sum;
    }
}

// Stage 2 (unquantized F16/F32 fallback): warp-per-row sparse candidate projection.
template <typename T>
static __global__ void flashhead_stage2_fp_kernel(
        const T       * __restrict__ W_out,
        const float   * __restrict__ x,
        const int32_t * __restrict__ top_clusters,
        const int32_t * __restrict__ cluster_idx,
        float         * __restrict__ dst,
        const int                    D,
        const int                    V,
        const int                    M,
        const int                    n_probes,
        const int64_t                stride_row_w,
        const int64_t                sx1,
        const int64_t                stride_dst) {
    const int nwarps   = blockDim.y;
    const int cand_idx = blockIdx.x * nwarps + threadIdx.y;
    const int tok      = blockIdx.y;
    if (cand_idx >= n_probes * M) {
        return;
    }

    const int p = cand_idx / M;
    const int m = cand_idx - p * M;
    const int c = top_clusters[(int64_t) tok * n_probes + p];
    if (c < 0) {
        return;
    }

    const int32_t tok_id = cluster_idx[(int64_t) c * M + m];
    if (tok_id < 0 || tok_id >= V) {
        return;
    }

    const T     * w_row = W_out + (int64_t) tok_id * stride_row_w;
    const float * x_row = x     + (int64_t) tok    * sx1;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += WARP_SIZE) {
        float wv;
        if constexpr (std::is_same_v<T, half>) {
            wv = __half2float(w_row[d]);
        } else {
            wv = (float) w_row[d];
        }
        sum = fmaf(wv, x_row[d], sum);
    }

    sum = warp_reduce_sum<WARP_SIZE>(sum);
    if (threadIdx.x == 0) {
        dst[(int64_t) tok * stride_dst + tok_id] = sum;
    }
}

bool ggml_cuda_flashhead_supported(const ggml_tensor * op) {
    const ggml_tensor * W_out       = op->src[0];
    const ggml_tensor * x           = op->src[1];
    const ggml_tensor * centroids   = op->src[2];
    const ggml_tensor * cluster_idx = op->src[3];

    if (!W_out || !x || !centroids || !cluster_idx) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        centroids->type != GGML_TYPE_F16 || cluster_idx->type != GGML_TYPE_I32) {
        return false;
    }
    if (centroids->ne[1] <= 0 || centroids->ne[1] > FLASHHEAD_MAX_CLUSTERS) {
        return false;
    }
    if (!ggml_is_contiguous(centroids) || !ggml_is_contiguous(cluster_idx)) {
        return false;
    }
    if (x->nb[0] != sizeof(float) || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }

    switch (W_out->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return (W_out->ne[0] % ggml_blck_size(W_out->type)) == 0;
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
            return true;
        default:
            return false;
    }
}

void ggml_cuda_op_flashhead(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * W_out       = dst->src[0];
    const ggml_tensor * x           = dst->src[1];
    const ggml_tensor * centroids   = dst->src[2];
    const ggml_tensor * cluster_idx = dst->src[3];

    GGML_ASSERT(ggml_cuda_flashhead_supported(dst));

    const int64_t D     = W_out->ne[0];
    const int64_t V     = W_out->ne[1];
    const int64_t C     = centroids->ne[1];
    const int64_t M     = cluster_idx->ne[0];
    const int64_t n_tok = x->ne[1];
    const int32_t n_probes = std::min<int32_t>(ggml_get_op_params_i32(dst, 0), (int32_t) C);

    cudaStream_t stream = ctx.stream();

    const int64_t sc1        = centroids->nb[1] / sizeof(half);
    const int64_t sx1        = x->nb[1]         / sizeof(float);
    const int64_t stride_dst = dst->nb[1]       / sizeof(float);

    // Stage 1: centroid matvec + shared-memory top-P cluster selection
    ggml_cuda_pool_alloc<int32_t> top_clusters(ctx.pool(), (size_t) n_tok * n_probes);
    {
        const dim3 grid((uint32_t) n_tok, 1, 1);
        const dim3 block(8 * WARP_SIZE, 1, 1);
        flashhead_stage1_kernel<<<grid, block, 0, stream>>>(
                (const half *)  centroids->data,
                (const float *) x->data,
                top_clusters.get(),
                (int) D, (int) C, (int) n_probes,
                sc1, sx1);
    }

    // Pre-fill dst[V, n_tok] with -INFINITY
    {
        const int64_t total = V * n_tok;
        const int threads = 256;
        const int blocks  = (int) ((total + threads - 1) / threads);
        flashhead_fill_neginf_kernel<<<blocks, threads, 0, stream>>>(
                (float *) dst->data, (int) V, (int) n_tok, stride_dst);
    }

    // Stage 2: sparse candidate projection over P*M rows
    constexpr int nwarps = 4;
    const int n_cand = n_probes * (int) M;
    const dim3 grid_s2((uint32_t) ((n_cand + nwarps - 1) / nwarps), (uint32_t) n_tok, 1);
    const dim3 block_s2(WARP_SIZE, nwarps, 1);

    if (W_out->type == GGML_TYPE_F16) {
        const int64_t stride_row_w = W_out->nb[1] / sizeof(half);
        flashhead_stage2_fp_kernel<half><<<grid_s2, block_s2, 0, stream>>>(
                (const half *)  W_out->data,
                (const float *) x->data,
                top_clusters.get(),
                (const int32_t *) cluster_idx->data,
                (float *) dst->data,
                (int) D, (int) V, (int) M, (int) n_probes,
                stride_row_w, sx1, stride_dst);
        return;
    }

    if (W_out->type == GGML_TYPE_F32) {
        const int64_t stride_row_w = W_out->nb[1] / sizeof(float);
        flashhead_stage2_fp_kernel<float><<<grid_s2, block_s2, 0, stream>>>(
                (const float *) W_out->data,
                (const float *) x->data,
                top_clusters.get(),
                (const int32_t *) cluster_idx->data,
                (float *) dst->data,
                (int) D, (int) V, (int) M, (int) n_probes,
                stride_row_w, sx1, stride_dst);
        return;
    }

    // Quantize x to block_q8_1 for DP4A vec_dot
    const int64_t D_padded    = GGML_PAD(D, MATRIX_ROW_PADDING);
    const int64_t stride_q8_1 = D_padded / QK8_1;
    ggml_cuda_pool_alloc<char> x_q8_1(ctx.pool(), (size_t) n_tok * D_padded * sizeof(block_q8_1) / QK8_1);
    {
        const int64_t sx2 = x->nb[2] / sizeof(float);
        const int64_t sx3 = x->nb[3] / sizeof(float);
        quantize_row_q8_1_cuda(
                x->data, x->type, x_q8_1.get(),
                D, sx1, sx2, sx3,
                D_padded, x->ne[1], x->ne[2], x->ne[3], stream);
    }

    const int64_t stride_row_x = W_out->nb[1] / ggml_type_size(W_out->type);

    switch (W_out->type) {
        case GGML_TYPE_Q4_K:
            flashhead_stage2_q_kernel<GGML_TYPE_Q4_K><<<grid_s2, block_s2, 0, stream>>>(
                    W_out->data, (const block_q8_1 *) x_q8_1.get(),
                    top_clusters.get(), (const int32_t *) cluster_idx->data,
                    (float *) dst->data,
                    (int) D, (int) V, (int) M, (int) n_probes,
                    stride_row_x, stride_q8_1, stride_dst);
            break;
        case GGML_TYPE_Q5_K:
            flashhead_stage2_q_kernel<GGML_TYPE_Q5_K><<<grid_s2, block_s2, 0, stream>>>(
                    W_out->data, (const block_q8_1 *) x_q8_1.get(),
                    top_clusters.get(), (const int32_t *) cluster_idx->data,
                    (float *) dst->data,
                    (int) D, (int) V, (int) M, (int) n_probes,
                    stride_row_x, stride_q8_1, stride_dst);
            break;
        case GGML_TYPE_Q6_K:
            flashhead_stage2_q_kernel<GGML_TYPE_Q6_K><<<grid_s2, block_s2, 0, stream>>>(
                    W_out->data, (const block_q8_1 *) x_q8_1.get(),
                    top_clusters.get(), (const int32_t *) cluster_idx->data,
                    (float *) dst->data,
                    (int) D, (int) V, (int) M, (int) n_probes,
                    stride_row_x, stride_q8_1, stride_dst);
            break;
        case GGML_TYPE_Q8_0:
            flashhead_stage2_q_kernel<GGML_TYPE_Q8_0><<<grid_s2, block_s2, 0, stream>>>(
                    W_out->data, (const block_q8_1 *) x_q8_1.get(),
                    top_clusters.get(), (const int32_t *) cluster_idx->data,
                    (float *) dst->data,
                    (int) D, (int) V, (int) M, (int) n_probes,
                    stride_row_x, stride_q8_1, stride_dst);
            break;
        default:
            GGML_ABORT("unsupported FlashHead weight type: %s", ggml_type_name(W_out->type));
    }
}
