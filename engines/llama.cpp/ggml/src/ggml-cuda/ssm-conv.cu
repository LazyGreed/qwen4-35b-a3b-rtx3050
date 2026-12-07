#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_t = src0_nb0 / sizeof(float);
    const int stride_c = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_c + j * stride_t];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_c + (i + d_conv - 1) * stride_t];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_t = src0_nb0 / sizeof(float);
    const int stride_c = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_c + col * stride_t];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] % sizeof(float) == 0 && src0->nb[1] % sizeof(float) == 0);
    GGML_ASSERT(src0->nb[0] == sizeof(float) || src0->nb[1] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}

template <bool apply_silu, size_t d_conv>
static __global__ void ssm_conv_replay_f32(
        const char * hist_ptr,
        const size_t hist_nb0, const size_t hist_nb1, const size_t hist_nb2,
        const char * __restrict__ win_ptr,
        const size_t win_nb1, const int64_t win_ne1,
        const char * __restrict__ x_ptr,
        const size_t x_nb0, const size_t x_nb1, const size_t x_nb2,
        const char * __restrict__ c_ptr,
        const size_t c_nb0, const size_t c_nb1,
        const float * __restrict__ bias_ptr,
        char * hist_dst_ptr,
        const size_t hist_dst_nb0, const size_t hist_dst_nb1, const size_t hist_dst_nb2,
        char * __restrict__ dst_ptr,
        const size_t dst_nb0, const size_t dst_nb1, const size_t dst_nb2,
        const int64_t channels, const int64_t n_seq_tokens, const int64_t n_dst) {
    ggml_cuda_pdl_lc();

    const int64_t ch  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    const int64_t seq = (int64_t) blockIdx.x;

    if (ch >= channels) {
        return;
    }

    constexpr int64_t n_conv = (int64_t) d_conv - 1;
    const int64_t tail_start = n_conv + n_seq_tokens - n_dst;

    const char *    hist_seq     = hist_ptr     + (size_t) seq * hist_nb2     + (size_t) ch * hist_nb0;
    const int32_t * win_seq      = (const int32_t *) (win_ptr + (size_t) (win_ne1 > 1 ? seq : 0) * win_nb1);
    const char *    x_seq        = x_ptr        + (size_t) seq * x_nb2        + (size_t) ch * x_nb0;
    const char *    c_ch         = c_ptr        + (size_t) ch  * c_nb1;
    char *          hist_dst_seq = hist_dst_ptr + (size_t) seq * hist_dst_nb2 + (size_t) ch * hist_dst_nb0;
    char *          dst_seq      = dst_ptr      + (size_t) seq * dst_nb2      + (size_t) ch * dst_nb0;

    float buf[d_conv];
    float w[d_conv];

    ggml_cuda_pdl_sync();

    // Load all n_conv history values into registers before writing hist_dst (safe when hist and hist_dst alias).
#pragma unroll
    for (int64_t j = 0; j < n_conv; ++j) {
        const int32_t row = win_seq[j];
        buf[j] = *(const float *) (hist_seq + (size_t) row * hist_nb1);
    }

#pragma unroll
    for (int64_t j = 0; j < (int64_t) d_conv; ++j) {
        w[j] = *(const float *) (c_ch + (size_t) j * c_nb0);
    }

    const float b = bias_ptr != nullptr ? bias_ptr[ch] : 0.0f;

#pragma unroll
    for (int64_t j = 0; j < n_conv; ++j) {
        if (j >= tail_start) {
            const int64_t k = j - tail_start;
            *(float *) (hist_dst_seq + (size_t) k * hist_dst_nb1) = buf[j];
        }
    }

    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        const float xt = *(const float *) (x_seq + (size_t) t * x_nb1);
        buf[n_conv] = xt;

        float sumf = 0.0f;
#pragma unroll
        for (int64_t j = 0; j < (int64_t) d_conv; ++j) {
            sumf += buf[j] * w[j];
        }
        sumf += b;

        *(float *) (dst_seq + (size_t) t * dst_nb1) = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;

        const int64_t col = n_conv + t;
        if (col >= tail_start) {
            const int64_t k = col - tail_start;
            *(float *) (hist_dst_seq + (size_t) k * hist_dst_nb1) = xt;
        }

#pragma unroll
        for (int64_t j = 0; j < n_conv; ++j) {
            buf[j] = buf[j + 1];
        }
    }
}

template <bool apply_silu>
static void ssm_conv_replay_f32_cuda(
        const char * hist, const size_t hist_nb0, const size_t hist_nb1, const size_t hist_nb2,
        const char * win,  const size_t win_nb1,  const int64_t win_ne1,
        const char * x,    const size_t x_nb0,    const size_t x_nb1,    const size_t x_nb2,
        const char * c,    const size_t c_nb0,    const size_t c_nb1,
        const float * bias,
        char * hist_dst, const size_t hist_dst_nb0, const size_t hist_dst_nb1, const size_t hist_dst_nb2,
        char * dst,      const size_t dst_nb0,      const size_t dst_nb1,      const size_t dst_nb2,
        const int64_t d_conv, const int64_t channels, const int64_t n_seq_tokens, const int64_t n_seqs,
        const int64_t n_dst, cudaStream_t stream) {
    const int  threads = 128;
    const dim3 blocks(n_seqs, (channels + threads - 1) / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);

    auto launch_kernel = [&](auto NC) {
        constexpr size_t kNC = decltype(NC)::value;
        ggml_cuda_kernel_launch(ssm_conv_replay_f32<apply_silu, kNC>, launch_params,
            hist, hist_nb0, hist_nb1, hist_nb2,
            win, win_nb1, win_ne1,
            x, x_nb0, x_nb1, x_nb2,
            c, c_nb0, c_nb1,
            bias,
            hist_dst, hist_dst_nb0, hist_dst_nb1, hist_dst_nb2,
            dst, dst_nb0, dst_nb1, dst_nb2,
            channels, n_seq_tokens, n_dst);
    };

    switch (d_conv) {
        case 2:  launch_kernel(std::integral_constant<size_t, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<size_t, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<size_t, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<size_t, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<size_t, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<size_t, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<size_t, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv_replay(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * hist,
        const ggml_tensor * win_cols,
        const ggml_tensor * x,
        const ggml_tensor * c,
        const ggml_tensor * bias_add_node,
        ggml_tensor * hist_dst,
        ggml_tensor * dst,
        bool apply_silu) {
    const int64_t d_conv       = c->ne[0];
    const int64_t n_conv       = win_cols->ne[0];
    const int64_t channels     = x->ne[0];
    const int64_t n_seq_tokens = x->ne[1];
    const int64_t n_seqs       = x->ne[2];
    const int64_t n_dst        = hist_dst->ne[1];

    GGML_ASSERT(n_conv == d_conv - 1);
    GGML_ASSERT(n_dst >= 1 && n_dst <= n_conv + n_seq_tokens);
    GGML_ASSERT(hist->ne[0] == channels && hist->ne[2] == n_seqs);
    GGML_ASSERT(hist_dst->ne[0] == channels && hist_dst->ne[2] == n_seqs);
    GGML_ASSERT(c->ne[1] == channels && c->ne[2] == 1);
    GGML_ASSERT(dst->ne[0] == channels && dst->ne[1] == n_seq_tokens && dst->ne[2] == n_seqs);
    GGML_ASSERT(win_cols->type == GGML_TYPE_I32 && win_cols->nb[0] == sizeof(int32_t));
    GGML_ASSERT(win_cols->ne[1] == 1 || win_cols->ne[1] == n_seqs);
    GGML_ASSERT(hist->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && c->type == GGML_TYPE_F32);
    GGML_ASSERT(hist_dst->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const ggml_tensor * bias = nullptr;
    if (bias_add_node != nullptr) {
        if (bias_add_node->op == GGML_OP_ADD) {
            bias = (bias_add_node->src[0]->op == GGML_OP_SSM_CONV) ? bias_add_node->src[1] : bias_add_node->src[0];
        } else {
            bias = bias_add_node;
        }
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == channels);
    }

    const char *  hist_d     = (const char *) hist->data;
    const char *  win_d      = (const char *) win_cols->data;
    const char *  x_d        = (const char *) x->data;
    const char *  c_d        = (const char *) c->data;
    const float * bias_d     = bias != nullptr ? (const float *) bias->data : nullptr;
    char *        hist_dst_d = (char *) hist_dst->data;
    char *        dst_d      = (char *) dst->data;
    cudaStream_t  stream     = ctx.stream();

    if (apply_silu) {
        ssm_conv_replay_f32_cuda<true>(
            hist_d, hist->nb[0], hist->nb[1], hist->nb[2],
            win_d, win_cols->nb[1], win_cols->ne[1],
            x_d, x->nb[0], x->nb[1], x->nb[2],
            c_d, c->nb[0], c->nb[1],
            bias_d,
            hist_dst_d, hist_dst->nb[0], hist_dst->nb[1], hist_dst->nb[2],
            dst_d, dst->nb[0], dst->nb[1], dst->nb[2],
            d_conv, channels, n_seq_tokens, n_seqs, n_dst, stream);
    } else {
        ssm_conv_replay_f32_cuda<false>(
            hist_d, hist->nb[0], hist->nb[1], hist->nb[2],
            win_d, win_cols->nb[1], win_cols->ne[1],
            x_d, x->nb[0], x->nb[1], x->nb[2],
            c_d, c->nb[0], c->nb[1],
            bias_d,
            hist_dst_d, hist_dst->nb[0], hist_dst->nb[1], hist_dst->nb[2],
            dst_d, dst->nb[0], dst->nb[1], dst->nb[2],
            d_conv, channels, n_seq_tokens, n_seqs, n_dst, stream);
    }
}
