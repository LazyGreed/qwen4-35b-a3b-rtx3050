#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

void ggml_cuda_op_ssm_conv_replay(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * hist,
    const ggml_tensor * win_cols,
    const ggml_tensor * x,
    const ggml_tensor * c,
    const ggml_tensor * bias_add_node,
    ggml_tensor * hist_dst,
    ggml_tensor * dst,
    bool apply_silu);
