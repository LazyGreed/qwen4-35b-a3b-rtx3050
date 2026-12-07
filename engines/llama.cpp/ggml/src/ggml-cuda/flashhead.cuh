#pragma once

#include "common.cuh"

void ggml_cuda_op_flashhead(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_flashhead_supported(const ggml_tensor * op);
