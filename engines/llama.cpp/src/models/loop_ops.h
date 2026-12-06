// Shared ggml op sequence of the Looped Qwen4 hyper-connection modules.
//
// Included by the engine graph builder and by the ops-only parity harness so
// both execute exactly the same nodes. The helpers only build the graph; naming
// and callbacks stay with the caller.

#pragma once

#include "ggml.h"

struct loop_we_tensors {
    ggml_tensor * norm_s;
    ggml_tensor * norm_a;
    ggml_tensor * a;
    ggml_tensor * b;
    ggml_tensor * gs;
    ggml_tensor * gm;
};

struct loop_we_ops {
    ggml_tensor * a3;
    ggml_tensor * s3;
    ggml_tensor * na;
    ggml_tensor * ns;
    ggml_tensor * s_hat;
    ggml_tensor * cat;
    ggml_tensor * delta;
    ggml_tensor * delta_s;
    ggml_tensor * gs;
    ggml_tensor * gm;
    ggml_tensor * sub;
    ggml_tensor * gs_mul;
    ggml_tensor * gm_mul;
    ggml_tensor * inner;
    ggml_tensor * out;
};

struct loop_mixer_tensors {
    ggml_tensor * norm;
    ggml_tensor * a;
    ggml_tensor * b;
    ggml_tensor * gamma;
    ggml_tensor * dkappa;
};

struct loop_mixer_ops {
    ggml_tensor * u;
    ggml_tensor * delta;
    ggml_tensor * delta_s;
    ggml_tensor * g;
    ggml_tensor * dk;
    ggml_tensor * out;
};

// per-stream RMS of x [d, hc, nt], broadcast back over d
static ggml_tensor * loop_ops_stream_rms(ggml_context * ctx0, ggml_tensor * x, float eps) {
    ggml_tensor * ms = ggml_mean(ctx0, ggml_sqr(ctx0, x));
    return ggml_sqrt(ctx0, ggml_scale_bias(ctx0, ms, 1.0f, eps));
}

// scale each HC stream of src to the per-stream RMS of ref
static ggml_tensor * loop_ops_rms_match(ggml_context * ctx0, ggml_tensor * src, ggml_tensor * ref, float eps) {
    return ggml_mul(ctx0, src, ggml_div(ctx0,
            loop_ops_stream_rms(ctx0, ref, eps), loop_ops_stream_rms(ctx0, src, eps)));
}

static loop_we_ops loop_ops_build_we(
        ggml_context * ctx0, ggml_tensor * anchor, ggml_tensor * prev,
        const loop_we_tensors & w, int64_t d, int64_t hc, int64_t nt, float eps) {
    loop_we_ops o = {};

    o.a3 = ggml_reshape_3d(ctx0, anchor, d, hc, nt);
    o.s3 = ggml_reshape_3d(ctx0, prev, d, hc, nt);

    o.na = ggml_rms_norm(ctx0, o.a3, eps);
    o.na = ggml_mul(ctx0, o.na, ggml_reshape_3d(ctx0, w.norm_a, d, hc, 1));
    o.ns = ggml_rms_norm(ctx0, o.s3, eps);
    o.ns = ggml_mul(ctx0, o.ns, ggml_reshape_3d(ctx0, w.norm_s, d, hc, 1));

    // s_hat = ns * rms(anchor), per stream
    o.s_hat = ggml_mul(ctx0, o.ns, loop_ops_stream_rms(ctx0, o.a3, eps));

    o.cat = ggml_concat(ctx0, ggml_reshape_2d(ctx0, o.ns, d * hc, nt),
                             ggml_reshape_2d(ctx0, o.na, d * hc, nt), 0); // [2*d*hc, nt]
    o.delta = ggml_mul_mat(ctx0, w.a, o.cat); // [r, nt]
    o.delta = ggml_mul_mat(ctx0, w.b, o.delta); // [hc*d, nt]
    o.delta = ggml_reshape_3d(ctx0, o.delta, d, hc, nt);

    // delta_s = rms_match(delta, anchor), per stream
    o.delta_s = loop_ops_rms_match(ctx0, o.delta, anchor, eps);

    o.gs = ggml_repeat(ctx0, w.gs, anchor);
    o.gm = ggml_repeat(ctx0, w.gm, anchor);

    // out = af + gs_tanh * (s_hat - af) + gm_tanh * delta_s
    o.sub = ggml_sub(ctx0, o.s_hat, anchor);
    o.gs_mul = ggml_mul(ctx0, o.gs, o.sub);
    o.gm_mul = ggml_mul(ctx0, o.gm, o.delta_s);
    o.inner = ggml_add(ctx0, o.gs_mul, o.gm_mul);
    o.out = ggml_add(ctx0, anchor, o.inner);
    return o;
}

static loop_mixer_ops loop_ops_build_mixer(
        ggml_context * ctx0, ggml_tensor * cur, ggml_tensor * m_prev,
        const loop_mixer_tensors & w, int64_t d, int64_t hc, int64_t nt, float eps) {
    loop_mixer_ops o = {};

    o.u = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, m_prev, d, hc, nt), eps);
    o.u = ggml_mul(ctx0, o.u, ggml_reshape_3d(ctx0, w.norm, d, hc, 1));
    o.u = ggml_reshape_2d(ctx0, o.u, d * hc, nt);

    o.delta = ggml_mul_mat(ctx0, w.a, o.u); // [r, nt]
    o.delta = ggml_mul_mat(ctx0, w.b, o.delta); // [hc*d, nt]
    o.delta = ggml_reshape_3d(ctx0, o.delta, d, hc, nt);
    o.delta_s = loop_ops_rms_match(ctx0, o.delta, cur, eps);

    o.g = ggml_repeat(ctx0, w.gamma, cur);
    o.dk = ggml_repeat(ctx0, w.dkappa, cur);

    // out = x * (1 + tanh(dkappa)) + tanh(gamma) * delta_s
    o.out = ggml_add(ctx0, ggml_mul(ctx0, cur, o.dk), ggml_mul(ctx0, o.g, o.delta_s));
    return o;
}
