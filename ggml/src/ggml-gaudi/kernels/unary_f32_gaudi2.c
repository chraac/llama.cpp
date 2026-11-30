// unary_f32_gaudi2.c — elementwise f32 unary op, one op per build
// (qwen3.5 hybrid decode; catalogue D7's follow-up).
//
//   in  : {N} f32 (flattened)
//   out : {N} f32
//
// Index space: dim0 = ceil(N / 64) instances, one float64 (64-lane) vector
// each — add_f32's geometry. The op is selected at compile time instead of by
// a mode word: a TPC branch would have to reduce a vector predicate to a
// scalar, and the three variants are two or three instructions each anyway.
//
//   -DUNARY_SILU     y = x * sigmoid(x)
//   -DUNARY_SIGMOID  y = sigmoid(x)
//   -DUNARY_SOFTPLUS y = log(1 + exp(x)), written as
//                        max(x,0) + log1p(exp(-|x|)) so large |x| never
//                        overflows (ggml's CPU form is log1p(exp(x)) with an
//                        x > 20 passthrough). log(1 + eps) alone drops the
//                        whole term once eps = exp(-|x|) < 2^-24 (it returns 0
//                        where the CPU's log1pf(eps) returns ~eps); below
//                        eps = 2^-10 the body uses the two-term series
//                        eps - eps^2/2, and keeps log(1 + eps) above it (see
//                        the body).
//
// Why it exists: llama.cpp's delta-net tower runs SIGMOID (the beta gate),
// SOFTPLUS (the dt gate) and SILU (the conv output) per SSM layer, and each
// unclaimed one costs a one-op host split between two device segments
// (measured on qwen35-27B: SOFTPLUS alone 94 us x 48 layers per token).

#include "sync_gaudi2.h"

#if !defined(UNARY_SILU) && !defined(UNARY_SIGMOID) && !defined(UNARY_SOFTPLUS)
#error "define exactly one of UNARY_SILU / UNARY_SIGMOID / UNARY_SOFTPLUS"
#endif

static float64 unary_op(float64 x)
{
#if defined(UNARY_SILU)
    return v_f32_mul_b(x, v_sigmoid_f32(x));
#elif defined(UNARY_SIGMOID)
    return v_sigmoid_f32(x);
#else
    const float64 ax = v_f32_abs_b(x);
    const float64 ex = v_exp_f32(v_f32_mul_b(ax, -1.0f));
    const float64 lg = v_log_f32(v_f32_add_b(1.0f, ex));
    // log1p(eps) via the two-term series eps - eps^2/2 below eps = 2^-10: the
    // truncation error is eps^3/3 (<= 3.1e-10 at the crossover, relative
    // <= 3.2e-7 there and ~eps^2/3 far smaller for the tiny eps the CPU keeps),
    // where log(1 + eps) would round 1 + eps to 1 and return 0. Above 2^-10 the
    // select keeps log(1 + eps) - byte-identical to the previous body - and
    // 1 + eps >= 1.000977 there, so that branch's own rounding is <= ~6e-5
    // relative. This is one per-lane SEL, not a scalar branch: no extra pass.
    const float64 se = v_f32_sub_b(ex, v_f32_mul_b(ex, v_f32_mul_b(ex, 0.5f)));
    const float64 lp = v_f32_sel_less_f32_b(ex, 0.0009765625f, se, lg);
    return v_f32_add_b(v_f32_max_b(x, 0.0f), lp);
#endif
}

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5 c = {i, 0, 0, 0, 0};
        v_f32_st_tnsr(c, out, unary_op(v_f32_ld_tnsr_b(c, in)));
    }

}
