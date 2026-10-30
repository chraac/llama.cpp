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
//                        max(x,0) + log(1 + exp(-|x|)) so large |x| never
//                        overflows (ggml's CPU form is log1p(exp(x)) with an
//                        x > 20 passthrough; the two agree to float precision)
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
    return v_f32_add_b(v_f32_max_b(x, 0.0f), v_log_f32(v_f32_add_b(1.0f, ex)));
#endif
}

void main(tensor in, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    for (int i = start[0] * 64; i < end[0] * 64; i += 64)
    {
        const int5 c = {i, 0, 0, 0, 0};
        v_f32_st_tnsr(c, out, unary_op(v_f32_ld_tnsr_b(c, in)));
    }

    sync_publish(word);  // S11: announce this partition
}
