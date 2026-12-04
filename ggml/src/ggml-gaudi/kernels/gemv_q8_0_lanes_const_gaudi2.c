// gemv_q8_0_lanes_const_gaudi2.c — h1264 item 0: the SHIPPED Q8_0 decode GEMV
// (gemv_q8_0_lanes_gaudi2.c) with the per-block activation-scale scalar load
// replaced by the constant 1.0. This is the model-free TIMING CONTROL for the
// x_d-scale-load route: the shipped body reads
//
//     const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));      // shipped :96
//
// and this body holds xs = 1.0f, so removing it isolates the load's cost (the
// stall h1230/h1227 measured on the FMA chain). It is NOT a shipped body and is
// never selected by default: the SPMU q8 fixture launches it only when
// GAUDI_Q8_CONST=1 asks for the const arm.
//
// The arithmetic is the shipped body's byte for byte except xs, which means the
// const output is the shipped output evaluated on a plane whose activation
// scales are all 1.0. The sim test (kernels/tests/gemv_q8_0_lanes_const_test.cpp)
// proves exactly that against a CPU reference computed at xs = 1, and it poisons
// x_d to show the body never reads it (no x_d `ld_g`, no x_d `ld_tnsr`).
//
// The x_d tensor is kept in the signature so the fixture's five-tensor
// descriptor is unchanged: the body simply never touches it.
//
// The shipped source is NEVER edited: it stays the same-binary A/B control.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int c = start[1]; c < end[1]; ++c)
        {
            float64 acc0 = 0.0f;  // rows row0 +   0 ..  63
            float64 acc1 = 0.0f;  // rows row0 +  64 .. 127
            float64 acc2 = 0.0f;  // rows row0 + 128 .. 191
            float64 acc3 = 0.0f;  // rows row0 + 192 .. 255

            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // h1264: the const twin -- the shipped body's per-block scalar
                // x_d load (gemv_q8_0_lanes_gaudi2.c:96) is replaced by 1.0, so
                // the launch models the body with the scale-load removed.
                const float64 xs = 1.0f;

                int256 ia = {0, 0, 0, 0};

                // K2 body: the shipped body's four j steps per group, verbatim.
#define Q8_0_J_STEP(jj)                                                       \
    {                                                                         \
        const int  j_ka = k0 + 2 * (jj);                                      \
        const int  j_kb = j_ka + 1;                                           \
        const int5 j_xa = {j_ka, c, 0, 0, 0};                                 \
        const int5 j_xc = {j_kb, c, 0, 0, 0};                                 \
        const int5 j_wa = {j_ka * NP + row0, 0, 0, 0, 0};                     \
        const int5 j_wc = {j_kb * NP + row0, 0, 0, 0, 0};                     \
        const char256 j_xv0 = v_i8_ld_g(gen_addr(j_xa, x_q));                 \
        const char256 j_wv0 = v_i8_ld_tnsr_b(j_wa, w_q);                      \
        const char256 j_xv1 = v_i8_ld_g(gen_addr(j_xc, x_q));                 \
        const char256 j_wv1 = v_i8_ld_tnsr_b(j_wc, w_q);                      \
        ia = v_i8_mac_x2_b(j_xv0, j_wv0, j_xv1, j_wv1, ia);                   \
    }
                for (int j = 0; j < 16; j += 4)
                {
                    Q8_0_J_STEP(j + 0)
                    Q8_0_J_STEP(j + 1)
                    Q8_0_J_STEP(j + 2)
                    Q8_0_J_STEP(j + 3)
                }
#undef Q8_0_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
            }

            // Tail predicate: the tensor unit clips the store to the
            // descriptor's dims[0] (K20), so plain full stores are safe.
            const int5 o0 = {row0, c, 0, 0, 0};
            const int5 o1 = {row0 + 64, c, 0, 0, 0};
            const int5 o2 = {row0 + 128, c, 0, 0, 0};
            const int5 o3 = {row0 + 192, c, 0, 0, 0};

            v_f32_st_tnsr(o0, output, acc0);
            v_f32_st_tnsr(o1, output, acc1);
            v_f32_st_tnsr(o2, output, acc2);
            v_f32_st_tnsr(o3, output, acc3);
        }
    }

}
