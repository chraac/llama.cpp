// ssm_conv_silu_state_f32_gaudi2.c — fused single-token causal depthwise conv
// (d_conv=4) + bit-exact CPU AVX2 SiLU + single-writer shifted state store.
//
// Window operand sx is the {4*ch} concatenated window (one concat_f32 on device,
// {4, ch} element (k,c) at 4*c+k). Weight is {4*ch} ({4,ch} at 4*c+k).
// dir_tab is 2560 bytes of f32 shuffle direction tables (gaudi-conv-silu-dirs.h):
// [0..5] r1,r2,cA,cB,snA,snB (same as ssm_conv_update_f32), [6..9] pk4A,pk4B,pk8A,pk8B.
//
// Outputs (two graph outputs of the absorbed nodes):
//   out       {ch}    f32  SILU node dst: SiLU(conv(window, weight)) via
//                         ggml_silu_exact_bits_f32 (CPU AVX2 bit-exact) stored as u32 bits.
//   state_dst {3*ch}  f32  state-store CPY dst: [h1,h2,x] per channel, written ONCE here
//                         (the graph's separate state CPY node is absorbed by the matcher).
// Math: 4-tap sum in butterfly order ((p0+p1)+(p2+p3)) (same rounding class as
// ssm_conv_update_f32); state shift is a pure permutation of V lanes.

#if defined(GAUDI_H1441_HOST_TWIN)
#    ifndef GAUDI_H1441_HOST_TWIN_CACHE_OPS
#        define GAUDI_H1441_HOST_TWIN_CACHE_OPS 1
#    endif
#else
#    include "sync_gaudi2.h"
#endif
#include "silu_exact.h"

void main(tensor sx, tensor weight, tensor dir_tab, tensor out, tensor state_dst,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);

    const uchar256 dir_r1  = (uchar256) v_i8_ld_tnsr_b((int5) {0,    0, 0, 0, 0}, dir_tab);
    const uchar256 dir_r2  = (uchar256) v_i8_ld_tnsr_b((int5) {256,  0, 0, 0, 0}, dir_tab);
    const uchar256 dir_cA  = (uchar256) v_i8_ld_tnsr_b((int5) {512,  0, 0, 0, 0}, dir_tab);
    const uchar256 dir_cB  = (uchar256) v_i8_ld_tnsr_b((int5) {768,  0, 0, 0, 0}, dir_tab);
    const uchar256 dir_snA = (uchar256) v_i8_ld_tnsr_b((int5) {1024, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_snB = (uchar256) v_i8_ld_tnsr_b((int5) {1280, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_p4A = (uchar256) v_i8_ld_tnsr_b((int5) {1536, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_p4B = (uchar256) v_i8_ld_tnsr_b((int5) {1792, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_p8A = (uchar256) v_i8_ld_tnsr_b((int5) {2048, 0, 0, 0, 0}, dir_tab);
    const uchar256 dir_p8B = (uchar256) v_i8_ld_tnsr_b((int5) {2304, 0, 0, 0, 0}, dir_tab);

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;
    const int ch     = get_dim_size(out, 0);

#define CONV_BLOCK(Q, OVAR)                                                                        \
    {                                                                                              \
        const int c = g_base + (Q) * 4;                                                            \
        const float64 V = v_f32_ld_tnsr_b((int5) {4 * c, 0, 0, 0, 0}, sx);                         \
        const float64 W = v_f32_ld_tnsr_b((int5) {4 * c, 0, 0, 0, 0}, weight);                     \
        const float64 P = v_f32_mul_b(V, W);                                                       \
        const float64 P1 = v_f32_add_b(P, v_f32_shuffle_b(P, dir_r1, 0, (float64) 0.0f));          \
        const float64 P2 = v_f32_add_b(P1, v_f32_shuffle_b(P1, dir_r2, 0, (float64) 0.0f));        \
        OVAR = v_f32_add_b(v_f32_shuffle_b(P2, dir_cA, 0, (float64) 0.0f),                         \
                           v_f32_shuffle_b(P2, dir_cB, 0, (float64) 0.0f));                        \
        const float64 N = v_f32_add_b(v_f32_shuffle_b(V, dir_snA, 0, (float64) 0.0f),              \
                                      v_f32_shuffle_b(V, dir_snB, 0, (float64) 0.0f));             \
        const int left_c = ch - c;                                                                 \
        if (left_c >= 4) {                                                                         \
            v_f32_st_tnsr_partial((int5) {3 * c, 0, 0, 0, 0}, state_dst, N, 11, 0);                \
        } else if (left_c > 0) {                                                                   \
            v_f32_st_tnsr_partial((int5) {3 * c, 0, 0, 0, 0}, state_dst, N, 3 * left_c - 1, 0);     \
        }                                                                                          \
    }

    for (int item = start[0]; item < end[0]; ++item)
    {
        const int item_c0 = item * 64;
        cache_invalidate(SW_D);

        #pragma unroll 1
        for (int g = 0; g < 4; ++g)
        {
            const int g_base = item_c0 + g * 16;
            float64 o0, o1, o2, o3;
            CONV_BLOCK(0, o0)
            CONV_BLOCK(1, o1)
            CONV_BLOCK(2, o2)
            CONV_BLOCK(3, o3)

            // pack lanes 0..3 of o0..o3 into lanes 0..15 of P
            const float64 m0 = v_f32_add_b(v_f32_shuffle_b(o0, dir_p4A, 0, (float64) 0.0f),
                                           v_f32_shuffle_b(o1, dir_p4B, 0, (float64) 0.0f));
            const float64 m1 = v_f32_add_b(v_f32_shuffle_b(o2, dir_p4A, 0, (float64) 0.0f),
                                           v_f32_shuffle_b(o3, dir_p4B, 0, (float64) 0.0f));
            const float64 Pv = v_f32_add_b(v_f32_shuffle_b(m0, dir_p8A, 0, (float64) 0.0f),
                                           v_f32_shuffle_b(m1, dir_p8B, 0, (float64) 0.0f));

            const uint64 y = ggml_silu_exact_bits_f32(Pv);
            const int left_g = ch - g_base;
            if (left_g >= 16) {
                v_u32_st_tnsr_partial((int5) {g_base, 0, 0, 0, 0}, out, y, 15, 0);
            } else if (left_g > 0) {
                v_u32_st_tnsr_partial((int5) {g_base, 0, 0, 0, 0}, out, y, left_g - 1, 0);
            }
        }

        cache_flush();
    }
}
