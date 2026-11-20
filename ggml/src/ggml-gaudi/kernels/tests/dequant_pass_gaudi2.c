// dequant_pass_gaudi2.c — h570 probe: q4_K repacked plane -> f16 {N,K}.
//
// TEST PROBE. Not a ggml op, no production ELF, no entry_points/kernel_blobs.h
// entry. It is loaded by name (the loader strips `ggml_` and opens
// <base>_gaudi2.o from GGML_GAUDI_KERNEL_PATH) and driven by the
// `dequant_perf` rung of gaudi-bringup; the shape, byte count and timing print
// from there.
//
// WHAT THIS MEASURES. The rate at which a TPC kernel turns one layer's q4_K
// weight matrix into its f16 operand at 17408x5120, the ffn_down shape that
// feeds the 346.2 us MME GEMM (512x17408x5120, 263.6 TFLOPS, §11.114). The
// bytes are the decision: at the ~576 GB/s GEMV wall a 47.8 MiB in + 170 MiB
// out pass is ~396 us -- more than the GEMM -- so a <=150 us pass is the only
// way option (b) (the per-layer f16 ring) pays without overlap.
//
// THE INPUT IS THE REPACKED PLANE, NOT ggml-NATIVE q4_K, AND THAT IS THE POINT.
// The MME B operand is {N, K} with dim 0 (N) fastest (h556 goldens: p.w =
// mkView({n,k})), i.e. each K-column contiguous over the N rows. The backend's
// repacked q4_K plane is already in that orientation -- w_q {K/2, N_pad}
// byte (s*16+j)*NP + row, w_d/w_m {N_pad, K/32} holding d*sc6 / dmin*m6 per
// (row, 32-sub-block) (gemv_q4_k_lanes' contract). So a pass that reads the
// repacked plane and writes {N,K} N-fastest writes EXACTLY what the generator
// consumes, with no transpose fold. ggml-native q4_K is row-major (lanes = k,
// the opposite orientation); a pass over it would need a transpose, and its
// 6-bit inline scales are per-32-element-block (chunk-constant) -- the awkward
// direction. That is why the byte count here is the REPACKED size, 53.1 MiB
// in, not the native 47.8 MiB: the repacked plane stores sc*d and m*dmin as
// full f16 (32 B/256-elem block) where native packs them 6-bit (16 B). The
// output is the same 170 MiB either way.
//
// Byte budget (one real ffn_down layer, N=17408, K=5120):
//   in  w_q  (K/2)*N      = 44,564,480 B
//       w_d  N*(K/32)*2   =  5,570,560 B
//       w_m  N*(K/32)*2   =  5,570,560 B   -> 55,705,600 B = 53.13 MiB
//   out  N*K*2            = 178,257,920 B = 170.00 MiB
//   total                                        = 223.13 MiB
// At 576 GB/s that is 406 us; at 1100 GB/s 213 us; at 1522 GB/s 154 us.
//
// Per (row block of 256, sub-block b) the kernel loads d*sc6 and dmin*m6 for
// 256 rows (2 x 128-lane f16), then 16 packed bytes for those 256 rows
// (char256 each -> low nibble element 32b+j, high nibble element 32b+j+16) and
// stores f16 = dsc*q - dm. Output is {N,K} dim0 = N stride 1 so each 128-lane
// store is a 256 B contiguous run at k*NP + row.

#include "sync_gaudi2.h"

void main(tensor w_q, tensor w_d, tensor w_m, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (multiple of 256; == N here)
    const int B  = get_dim_size(w_d, 1);  // dim1 = 32-element sub-blocks (K/32)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 256;

        for (int b = start[1]; b < end[1]; ++b)
        {
            // per-row scale (d*sc6) and min (dmin*m6) for this sub-block, 256 rows
            const int5 sd0 = {row0,       b, 0, 0, 0};
            const int5 sd1 = {row0 + 128, b, 0, 0, 0};
            const float128 dsc_lo = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
            const float128 dsc_hi = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);
            const float128 dm_lo  = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_m), SW_LINEAR);
            const float128 dm_hi  = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_m), SW_LINEAR);

            for (int j = 0; j < 16; ++j)
            {
                const int5     j_wp     = {(b * 16 + j) * NP + row0, 0, 0, 0, 0};
                const char256  j_packed = v_i8_ld_tnsr_b(j_wp, w_q);
                const char256  j_wlo    = v_i8_and_b(j_packed, 0x0F);
                const char256  j_whi    = v_i8_and_b(v_i8_shr_b(j_packed, 4), 0x0F);

                // widen the 256 i8 codes to f32. NOTE: v_convert_i8_to_f32_all_b
                // bank-deinterleaves (lane L -> float64 bank L%4), which scrambles
                // rows 1..254 (only 0 and 255 land correctly). The i32 "all" form
                // + convert_int256_to_float256 follows the MAC accumulator's
                // natural row layout (the gemv's proven path), so v1,v2 = rows
                // 0..127 and v3,v4 = rows 128..255.
                const float256 flo = convert_int256_to_float256(v_convert_i8_to_i32_all_b(j_wlo), SW_LINEAR);
                const float256 fhi = convert_int256_to_float256(v_convert_i8_to_i32_all_b(j_whi), SW_LINEAR);

                float128 lo_a; lo_a.v1 = flo.v1; lo_a.v2 = flo.v2;
                float128 lo_b; lo_b.v1 = flo.v3; lo_b.v2 = flo.v4;
                float128 hi_a; hi_a.v1 = fhi.v1; hi_a.v2 = fhi.v2;
                float128 hi_b; hi_b.v1 = fhi.v3; hi_b.v2 = fhi.v4;

                // y = dsc*q - dm
                const float128 ola = v_f32_sub_x2_b(v_f32_mul_x2_b(lo_a, dsc_lo.v1, dsc_lo.v2), dm_lo.v1, dm_lo.v2);
                const float128 olb = v_f32_sub_x2_b(v_f32_mul_x2_b(lo_b, dsc_hi.v1, dsc_hi.v2), dm_hi.v1, dm_hi.v2);
                const float128 oha = v_f32_sub_x2_b(v_f32_mul_x2_b(hi_a, dsc_lo.v1, dsc_lo.v2), dm_lo.v1, dm_lo.v2);
                const float128 ohb = v_f32_sub_x2_b(v_f32_mul_x2_b(hi_b, dsc_hi.v1, dsc_hi.v2), dm_hi.v1, dm_hi.v2);

                const int k_lo = b * 32 + j;       // low-nibble element of this sub-block
                const int k_hi = b * 32 + j + 16;  // high-nibble element

                v_f16_st_tnsr((int5) {row0,       k_lo, 0, 0, 0}, output, convert_float128_to_half128(ola, SW_LINEAR));
                v_f16_st_tnsr((int5) {row0 + 128, k_lo, 0, 0, 0}, output, convert_float128_to_half128(olb, SW_LINEAR));
                v_f16_st_tnsr((int5) {row0,       k_hi, 0, 0, 0}, output, convert_float128_to_half128(oha, SW_LINEAR));
                v_f16_st_tnsr((int5) {row0 + 128, k_hi, 0, 0, 0}, output, convert_float128_to_half128(ohb, SW_LINEAR));
            }
        }
    }
}
