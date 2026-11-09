// gemv_q5_k_packed_gaudi2.c — GEMV, Q5_K weights, PACKED code plane (K54).
//
// STATUS (h147 item 0, 2026-11-10): **NOT REGISTERED, NOT BUILT, CLOSED.**
// This file is the measured prototype of the packed body and the source of
// h147's pre-card numbers. It fails the item's gates at 830d476b9:
//   - 8 `st_l_v`/`ld_l_v` (1024 B VLM) in the 8-step form, 10 / 1280 B in the
//     16-step form — a VLM spill is sim-invisible and computes garbage on the
//     card (h14/h37);
//   - 40 VRF (the shipped q5_K body is 24);
//   - 101 cycle-words per 8 steps against the shipped body's 37 per 4
//     (12.6 vs 9.25 per step) for 0.75 vs 1.125 B/elt: the 1-bit extraction
//     costs ~10 ops/step on a body that emits ~21.5, so the 1.50x byte win
//     cannot hide under it. K54 closes; the byte-per-code body stays.
// Do not add this target to kernels/CMakeLists.txt without a fresh item.
//
// Same arithmetic and result as gemv_q5_k_lanes: the shipped body streams one
// byte per 5-bit code (1.125 B/elt with the two fp16 scale/min planes), which
// the 2026-11-09 profiling pinned at 86 GB/s against the ~97 GB/s single-TPC
// load roof. This body streams two planes instead:
//
//   w_q : {K/2, N_pad} u8   nibble plane, q4_K's shape: byte (16b + j) of a row
//                           holds element 32b + j in the LOW nibble and
//                           element 32b + j + 16 in the HIGH one (low 4 bits of
//                           the 5-bit code)
//   w_h : {K/8, N_pad} u8   high-bit plane: byte (4b + m) of a row holds the
//                           fifth bit of elements 32b + 8m + t in bit t
//
//   code(row, k) = low4(w_q) + ((w_h >> (k%8)) & 1) * 16
//
// so the code plane is 0.625 B/elt against 1.0, and the whole weight stream
// 0.75 B/elt against 1.125 -> 1.50x fewer bytes (66.1 -> 44.0 MB on the 1B's
// q5_K tensors).
//
// Why the extraction costs what it does: the x2 MAC wants one byte per lane, so
// the 1-bit plane is stored byte-per-(row, k/8) and read with a 256-lane load
// (lane L = row row0+L's byte for this k-octet). Each element then costs one
// AND plus a shift to move its bit to position 4. The shift direction is a
// compile-time constant because the j loop is written out; for k%8 > 4 the
// mask comes AFTER the shift so v_i8_shr_b's arithmetic fill cannot leak into
// bit 4. The high byte is re-read by the eight k in its octet, so its HBM
// traffic is 1 bit/elt even though the load is 1 byte/lane (the eight reads
// hit the same 256 B window).
//
// The nibble+high combine is an ADD, not an OR: the operands are disjoint
// (low nibble <= 15, high contribution exactly 0 or 16), so no carry forms and
// the full 5-bit code lands in the byte the x2 MAC reads. The MAC, the affine
// post-MAC line and the operand/lane map are Q4_K's verbatim; only the weight
// decode differs.
//
// Index space: dim0 = NP/256 row blocks, dim1 = n columns. Stores are clipped
// to the output descriptor's dims[0] (K20).

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor x_s, tensor w_q, tensor w_h, tensor w_d, tensor w_m,
          tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);  // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);  // dim1 = 32-element sub-blocks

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
                const int m0 = b * 16;  // first packed nibble byte of the sub-block
                const int h0 = b * 4;   // first high-bit byte of the sub-block

                // per-row scale and min for this sub-block (Q4_K's exact form)
                const int5    sd0 = {row0, b, 0, 0, 0};
                const int5    sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);
                const float128 ml = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_m), SW_LINEAR);
                const float128 mh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_m), SW_LINEAR);

                // this column's activation scale and block sum, both broadcast
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));
                const float64 sx = v_f32_ld_g(gen_addr(xb, x_s));

                int256 ia = {0, 0, 0, 0};
                int5 xi_lo = {k0,      c, 0, 0, 0};
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};

                // The eight bit positions of a k-octet, each moving bit b to
                // bit 4 (the 16s place of the code). Mask-then-shift for b<4;
                // shift-then-mask for b>4 (arithmetic fill is harmless once
                // masked); b==4 needs no shift.
#define Q5P_HB_0(h) v_i8_shl_b(v_i8_and_b(h, 0x01), 4)
#define Q5P_HB_1(h) v_i8_shl_b(v_i8_and_b(h, 0x02), 3)
#define Q5P_HB_2(h) v_i8_shl_b(v_i8_and_b(h, 0x04), 2)
#define Q5P_HB_3(h) v_i8_shl_b(v_i8_and_b(h, 0x08), 1)
#define Q5P_HB_4(h) v_i8_and_b(h, 0x10)
#define Q5P_HB_5(h) v_i8_and_b(v_i8_shr_b(h, 1), 0x10)
#define Q5P_HB_6(h) v_i8_and_b(v_i8_shr_b(h, 2), 0x10)
#define Q5P_HB_7(h) v_i8_and_b(v_i8_shr_b(h, 3), 0x10)

                // One MAC step: elements (k0+8o+jj) and (k0+16+8o+jj) of this
                // sub-block, one packed byte. Both share bit position jj, and
                // their high-bit bytes are two octets apart (o, o+2).
#define Q5P_STEP(o, jj, HB, HV0, HV1)                                          \
    {                                                                          \
        const int5    j_wp = {(m0 + (o) * 8 + (jj)) * NP + row0, 0, 0, 0, 0};  \
        const char256 j_pk = v_i8_ld_tnsr_b(j_wp, w_q);                        \
        const char256 j_lo = v_i8_add_b(v_i8_and_b(j_pk, 0x0F), HB(HV0));      \
        const char256 j_hi = v_i8_add_b(v_i8_and_b(v_i8_shr_b(j_pk, 4), 0x0F), HB(HV1)); \
        const char256 j_xl = v_i8_ld_g(gen_addr(xi_lo, x_q));                  \
        const char256 j_xh = v_i8_ld_g(gen_addr(xi_hi, x_q));                  \
        xi_lo[0] += 1;                                                         \
        xi_hi[0] += 1;                                                         \
        ia = v_i8_mac_x2_b(j_xl, j_lo, j_xh, j_hi, ia);                        \
    }
                // Octet loop: o and o+2 hold the two elements of each pair, so
                // o runs over the two low octets only. Keeping the body at 8
                // steps (not 16) is the register-pressure half of the h139 /
                // shipped-q5_K lesson: the 16-step form spills 1280 B VLM.
                for (int o = 0; o < 2; ++o)
                {
                    const int5    o_h0 = {(h0 + o) * NP + row0, 0, 0, 0, 0};
                    const int5    o_h1 = {(h0 + 2 + o) * NP + row0, 0, 0, 0, 0};
                    const char256 hA = v_i8_ld_tnsr_b(o_h0, w_h);
                    const char256 hC = v_i8_ld_tnsr_b(o_h1, w_h);
                    Q5P_STEP(o, 0, Q5P_HB_0, hA, hC)  Q5P_STEP(o, 1, Q5P_HB_1, hA, hC)
                    Q5P_STEP(o, 2, Q5P_HB_2, hA, hC)  Q5P_STEP(o, 3, Q5P_HB_3, hA, hC)
                    Q5P_STEP(o, 4, Q5P_HB_4, hA, hC)  Q5P_STEP(o, 5, Q5P_HB_5, hA, hC)
                    Q5P_STEP(o, 6, Q5P_HB_6, hA, hC)  Q5P_STEP(o, 7, Q5P_HB_7, hA, hC)
                }
#undef Q5P_STEP
#undef Q5P_HB_0
#undef Q5P_HB_1
#undef Q5P_HB_2
#undef Q5P_HB_3
#undef Q5P_HB_4
#undef Q5P_HB_5
#undef Q5P_HB_6
#undef Q5P_HB_7

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // (int dot * scale - min * block sum) * activation scale, once
                // per sub-block; Q4_K's exact line.
                acc0 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v1, wl.v1), v_f32_mul_b(ml.v1, sx)), xs, acc0);
                acc1 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v2, wl.v2), v_f32_mul_b(ml.v2, sx)), xs, acc1);
                acc2 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v3, wh.v1), v_f32_mul_b(mh.v1, sx)), xs, acc2);
                acc3 = v_f32_mac_b(
                    v_f32_sub_b(v_f32_mul_b(bs.v4, wh.v2), v_f32_mul_b(mh.v2, sx)), xs, acc3);
            }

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
