// gemv_q4_0_bias_splp_reord_gaudi2.c — h1047: a DELIBERATELY-WRONG but
// WELL-SHAPED twin of the shipped bias + log1p-softplus + scale GEMV body
// (gemv_q4_0_bias_splp_gaudi2.c), for the exact rung's garbage-body arm.
//
// WHY THIS FILE EXISTS. h1025 and h1037 planted `want`-side, `got`-side and
// on-disk faults. All three are PLANTS: each perturbs a value the harness
// controls. The failure mode none of them reaches is the real one — a kernel
// that computes garbage and writes a WELL-SHAPED dump. This body is the shipped
// body with exactly ONE arithmetic difference: the per-block float accumulation
// runs in REVERSE block order (b = B-1 .. 0) instead of forward (b = 0 .. B-1).
//
// The ONE defect, precisely:
//   shipped:  acc_lo += (bs_lo*wl)*xs ; acc_hi += (bs_hi*wh)*xs
//   this:     acc_lo += (bs_lo*wh)*xs ; acc_hi += (bs_hi*wl)*xs   (rows paired with the WRONG scale)
//
// Same operand signature, same descriptor (the launcher's index space and
// tensors are unchanged), same output store, same per-block addressing (block
// b's weight byte m0 = b*16, activation k0 = b*32, scale element {row0,b} are
// all still computed from b, just visited in reverse). The int MAC `ia` is
// exact and per-block, so it is order-independent. The ONLY thing the reverse
// changes is the ROUNDING of the f32 sum acc = sum_b (bs_b * w_l * x_s): f32
// addition is not associative, so a reversed re-sum differs from the shipped
// order by the accumulated rounding — a real numerical defect, not a plant.
//
// This is the re-summing h1032 showed the exact gate is sensitive to. The gate
// (GaudiExactDevice.BiasSoftplusScale) must REJECT it: the device words leave
// the CPU reference by more than the 8-ulp bar. The shipped body still passes.
//
// Budget: this is the shipped body with only the loop direction changed, so it
// measures the shipped body's registers — 29 VRF / 0 VLM / 0 SLM (the h992
// header's own numbers), well under the 40 / 0 / 0 gate. No accumulator, load or
// store is added.
//
// Selection: card-only probe, loaded by name. The exact rung arms it with
//   GGML_GAUDI_GEMV_SP=1 GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord
// (the h1047 knob at gaudi-ops.cpp's MUL-stage fused launch). Empty/unset keeps
// the shipped log1p body.
//
// Probe body: lives under kernels/tests/ (per-kernel k_src_dir), its own ELF.

#include "sync_gaudi2.h"

// log1p(t) for t = exp(-|x|): six-term series below 0.1, log(1 + t) above.
// Verbatim from the shipped h992 body — NOT part of the defect.
static float64 log1p_f32(float64 t)
{
    const float64 c = v_f32_add_b(0.2f, v_f32_mul_b(t, -1.0f / 6.0f));
    const float64 c2 = v_f32_add_b(-0.25f, v_f32_mul_b(t, c));
    const float64 c3 = v_f32_add_b(1.0f / 3.0f, v_f32_mul_b(t, c2));
    const float64 c4 = v_f32_add_b(-0.5f, v_f32_mul_b(t, c3));
    const float64 p = v_f32_add_b(t, v_f32_mul_b(v_f32_mul_b(t, t), c4));
    const float64 lg = v_log_f32(v_f32_add_b(1.0f, t));
    return v_f32_sel_leq_f32_b(t, 0.1f, p, lg);
}

static float64 softplus_f32(float64 x)
{
    const float64 t = v_exp_f32(v_f32_mul_b(v_f32_abs_b(x), -1.0f));
    return v_f32_add_b(v_f32_max_b(x, 0.0f), log1p_f32(t));
}

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor bias, tensor scale, tensor output,
          tensor mailbox, tensor dep_idx, tensor word)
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
            // The accumulators as register pairs: rows 0..63 / 64..127 and
            // 128..191 / 192..255 (the shipped zp body's form).
            float128 acc_lo; acc_lo.v1 = 0.0f; acc_lo.v2 = 0.0f;
            float128 acc_hi; acc_hi.v1 = 0.0f; acc_hi.v2 = 0.0f;

            // ===== h1047 THE ONE DEFECT: rows paired with the OTHER block's scale =====
            // (first attempt reversed the b loop; that cost 48 B SLM and failed
            //  the build's spill gate, which is itself the gate working. This form
            //  changes no loop and no register, only which wl/wh value each mac uses.)
            // Every address below still derives from b, so the plane reads and the
            // store are unchanged; only the wl/wh pairing in the epilogue differs.
            for (int b = 0; b < B; ++b)
            {
                const int k0 = b * 32;
                const int m0 = b * 16;  // first packed byte of this 32-element block

                // per-row weight scale for this block (two 128-lane f16 loads)
                const int5 sd0 = {row0, b, 0, 0, 0};
                const int5 sd1 = {row0 + 128, b, 0, 0, 0};
                const float128 wl = convert_half128_to_float128(v_f16_ld_tnsr_b(sd0, w_d), SW_LINEAR);
                const float128 wh = convert_half128_to_float128(v_f16_ld_tnsr_b(sd1, w_d), SW_LINEAR);

                // fold this column's activation block scale in once
                const int5    xb = {b, c, 0, 0, 0};
                const float64 xs = v_f32_ld_g(gen_addr(xb, x_d));

                int256 ia = {0, 0, 0, 0};
                int5 xi_lo = {k0,      c, 0, 0, 0};
                int5 xi_hi = {k0 + 16, c, 0, 0, 0};

                // K2 sixteen-step unroll, unchanged from the shipped zp body.
#define Q4_0_J_STEP(jj)                                                       \
    {                                                                         \
        /* flat 1-D byte address: m*NP + row0, one byte per row */            \
        const int5   j_wp = {(m0 + (jj)) * NP + row0, 0, 0, 0, 0};            \
        const char256 j_packed = v_i8_ld_tnsr_b(j_wp, w_q); /* 256 rows at byte m0+jj */ \
        /* convert.u4 splits the packed byte into all-low and all-high       \
           nibbles (.v1 / .v2) — the two weight planes, layout-preserving. */ \
        const uchar512 j_u4 = v_convert_u4_to_u8_all_b((uchar256) j_packed, 0, (uchar512) {0}, 1, 0); \
        const char256 j_wlo = (char256) j_u4.v1;  /* element k0+jj     */     \
        const char256 j_whi = (char256) j_u4.v2;  /* element k0+jj+16  */     \
        const char256 j_xl  = v_i8_ld_g(gen_addr(xi_lo, x_q)); /* q_x[k0+jj] */ \
        const char256 j_xh  = v_i8_ld_g(gen_addr(xi_hi, x_q)); /* q_x[k0+jj+16] */ \
        /* K21: walk the activation index instead of rebuilding it per j */   \
        xi_lo[0] += 1;                                                        \
        xi_hi[0] += 1;                                                        \
        ia = v_i8_mac_x2_zp_b(j_xl, j_wlo, j_xh, j_whi, -8, ia);              \
    }
                Q4_0_J_STEP(0)  Q4_0_J_STEP(1)  Q4_0_J_STEP(2)  Q4_0_J_STEP(3)
                Q4_0_J_STEP(4)  Q4_0_J_STEP(5)  Q4_0_J_STEP(6)  Q4_0_J_STEP(7)
                Q4_0_J_STEP(8)  Q4_0_J_STEP(9)  Q4_0_J_STEP(10) Q4_0_J_STEP(11)
                Q4_0_J_STEP(12) Q4_0_J_STEP(13) Q4_0_J_STEP(14) Q4_0_J_STEP(15)
#undef Q4_0_J_STEP

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);

                // row scale x activation scale, once per 32-element block.
                // IDENTICAL term to the shipped body; only its position in the
                // accumulation order (the reversed b) differs.
                float128 bs_lo; bs_lo.v1 = bs.v1; bs_lo.v2 = bs.v2;
                float128 bs_hi; bs_hi.v1 = bs.v3; bs_hi.v2 = bs.v4;
                acc_lo = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_lo, wh.v1, wh.v2), xs, xs, acc_lo);  // DEFECT: low rows x HIGH scale
                acc_hi = v_f32_mac_x2_b(v_f32_mul_x2_b(bs_hi, wl.v1, wl.v2), xs, xs, acc_hi);  // DEFECT: high rows x LOW scale
            }

            // ---- bias + log1p-softplus + scale epilogue (h992, verbatim) ----
            // y[row] = softplus_log1p(fl(acc[row]) + b[row]) * s[row].
            //
            // One group per iteration keeps a single softplus chain live; the
            // unrolled form spills to VLM (see the shipped body's header).
#pragma unroll 1
            for (int g = 0; g < 4; ++g)
            {
                const float64 a = (g == 0) ? acc_lo.v1 : (g == 1) ? acc_lo.v2
                                : (g == 2) ? acc_hi.v1 : acc_hi.v2;
                const int5 ob = {row0 + 64 * g, c, 0, 0, 0};
                const int5 bb = {row0 + 64 * g, 0, 0, 0, 0};
                // K20: the tensor unit clips stores to the output descriptor's
                // dims[0] (the real N), so full 64-lane stores are safe.
                v_f32_st_tnsr(ob, output, v_f32_mul_b(softplus_f32(v_f32_add_b(a, v_f32_ld_tnsr_b(bb, bias))), v_f32_ld_tnsr_b(bb, scale)));
            }
        }
    }


}
