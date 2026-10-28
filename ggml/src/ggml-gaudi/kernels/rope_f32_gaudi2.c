// rope_f32_gaudi2.c — RoPE, GGML_ROPE_TYPE_NORMAL, f32 (P1b).
//
//   x   : {n_rot, n_head, n_tok} f32   (in place: out == x for the _inplace form)
//   pos : {n_tok}                i32   (one position per token)
//   tab : {2*n_rot}              f32   [inv_freq (pair-duplicated) | lane sign]
//   af  : {1}                    f32   attn_factor
//   dir : {256}                  u8    pair-exchange shuffle directions
//   out : {n_rot, n_head, n_tok} f32
//
// NORMAL rope rotates ADJACENT elements: pair p is (2p, 2p+1), and
//   y[2p]   = x[2p]   * cos_p - x[2p+1] * sin_p
//   y[2p+1] = x[2p]   * sin_p + x[2p+1] * cos_p
// so for lane l with partner = x[l^1] one fused form covers both parities:
//   y[l] = x[l] * cos[l] + partner[l] * sin[l] * sign[l]   (sign: -1 even, +1 odd)
//
// Both the angle and the partner are vector operations:
//   * inv_freq is stored PAIR-DUPLICATED (entry 2p == entry 2p+1), so
//     theta = pos * inv_freq is already the per-lane angle;
//   * cos/sin are the toolchain's inline range-reduction + polynomial
//     (v_cos_f32 / v_sin_f32 in tpc-special.h) — no LUT, no special-function
//     instruction;
//   * the partner is one SHUFFLE. The direction encoding is NOT the one the
//     header documents (bits 0-4 element, bit 5 group). Measured with
//     `sim-shuf_probe`: a destination lane reads the direction byte at its BYTE
//     offset (4*l for f32) and the hardware resolves
//         source = (l & ~15) | (bit5(dir) ? 8 : 0) | (dir & 7)
//     — an 8-lane low half plus one half-select bit inside the destination
//     lane's own 16-lane group; bits 3, 4 and 6 are ignored. The pair exchange
//     is therefore dir[4*l] = ((l & 8) ? 0x20 : 0) | ((l & 7) ^ 1) | 0x80, with
//     0x80 enabling the shuffle. (The plan's earlier "64-byte table" attempt
//     failed exactly here: lane 8 read lane 1.)
//
// The table folds freq_base, freq_scale and the per-layer rope_freqs factors
// into inv_freq[p] = freq_scale * freq_base^(-2p/n_rot) / factors[p], so
// v_pow_f32 never runs on the device. YaRN (ext_factor != 0) is NOT claimed:
// it blends two angles with a per-dimension ramp, which needs the ramp on the
// device; ggml's default for this model has ext_factor = 0.
//
// Index space: dim0 = heads (the partitioned axis), dim1 = tokens,
// dim2 = 64-lane chunks of the row (1 for n_rot = 64, which is what the
// dispatcher claims).

#include "sync_gaudi2.h"

void main(tensor x, tensor pos, tensor tab, tensor af_t, tensor dir_t, tensor out, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int      ND  = get_dim_size(x, 0);   // n_rot
    const uchar256 dir = v_u8_ld_tnsr_b((int5) {0, 0, 0, 0, 0}, dir_t);
    const float64  af  = v_f32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, af_t));

    for (int t = start[1]; t < end[1]; ++t)
    {
        // pos is i32; the same slot is read by every head of this token
        const int p = s_i32_ld_g(gen_addr((int5) {t, 0, 0, 0, 0}, pos));

        for (int j = start[2]; j < end[2]; ++j)
        {
            const int5    k0 = {j * 64, 0, 0, 0, 0};
            const int5    k1 = {ND + j * 64, 0, 0, 0, 0};
            const float64 th = v_f32_mul_b(v_f32_ld_tnsr_b(k0, tab), (float) p);
            const float64 c  = v_f32_mul_b(v_cos_f32(th), af);
            // sin * attn_factor * sign, folded once per chunk (sign is constant)
            const float64 sq = v_f32_mul_b(v_f32_mul_b(v_sin_f32(th), af), v_f32_ld_tnsr_b(k1, tab));

            for (int h = start[0]; h < end[0]; ++h)
            {
                const int5 at = {j * 64, h, t, 0, 0};

                const float64 v  = v_f32_ld_tnsr_b(at, x);          // x[l]
                const float64 pr = v_f32_shuffle_b(v, dir, 0, v);   // x[l^1]

                v_f32_st_tnsr(at, out, v_f32_mac_b(pr, sq, v_f32_mul_b(v, c)));
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
