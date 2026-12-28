// gemv_q8_0_lanes_xp_gaudi2.c — h1413 prototype B: the shipped Q8_0 decode
// GEMV (gemv_q8_0_lanes) reading BOTH the activation bytes and the block scale
// from the packed activation plane x_pack instead of x_q/x_d.
//
// Replaced relative to gemv_q8_0_lanes (per 32-k block):
//   * 32 scalar `v_i8_ld_g(gen_addr({k, c}, x_q))` + 32 `gen_addr`
//     -> 4 plane `v_i8_ld_tnsr_b` (one 256-B vector per 8 k) + 32
//        `v_i8_shuffle_b` broadcasts (8 per 4-step group).
//   * 1 scalar `v_f32_ld_g(gen_addr({b, c}, x_d))`
//     -> one `v_f32_shuffle_b` from the last plane vector the block loop loaded
//        (every vector of the block carries the same x_d bits).
//
// MAC form (`v_i8_mac_x2_b`, int32 accumulator `ia`), the four sequential MAC
// steps per 4-j group in k order, the fold (`convert_int256_to_float256`,
// mul_b/mac_b against wl/wh) and the four full stores are gemv_q8_0_lanes'
// arithmetic and ORDER, unchanged -> bit-identical output by construction
// whenever x_pack is the plane the producer packed from the same x_q/x_d.
//
// CONTRACT (kernels/tests/quantize_q8_1_packprobe_gaudi2.c, PACK=1
// XD_IN_PLANE=1, compiled as ggml_quantize_q8_1_pack_xp):
//
//   x_pack : { B * 1024, n } i8/char, contiguous, element size 1 byte
//            (dim0 byte offset contiguous; dim1 stride = B*1024 bytes).
//            The consumer descriptor assumed here is exactly the producer's
//            `x_pack {nb*1024, n_tok}` (i8, 1 B element), with B = K/32 equal to
//            get_dim_size(w_d, 1); the plane is shared by every row block and
//            indexed at dim1 = c.
//
//   Per 32-k block b: four 256-B vectors at dim0 offsets
//     b*1024 + j*256   (j = 0..3; vector j holds k = 8j .. 8j+7).
//   Byte l of vector j (0 <= l < 256) = x_q[8j + (l & 7)], i.e. each 8-k group
//   is replicated 32 times across the vector, bytes 0..7 of every 64-B lane
//   group being the active gather source.
//
//   Vector -> k map: a 4-j group handles 8 consecutive k = k0 + 8*g .. +7
//   (g = 0..3 within the block) and loads vector j = g. The i8 shuffle gather
//   is 64-lane-group-relative: source = 64*(l>>6) + (dir & 0x7f), so
//   `v_i8_shuffle_b(xpv, (uchar256)(0x80 | off), 0, (char256)0)` with
//   off = k_local in 0..7 broadcasts x_q[k0 + 8*g + off] = x_q[k] to all 256
//   lanes. dir bit 7 is the enable; dir low 3 bits are the offset inside the
//   8-k vector. MAC step t in the group takes off = 2t (k_a) and off = 2t+1
//   (k_b), so the 8 broadcasts are dirs 0x80..0x87, t = 0..3.
//
//   x_d extraction: x_d's exact f32 bits are stored at f32 element 2 of EVERY
//   64-B group of all four vectors (bytes 8..11, 72..75, 136..139, 200..203).
//   The f32 shuffle source is (l & ~15) | 2, so
//   `v_f32_shuffle_b((float64) xpv, (uchar256) 0x82, 0, (float64) xpv)`
//   broadcasts element 2 of each 16-lane group; all groups carry the same
//   bits, so every lane gets x_d[b, c] bit-exactly. Because all four vectors
//   carry the same scale, the shuffle is applied once per block to the vector
//   loaded in the group loop's last iteration (held in `xlast`), keeping the
//   plane reads at exactly 4 ld_tnsr per 32-k block.
//
//   The 8 direction vectors are built in the prologue from an opaque runtime
//   zero vector `z` (lane-id u32 compare to 64, which is never equal for the
//   64-lane read_lane_id_4b_b vector, so the f32 select returns 0; cast to
//   uchar256 = 256 zero bytes) followed by `or.u8 z, 0x80|off`. That makes
//   them loop-invariant register values: tpc-clang holds V8..V15 in VRF
//   (37 printed VRF, 0 VLM, 0 SLM) instead of rematerialising 8 mov.i8 per
//   group inside the counted loop. The plain constant-vector spelling
//   `(uchar256)(0x80|off)` rematerialises all 8 dirs every iteration and
//   gives 28 cw/group (25 VRF), one word over the 27-cw gate.
//
// TENSOR LIST: same as gemv_q8_0_lanes (x_q, x_d, w_q, w_d, output, mailbox,
// dep_idx, word) with x_pack inserted after x_d. x_q and x_d are retained in
// the signature but are NOT read by this body.

#if defined(GAUDI_H1441_HOST_TWIN)
#include "../tests/h1441-host-twin-shim.h"
#else
#include "sync_gaudi2.h"
#endif

void main(tensor x_q, tensor x_d, tensor x_pack, tensor w_q, tensor w_d, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NP = get_dim_size(w_d, 0);    // padded rows (repack multiple of 256)
    const int B  = get_dim_size(w_d, 1);    // dim1 = 32-element scale blocks

    // Loop-invariant direction vectors 0x80..0x87. Built from a runtime zero
    // (lane_id XOR lane_id) so they are held in VRF rather than re-materialised
    // as mov.i8 inside the group loop.
    // Opaque runtime zero (see header): read_lane_id_4b_b lanes are 0..63, so
    // lane == 64 is never true and the select returns its 4th argument 0.0f;
    // reinterpreted as bytes that is a 256-byte zero vector. xor(lid,lid) was
    // folded by the compiler to a constant and did NOT keep the dirs in VRF.
    const uint64  lane4 = read_lane_id_4b_b();
    const uchar256 z = (uchar256) v_f32_sel_eq_u32_b(lane4, (uint64) 64, (float64) 1, (float64) 0);
    const uchar256 d0  = v_u8_or_b(z, (uchar256) (0x80 | 0));
    const uchar256 d1  = v_u8_or_b(z, (uchar256) (0x80 | 1));
    const uchar256 d2  = v_u8_or_b(z, (uchar256) (0x80 | 2));
    const uchar256 d3  = v_u8_or_b(z, (uchar256) (0x80 | 3));
    const uchar256 d4  = v_u8_or_b(z, (uchar256) (0x80 | 4));
    const uchar256 d5  = v_u8_or_b(z, (uchar256) (0x80 | 5));
    const uchar256 d6  = v_u8_or_b(z, (uchar256) (0x80 | 6));
    const uchar256 d7  = v_u8_or_b(z, (uchar256) (0x80 | 7));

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

                int256 ia = {0, 0, 0, 0};
                char256 xlast = (char256) 0;

                // Four 4-j groups per 32-k block; group g consumes plane vector
                // g (k = k0 + 8g .. +7) with the 8 dirs 0x80..0x87.
                for (int g = 0; g < 4; ++g)
                {
                    const int5 xp = {b * 1024 + g * 256, c, 0, 0, 0};
                    const char256 xpv = v_i8_ld_tnsr_b(xp, x_pack);
                    xlast = xpv;  // carries the block scale; used after the loop

                    const int kb = k0 + 8 * g;

                    // One j step: two consecutive k, one int8 x2 MAC.
                    {
                        const char256 xv0 = v_i8_shuffle_b(xpv, d0, 0, (char256) 0);
                        const char256 xv1 = v_i8_shuffle_b(xpv, d1, 0, (char256) 0);
                        const int5 wa = {(kb + 0) * NP + row0, 0, 0, 0, 0};
                        const int5 wb = {(kb + 1) * NP + row0, 0, 0, 0, 0};
                        const char256 wv0 = v_i8_ld_tnsr_b(wa, w_q);
                        const char256 wv1 = v_i8_ld_tnsr_b(wb, w_q);
                        ia = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia);
                    }
                    {
                        const char256 xv0 = v_i8_shuffle_b(xpv, d2, 0, (char256) 0);
                        const char256 xv1 = v_i8_shuffle_b(xpv, d3, 0, (char256) 0);
                        const int5 wa = {(kb + 2) * NP + row0, 0, 0, 0, 0};
                        const int5 wb = {(kb + 3) * NP + row0, 0, 0, 0, 0};
                        const char256 wv0 = v_i8_ld_tnsr_b(wa, w_q);
                        const char256 wv1 = v_i8_ld_tnsr_b(wb, w_q);
                        ia = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia);
                    }
                    {
                        const char256 xv0 = v_i8_shuffle_b(xpv, d4, 0, (char256) 0);
                        const char256 xv1 = v_i8_shuffle_b(xpv, d5, 0, (char256) 0);
                        const int5 wa = {(kb + 4) * NP + row0, 0, 0, 0, 0};
                        const int5 wb = {(kb + 5) * NP + row0, 0, 0, 0, 0};
                        const char256 wv0 = v_i8_ld_tnsr_b(wa, w_q);
                        const char256 wv1 = v_i8_ld_tnsr_b(wb, w_q);
                        ia = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia);
                    }
                    {
                        const char256 xv0 = v_i8_shuffle_b(xpv, d6, 0, (char256) 0);
                        const char256 xv1 = v_i8_shuffle_b(xpv, d7, 0, (char256) 0);
                        const int5 wa = {(kb + 6) * NP + row0, 0, 0, 0, 0};
                        const int5 wb = {(kb + 7) * NP + row0, 0, 0, 0, 0};
                        const char256 wv0 = v_i8_ld_tnsr_b(wa, w_q);
                        const char256 wv1 = v_i8_ld_tnsr_b(wb, w_q);
                        ia = v_i8_mac_x2_b(xv0, wv0, xv1, wv1, ia);
                    }
                }

                // All four plane vectors carry x_d's exact f32 bits at element 2
                // of every 16-lane group; broadcast from the last one loaded.
                const float64 xs = v_f32_shuffle_b((float64) xlast, (uchar256) (0x80 | 2), 0, (float64) xlast);

                const float256 bs = convert_int256_to_float256(ia, SW_LINEAR);
                acc0 = v_f32_mac_b(v_f32_mul_b(bs.v1, wl.v1), xs, acc0);
                acc1 = v_f32_mac_b(v_f32_mul_b(bs.v2, wl.v2), xs, acc1);
                acc2 = v_f32_mac_b(v_f32_mul_b(bs.v3, wh.v1), xs, acc2);
                acc3 = v_f32_mac_b(v_f32_mul_b(bs.v4, wh.v2), xs, acc3);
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
