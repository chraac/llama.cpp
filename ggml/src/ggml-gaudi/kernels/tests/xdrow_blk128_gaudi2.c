// xdrow_blk128_gaudi2.c -- h1237 item 1: the lane-order WITNESS for the 256-B
// f32 tensor read that form A uses (h1232 / h1236).
//
// Question: when a 64-lane v_f32_ld_tnsr_b reads x_d[64*G .. 64*G+63], which
// register lane holds which element, and which per-block extract yields
// x_d[64*G + N] for a block N of that group? Form A ran at the in-plane body's
// speed but every dump gate failed, and the probe's x_d pattern is 16-periodic,
// which masks a group-relative error (the f32 shuffle is group-relative in
// 64-BYTE units, so one shuffle cannot select an arbitrary element of a
// 64-lane row). This body settles the mechanism on the card under BOTH
// patterns; it computes nothing useful and times nothing.
//
// Body: ONE work item (index space {1,1}), five tensors in the stage_probe
// form (x_q, x_d, w_q, w_d, output). Only x_d is read; x_q / w_q / w_d are
// bound because the rung's descriptor carries them and are never touched.
//
//   G          rides on the x_d descriptor's dim1 as G + 1 (the launcher has no
//              scalar-argument channel, and the index space is partitioned
//              across TPCs, so a tensor extent is the one field every work item
//              sees identically). GAUDI_STAGE_XDROW_GROUP on the host, default 1.
//   xrow_      the SAME load form as formA_dircast.c: gr_ = {b0_, c, 0, 0, 0}
//              with b0_ = 64*G and c = 0.
//
// Output, 94 f32 (the host reads them by index):
//   out[0..63]        the 64 register lanes in lane order (lane i -> out[i]),
//                     written by one float64 tensor store.
//   out[64 + 10*c + j]  candidate c for the j-th N of
//                     {0, 1, 15, 16, 17, 31, 32, 47, 48, 63}, one f32 each
//                     (lane 0 of the candidate, v_f32_st_tnsr_partial(.., 0, 0)
//                     -- the card-proven scalar form gemv_f32 uses):
//     c=0  form A's dircast, GLOBAL index: v_f32_shuffle_b(xrow_, 0x80|N, 0,
//          xrow_) exactly as formA_dircast.c:194-195 writes it.
//     c=1  the xp producer's card-proven extract (quantize_q8_1_packprobe
//          XP_SP): the row with its 16-lane group g0 = N>>4 replicated to all
//          four groups, then the group-relative dir
//          ((lane>>2)&0x0f) + 0x90 + K - 2 with K = N&15. The replication is
//          the four CONSTANT-selector v_i8_mov_dual_group_all_b forms (the only
//          ones tpc-clang accepts: a runtime selector segfaults the front end,
//          h1237 build_check/h1237/bisect_b.c) selected by a splatted scalar
//          mask. The producer only exercised K 0..7; K = 15 (N = 15/31/47/63)
//          is new here, and if its "- 2" is specific to the producer's table
//          layout this candidate reads element K-2 -- the dump shows which.
//     c=2  v_broadcast_element_f32(xrow_, N), the runtime-N broadcast form
//          censused as formA_bcast (40 printed VRF / 0 VLM, never card-run).
//
// Every candidate sees a RUNTIME N: the literal is XORed with
// (index_space[1] - 1), which is 0, so tpc-clang cannot fold the shuffle dir
// or the broadcast's mov_dg predicate (form A's index is a loop variable).
//
// Readout (host side, gaudi-bringup rung_stage_probe, GAUDI_STAGE_BODY=xdrow):
//   row dump == memory order for every lane -> the read is linear and form A's
//   bug is the dir; permuted -> read the permutation off the dump. A candidate
//   exact for every N of the list under the non-periodic pattern
//   (GAUDI_STAGE_XD_PATTERN=1) is a form item 2 may carry to its own 64-N dump
//   gate; none -> the route closes.
//
// Same home and registration shape as the stage*_blk128 probes: card-only,
// loaded by name from the stage_probe rung, no glue blob, no sim test.

#include "sync_gaudi2.h"

#define XDROW_ROW   64   /* out[0..63]: the row, lane i -> out[i]          */
#define XDROW_CAND  10   /* candidates stride: out[64 + 10*c + j]           */

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    (void) x_q;
    (void) w_q;
    (void) w_d;

    const int G = get_dim_size(x_d, 1) - 1;

    // the SAME load form as formA_dircast.c (c = 0 here: index_space[1] = 1)
    const int5     gr_   = {G << 6, 0, 0, 0, 0};
    const float64  xrow_ = v_f32_ld_tnsr_b(gr_, x_d);

    // lane i -> out[i]
    const int5 o0 = {0, 0, 0, 0, 0};
    v_f32_st_tnsr(o0, output, xrow_);

    // (lane >> 2) & 0x0f: the lane's position in its 16-f32 (64-B) group
    // (lane id is the 0..255 BYTE lane, so >> 2 is the f32 lane)
    const uchar256 lane8 = read_lane_id_1b_b();
    const uchar256 lrel  = v_u8_and_b(v_u8_shr_b(lane8, 2), (uchar256) 0x0f);

    // the runtime launder: 0 on every launch, opaque to the compiler
    const int rt0 = get_index_space_size()[1] - 1;

    // group k replicated to all four 64-B groups: the card-proven CONSTANT
    // selector forms (quantize_q8_1_packprobe: src0..src3). One per k, built
    // once; candidate c=1 selects one by a splatted scalar mask.
    const char256 rep0_ = v_i8_mov_dual_group_all_b((char256) xrow_, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), (char256) 0);
    const char256 rep1_ = v_i8_mov_dual_group_all_b((char256) xrow_, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), (char256) 0);
    const char256 rep2_ = v_i8_mov_dual_group_all_b((char256) xrow_, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), (char256) 0);
    const char256 rep3_ = v_i8_mov_dual_group_all_b((char256) xrow_, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), (char256) 0);

#define XDROW_C(N, J)                                                                    \
    {                                                                                    \
        const int n_ = (N) ^ rt0;                                                        \
                                                                                         \
        /* c=0: form A's dircast, GLOBAL index */                                        \
        const uchar256 xdir = (uchar256) (0x80 | n_);                                    \
        const float64  c0_  = v_f32_shuffle_b(xrow_, xdir, 0, xrow_);                   \
                                                                                         \
        /* c=1: the xp producer's card-proven group-relative extract on the */          \
        /* row with group g0 replicated (scalar-mask select of rep0_..rep3_) */         \
        const int      g0_  = n_ >> 4;                                                   \
        const int      k_   = n_ & 15;                                                   \
        const char256  m0_  = (char256) (g0_ == 0 ? -1 : 0);                             \
        const char256  m1_  = (char256) (g0_ == 1 ? -1 : 0);                             \
        const char256  m2_  = (char256) (g0_ == 2 ? -1 : 0);                             \
        const char256  m3_  = (char256) (g0_ == 3 ? -1 : 0);                             \
        const char256  rep_ = v_i8_or_b(                                                 \
            v_i8_or_b(v_i8_and_b(rep0_, m0_), v_i8_and_b(rep1_, m1_)),                   \
            v_i8_or_b(v_i8_and_b(rep2_, m2_), v_i8_and_b(rep3_, m3_)));                  \
        const uchar256 drel = v_u8_add_b(lrel, (uchar256) (0x90 + k_ - 2));             \
        const float64  c1_  = v_f32_shuffle_b((float64) rep_, drel, 0, (float64) 0);    \
                                                                                         \
        /* c=2: the runtime-N broadcast */                                               \
        const float64  c2_  = v_broadcast_element_f32(xrow_, n_);                       \
                                                                                         \
        v_f32_st_tnsr_partial((int5) {XDROW_ROW + XDROW_CAND * 0 + (J), 0, 0, 0, 0},    \
                              output, c0_, 0, 0);                                       \
        v_f32_st_tnsr_partial((int5) {XDROW_ROW + XDROW_CAND * 1 + (J), 0, 0, 0, 0},    \
                              output, c1_, 0, 0);                                       \
        v_f32_st_tnsr_partial((int5) {XDROW_ROW + XDROW_CAND * 2 + (J), 0, 0, 0, 0},    \
                              output, c2_, 0, 0);                                       \
    }

    XDROW_C(0, 0)
    XDROW_C(1, 1)
    XDROW_C(15, 2)
    XDROW_C(16, 3)
    XDROW_C(17, 4)
    XDROW_C(31, 5)
    XDROW_C(32, 6)
    XDROW_C(47, 7)
    XDROW_C(48, 8)
    XDROW_C(63, 9)
#undef XDROW_C
}
