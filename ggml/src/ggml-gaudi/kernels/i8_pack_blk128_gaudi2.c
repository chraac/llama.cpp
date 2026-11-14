// i8_pack_blk128_gaudi2.c — the device producer for the Q4_0 blk128 GEMV's
// packed activation plane (h266/h269).
//
// x_q   : {K, n} i8          the quantizer's natural int8 codes (K % 32 == 0)
// plane : {nb*1024, n} i8    nb = K/32
//
// For every 32-k block b the plane holds four 256-B vectors (j = 0..3):
//
//     plane[b*1024 + j*256 + l] = x_q[b*32 + 8*j + (l & 7)]     l = 0..255
//
// i.e. each 8-code group of the block replicated 32 times, in order. This is
// the map the host loop in gaudi-ops.cpp (q4_0_blk128_act_ensure) and the
// fixture in tests/gaudi-bringup.cpp (spmu_q4x) emit; the GEMV body reads it.
//
// ONE WORK ITEM PER 32-k BLOCK (index_space[0] = nb, dim1 = n):
//
//   1. one 256-B load of the block's 32 codes into lanes 0..31 (lanes past
//      dims[0] read the tensor unit's pad value, so the last block's tail is
//      safe — same K20 contract as quantize_q8_1);
//   2. one v_i8_mov_dual_group_all_b broadcast of the 64-lane group that
//      carries those codes into all four groups. The i8 SHUFFLE can only read
//      inside the destination lane's own 64-lane group (h18/h155, measured),
//      so without this step only group 0 would see the block;
//   3. four i8 shuffles with dir = 0x80 | (8j + (lane & 7)): destination lane
//      l reads byte 8j + (l&7) of its own (now replicated) 64-lane group, which
//      is exactly the 8-code window of vector j;
//   4. four 256-B stores.
//
// Normalizing to bytes: lane & 7 is lane id mod 8, 0x80 is the shuffle enable,
// and 8j + 7 <= 31 so the source stays inside the replicated code lanes.
// Register live set: 4 direction vectors + load + broadcast + infrequent
// index registers — well under the 40-VRF default budget.
//
// v_i8_mov_dual_group_all_b is NOT modelled by the simulator (k35_probe_test:
// every form returns `income`), so this kernel is card-verified: h269 compared
// its bytes against the host loop it replaces (0 mismatches over every shape,
// K=2048 and K=8192, on HL225).
//
// h270: production moved INTO the quantizer (quantize_q8_1_pack), so this
// ELF is kept as the card-side oracle the PACK=1 plane was verified against
// (0 mismatches at nb=64/65/256, HL225). Nothing dispatches it.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor plane, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    // One direction vector per output vector: 0x80 (shuffle enable) |
    // (8j + (lane & 7)). The four are loop-invariant.
    const uchar256 dir0 = v_u8_or_b(v_u8_and_b(read_lane_id_1b_b(), 0x07), 0x80);
    const uchar256 dir1 = v_u8_add_b(dir0, 0x08);
    const uchar256 dir2 = v_u8_add_b(dir0, 0x10);
    const uchar256 dir3 = v_u8_add_b(dir0, 0x18);

    for (int b = start[0]; b < end[0]; ++b)
    {
        const int k0 = b * 32;    // natural int8 codes
        const int p0 = b * 1024;  // four packed 256-B vectors

        for (int c = start[1]; c < end[1]; ++c)
        {
            const int5 xi = {k0, c, 0, 0, 0};
            const char256 x = v_i8_ld_tnsr_b(xi, x_q);

            // replicate the 64-lane group carrying the block's 32 codes into
            // all four groups (sdg0..sdg3 = 0; both halves of each group).
            const char256 xr = v_i8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 0, 0, 0, 0,
                                                          MkWrA(3, 3, 3, 3), (char256) 0);

            const int5 s0 = {p0,       c, 0, 0, 0};
            const int5 s1 = {p0 + 256, c, 0, 0, 0};
            const int5 s2 = {p0 + 512, c, 0, 0, 0};
            const int5 s3 = {p0 + 768, c, 0, 0, 0};

            v_i8_st_tnsr(s0, plane, v_i8_shuffle_b(xr, dir0, 0, (char256) 0));
            v_i8_st_tnsr(s1, plane, v_i8_shuffle_b(xr, dir1, 0, (char256) 0));
            v_i8_st_tnsr(s2, plane, v_i8_shuffle_b(xr, dir2, 0, (char256) 0));
            v_i8_st_tnsr(s3, plane, v_i8_shuffle_b(xr, dir3, 0, (char256) 0));
        }
    }
}
