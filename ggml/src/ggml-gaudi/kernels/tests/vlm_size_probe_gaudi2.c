// vlm_size_probe_gaudi2.c — h1348 Item 1: how much vector local memory can one
// work item address, with the LUT reciprocal in the loop?
//
// The fused quantizer + GEMV probe body (gemv_q4_0_blk128shuf_xp_fq) leaves the
// column's packed activation plane in the TPC's vector local memory with
// v_i8_st_l_v / v_i8_ld_l_v_b: B x 1024 B per work item, 160 KB at K = 5120
// and 544 KB at K = 17408. tpc-clang does not track those explicit-address
// stores (the fused body's spill report reads "VLM used: 0 bytes"), and its
// architecture limit is MAX_VLM = 80 KB (clang/lib/Basic/Targets/TPC.cpp).
// This body measures what the card holds.
//
// One work item (index space {1, 1}); nvec (256-B vectors in the window) rides
// on x_d's dim1 as nvec + 1, as the xdrow witness's G does.
//
//   pass 1  every 256-B vector of the staged x_d pattern is stored at local
//           offset 256*i. v_reciprocal_f32 is computed and accumulated in the
//           same loop on purpose: the fused body lowers it to LOOKUP, and a
//           program that uses LOOKUP gets the smaller default VLM budget
//           (tpc-clang README: 80 KB without LOOKUP, 16 KB with).
//   pass 2  every vector is reloaded, last to first, and written to `output`
//           at element 64*i. The host compares each one with the bytes it
//           staged, so a wrapped, aliased or dropped vector names itself.
//
// The first form of pass 2 XORed the reloaded vectors into one accumulator.
// Its checksum was wrong by the same constant at every window size (4 KB to
// 80 KB) and the cause was not found; the per-vector dump replaces it.
//
// Same home and registration shape as the xdrow witness: card-only, loaded by
// name from the stage_probe rung, no glue blob, no sim test.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output, tensor acc_out)
{
    (void) x_q;
    (void) w_q;
    (void) w_d;

    const int nvec = get_dim_size(x_d, 1) - 1;

    float64 accv = 0.0f;
    for (int i = 0; i < nvec; ++i)
    {
        const float64 v = v_f32_ld_tnsr_b((int5) { 64 * i, 0, 0, 0, 0 }, x_d);
        v_i8_st_l_v(i * 256, (char256) v);
        accv = v_f32_add_b(accv, v_reciprocal_f32(v_f32_add_b(v, 1.0f)));
    }

    for (int i = nvec - 1; i >= 0; --i)
    {
        v_f32_st_tnsr((int5) { 64 * i, 0, 0, 0, 0 }, output, (float64) v_i8_ld_l_v_b(i * 256));
    }

    v_f32_st_tnsr((int5) { 0, 0, 0, 0, 0 }, acc_out, accv);
}
