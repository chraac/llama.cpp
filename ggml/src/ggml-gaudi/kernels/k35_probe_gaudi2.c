// k35_probe_gaudi2.c — the primitives the vector activation quantizer (K35)
// rests on, run in the simulator so the card is not the first place they are
// trusted:
//
//   1. `v_f32_reduce_add` / `v_f32_reduce_max` scope. MEASURED: a whole 64-lane
//      reduce, result broadcast to every lane. (The quantizer needs a per-32
//      max, so it masks lanes and reduces twice per 64-lane quarter.)
//   2. `v_f32_mov_dual_group_b` / `_all_b`: NOT modelled by the simulator
//      (every call returns `income`), so this probe runs only as a card oracle.
//   3. `convert_float256_to_char256(.., SW_LINEAR | SW_RHNE)`: MEASURED to keep
//      lane order and match the scalar RHNE mode on .5 ties.
//   4. `v_f32_sel_less_u32_b` / `v_f32_sel_eq_f32_b`: which operand the
//      comparison true-lane takes (c), and that a masked reduce really cuts
//      the lanes (the per-32 max).
//
//   x : {64}  f32  x[l] = l (lane id in, lane id out)
//   t : {256} f32  the convert input (linspace + exact ties)
//   o_red  : {128} f32  [0..63] reduce_max(x), [64..127] reduce_add(x)
//   o_dg   : {256} f32  4 x 64 lanes: move 1->0, 0->1, 3->2, 2->3
//   o_dgm  : {128} f32  byte-write mask halves 0x0000FFFF / 0xFFFF0000
//   o_conv : {256} i8   the vector convert (SW_LINEAR | SW_RHNE)
//   o_sel  : {192} f32  [0..63] sel_less(lane,32,1,2) -> 1 in lanes 0..31
//                       [64..127] sel_eq(x,32,7,9) -> 7 in lane 32, else 9
//                       [128..191] reduce_max(sel_less(lane,32,x,0)) -> 31

#include "sync_gaudi2.h"

void main(tensor x, tensor t, tensor o_red, tensor o_dg, tensor o_dgm, tensor o_conv,
          tensor o_sel, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 z = {0, 0, 0, 0, 0};

    const float64 a     = v_f32_ld_tnsr_b(z, x);
    const uint64  lane  = read_lane_id_4b_b();

    v_f32_st_tnsr(z, o_red, v_f32_reduce_max(a));
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_red, v_f32_reduce_add(a));

    v_f32_st_tnsr(z, o_dg, v_f32_mov_dual_group_b(a, 0xFFFFFFFFu, 1, 0, 0, (float64) 0));
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_dg,
                  v_f32_mov_dual_group_b(a, 0xFFFFFFFFu, 0, 1, 0, (float64) 0));
    v_f32_st_tnsr((int5) {128, 0, 0, 0, 0}, o_dg,
                  v_f32_mov_dual_group_b(a, 0xFFFFFFFFu, 3, 2, 0, (float64) 0));
    v_f32_st_tnsr((int5) {192, 0, 0, 0, 0}, o_dg,
                  v_f32_mov_dual_group_b(a, 0xFFFFFFFFu, 2, 3, 0, (float64) 0));

    v_f32_st_tnsr(z, o_dgm, v_f32_mov_dual_group_b(a, 0x0000FFFFu, 1, 0, 0, (float64) 0));
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_dgm,
                  v_f32_mov_dual_group_b(a, 0xFFFF0000u, 1, 0, 0, (float64) 0));

    float256 f;
    f.v1 = v_f32_ld_tnsr_b((int5) {0, 0, 0, 0, 0}, t);
    f.v2 = v_f32_ld_tnsr_b((int5) {64, 0, 0, 0, 0}, t);
    f.v3 = v_f32_ld_tnsr_b((int5) {128, 0, 0, 0, 0}, t);
    f.v4 = v_f32_ld_tnsr_b((int5) {192, 0, 0, 0, 0}, t);
    v_i8_st_tnsr(z, o_conv, convert_float256_to_char256(f, SW_LINEAR | SW_RHNE));

    // the per-32 max: lane-masked select, then the whole-vector reduce
    const float64 lo = v_f32_sel_less_u32_b(lane, (uint64) 32, a, (float64) 0);
    v_f32_st_tnsr(z, o_sel, v_f32_sel_less_u32_b(lane, (uint64) 32, (float64) 1, (float64) 2));
    v_f32_st_tnsr((int5) {64, 0, 0, 0, 0}, o_sel,
                  v_f32_sel_eq_f32_b(a, (float64) 32, (float64) 7, (float64) 9));
    v_f32_st_tnsr((int5) {128, 0, 0, 0, 0}, o_sel, v_f32_reduce_max(lo));

    sync_publish(word);  // S11: announce this partition
}
