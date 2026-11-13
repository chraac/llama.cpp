// x2_zp_probe_gaudi2.c — pin what the x2 zero-point MAC does, and (h226)
// measure the ACC16 x2 operand -> lane map on silicon.
//
// Two arms, selected at runtime by a mode scalar (tensor `mode`, i32):
//
//   mode 0 : the ORIGINAL int32-zp arm, arithmetically unchanged
//            (`int256 ai = v_i8_mac_x2_zp_b(A, B, C, D, zv, ai)`). With the
//            zero point staged at 8 this reproduces the 2026-10-30 measurement
//            (zp applies to the weight operand as an ADD: a=1,b=9 -> 17;
//            a=9,b=1 -> 81; both pairs -> 34; the x2 int32 map is
//            lane L <- position 4*(L&63)+2*((L>>7)&1)+((L>>6)&1)).
//   mode 1 : the h226 ACC16-zp arm
//            (`short256 sa = v_i8_mac_x2_zp_acc16_b(A, B, C, D, zv, sa)`, the
//            exact MAC the 512-row blk128 body uses). Stored raw as int16;
//            the rung reads it as 256 int16 lanes. One-hot operands then name
//            lane by lane which operand position feeds which accumulator lane
//            — the map the blk128 plane/repack/fold must invert, measured here,
//            not fitted.
//
// Why the zero point is a RUNTIME scalar (tensor `zp`, i32) and not a literal:
//
//   tpc-clang 2.7.33 cannot compile a function that contains BOTH a
//   literal-zp int32 MAC and a literal-zp acc16 MAC whose zp constants differ
//   (8 vs -8). Both feed the hardwired %ZP_REG; with two distinct live values
//   the greedy register allocator aborts with
//   "Unsupported register class in StoreToStack". Two MACs of the SAME width
//   (any zp) compile, and a zp MAC of one width mixed with a NON-zp MAC of the
//   other width compiles — the fault is specifically the two literal-zp widths.
//   Feeding both MACs ONE runtime zp value (`zv`, loaded once, materialized
//   into %ZP_REG a single time) compiles cleanly (0 VLM), and the mode branch
//   makes only the taken arm's store live. The host stages zp = 8 for mode 0
//   and zp = -8 for mode 1, so each arm runs with its own correct zero point.
//   The int32 arm's MAC instruction is byte-for-byte the 2026-10-30 sequence;
//   only the *source* of %ZP_REG changes (a register fed from `zv` instead of a
//   literal), and stage zp=8 reproduces the recorded readback exactly.
//
// Why the two arms are stored raw (int32 / int16) and not widened to f32: a
// function that widens BOTH accumulator results to f32 hits the same backend
// limit from the other side (two live wide f32 results). The lane map is an
// integer property, so the raw lanes are the ground truth. The rung holds the
// mode and decodes out[mode==0 ? 4B int32 : 2B int16] accordingly.
//
//   a, b, c, d : {256} int8   staged operands
//   mode       : {1}   i32    0 = int32-zp arm, 1 = acc16-zp arm
//   zp         : {1}   i32    zero point staged for the selected arm (8 / -8)
//   out        : {256} elem    mode 0: 256 int32 (elem 4); mode 1: 256 int16
//                              (elem 2) — out[l] is the product(s) at lane l
//
// gen_addr / s_i32_ld_g are TPC builtins (kernels/signal_gaudi2.c uses them
// with no include), so this translation unit needs no header.

void main(tensor a, tensor b, tensor c, tensor d, tensor mode, tensor zp, tensor out)
{
    const int5 z = {0, 0, 0, 0, 0};

    const char256 A = v_i8_ld_tnsr_b(z, a);
    const char256 B = v_i8_ld_tnsr_b(z, b);
    const char256 C = v_i8_ld_tnsr_b(z, c);
    const char256 D = v_i8_ld_tnsr_b(z, d);

    // runtime arm selector + the ONE zero point both MACs read (see header)
    const int m  = s_i32_ld_g(gen_addr(z, mode));
    const int zv = s_i32_ld_g(gen_addr(z, zp));

    if (m & 1) {
        // ---- h226: acc16-zp arm (the shipped blk128 MAC), stored raw int16 ----
        short256 sa;
        sa.v1 = 0;
        sa.v2 = 0;
        sa = v_i8_mac_x2_zp_acc16_b(A, B, C, D, zv, sa);
        v_i16_st_tnsr((int5) {  0, 0, 0, 0, 0}, out, sa.v1);  // lanes   0..127
        v_i16_st_tnsr((int5) {128, 0, 0, 0, 0}, out, sa.v2);  // lanes 128..255
    } else {
        // ---- original int32-zp arm (2026-10-30), stored raw int32 ----
        int256 ai = {0, 0, 0, 0};
        ai = v_i8_mac_x2_zp_b(A, B, C, D, zv, ai);
        v_i32_st_tnsr((int5) {  0, 0, 0, 0, 0}, out, ai.v1);  // lanes   0.. 63
        v_i32_st_tnsr((int5) { 64, 0, 0, 0, 0}, out, ai.v2);  // lanes  64..127
        v_i32_st_tnsr((int5) {128, 0, 0, 0, 0}, out, ai.v3);  // lanes 128..191
        v_i32_st_tnsr((int5) {192, 0, 0, 0, 0}, out, ai.v4);  // lanes 192..255
    }
}
