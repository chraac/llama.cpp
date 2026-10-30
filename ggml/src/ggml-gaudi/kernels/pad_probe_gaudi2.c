// pad_probe_gaudi2.c — K20 falsifier: what does the tensor unit do past dims[0]?
//
// Every shipped quant kernel pads its weight plane to a 256-row multiple and
// predicates the tail stores with `v_f32_st_tnsr_partial`, because rows past the
// real N would otherwise be written. The descriptor has a `padding_value` field
// (gaudi-tpc-desc.h, already set by the builder) and the programming-model doc
// says lanes past dims[0] read as that value. If *writes* past the extent are
// also suppressed, a kernel can drop the predicates and declare the real
// extent; if they are not, the predicates are load-bearing and K20 is dead.
//
// The probe answers both halves in one launch, with dims[0] = 8 on the operands:
//   * read  — a full 64-lane load at offset 0 of `src` (dims[0] = 8), so lanes
//             8..63 are past the extent; stored to `dst_read` (extent 64);
//   * write — a full 64-lane store to `dst_write` (extent 8), so lanes 8..63 are
//             past the extent and the canary behind them says whether they were
//             written.
//
// Driven by `gaudi-bringup pad_probe`; the rung prints READ/WRITE PASS lines.

void main(tensor src, tensor dst_read, tensor dst_write)
{
    const int5 zero = {0, 0, 0, 0, 0};
    const int5 past = {0, 0, 0, 0, 0};  // src dims[0] = 8: lanes 8.. are past

    // read half: past-extent lanes should come back as the descriptor's padding
    const float64 r = v_f32_ld_tnsr_b(past, src);
    v_f32_st_tnsr(zero, dst_read, r);

    // write half: dst_write dims[0] = 8, so lanes 8..63 are past its extent
    const float64 one = 1.0f;
    v_f32_st_tnsr(zero, dst_write, one);
}
