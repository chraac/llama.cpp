// stage0_blk128_gaudi2.c — h1032 stage 0: the blk128 decode body's WEIGHT
// address pattern, load-only.
//
// The shipped body (kernels/gemv_q4_0_blk128shuf_gaudi2.c) reads, per (512-row
// item, 32-k block b), eight cc chunks; per cc it issues four 256-B weight
// loads at wc[0] + {0, 2048, 4096, 6144} and advances wc[0] += 256. That is
// 32 loads of 256 B = 8192 B per (item, block). This probe walks EXACTLY those
// addresses in EXACTLY that order and consumes each load with a v_i8_add into
// one of EIGHT per-cc accumulators. No convert, no MAC, no shuffle, no scale,
// no activation read — the activation and scale tensors are bound (the body's
// descriptor has them) but never touched.
//
// Why eight accumulators (the body has four MAC chains): stream_load_gaudi2.c
// measured that two chains turn a pipe probe into a LATENCY probe (43 vs 150
// GB/s on the same TPC). One accumulator per cc makes each chain 28 loads deep
// between uses, so the probe measures the load pipe, not the add latency. The
// four-load address pattern and the load ORDER are the body's; only the
// consumption differs (an add instead of a MAC).
//
// Descriptor (kernels/tests/gaudi-bringup.cpp rung_stage_probe), the same dims
// the blk128 dispatch builds (gaudi-ops.cpp: w_pad/512 items, n_tok = 1):
//   x_q    {nb*1024, 1} byte   packed activation plane (bound, unread)
//   x_d    {nb, 1}      f32    activation scales    (bound, unread)
//   w_q    {w_pad*(k/2)} byte  the 512-row blk128 weight plane (READ)
//   w_d    {w_pad, nb}  f16    weight scales; dim1 = nb = B (READ for its dim)
//   output {items*256}  byte   one combined accumulator per work item
//
// STAGE 1 (stage1_blk128_gaudi2.c) is this file plus one operation per load:
// v_convert_u4_to_u8_all_b. The two files MUST stay identical below the
// STAGE_LOAD macro except for that convert.

#include "sync_gaudi2.h"

void main(tensor x_q, tensor x_d, tensor w_q, tensor w_d, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int B = get_dim_size(w_d, 1);   // 32-element scale blocks (nb = k/32)

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int wbase = rb * B * 8192;

        // one accumulator per cc chunk; each is reused only after 7 sibling
        // chunks (28 loads) have issued, so its add chain never gates the pipe
        char256 a0 = (char256) 0;
        char256 a1 = (char256) 0;
        char256 a2 = (char256) 0;
        char256 a3 = (char256) 0;
        char256 a4 = (char256) 0;
        char256 a5 = (char256) 0;
        char256 a6 = (char256) 0;
        char256 a7 = (char256) 0;

        for (int c = start[1]; c < end[1]; ++c)
        {
            (void) c;
            for (int b = 0; b < B; ++b)
            {
                const int wb = wbase + b * 8192;

                // ONE cursor walked 256 B per cc (the body's wc)
                int5 wc = { wb, 0, 0, 0, 0 };

                // per cc: four 256-B loads at +0/+2048/+4096/+6144 (the four
                // row blocks bi), then wc[0] += 256. Eight cc chunks.
#define STAGE0_CC(ACC)                                                        \
    {                                                                         \
        const int5 ix0 = { wc[0],        0, 0, 0, 0 };                        \
        const int5 ix1 = { wc[0] + 2048, 0, 0, 0, 0 };                        \
        const int5 ix2 = { wc[0] + 4096, 0, 0, 0, 0 };                        \
        const int5 ix3 = { wc[0] + 6144, 0, 0, 0, 0 };                        \
        wc[0] += 256;                                                         \
        const char256 l0 = v_i8_ld_tnsr_b(ix0, w_q);                          \
        const char256 l1 = v_i8_ld_tnsr_b(ix1, w_q);                          \
        const char256 l2 = v_i8_ld_tnsr_b(ix2, w_q);                          \
        const char256 l3 = v_i8_ld_tnsr_b(ix3, w_q);                          \
        ACC = v_i8_add_b(ACC,                                                 \
                         v_i8_add_b(v_i8_add_b(l0, l1), v_i8_add_b(l2, l3))); \
    }
                STAGE0_CC(a0)
                STAGE0_CC(a1)
                STAGE0_CC(a2)
                STAGE0_CC(a3)
                STAGE0_CC(a4)
                STAGE0_CC(a5)
                STAGE0_CC(a6)
                STAGE0_CC(a7)
#undef STAGE0_CC
            }
        }

        // one store per work item so the loads cannot be eliminated
        const char256 s = v_i8_add_b(
            v_i8_add_b(v_i8_add_b(a0, a1), v_i8_add_b(a2, a3)),
            v_i8_add_b(v_i8_add_b(a4, a5), v_i8_add_b(a6, a7)));
        const int5 oc = { rb * 256, 0, 0, 0, 0 };
        v_i8_st_tnsr(oc, output, s);
    }
}
