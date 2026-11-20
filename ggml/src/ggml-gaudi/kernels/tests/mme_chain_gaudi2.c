// mme_chain_gaudi2.c — h572 probe: the TPC producer that writes the MME's B
// operand with a deterministic value.
//
// TEST PROBE. Not a ggml op, no production ELF, no entry_points/kernel_blobs.h
// entry. Loaded by name (the loader opens <name>_gaudi2.o from
// GGML_GAUDI_KERNEL_PATH) and driven by the `mme_chain` rung of gaudi-bringup.
//
// WHAT IT DOES. Writes the f16 scalar staged in `bit` (the driver stages 2.0)
// into every element of `output` {N, K}, dim 0 (N) fastest — the MME B operand
// view. The whole tile is the same constant, so the fill is layout-invariant:
// the point is not the pattern's shape but that the MME's C reveals WHICH buffer
// the engine read. The driver pre-stages B with a -1.0 sentinel, so C = 1536.0
// (A=3.0, B=2.0, 256 MACs) proves the MME read the TPC's 2.0 and C = -768.0
// proves it read the sentinel.
//
// A 128-lane f16 store lands 128 CONSECUTIVE dim0 elements (rows) at one k, so
// the walk is (row-block of 128, k): index_space[0] = N/128, index_space[1] = K.

#include "sync_gaudi2.h"

void main(tensor bit, tensor output, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_publish_behalf(dep_idx, word);  // h29: publish the previous chunk's word (on behalf)

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    // the value to fill, one f16 (staged 2.0 by the driver), broadcast to 128 lanes
    const half128 v = v_f16_ld_tnsr_b((int5) {0, 0, 0, 0, 0}, bit);

    for (int rb = start[0]; rb < end[0]; ++rb)
    {
        const int row0 = rb * 128;
        for (int k = start[1]; k < end[1]; ++k)
        {
            v_f16_st_tnsr((int5) {row0, k, 0, 0, 0}, output, v);
        }
    }
}
