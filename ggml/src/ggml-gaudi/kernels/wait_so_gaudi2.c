// wait_so_gaudi2.c — spin on a device-memory completion word (S11).
//
//   so     : {1} i32   the completion word to poll — DEVICE MEMORY (DRAM or
//                      SRAM), not the sync manager
//   target : {1} i32   the value it must reach
//
// A QMAN command stream is FIFO for *dispatch*, not for engine completion: a
// consumer chunk can start on one TPC while the producer's work is still
// running on another. The queue layer has no "wait for that semaphore" packet,
// so S11 orders dependent chunks by putting this kernel in a chunk of its own
// on the consumer's queue: the TPC executes same-queue chunks in order, so the
// consumer cannot start until this chunk retires, and this chunk retires only
// once the producer's completion word has been published.
//
// Two hardware facts, both measured on the card (2026-10-28):
//
//  * The poll address must be device memory. A TPC scalar load of a sync-
//    manager SOB (0x1000007FFC1xxxxx) is not decodable for TPC traffic and
//    faults the device (`tpc_hbw_rresp_err`, PSOC RAZWI at the 128-byte-
//    aligned address). The descriptor's SO is a QMAN/host completion signal,
//    not a TPC-readable word — the producer side must publish DRAM/SRAM.
//  * Scalar global loads are cached and the default load does NOT select the
//    data cache, so a bare reload keeps returning the stale value forever
//    (measured: a 5 s spin never observed another TPC's store). `cache_
//    invalidate(SW_D)` before each load is required — the same idiom 1Cat's
//    peer-receive kernel uses. It also gives the loop a side effect, which is
//    what keeps the compiler from deleting it (without either this or a
//    volatile counter, the whole spin compiles away to prologue + halt).
void main(tensor so, tensor target_t)
{
    const int         target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));
    __global__ void * addr   = gen_addr((int5) {0, 0, 0, 0, 0}, so);

    // ~2^30 loads: long enough that no real producer takes that long, short
    // enough that a bug cannot spin forever.
    for (int spin = 0; spin < (1 << 30); ++spin)
    {
        cache_invalidate(SW_D);
        if (s_i32_ld_g(addr) >= target)
        {
            break;
        }
    }
}
