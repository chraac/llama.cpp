// wait_so_gaudi2.c — spin on device-memory completion words (S11).
//
//   so     : {N} i32   the completion words to poll — DEVICE MEMORY (DRAM or
//                      SRAM), not the sync manager. Each one must reach
//                      `target` (msg_long can only *set*, not increment, so a
//                      multi-partition producer uses one word per queue or
//                      partition and the consumer waits on all of them).
//   target : {1} i32   the value each word must reach
//
// A QMAN command stream is FIFO for *dispatch*, not for engine completion: a
// consumer chunk can start on one TPC while the producer's work is still
// running on another. The queue layer has no "wait for that semaphore" packet,
// so S11 orders dependent chunks by putting this kernel in a chunk of its own
// on the consumer's queue: the TPC executes same-queue chunks in order, so the
// consumer cannot start until this chunk retires, and this chunk retires only
// once the producer has published its words.
//
// Three hardware facts, all measured on the card (2026-10-28):
//
//  * The poll address must be device memory. A TPC scalar load of a sync-
//    manager SOB (0x1000007FFC1xxxxx) is not decodable for TPC traffic and
//    faults the device (`tpc_hbw_rresp_err`, PSOC RAZWI at the 128-byte-
//    aligned address). The descriptor's SO is a QMAN/host completion signal,
//    not a TPC-readable word.
//  * Scalar global loads are cached and the default load does NOT select the
//    data cache, so a bare reload keeps returning the stale value forever
//    (measured: a 5 s spin never observed another TPC's store). `cache_
//    invalidate(SW_D)` before each load is required — the same idiom 1Cat's
//    peer-receive kernel uses.
//  * The invalidate is also what keeps the loop from being deleted: without a
//    side effect the compiler emits prologue + halt and the "wait" returns
//    immediately (the first shipped version did exactly that).
//
// The producer side publishes with a `msg_long` packet appended to its chunk
// after the execute packet; the execute's engine barrier holds the QMAN until
// the TPC is done, so the write lands after the work. An engine packet
// (`lin_dma`) on a TPC queue does not run — the queue is bound to its engine.
void main(tensor so, tensor target_t)
{
    // the target is the pass's sequence (S13-B) and changes every pass; this
    // TPC may hold the previous pass's copy in its data cache, so refresh it
    // before the single read (the pre-S13-B form passed a constant 1)
    cache_invalidate(SW_D);
    const int target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));
    const int words  = get_dim_size(so, 0);

    for (int i = 0; i < words; ++i)
    {
        __global__ void * addr = gen_addr((int5) {i, 0, 0, 0, 0}, so);
        // ~2^30 loads: long enough that no real producer takes that long,
        // short enough that a bug cannot spin forever.
        for (int spin = 0; spin < (1 << 30); ++spin)
        {
            cache_invalidate(SW_D);
            if (s_i32_ld_g(addr) >= target)
            {
                break;
            }
        }
    }
}
