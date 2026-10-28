// wait_so_gaudi2.c — spin until a sync-object reaches a target (S11).
//
//   so     : {1} i32   the SOB word to poll (a sync-manager address)
//   target : {1} i32   the value it must reach
//
// A QMAN command stream is FIFO for *dispatch*, not for engine completion: a
// consumer chunk can start on one TPC while the producer's work is still
// running on another. The queue layer has no "wait for that semaphore" packet,
// so S11 orders dependent chunks by putting this kernel in a chunk of its own
// and relying on the execute packet's engine barrier: the CP holds the next
// chunk until this one retires, and this one retires only once the producer's
// partitions have all incremented the SOB.
//
// The SO lives in the sync manager, which is not cached memory: a plain
// scalar load observes each increment (the same assumption the completion DB
// and 1Cat's mailbox spins make). The loop is bounded so a lost increment
// turns into a slow chunk rather than a wedged TPC.

void main(tensor so, tensor target_t)
{
    const int target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));

    // ~2^30 loads: long enough that no real producer takes that long, short
    // enough that a bug cannot spin forever.
    for (int i = 0; i < (1 << 30); ++i)
    {
        if (s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, so)) >= target)
        {
            break;
        }
    }
}
