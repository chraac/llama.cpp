// seq_advance_gaudi2.c — the device-advanced pass sequence (launch queue depth
// 2).
//
//   word : {1} i32   DEVICE memory: the single pass-sequence word every wait
//                     and signal chunk reads (the args page's [0], or the
//                     BATCH_SEQ_DEVICE buffer). This chunk loads it, adds one
//                     and stores it back.
//
// Placement: the launcher appends this chunk AFTER the pass's closer signal on
// the closer's queue. The closer's wait_idx already spun on every queue's last
// published word, so every chunk of the pass that reads the sequence word (an
// op chunk's publish-on-behalf prologue, a wait_idx target read, a tail signal)
// has finished before the closer wait completed; the closer signal then reads
// the old value for the host page, and this chunk runs last on the same FIFO
// queue, so it cannot race a read. The per-launch barrier bracket keeps the next
// pass from starting before this chunk (and the whole program) completes, so the
// next pass's chunks read the advanced value.
//
// The invalidate before the load and the flush after the store are the same
// idiom signal_gaudi2.c uses: a TPC's scalar data cache serves stale values
// forever without cache_invalidate(SW_D), and another TPC polling the word
// (cache_invalidate) does not see a dirty line, so the store must be flushed.
// The arithmetic is integer: the sequence is a 32-bit count, not a float, and
// the wait compares it with `>=`.

void main(tensor word)
{
    // this TPC may hold the previous pass's copy of the word in its data cache
    cache_invalidate(SW_D);
    const int value = s_i32_ld_g(gen_addr((int5) { 0, 0, 0, 0, 0 }, word));
    cache_flush();
    __global__ void * addr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    s_i32_st_g(addr, value + 1);
    // the advanced word must reach device memory: the next pass's chunks poll
    // it with cache_invalidate, and a dirty line in this TPC's cache is not
    // readable from another TPC
    cache_flush();
}
