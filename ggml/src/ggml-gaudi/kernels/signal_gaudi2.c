// signal_gaudi2.c — S11 producer-side completion publish (one word per
// partition of a producer op).
//
//   word  : {1} i32   DEVICE memory: written with `value` when the producer's
//                     data is visible. A consumer queue's wait chunk polls it.
//   value : {1} i32   the pass's completion sequence (S13-B). One resident word
//                     the host rewrites per pass; producers publish `seq` and
//                     consumers wait for `>= seq`, so the completion word never
//                     has to be cleared between passes (that ring-clear DMA and
//                     its 16-deep addressing are what S13-B retires). Before
//                     S13-B the word was the constant 1 and the mailbox was a
//                     ring; `value` then just reads 1 and nothing changes.
//
// Why a kernel and not the QMAN's `msg_long`: a CS is FIFO per queue for
// *dispatch*, but appending a msg_long packet after a chunk's `tpc_execute`
// does not make the write land after the work. Measured on the card (2026-10-28,
// batch mode): a pass holding several ops is incoherent no matter how many
// orderings are added (GGML_GAUDI_BATCH_ALLDEPS included), while the same ops
// in one-op passes are coherent — i.e. every consumer starts while its
// producer is still running, and the mailbox word it waits on is already set
// when it gets there.
//
// A TPC executes its queue's chunks one at a time, so a signal chunk placed
// after the producer's chunk on the *same* queue cannot start until that
// producer kernel has retired. That is the ordering the msg_long packet does
// not give us. The flush is belt and braces for a write-back data cache: it
// pushes this TPC's dirty lines out before the word that announces them.

void main(tensor word, tensor value_t)
{
    // the sequence changes every pass, and this TPC may have cached the word on
    // a previous pass's signal chunk: invalidate before reading it, or the
    // publish would repeat a stale sequence and consumers would pass early
    cache_invalidate(SW_D);
    const int value = s_i32_ld_g(gen_addr((int5) { 0, 0, 0, 0, 0 }, value_t));
    cache_flush();
    __global__ void * addr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    s_i32_st_g(addr, value);
    // the word itself must reach device memory: the consumer polls it with
    // cache_invalidate, and a dirty line in this TPC's cache is not readable
    // from another TPC
    cache_flush();
}
