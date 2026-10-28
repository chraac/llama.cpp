// signal_gaudi2.c — S11 producer-side completion publish (one word per
// partition of a producer op).
//
//   word : {1} i32   DEVICE memory: set to 1 when the producer's data is
//                    visible. A consumer queue's wait chunk (wait_so) polls it.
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

void main(tensor word)
{
    cache_flush();
    __global__ void * addr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    s_i32_st_g(addr, 1);
    // the word itself must reach device memory: the consumer polls it with
    // cache_invalidate, and a dirty line in this TPC's cache is not readable
    // from another TPC
    cache_flush();
}
