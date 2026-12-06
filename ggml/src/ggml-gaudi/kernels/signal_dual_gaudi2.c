// signal_dual_gaudi2.c — S11 producer-side completion publish, with a SECOND
// store of the same value into a spare word (h1317 Item 9).
//
//   word    : {1} i32  DEVICE memory: written with `value` when the producer's
//                      data is visible. A consumer queue's wait chunk polls it.
//   word2   : {1} i32  a spare word (op 0 slot 21, a different cache line from
//                      slot 0): the SAME value is stored here too. The host
//                      reads it after a mailbox miss to separate "the load
//                      returned 0" from "the store into slot 0 was lost/zeroed
//                      after the fact": slot 21 = expected with slot 0 = 0
//                      means the load was fine and slot 0's store was clobbered;
//                      both 0 means the load was bad or both stores were lost.
//   value_t : {1} i32  the pass's completion sequence (S13-B). One resident word
//                      the host rewrites per pass; producers publish `seq` and
//                      consumers wait for `>= seq`.
//
// This is signal_gaudi2.c with ONE change: the value it loaded is stored into
// `word` and then into `word2`, each store followed by a flush. The read is the
// shipped one (`cache_invalidate(SW_D)` then load). The second store target is
// not touched by the next chunk on this queue, so a store clobbered on slot 0's
// cache line leaves slot 21 intact.

void main(tensor word, tensor word2, tensor value_t)
{
    // the sequence changes every pass, and this TPC may have cached the word on
    // a previous pass's signal chunk: invalidate before reading it, or the
    // publish would repeat a stale sequence and consumers would pass early
    cache_invalidate(SW_D);
    const int value = s_i32_ld_g(gen_addr((int5) { 0, 0, 0, 0, 0 }, value_t));

    // publish on the producer's own word first, exactly as the shipped signal
    cache_flush();
    __global__ void * addr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    s_i32_st_g(addr, value);
    cache_flush();

    // then the witness copy into the spare word
    __global__ void * addr2 = gen_addr((int5) { 0, 0, 0, 0, 0 }, word2);
    s_i32_st_g(addr2, value);
    cache_flush();
}
