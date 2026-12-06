// signal_const_gaudi2.c — S11 producer-side completion publish, constant flag
// (h1317 Item 10).
//
//   word    : {1} i32  DEVICE memory: the producer's completion word. A
//                      consumer queue's wait chunk polls it.
//   value_t : {1} i32  bound and UNREAD. The const protocol publishes the
//                      constant 1 instead of the pass sequence: the entire point
//                      is to take the sequence read OFF the device ordering path.
//                      §11.220: the shipped `signal`'s invalidate-then-load of
//                      the sequence returned a wrong value (0 or the previous
//                      sequence) on some passes, and the store faithfully
//                      published it back, wedging the closer wait.
//
// Selected by GGML_GAUDI_BATCH_PUBLISH_CONST for every publish chunk that writes
// a MAILBOX word (the tail / per-partition signals and the witness chunks). The
// closer signal — the one that mirrors the sequence into the host completion
// page — keeps the shipped `signal`, because the host waits on that page for the
// pass sequence and that read is not on the ordering path.
//
// The leading flush pushes a predecessor's dirty lines out before the store; the
// trailing flush pushes this store to device memory so another TPC polling the
// word with cache_invalidate sees it (the same idiom as signal_gaudi2.c, minus
// the load).

void main(tensor word, tensor value_t)
{
    // push any dirty line the predecessor left behind out first
    cache_flush();
    __global__ void * addr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    s_i32_st_g(addr, 1);
    // the word must reach device memory: the consumer polls it with
    // cache_invalidate, and a dirty line in this TPC's cache is not readable
    // from another TPC
    cache_flush();
}
