// signal_selfwitness_gaudi2.c — S11 producer-side completion publish that
// reads its OWN store back and copies what it read into a spare word
// (h1317 Item 11).
//
//   word    : {1} i32  DEVICE memory: written with `value` when the producer's
//                      data is visible. A consumer queue's wait chunk polls it.
//   word2   : {1} i32  a spare word (op 0 slot 21, a different cache line from
//                      slot 0): the value the chunk READ BACK from `word` after
//                      its own store is copied here. The host pre-writes this
//                      word to 0x5A5A5A5A before the pass and reads it after a
//                      mailbox miss:
//                        21 = sequence, 0 = sequence → the store lands and
//                            survives an invalidate; the fault is the wait's read.
//                        21 = 0,         0 = 0        → the store was dropped
//                            (or read back as 0), i.e. it did not reach memory.
//                        21 = 0x5A5A5A5A                → the chunk did not execute.
//   value_t : {1} i32  the pass's completion sequence (read as shipped).
//
// Three tensors — the same count as signal_dual_gaudi2.c, the shape that ran
// clean on the card (the four-tensor sentinel faulted, §11.221). Selected by
// GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS for every publish chunk that writes a
// MAILBOX word; the closer signal (its word is the host mirror page) keeps the
// shipped `signal`.

void main(tensor word, tensor word2, tensor value_t)
{
    // the shipped read of the sequence: invalidate before loading, or this TPC
    // may repeat a stale sequence from a previous pass
    cache_invalidate(SW_D);
    const int value = s_i32_ld_g(gen_addr((int5) { 0, 0, 0, 0, 0 }, value_t));

    // the shipped publish: store the value into `word`, then flush it out
    cache_flush();
    __global__ void * addr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    s_i32_st_g(addr, value);
    cache_flush();

    // self-witness: invalidate, read the word back, flush
    cache_invalidate(SW_D);
    const int back = s_i32_ld_g(gen_addr((int5) { 0, 0, 0, 0, 0 }, word));
    cache_flush();

    // copy what was read into the spare word and flush it out
    __global__ void * addr2 = gen_addr((int5) { 0, 0, 0, 0, 0 }, word2);
    s_i32_st_g(addr2, back);
    cache_flush();
}
