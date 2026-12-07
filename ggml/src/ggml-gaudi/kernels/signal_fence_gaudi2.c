// signal_fence_gaudi2.c — S11 producer-side completion publish with the
// vendor's explicit TPC fence after the store (h1317 Item 12d).
//
// Isolation (2026-12-07, h1317 Item 12d): CLEARED in the h1222 rung -- u19
// (this kernel alone) and u20 (this kernel then the shipped wait_idx, two
// lists on qid 20) are both EXACT 30/30 with no device fault.
//
// Production (2026-12-07, h1317 Item 13): ran in the production scal pass
// (GGML_GAUDI_BATCH_SIGNAL_FENCE=1) with NO device fault, and it does NOT fix
// the pass-7 stall -- the stall reproduces with the identical signature
// (mailbox word 0 = 0). The fence is not the missing piece.
//
// The body is byte-for-byte signal_gaudi2.c except that the store is followed
// by the vendor fence idiom used by Synapse/1Cat kernels after a store whose
// visibility a later global read depends on:
//
//     aso(SW_INC|SW_VPU);
//     aso(SW_DEC|SW_SPU);
//
// (evidence: 1Cat-VLLM-Gaudi csrc/deepseek_v41_unique/kernels/"Vector stores
// followed by global reads require an explicit TPC fence" — the same pair the
// vendor kernels use.)
//
//   word    : {1} i32   DEVICE memory: written with `value` when the producer's
//                       data is visible. A consumer queue's wait chunk polls it.
//   value_t : {1} i32   the pass's completion sequence (S13-B).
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
    // h1317 Item 12d: the vendor's explicit TPC fence between the vector store
    // and a later global read (Synapse/1Cat put this after a store a dependent
    // read consumes).
    aso(SW_INC|SW_VPU);
    aso(SW_DEC|SW_SPU);
    // the word itself must reach device memory: the consumer polls it with
    // cache_invalidate, and a dirty line in this TPC's cache is not readable
    // from another TPC
    cache_flush();
}
