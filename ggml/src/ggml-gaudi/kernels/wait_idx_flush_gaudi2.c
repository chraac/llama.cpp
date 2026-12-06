// wait_idx_flush_gaudi2.c — S11 consumer-side ordering chunk over an index
// list, opening with a cache flush before the invalidate that precedes the
// target read (h1317 Item 9).
//
// This is wait_idx_gaudi2.c with ONE change: the first operation is
// `cache_flush();`, before the `cache_invalidate(SW_D)` that precedes the
// target read. Everything else — the signature, the publish-on-behalf
// prologue, the per-word spin — is identical. A flush before the invalidate is
// the candidate fix for a store into the tail signal's mailbox word that the
// next chunk's invalidate races; the kernel is selected by
// GGML_GAUDI_BATCH_WAIT_FLUSH for the closer wait.
//
//   mailbox : {W} i32  the pass's completion-word array (device DRAM)
//   idx     : {N} i32  RAW word indices into `mailbox` that must read >=
//                      `target` before this queue's next chunk may run
//   target  : {1} i32  the pass's completion sequence (S13-B)
//   pub_word: {1} i32  h29 publish-on-behalf: the completion word of the
//                      PREVIOUS chunk on this queue (base 0 or dims 0 = none)
void main(tensor mailbox, tensor idx, tensor target_t, tensor pub_word)
{
    // h1317 Item 9: flush this TPC's dirty lines BEFORE invalidating, so a
    // signal chunk's just-issued store cannot be dropped by the invalidate.
    cache_flush();
    cache_invalidate(SW_D);
    const int target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));

    // h29: publish the chunk that just retired on this queue (sync_gaudi2.h
    // explains why a kernel boundary is enough and the epilogue form is not).
    if (get_dim_size(pub_word, 0) != 0)
    {
        __global__ void * pub_addr = gen_addr((int5) {0, 0, 0, 0, 0}, pub_word);
        cache_flush();
        s_i32_st_g(pub_addr, target);
        cache_flush();
    }

    const int n      = get_dim_size(idx, 0);

    for (int i = 0; i < n; ++i)
    {
        const int w = s_i32_ld_g(gen_addr((int5) {i, 0, 0, 0, 0}, idx));
        __global__ void * addr = gen_addr((int5) {w, 0, 0, 0, 0}, mailbox);
        // ~2^30 polls: long enough that no real producer takes that long,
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
