// wait_idx_const_gaudi2.c — S11 consumer-side ordering chunk over an index
// list, with the target READ removed (h1317 Item 10).
//
// This is wait_idx_gaudi2.c with ONE change: it never reads `target_t`. The
// constant 1 is used wherever the target was used — the publish-on-behalf
// prologue (when `pub_word` has a non-zero dim) stores 1, and the spin compares
// against 1. The per-word spin's OWN cache_invalidate + load of the mailbox word
// stays exactly as shipped (that read is the ordering signal, not the sequence).
//
// Selected by GGML_GAUDI_BATCH_PUBLISH_CONST for every wait_idx chunk on the
// device ordering path. The shipped wait_idx reads the pass sequence as its
// target with the same invalidate-then-load idiom §11.220 faulted for the tail
// signal; removing that read keeps a stale/wrong sequence off the ordering path.
// The mailbox words this chunk polls have been zeroed before the pass and are
// set to 1 by the signal_const publishes, so `>= 1` is the correct test.
//
//   mailbox : {W} i32  the pass's completion-word array (device DRAM)
//   idx     : {N} i32  RAW word indices into `mailbox` that must read >= 1
//                      before this queue's next chunk may run. N = 0 waits on
//                      nothing.
//   target_t: {1} i32  bound and UNREAD.
//   pub_word: {1} i32  h29 publish-on-behalf: the completion word of the
//                      PREVIOUS chunk on this queue; published with the
//                      constant 1. Base address 0 (or dims 0) = nothing to
//                      publish.
void main(tensor mailbox, tensor idx, tensor target_t, tensor pub_word)
{
    // h29: publish the chunk that just retired on this queue, with the constant
    // flag. A chunk with nothing to publish is bound to the launcher's scratch
    // word (tpc-clang rejects a global-pointer null check).
    if (get_dim_size(pub_word, 0) != 0)
    {
        __global__ void * pub_addr = gen_addr((int5) {0, 0, 0, 0, 0}, pub_word);
        cache_flush();
        s_i32_st_g(pub_addr, 1);
        cache_flush();
    }

    const int n = get_dim_size(idx, 0);

    for (int i = 0; i < n; ++i)
    {
        const int w = s_i32_ld_g(gen_addr((int5) {i, 0, 0, 0, 0}, idx));
        __global__ void * addr = gen_addr((int5) {w, 0, 0, 0, 0}, mailbox);
        // ~2^30 polls: long enough that no real producer takes that long,
        // short enough that a bug cannot spin forever.
        for (int spin = 0; spin < (1 << 30); ++spin)
        {
            cache_invalidate(SW_D);
            if (s_i32_ld_g(addr) >= 1)
            {
                break;
            }
        }
    }
}
