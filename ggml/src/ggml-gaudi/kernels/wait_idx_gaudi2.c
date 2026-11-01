// wait_idx_gaudi2.c — S11 consumer-side ordering chunk over an index list.
//
//   mailbox : {W} i32  the pass's completion-word array (device DRAM) — the
//                      same allocation the in-kernel carrier's sync_wait and
//                      the launcher's slot_base math index into
//   idx     : {N} i32  RAW word indices into `mailbox` that must read >=
//                      `target` before this queue's next chunk may run. Every
//                      entry is a real word — unlike sync_wait's dep_idx there
//                      is no 0 sentinel, because the launcher builds this list
//                      itself; an empty tensor (N = 0) waits on nothing.
//   target  : {1} i32  the pass's completion sequence (S13-B). The image before
//                      S13-B passed the constant 1 and a ring of words that
//                      were re-zeroed every 16 passes; with the sequence form
//                      the same resident words are never cleared (an older
//                      pass left `target - 1` there, which cannot satisfy the
//                      wait). Read once, after an invalidate: the value changes
//                      every pass, and this TPC's data cache may still hold the
//                      previous pass's copy of that word.
//   pub_word: {1} i32  h29 publish-on-behalf: the completion word of the
//                      PREVIOUS chunk on this queue. This kernel runs only
//                      after that chunk retired (its queue is FIFO), so the
//                      store below is the same guarantee a `signal` chunk
//                      bought — and it is done BEFORE the spin, so a queue that
//                      blocks here has already published its predecessor.
//                      Base address 0 (or dims 0) = nothing to publish, which
//                      is the first chunk on a queue in a pass.
//
// Same contract and same card-proven poll idiom as wait_so (a bare ld_g
// serves stale values forever, so cache_invalidate(SW_D) before every poll is
// mandatory — and it is what keeps the spin from being deleted). The
// difference is addressing: wait_so polls a contiguous run of word
// *addresses*, which forces the launcher to push one chunk per dependency op;
// this one walks an index list, so a single chunk can wait on the filtered,
// merged words of every producer a queue depends on. The launcher pushes one
// such chunk per queue: a producer partition on this very queue is already
// ordered (a TPC runs its queue's chunks one at a time), and a word that has
// reached the pass's sequence stays there (nothing re-zeroes the array).
void main(tensor mailbox, tensor idx, tensor target_t, tensor pub_word)
{
    cache_invalidate(SW_D);
    const int target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));

    // h29: publish the chunk that just retired on this queue (sync_gaudi2.h
    // explains why a kernel boundary is enough and the epilogue form is not).
    // A chunk with nothing to publish is bound to the launcher's scratch word
    // (tpc-clang rejects a global-pointer null check).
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
