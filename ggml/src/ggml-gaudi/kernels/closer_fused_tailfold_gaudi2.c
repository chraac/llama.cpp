// closer_fused_tailfold_gaudi2.c — h1382 candidate C-C: the fused pass closer
// with publish-on-behalf. Its own ELF (one function, one allocation) so the
// shipped closer_fused_gaudi2.c stays byte-identical: h1383 measured the
// shipped kernel's image size as a per-pass launch cost (10.3 KB vs 5.8 KB
// cost 3.1 % tg256), so variants must not grow it — they get their own ELF.
//
//   mailbox : {W} i32  the pass's completion-word array (device DRAM) — the
//                      same flat mailbox wait_idx polls.
//   idx     : {N} i32  RAW word indices into `mailbox` that must reach
//                      `target` before the host page is written. Each queue's
//                      LAST published word is one entry. An empty list (N = 0)
//                      waits on nothing: the page is written immediately
//                      (every word observed vacuously), the same completion
//                      semantics as a skipped wait chunk.
//   target  : {1} i32  the pass's completion sequence (S13-B), read once after
//                      an invalidate (it changes every pass and this TPC's
//                      data cache may hold the previous pass's copy).
//   word    : {1} i32  the host-mapped completion page word (mirror_page_.
//                      host_va). Written with `target` ONLY AFTER every word
//                      in `idx` has been observed >= target.
//   pub_word: {1} i32  publish-on-behalf: the closer queue's own pending
//                      completion word (what the tail signal chunk this launch
//                      replaces would have published). This chunk is FIFO
//                      behind that queue's last op, so storing `target` here in
//                      the prologue is the same guarantee a `signal` chunk
//                      bought; it runs BEFORE the spin, so a closer blocked on
//                      another queue has already published. An EMPTY record
//                      (dims 0) skips the prologue.
//
// Exact completion semantics (C1 plus the prologue): the spin uses the shipped
// wait_idx poll idiom (cache_invalidate(SW_D) before every load; a bare ld_g
// serves stale values forever), the wait order is the index-list order, and
// the publish reads the same sequence word the shipped `signal` chunk read
// (the mailbox words and the host page carry the same sequence), flushes
// before the store and flushes again after it so the host's volatile load
// observes the store (signal_gaudi2.c); the store sits after the whole spin
// loop, so a pass whose words have not all landed can never satisfy the host's
// wait early.
void main(tensor mailbox, tensor idx, tensor target_t, tensor word, tensor pub_word)
{
    cache_invalidate(SW_D);
    const int target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));

    // h1382 (C-C): publish-on-behalf prologue, the wait_idx_gaudi2.c idiom. A
    // chunk with nothing to publish is bound an EMPTY record (dims 0), the
    // cheap skip tpc-clang requires in place of a null-pointer check.
    if (get_dim_size(pub_word, 0) != 0)
    {
        __global__ void * pub_addr = gen_addr((int5) {0, 0, 0, 0, 0}, pub_word);
        cache_flush();
        s_i32_st_g(pub_addr, target);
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
            if (s_i32_ld_g(addr) >= target)
            {
                break;
            }
        }
    }

    // Every waited word has reached this pass's sequence (or the list was
    // empty): publish the sequence into the host completion page.
    __global__ void * out = gen_addr((int5) {0, 0, 0, 0, 0}, word);
    cache_flush();
    s_i32_st_g(out, target);
    cache_flush();
}
