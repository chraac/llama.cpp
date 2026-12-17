// closer_fused_gaudi2.c — h1372 candidate C1: the pass closer as ONE TPC
// launch. Fuses the two shipped closer chunks (wait_idx_gaudi2.c followed on
// the same FIFO queue by signal_gaudi2.c writing the host completion page):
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
//   pub_word: {1} i32  h1382 (C-C) publish-on-behalf: the closer queue's own
//                      pending completion word (what the tail signal chunk
//                      this launch replaces would have published). This chunk
//                      is FIFO behind that queue's last op, so storing
//                      `target` here in the prologue is the same guarantee a
//                      `signal` chunk bought; it runs BEFORE the spin, so a
//                      closer blocked on another queue has already published.
//                      An EMPTY record (dims 0, the launcher's shipped C1
//                      binding) = nothing to publish.
//   rrmode  : {1} i32  h1383 (C-B): a non-empty marker (only its dim0 is read;
//                      the word is never loaded) selecting the round-robin
//                      poll over all `idx` words. An EMPTY record (dims 0) =
//                      the shipped serial word 0..N spin, unchanged.
//
// Exact completion semantics of the split pair (C1): the spin uses the shipped
// wait_idx poll idiom (cache_invalidate(SW_D) before every load; a bare ld_g
// serves stale values forever), and the publish reads the same sequence word
// the shipped `signal` chunk read (the mailbox words and the host page carry
// the same sequence), flushes before the store and flushes again after it so
// the host's volatile load observes the store (signal_gaudi2.c); the store
// sits after the whole spin loop, so a pass whose words have not all landed
// can never satisfy the host's wait early.
//
// With both optional records empty this kernel behaves exactly as the pre-
// h1382 factory: the prologue is skipped and the serial loop runs. The new
// records are runtime descriptor fields, not a compile-time rename.
void main(tensor mailbox, tensor idx, tensor target_t, tensor word, tensor pub_word, tensor rrmode)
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
    if (get_dim_size(rrmode, 0) != 0)
    {
        // h1383 (C-B): round-robin over all n words so the slowest producer is
        // observed within one pass of the word list instead of only after the
        // earlier words retire. Each round polls every word once (invalidate +
        // load) and counts the words at/above target; done when a whole round
        // observes all n. Words only advance during the pass (sequence form),
        // so a word seen done stays done. The 2^30 bound is the same guard as
        // the serial loop, now over whole rounds.
        for (int spin = 0; spin < (1 << 30); ++spin)
        {
            int done = 0;
            for (int i = 0; i < n; ++i)
            {
                const int w = s_i32_ld_g(gen_addr((int5) {i, 0, 0, 0, 0}, idx));
                __global__ void * addr = gen_addr((int5) {w, 0, 0, 0, 0}, mailbox);
                cache_invalidate(SW_D);
                if (s_i32_ld_g(addr) >= target)
                {
                    done++;
                }
            }
            if (done == n)
            {
                break;
            }
        }
    }
    else
    {
        // Shipped C1 serial wait: word 0..N, each spun to target before the
        // next. Unchanged for an empty rrmode record.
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

    // Every waited word has reached this pass's sequence (or the list was
    // empty): publish the sequence into the host completion page.
    __global__ void * out = gen_addr((int5) {0, 0, 0, 0, 0}, word);
    cache_flush();
    s_i32_st_g(out, target);
    cache_flush();
}
