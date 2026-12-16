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
//
// Exact completion semantics of the split pair:
//   * the spin uses the shipped wait_idx poll idiom (cache_invalidate(SW_D)
//     before every load; a bare ld_g serves stale values forever), and the
//     order of the waits is the index-list order;
//   * the publish reads the same sequence word the shipped `signal` chunk
//     read (the mailbox words and the host page carry the same sequence),
//     flushes before the store and flushes again after it so the host's
//     volatile load observes the store (signal_gaudi2.c);
//   * the store sits after the whole spin loop, so a pass whose words have
//     not all landed can never satisfy the host's wait early.
//
// This kernel has no publish-on-behalf prologue: the closer passes carry = 0
// and its predecessor (the queue's tail signal) is an independent chunk.
void main(tensor mailbox, tensor idx, tensor target_t, tensor word)
{
    cache_invalidate(SW_D);
    const int target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));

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
