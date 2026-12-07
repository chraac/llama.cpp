// wait_idx_rstpref_gaudi2.c — S11 consumer-side ordering chunk over an index
// list, with Synapse's data-prefetcher-reset invalidate (h1317 Item 19).
//
// This is wait_idx_gaudi2.c with exactly ONE change: every
// `cache_invalidate(SW_D)` becomes `cache_invalidate(SW_D | SW_RST_D_PREF)` —
// the invalidate before the target read and the one in the per-word poll loop.
// Signature, publish-on-behalf prologue, index list and spin bound are
// identical.
//
// Source of the idiom: llama.cpp-hpu's Synapse TPC common header
// (ggml/src/ggml-synapse/tpc/syn_common.h:201-202), "scalar loads go through a
// data cache that is not coherent with vector stores", whose
// scalar_cache_reset() is `cache_invalidate(SW_D | SW_RST_D_PREF)`. The flag is
// the TPC compiler's builtin enum (tpc-clang 2.7.33: SW_D = 0x1 << 1,
// SW_RST_D_PREF = 0x1 << 4; cache_invalidate takes the flag mask).
//
// OPT-IN: selected for the closer wait by GGML_GAUDI_BATCH_WAIT_RSTPREF only;
// the shipped wait_idx keeps cache_invalidate(SW_D) and every existing byte is
// unchanged.
//
//   mailbox : {W} i32  the pass's completion-word array (device DRAM)
//   idx     : {N} i32  RAW word indices into `mailbox` that must read >=
//                      `target` before this queue's next chunk may run
//   target  : {1} i32  the pass's completion sequence (S13-B)
//   pub_word: {1} i32  h29 publish-on-behalf: the completion word of the
//                      PREVIOUS chunk on this queue (base 0 or dims 0 = none)
void main(tensor mailbox, tensor idx, tensor target_t, tensor pub_word)
{
    cache_invalidate(SW_D | SW_RST_D_PREF);
    const int target = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, target_t));

    // h29: publish the chunk that just retired on this queue.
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
            cache_invalidate(SW_D | SW_RST_D_PREF);
            if (s_i32_ld_g(addr) >= target)
            {
                break;
            }
        }
    }
}
