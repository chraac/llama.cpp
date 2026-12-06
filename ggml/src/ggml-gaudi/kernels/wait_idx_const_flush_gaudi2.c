// wait_idx_const_flush_gaudi2.c — S11 consumer-side ordering chunk over an
// index list, with the target READ removed AND a cache flush before the
// invalidate that precedes each poll (h1317 Item 11).
//
// HAZARD (2026-12-07, h1317 Item 11 arm B): this kernel FAULTED THE DEVICE at
// pass 0 of the production scal pass — `tpc_hbw_rresp_err`, `tpc_lbw_bresp_err`,
// `TPC_0-RAZWI … captured address 0x1000007FFBBF9500`, `tpc_illegal_instruction`,
// `PMMU page fault on va 0x0`, driver reset. Its two parents (wait_idx_const,
// wait_idx_flush) each ran fault-free. The cause is NOT established. Do not
// select it in a production pass (GGML_GAUDI_BATCH_PUBLISH_CONST together with
// GGML_GAUDI_BATCH_WAIT_FLUSH); isolate it in the h1222 rung first.
//
// This is wait_idx_const_gaudi2.c with ONE change: the first operation is
// `cache_flush();`. It combines the two single-change variants of Items 9
// and 10 for the case where BOTH knobs are set:
//   * wait_idx_const (Item 10) takes the sequence READ off the ordering path
//     (publish-on-behalf stores 1; the spin compares against 1);
//   * wait_idx_flush (Item 9) flushes the TPC's dirty lines BEFORE the
//     invalidate that precedes the target read, so a signal chunk's
//     just-issued store cannot be dropped by that invalidate.
//
// The leading flush is the whole of this kernel's change: everything else —
// the signature, the publish-on-behalf prologue (constant 1), the per-word
// spin (invalidate then load, compare >= 1) — is byte-for-byte
// wait_idx_const_gaudi2.c. Selected for the closer wait by
// GGML_GAUDI_BATCH_PUBLISH_CONST + GGML_GAUDI_BATCH_WAIT_FLUSH together.
//
//   mailbox : {W} i32  the pass's completion-word array (device DRAM)
//   idx     : {N} i32  RAW word indices into `mailbox` that must read >= 1
//                      before this queue's next chunk may run. N = 0 waits on
//                      nothing.
//   target_t: {1} i32  bound and UNREAD.
//   pub_word: {1} i32  h29 publish-on-behalf: published with the constant 1.
//                      Base address 0 (or dims 0) = nothing to publish.
void main(tensor mailbox, tensor idx, tensor target_t, tensor pub_word)
{
    // h1317 Item 11: flush this TPC's dirty lines BEFORE invalidating, so a
    // signal chunk's just-issued store cannot be dropped by the invalidate.
    cache_flush();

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
