// signal_retry_gaudi2.c — S11 producer-side completion publish, with a bounded
// retry on a zero read (h1317 Item 8).
//
//   word    : {1} i32  DEVICE memory: written with `value` when the producer's
//                      data is visible. A consumer queue's wait chunk polls it.
//   value_t : {1} i32  the pass's completion sequence (S13-B). One resident word
//                      the host rewrites per pass; producers publish `seq` and
//                      consumers wait for `>= seq`.
//
// This is signal_gaudi2.c with ONE change: the read of `value_t` is retried
// while it returns 0, so a bad first read cannot publish 0.
//
// Why 0 is never a valid sequence, hence never a valid value to publish:
//   * the arena regime (GGML_GAUDI_IMG_ARENA, the default) publishes a per-pass
//     SEQUENCE held in `batch_seq_`, which starts at 1 and only increments
//     (gaudi-launch-hlthunk.cpp: `batch_seq_++; memcpy(args_page_, &batch_seq_)`);
//   * the non-arena (per-op) regime publishes the constant 1.
// So on every pass the word holds a positive value and only ever grows. A read
// of 0 is therefore always a stale/incoherent read of the line, never the
// sequence, and re-reading cannot change a real answer into a worse one.
//
// The production tail signal reads with `cache_invalidate(SW_D); v = ld_g;` and
// on some passes stored 0 where the line held the sequence (mme-code-research
// §11.216); the store lands (the slot is its only writer) and a later reader of
// the same line is correct, so the read itself is what returned 0. A retry that
// re-issues the invalidate-then-load, with a different access between tries, is
// the smallest change that can publish the value the line actually holds.
//
// The delay between tries is a harmless invalidate + load of `word` (the
// mailbox slot this chunk will publish) — the same line another writer owns on
// a previous pass — so a retry is not issued in the same instant as the failed
// read. The load is kept live by a comparison against a sentinel no pass
// sequence can take (the sequence is a bounded positive counter).

void main(tensor word, tensor value_t)
{
    __global__ void * waddr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    __global__ void * vaddr = gen_addr((int5) { 0, 0, 0, 0, 0 }, value_t);

    cache_invalidate(SW_D);
    int value = s_i32_ld_g(vaddr);

    // up to 8 tries total (the first load above, then at most 7 retries). Break
    // as soon as the line yields the non-zero sequence.
    for (int tries = 1; value == 0 && tries < 8; ++tries)
    {
        // bounded delay: invalidate + load of the mailbox slot this chunk
        // publishes (harmless; the slot is not the sequence).
        cache_invalidate(SW_D);
        const int probe = s_i32_ld_g(waddr);
        if (probe == 0x5A5A5A5A)
        {
            // unreachable: a pass sequence is a positive counter, never this.
            value = probe;
        }
        cache_invalidate(SW_D);
        value = s_i32_ld_g(vaddr);
    }

    cache_flush();
    s_i32_st_g(waddr, value);
    // the word itself must reach device memory: the consumer polls it with
    // cache_invalidate, and a dirty line in this TPC's cache is not readable
    // from another TPC
    cache_flush();
}
