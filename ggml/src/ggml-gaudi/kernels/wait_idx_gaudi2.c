// wait_idx_gaudi2.c — S11 consumer-side ordering chunk over an index list.
//
//   mailbox : {W} i32  the pass's completion-word ring (device DRAM) — the
//                      same allocation the in-kernel carrier's sync_wait and
//                      the launcher's slot_base math index into
//   idx     : {N} i32  RAW word indices into `mailbox` that must read >= 1
//                      before this queue's next chunk may run. Every entry is
//                      a real word — unlike sync_wait's dep_idx there is no
//                      0 sentinel, because the launcher builds this list
//                      itself; an empty tensor (N = 0) waits on nothing.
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
// reached 1 stays 1 for the rest of the pass (the ring is re-zeroed only
// after the pass retires).
void main(tensor mailbox, tensor idx)
{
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
