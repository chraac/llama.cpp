// sync_gaudi2.h — in-kernel S11 ordering (batch mode).
//
// The launcher normally orders a batch pass with dedicated chunks: a `signal`
// chunk publishes a per-partition completion word, a `wait_so` chunk spins on
// the words of the ops a consumer depends on. Both cost a whole chunk (and a
// TPC launch) per partition, which on the card was 38 % of decode time — the
// same graph with no ordering chunks runs 39.9 t/s instead of 28.8.
//
// So the two halves move into the kernels themselves. Every dispatched kernel
// takes three extra descriptors, appended by the launcher after the op's own
// tensors:
//
//   mailbox : {W} i32  the pass's completion-word ring, in device DRAM. Only
//                      its base address is used: the kernel indexes it.
//   dep_idx  : {N} i32  indices into `mailbox` of the words this op must see
//                      before it touches its inputs (N = 0 -> no wait)
//   word     : {1} i32  index-0 tensor for this partition's own completion
//                      word; set to 1 when the partition is done (dims 0 ->
//                      no publish — that is the per-op path)
//
// Indices rather than addresses on purpose: the ring lives above 4 GB, and a
// 32-bit index keeps both loads scalar. A record the launcher leaves zeroed has
// dim0 = 0, so both helpers compile to a fast skip there (the per-op path).
//
// Keep in sync with `kernels/CMakeLists.txt` (this header is copied into the
// cross-compile dir) and with the three extra records in
// `gaudi-launch-hlthunk.cpp`.
#pragma once

// Wait until every word named in `dep_idx` reads >= 1. The invalidate is
// mandatory: the scalar data cache serves stale values forever otherwise (and
// the loop would be dead-code-eliminated without the side effect).
static inline void sync_wait(tensor mailbox, tensor dep_idx)
{
    const int n = get_dim_size(dep_idx, 0);
    for (int i = 0; i < n; ++i)
    {
        const int idx = s_i32_ld_g(gen_addr((int5) {i, 0, 0, 0, 0}, dep_idx));
        if (idx <= 0)
        {
            continue;
        }
        __global__ void * word = gen_addr((int5) {idx, 0, 0, 0, 0}, mailbox);
        for (int spin = 0; spin < (1 << 30); ++spin)
        {
            cache_invalidate(SW_D);
            if (s_i32_ld_g(word) >= 1)
            {
                break;
            }
        }
    }
}

// Publish this partition's completion: flush the kernel's dirty lines first,
// then write the word, then flush again so the word itself reaches memory — a
// consumer on another TPC reads it with cache_invalidate and would otherwise
// miss a dirty line.
static inline void sync_publish(tensor word)
{
    if (get_dim_size(word, 0) == 0)
    {
        return;
    }
    __global__ void * addr = gen_addr((int5) {0, 0, 0, 0, 0}, word);
    cache_flush();
    s_i32_st_g(addr, 1);
    cache_flush();
}
