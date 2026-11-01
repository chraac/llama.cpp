// sync_gaudi2.h — in-kernel S11/h29 ordering (batch mode).
//
// The launcher orders a batch pass with dedicated chunks: a `wait_idx` chunk
// spins on the completion words of the ops a consumer depends on, and until
// h29 a `signal` chunk published each producer partition's word. Both cost a
// whole chunk (and a TPC launch) per partition; the carrier was 30-40 % of the
// token on the card, and publish chunks alone were half of it.
//
// h29 — publish on behalf. Every dispatched kernel takes three extra
// descriptors, appended by the launcher after the op's own tensors:
//
//   mailbox : {W} i32  the pass's completion-word array, in device DRAM. The
//                      chunk carrier no longer reads it (the retired in-kernel
//                      wait did); it is still bound so a kernel that wants the
//                      array has it.
//   dep_idx  : {1} i32  h29: the pass's completion SEQUENCE (S13-B). The
//                      kernel copies this value into the completion word it
//                      carries. (Before h29 this was the in-kernel wait's
//                      index list — that form is falsified on this part, see
//                      the h27/h28 record, and the chunk carrier's wait_idx
//                      is the sound half.)
//   word     : {1} i32  the completion word of the PREVIOUS chunk on this
//                      kernel's queue, or base address 0 for "nothing to
//                      publish" (dims 0 is the per-op path).
//
// A TPC runs its queue's chunks in order, so the previous chunk has already
// retired when this kernel starts: the kernel boundary is exactly the ordering
// a `signal` chunk bought, and publishing in the *prologue* (not the epilogue)
// is what makes it sound — h27's epilogue publish became visible before the
// producer's own stores. Every chunk therefore carries its predecessor's
// publish, and only the last chunk on each queue needs a real `signal` chunk.
//
// A record the launcher leaves zeroed has dim0 = 0 (or base address 0), so the
// helper compiles to a fast skip there (the per-op path).
//
// Keep in sync with `kernels/CMakeLists.txt` (this header is copied into the
// cross-compile dir) and with the three extra records in
// `gaudi-launch-hlthunk.cpp`.
//
// The arena (GGML_GAUDI_IMG_ARENA, the default) publishes a per-pass SEQUENCE,
// which is why the value arrives through `dep_idx` rather than being the
// constant 1 the pre-S13-B helper below hard-codes.
#pragma once

// h29 publish-on-behalf: store the pass sequence (`value_t`, normally the
// kernel's dep_idx descriptor, also the value every wait_idx chunk compares
// against) into the previous chunk's completion word (`word`).
//
// Placement matters: it must run BEFORE anything this kernel waits on, or a
// publisher that blocks would hold up its predecessor's consumers (the launch
// path is a DAG over ops, and the publish is about a chunk that has already
// retired — it never depends on this kernel's own inputs).
//
// The flushes are the same guarantee `signal_gaudi2.c` gives: push this TPC's
// dirty lines out (they belong to the chunk that just retired here) and then
// push the word itself, which a consumer on another TPC reads with
// cache_invalidate.
static inline void sync_publish_behalf(tensor value_t, tensor word)
{
    if (get_dim_size(word, 0) == 0)
    {
        return;
    }
    // NB the card's tpc-clang rejects any comparison on a global pointer
    // ("unsupported operation on global pointer"), so there is no null-address
    // skip here: a chunk that carries no publish is bound to a scratch word the
    // launcher owns (see pub_dummy_va_ in gaudi-launch-hlthunk.cpp), and the
    // store below is harmless.
    __global__ void * addr = gen_addr((int5) {0, 0, 0, 0, 0}, word);
    cache_invalidate(SW_D);
    const int value = s_i32_ld_g(gen_addr((int5) {0, 0, 0, 0, 0}, value_t));
    cache_flush();
    s_i32_st_g(addr, value);
    cache_flush();
}

// ---- retired carriers (kept as the record) ---------------------------------
//
// sync_wait/sync_publish are the pre-h29 in-kernel pair. The wait half is
// falsified on this part (the store->load pair is incoherent across TPCs, so a
// spin orders the instructions but not the loads after it); the publish half is
// the *epilogue* form h27 measured as nondeterministic. No kernel calls them
// any more; `wait_idx_gaudi2.c` is the sound wait and this header's prologue
// helper is the sound publish.

// Wait until every word named in `dep_idx` reads >= 1. The invalidate is
// mandatory: the scalar data cache serves stale values forever otherwise (and
// the loop would be dead-code-eliminated without the side effect).
static inline void sync_wait(tensor mailbox, tensor dep_idx)
{
    const int n = get_dim_size(dep_idx, 0);
    for (int i = 0; i < n; ++i)
    {
        const int idx = s_i32_ld_g(gen_addr((int5) {i, 0, 0, 0, 0}, dep_idx));
        // 0 is the "nothing to wait for" sentinel: the sim harness binds a
        // dep_idx of {0} (tests/sim_test.hpp) and a zeroed record must stay
        // free too. The launcher therefore stores mailbox indices 1-based.
        // Storing them raw made index 0 -- op 0 / partition 0 of ring slot 0,
        // a perfectly real dependency -- indistinguishable from the sentinel,
        // so every pass in ring slot 0 skipped that wait. That was the
        // batch-mode nondeterminism: five greedy runs, five different texts,
        // while the chunk carrier (addresses, no sentinel) was 5/5 CPU-exact.
        if (idx <= 0)
        {
            continue;
        }
        __global__ void * word = gen_addr((int5) {idx - 1, 0, 0, 0, 0}, mailbox);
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
