// h1317_seqprobe_gaudi2.c — the tail signal's invalidate-then-load, in
// isolation (h1317 Item 7). Card-only probe body; no shipped op names it.
//
// The production tail signal (signal_gaudi2.c / sync_gaudi2.h's
// sync_publish_behalf) reads the pass sequence with
//
//     cache_invalidate(SW_D);
//     value = s_i32_ld_g(value_t);
//     cache_flush(); s_i32_st_g(word, value); cache_flush();
//
// and on some passes it stores 0 into the mailbox word where the args page (or
// the SEQ_DEVICE buffer) holds a non-zero value (mme-code-research.md §11.216).
// The three established facts: the store lands (the slot changes to 0 and the
// tail signal is its only writer), the line is readable (a signal chunk one
// slot behind read the expected value), and the value's source is not the
// fault (a completion-waited scal DMA into hbm_shared stalls identically).
//
// This body is that read with a runtime-selected mode, so the rung can run
// thousands of iterations without a stall to wait out. Every launch reads the
// sequence word ONCE (mode 3 retries a bounded number of times) and stores what
// it read into `word`, which the host reads back with the scal copy transport.
//
//   word     : {1} i32  the witness slot (hbm_shared) — the host compares it
//                       with the value it wrote externally
//   value_t  : {1} i32  the sequence word (hbm_shared), written externally
//                       between iterations by a completion-waited scal DMA
//   mode_t   : {1} i32  the read form, written once before the run
//
// Modes:
//   0  the shipped idiom: invalidate, load
//   1  flush, invalidate, load
//   2  invalidate, load, invalidate, load again; store the SECOND value (the
//      first load is kept live by a comparison no real value can satisfy)
//   3  invalidate, load, and if the value is 0 retry (invalidate + load) up to
//      RETRIES times; store the last value
//   4  the control: no invalidate at all; a bare load (the scalar data cache
//      would serve a stale value forever if that is what it does)
//
// The mode line is read WITHOUT an invalidate so mode 4's "no invalidate at
// all" meaning is preserved; the mode is written once and never changes, so a
// cached copy cannot hurt.

#include "sync_gaudi2.h"

#define RETRIES 8

void main(tensor word, tensor value_t, tensor mode_t)
{
    const int5 z = { 0, 0, 0, 0, 0 };

    __global__ void * waddr = gen_addr(z, word);
    __global__ void * vaddr = gen_addr(z, value_t);
    __global__ void * maddr = gen_addr(z, mode_t);

    const int mode = s_i32_ld_g(maddr);

    int value = 0;
    if (mode == 1) {
        cache_flush();
        cache_invalidate(SW_D);
        value = s_i32_ld_g(vaddr);
    } else if (mode == 2) {
        cache_invalidate(SW_D);
        const int first = s_i32_ld_g(vaddr);
        cache_invalidate(SW_D);
        value = s_i32_ld_g(vaddr);
        // Keep the first load live: no externally written sequence word can be
        // 0x5A5A (the rung writes 1..N), so this never changes the result.
        if (first == 0x5A5A) {
            value = first;
        }
    } else if (mode == 3) {
        for (int k = 0; k < RETRIES; ++k) {
            cache_invalidate(SW_D);
            value = s_i32_ld_g(vaddr);
            if (value != 0) {
                break;
            }
        }
    } else if (mode == 4) {
        value = s_i32_ld_g(vaddr);  // the control: no invalidate
    } else {
        cache_invalidate(SW_D);
        value = s_i32_ld_g(vaddr);
    }

    // The shipped store idiom: push this TPC's dirty lines out, store the
    // witness, push the witness out so the host's DMA reads it from memory.
    cache_flush();
    s_i32_st_g(waddr, value);
    cache_flush();
}
