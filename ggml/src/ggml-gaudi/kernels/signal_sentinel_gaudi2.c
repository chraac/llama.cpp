// signal_sentinel_gaudi2.c — S11 producer-side completion publish with a
// constant sentinel store (h1317 Item 10).
//
// HAZARD (2026-12-07, h1317 Item 10 arm 2): this kernel FAULTED THE DEVICE at
// pass 0 of the production scal pass — `PMMU0_PAGE_FAULT_WR_PERM`, `PMMU page
// fault on va 0x0`, `DCORE0_TPC0_AXI_ERR_RSP: tpc_hbw_rresp_err`, driver reset.
// The cause is NOT established. Do not select it in a production pass
// (GGML_GAUDI_BATCH_SIGNAL_SENTINEL); isolate it in the h1222 rung first.
//
//   word    : {1} i32  DEVICE memory: written with `value` when the producer's
//                      data is visible. A consumer queue's wait chunk polls it.
//   word2   : {1} i32  a spare word (op 0 slot 21): written with the SAME value.
//   word3   : {1} i32  a spare word (op 0 slot 20): written with the constant
//                      sentinel 0x5A5A5A5A.
//   value_t : {1} i32  the pass's completion sequence (read as shipped).
//
// This is signal_dual_gaudi2.c with a THIRD store of a constant. The host reads
// slot 20 after a mailbox miss (`witness-sentinel`): slot 20 = 0x5A5A5A5A means
// the chunk's stores LAND and the slot-0 miss is a bad load; slot 20 not the
// sentinel means the stores are LOST. The load is the shipped one
// (cache_invalidate(SW_D) then load), and the second target is a different cache
// line from slot 0, so a store clobbered on slot 0's line leaves slots 20/21
// intact. Selected by GGML_GAUDI_BATCH_SIGNAL_SENTINEL.

void main(tensor word, tensor word2, tensor word3, tensor value_t)
{
    // the sequence changes every pass, and this TPC may have cached the word on
    // a previous pass's signal chunk: invalidate before reading it
    cache_invalidate(SW_D);
    const int value = s_i32_ld_g(gen_addr((int5) { 0, 0, 0, 0, 0 }, value_t));

    // publish on the producer's own word first, exactly as the shipped signal
    cache_flush();
    __global__ void * addr = gen_addr((int5) { 0, 0, 0, 0, 0 }, word);
    s_i32_st_g(addr, value);
    cache_flush();

    // then the witness copy of the SAME value into the spare word
    __global__ void * addr2 = gen_addr((int5) { 0, 0, 0, 0, 0 }, word2);
    s_i32_st_g(addr2, value);
    cache_flush();

    // and the constant sentinel into the third word
    __global__ void * addr3 = gen_addr((int5) { 0, 0, 0, 0, 0 }, word3);
    s_i32_st_g(addr3, 0x5A5A5A5A);
    cache_flush();
}
