// wait_nop_gaudi2.c — h28 probe A: the consumer-side ordering chunk with no
// dependency.
//
// Same four descriptors (h29 added the publish-on-behalf word), same queue, same
// engine barrier, same CB shape as wait_idx_gaudi2.c — the body is empty, so
// this chunk costs exactly what a shipped wait chunk costs (a CB fetch, a TPC
// launch, an engine barrier) and imposes no ordering. Selected by the launcher
// through GGML_GAUDI_ORDER_NOSPIN=1; with the publish chunks left in place it
// prices the dependency the carrier imposes (shipped - NOSPIN) separately from
// the chunks themselves (NOSPIN - BATCH_NOORDER).
//
// Why a separate ELF rather than wait_idx with a target word that reads 0:
// h27 tried that form and the 1B's first decode pass ended in a non-operational
// device (`submit_at_group: ioctl failed for 256 chunks: Device or resource
// busy`, then every hlthunk_device_memory_alloc failed). The cause was never
// established, so h28 keeps every address, tensor and chunk identical and
// removes only the spin.
//
// A probe, not a mode: the pass it runs in is incoherent by construction.
//
// The fourth descriptor is here for arity only: the launcher builds this chunk
// from the same descriptor as wait_idx, so the publish-on-behalf word must exist
// in both kernels' parameter lists. The body stays empty (the probe's whole
// point is that the ordering is gone), which means the NOSPIN arm now also
// drops the wait chunk's publish — that is the h28 probe's arm, unchanged.
void main(tensor mailbox, tensor idx, tensor target_t, tensor pub_word)
{
    // deliberately empty — the launches are the measurement
}
