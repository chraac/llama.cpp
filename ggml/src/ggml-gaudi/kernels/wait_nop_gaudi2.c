// wait_nop_gaudi2.c — h28 probe A: the consumer-side ordering chunk with no
// dependency.
//
// Same three descriptors, same queue, same engine barrier, same CB shape as
// wait_idx_gaudi2.c — the body is empty, so this chunk costs exactly what a
// shipped wait chunk costs (a CB fetch, a TPC launch, an engine barrier) and
// imposes no ordering. Selected by the launcher through
// GGML_GAUDI_ORDER_NOSPIN=1; with the publish chunks left in place it prices
// the dependency the carrier imposes (shipped - NOSPIN) separately from the
// chunks themselves (NOSPIN - BATCH_NOORDER).
//
// Why a separate ELF rather than wait_idx with a target word that reads 0:
// h27 tried that form and the 1B's first decode pass ended in a non-operational
// device (`submit_at_group: ioctl failed for 256 chunks: Device or resource
// busy`, then every hlthunk_device_memory_alloc failed). The cause was never
// established, so h28 keeps every address, tensor and chunk identical and
// removes only the spin.
//
// A probe, not a mode: the pass it runs in is incoherent by construction.
void main(tensor mailbox, tensor idx, tensor target_t)
{
    // deliberately empty — the launches are the measurement
}
