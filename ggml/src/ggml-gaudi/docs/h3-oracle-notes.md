# H3 oracle notes — API pins + G2 launch recipe evidence

**Date:** 2026-10-23 · **Pin:** hl-thunk-open `2a0673214b7ac03fefac5639b53d63fc3206ec49`
(all `/opt/hl-thunk/...` cites = this pin, inside `chraac/llama-cpp-gaudi-builder:latest`)
· **UAPI:** habanalabs-dkms 1.24.2-481 deb headers (`/usr/local/include/{drm,linux}/habanalabs_accel.h`)
· **G1 recipe:** `SynapseAI_Core/synapse_backend/low_level_driver/{launcher,program}.cpp` (local).
Evidence legend: **[P]** = pinned-pin source, line numbers · **[D]** = DKMS UAPI · **[G1]** = G1 reference.

This is the input doc for H3a code (shim/session/CB/launcher) and the H3b rung ladder.
Unknowns are explicitly tagged **[RUNG-n]** — resolved on-card, not by more reading.

---

## 1. hlthunk API additions (exact signatures at the pin)

`/opt/hl-thunk/include/uapi/hlthunk.h` [P]:

```c
int      hlthunk_request_command_buffer(int fd, uint32_t cb_size, uint64_t *cb_handle);   // :1375
int      hlthunk_request_mapped_command_buffer(int fd, uint32_t cb_size, uint64_t *cb_handle); // :1385
int      hlthunk_destroy_command_buffer(int fd, uint64_t cb_handle);                       // :1394
int      hlthunk_command_submission(int fd, struct hlthunk_cs_in *in, struct hlthunk_cs_out *out); // :1413
int      hlthunk_command_submission_timeout(int fd, struct hlthunk_cs_in *, struct hlthunk_cs_out *,
                                            uint32_t timeout_sec);                          // :1424
int      hlthunk_wait_for_cs(int fd, uint64_t seq, uint64_t timeout_us, uint32_t *status); // :1472
uint64_t hlthunk_host_memory_map_flags(int fd, void *host_virt_addr, uint64_t hint_addr,
                                       uint64_t host_size, uint32_t flags);                // :1770
char    *hlthunk_get_version(void);                                                        // :2217
```

Shim set for A2 (9 new pfns): the six planned + `request_mapped_command_buffer` +
`command_submission_timeout` + `get_mapped_cb_device_va_by_handle` (seen used in tests
`command_submission.c:3265` — gives the device VA of a mapped CB; useful for CB_LIST/CP_DMA
indirection later).

CS structs — full-copy into the shim, pinned widths [P hlthunk.h:232-244]:

```c
struct hlthunk_cs_in  { void *chunks_restore; void *chunks_execute;
                        uint32_t num_chunks_restore; uint32_t num_chunks_execute;
                        uint32_t flags; };
struct hlthunk_cs_out { uint64_t seq; uint32_t status; uint16_t sob_count_before_submission; };
```

**The chunk struct is driver-UAPI, not thunk-UAPI** — at this pin it is `struct hl_cs_chunk`
(the `hlcs_chunk` name is a later upstream rename; it does NOT exist in this pin — verified
by grep). habanalabs_accel.h:2038 [D], full-copy too:

```c
struct hl_cs_chunk {
        union { __u64 cb_handle;    /* host CB handle, or SRAM/DRAM/mapped-host device VA */
                __u64 signal_seq_arr; __u64 encaps_signal_seq; };
        __u32 queue_index;
        union { __u32 cb_size; __u32 num_signal_seq_arr; __u32 encaps_signal_offset; };
        __u32 cs_chunk_flags;       /* HL_CS_CHUNK_FLAGS_* */
};
```

static_asserts: `sizeof(hl_cs_chunk) == 24`, `sizeof(hlthunk_cs_in) == 32 (LP64)`,
`sizeof(hlthunk_cs_out) == 16`.

## 2. CB model on G2 (from the pin's test suite)

- **User-allocated CBs are the G2 norm**: `hltests_create_cb` on gaudi2 forces `CB_TYPE_USER`
  (kernel-allocated CBs are goya/gaudi only) — the CB is **host memory mapped into the device
  MMU** (`hltests_allocate_host_mem_aligned`, align 8), and the chunk carries
  `HL_CS_CHUNK_FLAGS_USER_ALLOC_CB` [P hlthunk_tests.c `hltests_create_cb` / `hltests_fill_cs_chunk`].
  `hltests_fill_cs_chunk`: cb_ptr known → kernel handle; **unknown ptr → treated as a device
  address directly** (`chunk->cb_handle = (u64)cb_ptr`) — i.e. for user CBs you put the
  **mapped host CB's device VA** in cb_handle.
- **Alignment/size**: `cb_size = ALIGN_UP(payload + suffix, 64)`; **suffix = SZ_4K "for now"**
  (`gaudi2_arc_get_cb_suffix_size`, hlthunk_tests_gaudi2.c:3514) — non-legacy mode reserves
  a 4KB ARC tail per CB that the f/w-owned scheduler may use. Nothing in the tests writes it;
  we reserve it and keep payload ≤ cb_size − 4K. **[RUNG-1]** confirm hw accepts payload-only
  size in cb_size (tests submit `cb_size = hltests_add_* return value` = payload only — they do
  exactly that, so payload-size submissions are proven; the suffix is only an allocation-size
  headroom).
- The old hlthunk `request_command_buffer` path (kernel CB) also exists at the pin; keep shimmed
  for fallback but the user-CB path is primary.

## 3. Submission flow (pin's own recipe)

```
cb        = aligned host alloc; host_memory_map(fd, cb, 0, size) → device_va   (§2)
fill packets at cb (plain host writes, little-endian)
chunk     = { .cb_handle = device_va (user CB), .queue_index = qid,
              .cb_size = payload_bytes, .cs_chunk_flags = HL_CS_CHUNK_FLAGS_USER_ALLOC_CB }
cs_in     = { .chunks_execute = &chunk, .num_chunks_execute = 1, .flags = 0 }  // 0 = HW queue
hlthunk_command_submission(fd, &cs_in, &cs_out) → cs_out.seq
hlthunk_wait_for_cs(fd, seq, timeout_us, &status) → status == HL_WAIT_CS_STATUS_COMPLETED
```

[P: hlthunk_tests.c `hltests_submit_cs` → asic->submit_cs → `fill_cs_chunks` +
`hlthunk_command_submission`; the TPC-alternating NOP-CB test at command_submission.c:85-135
submits a NOP packet CB on a TPC qid and waits — the pin's own rung-① recipe.]

## 4. Queue-id geometry

`NUM_OF_PQ_PER_QMAN = 4`, `NUM_OF_TPC_PER_DCORE = 6`, 4 dcores + dcore0-tpc6 → 25 TPCs
[specs/gaudi2/gaudi2.h:86-96]. TPC qid = `GAUDI2_QUEUE_ID_DCORE<d>_TPC_<i>_0 + stream`
(dcore = tpc_id/6, instance = tpc_id%6; the 25th TPC (linear index 24) special-cases to
`GAUDI2_QUEUE_ID_DCORE0_TPC_6_0 + stream`) [P hlthunk_tests_gaudi2.c `gaudi2_get_tpc_qid`].
PDMA-down ch0 = `GAUDI2_QUEUE_ID_PDMA_0_0 + stream` [P `gaudi2_get_dma_down_qid`].
TPC discovery: `hw_ip->tpc_enabled_mask_ext` (ffs → first tpc_id).

**Values PINNED (2026-10-23):** the enum lives in the driver UAPI itself —
`habanalabs_accel.h` @ 1.24.2-481, the same header already vendored into the builder
image at `/usr/local/include/drm/` (the pin's own test tree references it via hlthunk.h's
include, which is why grep in /opt/hl-thunk alone finds no definition):

| constant | value |
|---|---|
| `GAUDI2_QUEUE_ID_PDMA_0_0` | 0 |
| `GAUDI2_QUEUE_ID_DCORE0_EDMA_0_0` | 8 |
| `GAUDI2_QUEUE_ID_DCORE0_TPC_0_0` | 20 |
| `GAUDI2_QUEUE_ID_DCORE0_TPC_1_0` | 24 |
| `GAUDI2_QUEUE_ID_DCORE0_TPC_5_0` | 40 |
| `GAUDI2_QUEUE_ID_DCORE0_TPC_6_0` | 44 (25th TPC on dcore0) |
| `GAUDI2_QUEUE_ID_DCORE1_TPC_0_0` | 60 (dcore stride 40) |
| `GAUDI2_QUEUE_ID_CPU_PQ` | 260 |

Coded in `gaudi-qids.h` (`gaudi2_tpc_qid`, `gaudi2_pdma_qid`) and asserted against these
values in `tests/test-gaudi-session.cpp`. **[B0]** sanity-check one on card (rung 1 accepts
submissions on qid 20).

## 5. Packet recipes (gaudi2 impls, pin) — cross-check for gaudi-cb emitters

`hlthunk_tests_gaudi2.c` `gaudi2_add_wreg32_pkt` (:791), `_add_cp_dma_pkt` (:1023),
`_add_load_and_exe_pkt` (:1067) — all plain `struct packet_*` fills from
`specs/gaudi2/gaudi2_packets.h` + `htole*` + `hltests_add_packet_to_cb` (no offset windowing
beyond the 16-bit `reg_offset` field itself). Vendored `vendor/gaudi2_packets.h` is byte-identical
layouts from the same pin — our `gaudi-cb` emitters match the same structs, and the full enum
(packets.h:28-49) includes **`PACKET_WREG_64_SHORT = 0x12` / `PACKET_WREG_64_LONG = 0x13`**
(64-bit reg writes exist on G2 — no hi/lo-pair hack needed) and `PACKET_LOAD_AND_EXE = 0xF`
(cfg: dst/pmap/load/exe/etype; src_addr).

## 6. G1 recipe → G2 mapping (the H3 loader skeleton)

G1 `TestLauncher` [G1 launcher.cpp] decomposes exactly as the route plan §0 said:

1. **PrepareProgBuff** (:65-106): per kernel, a *user-alloc mini-CB* whose sole packet is
   **CP_DMA(src = ELF bytes' device addr, tsize = ELF size)**; submitted on the kernel's TPC
   qid — *the launch is a one-packet CB*. `HL_CS_CHUNK_FLAGS_USER_ALLOC_CB` even on G1.
2. **DownloadProgram2Device** (:108-156): LIN_DMA(host VA → device VA, host→dram) on the
   DMA-in qid + `SubmitWklds` + `Wait` + release.
3. **ExecuteProgram** (:158-348), one CS with three wkld lists:
   - input CB on DMA-in qid: 3× WReg32 (PDMA `wr_comp_addr_lo/hi` = SOB addr,
     `wr_comp_wdata` = 1, barriers) — DMA-completion signaling — then one LIN_DMA per input.
   - output CB on DMA-out qid: monitor arm (`addMonitorForNode`: MsgLongs + fence),
     LIN_DMA per output (dram→host), MsgLong resets of in/out SOBs.
   - the program mini-CBs on their TPC qids.
   Then `Wait(submitHandle)`.
4. **Tensor descriptors** (`program.cpp:95 AddTclSeq`): WReg32 for odd/unaligned head/tail,
   WRegBulk for the even middle — exactly the shape our `gaudi-cb` implements. The TCL payload
   itself came from the caller's `CPProgram` (glue/synapse-era) — **not present in this file**.

G2 deltas (evidence status):

| Item | G1 | G2 evidence | Status |
|---|---|---|---|
| launch packet | CP_DMA mini-CB on TPC qid | packet struct identical (§5); TPC queues accept user CBs (§3 NOP test) | believed same **[RUNG-4]** |
| tensor descriptors | TCL regs via WRegBulk | **`DCORE0_TPC0_EML_TPC_CFG_KERNEL_TENSOR_<0..15>` blocks, 0x50 bytes (20 u32) per tensor, stride 0x50** (gaudi2_blocks.h:69-95; `TPC_NUM_OF_KERNEL_TENSORS 16`, gaudi2.h:110) | location known, **word layout closed** — **[RUNG-3]** |
| reaching the descriptor block | WRegBulk reg_offset (16-bit, engine-cfg window) | EML addresses are full VAs (0x1000_0007_FF80_4100 + n·0x50); candidate write paths: WReg64 w/ `base` window, MSG_LONG to VA, LIN_DMA to VA | unknown **[RUNG-3]** — bringup tries in this order |
| TPC execute/flags | TPCProgramHeader flags → CFG writes | `mmDCORE0_TPC0_CFG_TPC_EXECUTE/TPC_CMD/ICACHE_BASE_*` exist in vendored cfg header | unknown which are needed **[RUNG-4]** |
| completion | SOB/monitor + fence | same packets; SOB/mon bit layouts in `dcore0_sync_mngr_objs_masks.h` (MIT, **vendor it** — pin has it at asic_reg/) | mostly known, **[RUNG-5]** |

## 7. TPC ELF header (TPCProgramHeader)

The 1.24.2 deb ships **no `tpc_elf_api.hpp`** — only `libTpcElfReader.so` (+ sim/test-core
headers) [find-verified]. Our vendored .hpp is the SynapseAI_Core G1-era copy. The .so decodes
v20 ELFs correctly (it's what the sim harness uses). **A3 experiment (CI, no card):** allocate
an oversized zeroed buffer, call `ExtractTpcProgramHeaderFromElf`, hex-dump the bytes the .so
wrote → recover the v20 layout empirically; cross-check flag semantics vs `tpc-objdump` and
kernels compiled with known properties (mmio on/off). Safe-defaults table for any bit that
stays ambiguous: assume no mmio / no rmw; always emit explicit CFG fence.

## 8. Sync manager (rung ⑤)

`dcore0_sync_mngr_objs_masks.h` [P]: SOB obj = `val:15 @0 | long_sob @24 | trace_evict @30 |
inc @31`; monitor arm/config layouts in `packet_msg_short` unions (packets.h:141-187) —
already golden-tested in `gaudi-cb` (`msg_short_sob`, `msg_short_monitor_arm`). G1's
`addMonitorForNode` shows the arm sequence shape (MsgLong ×(3..4) + fence) [G1 launcher.cpp:294].

## 9. Rung-ladder unknowns ledger

| Rung | Unknown | First evidence source | Fallback |
|---|---|---|---|
| 1 | NOP CB on TPC qid + wait | pin's own test does exactly this | — |
| 2 | LOAD_AND_EXE scalar write + debugfs readback | packet struct known (§5) | WReg32 + debugfs |
| 3 | EML tensor word layout + write path | debugfs dump after GC-run on vault image (read-only), or write-then-readback probes | synapse-reference CB mining |
| 4 | CP_DMA-launch semantics (+TPC_EXECUTE/ICACHE regs) | G1 recipe (§6.1); debugfs TPC status regs | TPC_CFG_TPC_EXECUTE poke variant |
| 5 | SOB/monitor chain | packets known; G1 addMonitorForNode | — |

## 10. Card-host findings (2026-10-24, chraac-tester @ 192.168.1.115)

First live hardware session. The ladder's host-side layers all work: builder image +
`--device /dev/accel` passthrough, real-lib load, DONT_CARE enumeration, hw_ip (HL225,
97536 MB, 24 TPCs, `pdma_user_owned_ch_mask=0`), HL_INFO/HL_MEMORY/HL_CS/HL_WAIT_CS
ioctls all succeed. Fixed on the way: consumer-side wrapper visibility (dlopen("") alias
→ recursion), empty-env guard, GAUDI2B revision enum, expected-train 1.24.1 (the pinned
hl-thunk identifies as `1.24.1-2a06732`).

**Rung-1 status: CS accepted (seq=1) but the CB never completes** (wait → BUSY at 5 s /
ETIMEDOUT at 60 s; 4K NOP-padded CB; qid 20 TPC). A stuck CS wedges subsequent opens
until driver reload. Root-cause assessment: on this platform the driver brings the
engines up under the f/w **scal scheduler** (what Synapse/PyTorch use — verified working
per the HL-225 deployment manual), and **legacy direct-to-engine-queue submissions are
not served**. The pin's own tests default `legacy_mode_enabled=1`, but their Gaudi2
non-legacy path (`gaudi2_submit_cs` → `hltests_sched_arc_submit_cs`) routes every
submission through **CPU_ID_SCHED_ARC0** with an ECB (engine-command-buffer) dispatch
envelope — the reimplemented scal protocol, MIT source at `tests/common/
hlthunk_tests_arc.c` + `tests/engines-arc/` in the image.

**Next step (rung-1 v2): port the sched-ARC submission layer** — `hltests_arc_db`
(doorbell buffers + fw_info per ARC), `hltests_sched_arc_send_cb`, and the gaudi2
`add_sched_arc_nop_cmd` / `add_sched_arc_dispatch_static_ecb_list` envelope builders —
then submit our packet CBs as ECB payloads. This is the concrete form of the route's
"G1→G2 port" risk budget; everything below the envelope (packets, CBs, copies) is
unchanged.

Platform note (HL-225 on non-certified platform): the driver needs the three SerDes
source patches + `nic_ports_ext_mask=0` — builder-repo `scripts/fix-driver-one-shot.sh`
re-applies them after any dkms reinstall; **`iommu=pt` must stay in the kernel cmdline**
(1.24.1 host-resident PMMU panics otherwise). Firmware: preboot 1.19.0/fw-56.1.0,
boot-fit 62.6.2-sec-11.
