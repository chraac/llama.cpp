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

## 11. The sched-ARC submission protocol (mined 2026-10-25, kernel-deb-verified)

Everything §10 pointed at, now pinned fact by fact. Sources: the pin's own tests
(`tests/common/hlthunk_tests_arc.c`, `tests/common/hlthunk_completion.c`, MIT; ref
copies stashed in the builder repo `build_gaudi/`) plus the 1.24.1 dkms deb (the exact
driver on the card). Implemented as `gaudi-sched-arc` + `gaudi-completion`
(transport) and `gaudi-arc-cmds.h` (layout).

### Transport — not doorbells, not a new CS ioctl

1. `hlthunk_debug(fd, {op=HL_DEBUG_OP_SET_MODE, enable=1})` — device must be in debug
   mode or the op below returns EPERM (kernel `hl_debug_op_requires_debug`,
   habanalabs_ioctl.c:1637 of the 1.24.1 deb).
2. `hlthunk_debug(fd, {op=HL_DEBUG_OP_SCHED_SUBMIT_BUF=1031,
   input=hl_debug_params_scheduler{cpu_id=0, queue_id=0, buffer=&cmd, size}})`.
   Kernel (`gaudi2_scheduler_submit_buf`, gaudi2.c:12516 of the deb) does a plain
   dword-by-dword `WREG32(mmARC_FARM_ARC0_AUX + ARC_AUX_DCCM_QUEUE_PUSH_REG_0)` —
   pushes the command into sched ARC0's DCCM FIFO. Constraints: size ≤
   MAX_SCHEDULER_BUF_SIZE (128), multiple of 4, queue_id must be 0.
3. The command is a `sched_arc_cmd_dispatch_static_ecb_t` (engines-arc
   `common/include/arc_sched_packets.h`, SPDX-MIT) — **20 packed bytes**:
   `{opcode:5 = 0 (DISPATCH_STATIC_ECB), predicate:5, engine_group_type:4,
   reserved:18 | size:u32 | engine_cpu_id:u32 | addr:u64}`. `addr` = device VA of the
   ECB (our user CB), `size` = payload bytes.
4. FW pops it from the DCCM queue and broadcasts `{addr, size, engine_cpu_id}` to
   every enabled engine ARC of `engine_group_type`; only the ARC whose cpu matches
   acts — it pushes addr/size into its QMAN CQ fetcher and the QMAN HW fetches +
   executes the CB. FW-side chain: engines-arc `scheduler/src/qman_cmds.c:52`.

Queue→(cpu, group) for our qids (hlthunk_tests_gaudi2_ref.c:335/494):
`qid 20 (DCORE0_TPC_0_0) → CPU_ID_TPC_QMAN_ARC0 = 6, ENG_GROUP_TPC_COMPUTE = 1`;
`qid 0 (PDMA_0_0) → CPU_ID_PDMA_QMAN_ARC0 = 41, ENG_GROUP_PDMA_TX_CMD = 8`.
TPC cpu = 6 + 6·dcore + tpc; the 25th TPC (qid 44 → ARC24) carries
ENG_GROUP_INVALID (isolated, never broadcast to). Full enums vendored in
`gaudi-arc-cmds.h`.

### Completion — no CS seq exists on this path

The tests use pure-HW SOB/monitor/CQ (tests-common `hlthunk_completion.c`),
FW-independent:

- **CQ**: `hlthunk_request_mapped_command_buffer` + `mmap` +
  `hlthunk_get_mapped_cb_device_va_by_handle`; an 8-byte CQ in counter mode
  (`CQ_INC_MODE=1`, "64 bits with data increment") — every monitor payload adds to
  the counter. Configured by MSG_LONG writes to the SM GLBL CQ registers
  (`CQ_BASE_ADDR_L/H`, `CQ_SIZE_LOG2`, `LBW_ADDR_L/H` = virtual-MSIX doorbell,
  `LBW_DATA` = interrupt id, `CQ_INC_MODE`; gaudi2 reg values vendored in
  `vendor/asic_reg/gaudi2/dcore0_sync_mngr_regs.h`).
- **Monitor** (short mode): one MSG_SHORT config word (`MON_CONFIG`: cq_en + lbw_en +
  wr_num) + PAY_ADDRL (= the CQ id when cq-targeted) / PAY_ADDRH / PAY_DATA (payload),
  then the arm (`MON_ARM`: mode bit 1 = SOB_EQUAL, threshold, sob selection via
  group_id = sob/8 + mask = ~(1<<(sob&7))). Offsets are msg_short base-0 relative to
  `MON_PAY_ADDRL_0 = 0x4108000`.
- **SOB writes**: msg_short with **base=1**, `msg_addr_offset = sob_id*4`, value =
  so_upd{sync_value:15, mode(0=set/1=inc)} — the H2 emitter omitted the base bit;
  fixed, goldens regenerated.
- **Per submission**: patch the CB tail with `[SOB set 0][monitor arm EQ n_chunks]`
  on the group's first CB and a trailing `[SOB inc 1, EB+MB]` on every CB; the
  monitor fires on the last increment and bumps the counter CQ. Wait =
  `hlthunk_wait_for_interrupt_by_handle(fd, cq_handle, 0, target, intid, …)` (the
  MSIX doorbell wakes it), host-memory poll of the mapped CQ as fallback.
- **Bootstrap**: the init CB (CQ config + sync-object clear) is itself dispatched
  through the envelope; its completion is observed by polling the mmap'd CQ memory.
- **Multi-session**: sync-object pools are device-global; our device fd and launcher
  fd each get a distinct slot (`first_available_* + slot`) so a second init can never
  re-point the first session's CQ.

Simplification vs the reference: no payload CQ / per-entry SOB pool — that machinery
identifies out-of-order completions across submitters; this backend is
single-in-flight (submit → wait → submit) under one submission lock, so the counter
alone is exact. H4's async launcher revisit will revisit if needed.

### Known risk (carried to P1)

The scheduler FW source we have is the C++ BFM build; production FW consumes scal's
HBW rings (`ccb_t` in DCCM, scal_rt_gaudi2.cpp:175) and *should* also poll the DCCM
command queue, but that's unproven until the card session. Fallback (only if silent):
scal-style ccb registration in mapped sched-ARC DCCM (`hlthunk_get_hw_block` of the
ARC AUX block) — bigger lift; diagnose first via DCCM queue pi/ci + canary
(`--dump-arc` bringup flag, P1 failure ladder step b).

## 12. Rung-1 v2 card session (2026-10-25 PM) — transport lands, production FW doesn't serve it

The envelope layer (§11) ran on the card. Everything below the scheduler works;
the scheduler itself is the wall.

**What works on production FW (all first-try):**
- `SET_MODE` debug-mode enter (and the whole session: no wedges, no dmesg noise).
- Real `get_sync_manager_info(dcore 0)`: first_sob=437, first_mon=361, first_cq=2
  (FW reserves the low pool ids; the per-session slot allocation from §11 absorbs
  this by construction).
- `SCHED_SUBMIT_BUF` ioctl: accepted (rc=0) every time.
- `hlthunk_get_hw_block` + mmap of sched ARC0's DCCM0 (0x1000007FFCE90000,
  0x10000 window) — **after** entering debug mode (the hw-block ioctl is
  debug-gated too).
- LIN_DMA copies, CB mapping, the whole pre-existing stack — unchanged.

**What doesn't:** the init CB dispatched through the envelope never executes
(counter CQ stays 0; no CB effects). `gaudi-bringup arc_queue` (new diagnostic
rung) mapped the DCCM and probed:
- FW-info words (sched_registers_t @ DCCM+0: canary/asic_model/checkpoint_idx/
  log_buf_ci) read zero and only canary/checkpoint_idx ticked to 1 during the
  session — no live log/checkpoint traffic.
- Three pushed NOP envelopes: no dwords ever appear at the BFM layout's queue
  area (qs[0] @ DCCM+0x410), and nothing is consumed anywhere observable.

**Root cause (now proven, not just suspected):** the DCCM command queue is a
property of the *pin's own test FW*, not production FW. `hltests_arc_init`
(tests/common/hlthunk_tests_arc.c:872) **loads its own BFM scheduler FW** to the
ARCs (host/device memory blocks, region setup, config, `ENGINE_CORE_RUN`, stream
config) before any sched-ARC submission — on real silicon too
(`hltests_asic_load_fw_to_device`, FW images from the build path). Production FW
(the sec-11 boot on this card) serves scal's registered ccb rings instead.

**Next step — the P1 fallback (scal-style ccb registration), its own session:**
scal sources are local (`intel/Intel_Gaudi3_Software/scal/src/`,
scal_rt_gaudi2.cpp — ccb_t rings in DCCM). Port the registration so production
FW polls OUR rings. Alternative (heavier, untested on secured boot): port
`hltests_arc_init` and load the BFM FW ourselves (takes over sched + engine ARC
cores; the tests' complete world). Decision pending.

## 13. The scal-ccb stream protocol (mined 2026-10-25, Intel_Gaudi3_Software)

Everything `vendor/scal/gaudi2_stream_pkts.h`, `gaudi-scal-stream` and
`gaudi-ecb-list` encode, with the file each fact came from. Tree:
`h:/code/cpp/ml/intel/Intel_Gaudi3_Software` (MIT — `COPYING.MIT` at the root;
the `qman_fw` headers carry SPDX-MIT tags, the `scal` sources have no per-file
tag).

**Registration** — `scal/src/platform/gaudi2/scal_rt_gaudi2.cpp`
`setStreamBuffer` (≈line 142): two `writeLbwReg`s into sched ARC0's DCCM
(`sched_registers_t` starts at the DCCM base):

- `ccb[id].ccb_addr = buffer->base + pool->coreBase` — a **32-bit core**
  address, 128-byte aligned (the pool's region base is the top nibble)
- `ccb[id].ccb_size` — ≥ 2^16, ≤ 2^24, power of two ("first stage FW supports
  only 2^16"); `ccb_ctxt_dccm_offset` stays 0

**Submission** — same file, `streamSubmit` (≈line 124):
`writeLbwReg(stream->pi, (pi % coreBuffer->size) / submission_alignment)` with
`submission_alignment = size >> 16` — i.e. **PI is in ring bytes** for a 64 KB
ring (only gaudi3 uses 64). `stream->pi = acpHostAddress + stream->id`
(`scal_init_gaudi2.cpp` `mapLBWBlocks`), so the doorbell for stream *n* is the
ACP block + `4*n` (`mmARC_FARM_ARC0_ACP_ENG_ACP_PI_REG_0 = 0x4E8F000`).

**DCCM layout** — `qman_fw/engines-arc/include/gaudi2_arc_host_packets.h`
`struct sched_registers_t`: `ccb_t ccb[32]` @0 (12 bytes each in production;
the `pi`/`ci` fields only exist under `USE_FW_ACP`), `canary` @0x180,
`heartbeat` @0x184, `sched_type` @0x188, `last_so_set_alloc_start_id` @0x18C,
`assert_code` @0x190, `exception_code` @0x194, `checkpoint_index` @0x198,
`checkpoint[256]` @0x19C → 0x59C.

**Host memory the ARCs can reach** — `scal/src/common/scal_base.h`
(`MemoryExtensionRange`: PCI = 9, size 0x10000000) +
`scal_init_gaudi2.cpp` `initMemoryPools`: device VA =
`RESERVED_VA_RANGE_FOR_ARC_ON_HOST{,_HPAGE}_START` + the region-scaled low bits,
and the core address is that low 32-bit word. So mapping host memory at
`0xFFF0F80090000000` makes it `0x90000000` to the ARCs. The driver owns that VA
range; `hlthunk_host_memory_map(hint)` must return the hint (scal asserts it).

**Region-9 window registers** — `createCoreConfigQmanProgram` programs the ARC
AUX block (`mmARC_FARM_ARC0_AUX_*`, base 0x4E88000; `PCIE_LSB_ADDR` 0x4E88138 /
`PCIE_MSB_ADDR` 0x4E8813C) over QMAN `msg_short` packets. Not yet replicated —
card probe; if the hint map fails or the FW faults on a region-9 fetch, this is
the first suspect.

**Activation** — `scal_init_gaudi2.cpp` `activateEngines()`: after writing the
FW init config through the AUX scratchpads (`SCHED_FW_CONFIG_ADDR_SCRATCHPAD_ID
= 1`, `..._SIZE_... = 2`), scal writes `SCAL_INIT_COMPLETED = 0x00010000`
(`gaudi2_arc_common_packets.h`) into the sched canary. `scal_stream::activate_fw`
performs only that last write — the config program is the open question.

**Sched ring commands** — `gaudi2_arc_sched_packets.h` opcodes (FENCE_WAIT 0,
LBW_WRITE 1, LBW_BURST_WRITE 2, DISPATCH_BARRIER 3, FENCE_INC_IMMEDIATE 4,
NOP 5, ALLOC_BARRIER_V2 6, DISPATCH_COMPUTE_ECB_LIST_V3 7,
PDMA_BATCH_TRANSFER 8, UPDATE_RECIPE_BASE_V2 9, LBW_READ 10, MEM_FENCE 11) and
the builders in `scal/src/infra/packets/common/sched_pkts.cpp`:
`static_ecb_list_offset = (addrStatic - addrDynamic) >> 8`,
`dynamic_ecb_list_addr_256 = addrDynamic >> 8`,
`single_static_chunk = staticSize <= 256` (when no per-engine offset is used),
`single_dynamic_chunk = dynamicSize <= 256`. The engine group numbering is
`scal.h` `ScalComputeGroups` (TPC = 1, PDMA_TX_CMD = 4) — *not* the BFM
`dup_group_id` numbering in `gaudi-arc-cmds.h` (PDMA_TX_CMD = 8).

**Recipe bases** — `sched_arc_cmd_update_recipe_base_v2_t`: 8-byte header
(opcode, n addrs, n groups, four 4-bit indices) + n u64 device VAs. A
`static_desc_v2` targets `recipe_base[addr_index] + addr_offset`; QMAN HW
fetches it. Recipe indices (`arc_fw_recipe_indices_t`): 0 PATCHING, 1 EXECUTE,
2 DYNAMIC, 7 the GC NOP kernel.

**ECB lists** — `gaudi2_arc_eng_packets.h`: `LIST_SIZE` (first command, counts
itself), `STATIC_DESC_V2` (cpu_index / size:13 / addr_index:3 / addr_offset),
`NOP` (padding dwords, `switch_cq` on the last chunk). The reference "minimal
valid list" is `synapse/tests/utils/test_dummy_recipe.cpp`
`createSingleValidEcbList`: 0x80-byte chunks, `LIST_SIZE(topology_start, yield)`
+ a trailing NOP padding to the chunk end; `switch_cq` is only set on chunks
≥ 1, so a single-chunk (128-byte) list carries no `switch_cq` — the shape our
builder emits and the shape synapse's own tests run on silicon.

**What this tree does not answer** (the P1c probes): whether production FW
services a ccb before `activateEngines`' config program; whether it gates on the
canary alone; whether region 9 is already programmed by the driver; PI
granularity beyond gaudi2's documented bytes.

## 14. P1c card session (2026-10-25 late) — FW isn't loaded, and the v1 path works

Ran after a **full driver reload** (habanalabs_ib/en/cn/habanalabs/compat + modprobe;
~50 s FW load; `Found GAUDI2 device with 96GB DRAM`). Two things came out of it.

**1. `scal_stream` (H3c) on silicon.** `hlthunk_host_memory_map` **ignores the
hint**: asked for `0xfff0f80090000000`, got `0xfff0000100200000`. The low 32 bits
are still the ARC "core" address the driver assigned, so `scal_stream` derives
`ring_core_addr_` from the returned VA — registration in `ccb[31]` wrote and read
back correctly (`0x00200000/65536`), and the **ACP block maps fine** (PI
doorbells available). But the FW state at DCCM+0 is all zeros — canary 0,
heartbeat frozen, `sched_type` 0 — so nothing consumes the ring.
The AUX block is **not** user-mappable (`Invalid block address
0x1000007ffce88000`, see `gaudi2_user_mapped_blocks_init`): the user-mapped set is
every ARC DCCM, the ARC ACP blocks, dcore1-3 sync-manager OBJS/GLBL, NIC UMR and
DEC. Region/scratchpad programming therefore has to ride QMAN programs (as scal
does), not host LBW writes.

**2. Root cause of §12 (and of §10).** The driver does **not** load the
scheduler/engine ARC firmware: `habanalabs` only loads the PSOC boot/linux FIT
(`gaudi2_init_firmware_loader`). `scal` loads the ARC FW itself —
`Scal_Gaudi2::Init()` = halt cores → `resetQMANs` → `configureSMs` →
`loadFWImage` (DCCM+HBM images from `/opt/habanalabs/engines_fw/*.bin`, present
on the box) → `loadTPCNopKernel` → `configSchedulers`/`configEngines` →
`activateEngines` (canary). With a freshly loaded driver the ARCs are empty, so
**both** transports are inert — that, not the transport, is what §12 observed.

**3. The bootstrap transport works.** `scal_qman_gaudi2.cpp` `submitQmanWkld()`
submits QMAN programs through `hlthunk_host_memory_map` +
`hlthunk_command_submission` + `HL_CS_CHUNK_FLAGS_USER_ALLOC_CB` — i.e. our v1
path. New rung `gaudi-bringup qman_reset` (H4 M1) halts the launch core
(`hlthunk_engines_command(HL_ENGINE_CORE_HALT)`) and submits scal's exact
`resetQMANs()` program (WReg32 `cp_ext_switch`=0 ×2, `arc_cq_cfg0`=1,
`cq_cfg0[4]`=1 at DCCM offsets `0xA894`/`0xA800`/`0xA0F0`, i.e. QMAN block base
`0xA000` in the ARC DCCM window). On the card: **PASS, seq 1, status 0** — a user
CB completes on a fresh driver load once the core is halted and the QMAN reset.

**4. FW images parse as expected (H4 M2, parser half).** `gaudi-bringup fw_image`
(needs the host's `/opt/habanalabs/engines_fw` mounted into the device
container — run_device.sh/compose now do that):

```
sched_cmpt_media.bin: scheduler FW v2.0 (specs 0x1a), dccm 65536 B in 2 chunk(s), hbm 262144 B
eng_tpc_cmpt.bin:     engine FW    v2.0 (specs 0x1a), dccm 32768 B in 1 chunk(s), hbm 262144 B
```

`specs_version` 0x1a == `ARC_FW_INIT_CONFIG_VER`, and the DCCM sizes match the
reference's chunking (scheduler = both 32 KB halves, engine = one), so the
metadata offsets/sizes are being read correctly. The DCCM sections start with
zero words (vector table), so the first bytes are not a sanity signal — use the
FW's own version words once it is running.

**5. DCCM writes are plain host writes (H4 M2, device half).** `gaudi-bringup
fw_load` halts ARC0 (sched) + ARC6 (dcore0/tpc0 QMAN ARC), then memcpy's the
parsed image into each mapped DCCM block and verifies by readback:

```
[FWL PASS] sched dccm 0x1000007ffce90000: 65536 B loaded + verified
[FWL PASS] tpc   dccm 0x1000007ffc000000: 32768 B loaded + verified
```

So scal's `msg_short` HBM→DCCM copy program is an optimisation, not a
requirement — the user-mapped DCCM block is writable at 64 KB (sched) / 32 KB
(engine). DCCM block base = `gaudi2_arc_dccm_bases[cpu_id]` from the driver;
dcore0's TPC ARCs are `0x1000007FFC000000 + 0x10000 * tpc`.

What is still missing before the FW can run (M3): the **HBM section** of each
image placed in ARC-reachable memory with its address in the FW config, and the
config itself — scal writes `scheduler_config_t` / `engine_config_t`
(`gaudi2_arc_host_packets.h`) into HBM and then programs the ARC AUX
scratchpads (`SCHED_FW_CONFIG_ADDR/SIZE`, `arc_num`, `base3`) with QMAN
`msg_short` writes (the AUX block is not host-mappable), then RUNs the cores
and finally writes the canary.

**6. The FW HBM region: one pool, per-core slots, page-aligned hint (H4 M3a).**
`gaudi-bringup fw_hbm` places both images and verifies them:

```
[FWH INFO] hbm pool: 2097152 B at dev 0x1001900150000000 (slot0 core 0x50000000, 8 slots)
[FWH PASS] sched hbm verified (262144 B)      # slot 0  -> core 0x50000000
[FWH PASS] eng   hbm verified (262144 B)      # slot 6  -> core 0x50180000
```

Three non-obvious requirements, each found the hard way:

1. **The map hint is honoured only when it is DRAM-page aligned.** scal's
   constant (0x1001900050000000) was ignored and the driver returned its own
   block with `low32 = 0` — useless, because the low 32 bits *are* the ARC core
   address. This KMD's `device_mem_alloc_default_page_size` is **0x30000000**
   (768 MB), so scal's "bump 4 GB until page-aligned" search (initMemoryPools)
   is what turns the hint into 0x1001900150000000, keeping `low32 = 0x50000000`
   (region 5). With that, `addr == hint` and the ARC address is encodable.
2. **Slots, not packing.** LoadFWHbm copies each image's 256 KB HBM section to
   `binaryBase + coreIdx * 256KB` and the FW config gets
   `hbm0_offset = coreIdx * 256KB`; ARCFARM_0 is coreIdx 0, DCORE0_TPC_0 is 6.
3. **No fences on the copy.** The session's `copy_h2d/copy_d2h` append a
   `Fence(0,1,1)` and the QMAN fence counters are only initialised by the FW
   config — a fence that never fires **wedges the device** (one reload cost,
   uncorrectable event recorded). Bring-up copies use a bare LIN_DMA CB; the
   same path does the readback verification.

**7. M3b (engine config) — implemented, first QMAN program stalls, bisect in place.**
The config path is ported (`vendor/scal/gaudi2_fw_config.h`: `engine_config`
176 B, `scheduler_config` 1292 B — note the synapse params are 16 *dwords*, so
the subagent's 1356 B was wrong; `scal_init_build_config_program` emits scal's
packet order with every register offset re-verified against the vendored ASIC
header: base2 0xA250/0xA264, base3 0xA278/0xA28C, fence0_rdata 0xA2A0 → SP0
0xF4A0A2A0 matching scal's own computed value).

Card results (bisect knob `GAUDI_SCAL_CFG_STAGES`, bits: 1 base2, 2 base3,
4 flush/fence, 8 aux msg_shorts):

- stage 1 (seed `cp_msg_base2`, 80 B) — **completes**;
- stage 3 (+ `cp_msg_base3` → local aux 0x1000007FFCA08000, 96 B) — **completes**;
- full program (168 B) — **stalls the QMAN** (CS never completes; the ARC is
  never RUN).
- After a *successful* stage-3 run the device raised
  `PCIE_ADDR_DEC_ERR: No error cause for H/W event 412` ~20 s later and the
  driver reset itself — i.e. leaving the QMAN's base2/base3 pointing where we
  put them produces an invalid PCIe transaction even with no program running.
  Prime suspect for the next round: the aux/local-window values are not what
  this QMAN accepts.

**Recovery without a reboot (important):** `echo 1 | sudo tee
/sys/class/accel/accel0/device/hard_reset` resets the device (`hl_device_reset`)
and reloads the FW in ~60 s. Opening before the FW is back fails with a plain
"open" error, so wait for `hl-smi` to show a temperature/power reading first.
A *reboot* is only needed if a reload races a pending IRQ (observed once: oops
in `irq/137-gaudi2` while modules were unloaded under a wedged CS, leaving
`habanalabs` refcount -1 and stuck modprobes).

**Useful debugfs knobs** under `/sys/kernel/debug/accel/0000:01:00.0/`:
`skip_reset_on_timeout` (keep a timed-out device instead of resetting it),
`state_dump`, `mmu_error`, `dump_razwi_events`, `engines`, `command_submission*`,
and `addr`/`data32`/`data64` (MMIO read/write — but `hl_access_mem` rejected
0x4E90180 and 0x40000000 as "invalid addr", so its allow-list needs finding
before it can be used as a register oracle).

**8. M3b bisect result: every QMAN message write stalls.** On the card, with a
fresh device per run and a `hard_reset` between attempts:

- base2 seeding (stage 0x01) — completes
- + base3 (0x03) — completes
- + **one** aux `msg_short` (`arc_num`, 0x0B) — **stalls**
- aux via `msg_long` to the same address (0x4B) — **stalls**
- aux at the physical block `0x1000007FFC008000` instead of the local aperture
  `0x1000007FFCA08000` (`GAUDI_SCAL_AUX=phys`) — **stalls**

So it is not the fence, not the packet type, and not the choice between the two
address forms: the QMAN will not accept a message write to the engine AUX block
from our CB. Every stall also leaves the device latching `PCIE_ADDR_DEC_ERR`
(uncorrectable events increment), i.e. the write is going somewhere undecodable.

Working hypothesis for the next session: one of the *earlier* writes in the
reference program — most likely `cp_ext_switch` / the CP message-path setup in
`resetQMANs` — is what makes externals writable, and our reset program (which
only sets `cp_ext_switch=0` as scal does) is not equivalent on this KMD.
Do not keep guessing: get scal's actual CBs.

**The decisive next step — dump scal's own init command buffers.** The card
host runs a working Synapse stack, and scal submits its init through
`hlthunk_command_submission` just like us. An `LD_PRELOAD` shim that
intercepts `hlthunk_command_submission` / `hlthunk_host_memory_map` and dumps
every CB (device VA, size, first N bytes) while a minimal Synapse program
initialises the device gives us, in one run: the exact packet order, the exact
aux addresses and the exact `cp_msg_base2/3` values scal programs — replacing
every remaining guess in M3b. Keep the dump offline (it is Intel binary
behaviour, not source) and encode only what we need as constants, with the
`createCoreConfigQmanProgram` lines as the citation.

**9. scal oracle: an LD_PRELOAD CB dumper (2026-10-26).** Built a small
`LD_PRELOAD` shim (`dump_submit.c`, offline diagnostic, not vendored) that
interposes `hlthunk_command_submission` + `hlthunk_host_memory_map`, tracks the
user-alloc CB device VAs, and dumps every CB and — following `CpDma` packets —
the program payload it fetches. Run against a *minimal Synapse init* inside the
habana pytorch image:

```
docker run --rm --privileged --ipc=host --device /dev/accel/accel0 \
  --device /dev/accel/accel_controlD0 -v /tmp/hl_dump.so:/hl_dump.so:ro \
  -v /tmp/dumps:/dumps -e LD_PRELOAD=/hl_dump.so -e HL_DUMP_FILE=/dumps/cb.txt \
  <habana pytorch image> python3 -u -c 'import torch, habana_frameworks.torch.hpu as h;
  x=torch.ones(4,4).to("hpu"); print(float(x.sum()))'
```

Notes for next time: the container needs **`--privileged --ipc=host`** or
Synapse fails with `synStatus=26 Device acquire failed`; and `dlsym(RTLD_NEXT)`
returns NULL because torch dlopens libhl-thunk privately — resolve the real
symbols by reading the mapped path out of `/proc/self/maps` and
`dlopen(path, RTLD_NOLOAD)`.

Capture: 287 CBs, 93 host maps, 214 `CpDma` payloads. What it shows:

- **scal wraps its config programs in `CpDma`.** The CB itself only programs
  `cp_fence0_cnt[0]=0`, `cp_msg_base3` (cp4) and then `Wait`/`Fence`/`CpDma`;
  the real program (e.g. a 3360-byte scheduler config) is fetched by the QMAN
  from the mapped buffer at CB+128. `resetQMANs` is the exception — it is
  submitted inline (`upper_cp`), and its four `WReg32`s match ours exactly
  (`cp_ext_switch`=0 ×2, `arc_cq_cfg0`=1, `cq_cfg0[4]`=1).
- **The repair/aux writes scal performs are `MsgLong` to *physical* block
  addresses** (`0x1000007FFCxxxxxx`), not `MsgShort(base=3)`: `configureSMs`
  is a 1192-byte all-`MsgLong` program, and the region/scratchpad writes
  likewise carry full 64-bit addresses (`0x1000007FFC50xxxx`-style AUX blocks,
  with the usual msb/lsb pairs).
- `cp_msg_base3` for a `dcore0/tpc0` QMAN is indeed **0x1000007FFCA08000** —
  the value we use. So the base3 address was never the problem; the *submission
  form* is the difference: our config program is inline (`UpperCp`), scal's is
  `CpDma`-fetched, and that is the next thing to mirror.

Raw dumps on the card host: `/tmp/dumps/cb.txt`; decoder scratch locally in
`/tmp/cb.txt` + `/tmp/cb2.txt` (the `MsgLong` decode still needs 16-byte
alignment fixed before extracting TPC0's exact region/scratchpad values).

**10. All four submission/write combinations stall.** With a fresh device per
run (`hard_reset` + 60 s wait), each of these hangs the QMAN on the engine
config program:

| submission | aux write form | aux address | result |
|---|---|---|---|
| inline CB | `msg_short` base 3 | local aperture 0x1000007FFCA08000 | stall |
| inline CB | `msg_long` | local aperture | stall |
| inline CB | `msg_short` base 3 | physical 0x1000007FFC008000 | stall |
| CpDma wrapper (preamble + 128-byte payload) | `msg_short` base 3 | local aperture | stall |
| CpDma wrapper | `msg_long` | physical | stall |
| CpDma wrapper | `msg_long` | local aperture | stall |

The preamble (base2 seeding + base3 + fence flush) completes in every case; the
first *aux write* is what never retires. So the difference to scal is in the
write itself — value, ordering or a register we have not touched — and the
answer is in the captured dump, not in more probing.

Next: decode scal's payloads byte-exactly. The local decoder mis-parses
`msg_long` (16-byte packets) — start from a small payload (e.g. the 176-byte
engine config) and print raw dwords first, then the packet walk. What to read
off it: the exact AUX block address for `dcore0/tpc0`, the SP0/SP1/SP2 values
and whether scal writes `arc_num`/`hbm0_*` with the same encoding we derived.
Also confirm from the dump whether the engine-config program is submitted on
qid 20 at all in this workload (the minimal `torch.ones` run may only exercise
MME/PDMA paths — a TPC kernel workload would be a stronger capture).

**11. Reading the dump — state and next decode step.** The captured payloads are
`MsgLong` streams, and the addresses scal writes are **not** the AUX block
layout we modelled: the decoded dwords resolve to addresses of the form
`0x1000007FFC50xxxx` / `0x7Cxxxxxx` with values such as `0x60`, `0x40`,
`0x80000001`, `0x8000ffff` — i.e. per-QMAN blocks in the "ARC accessible
engines" window, plus pairs that look like msb/lsb register halves.

The local decoder still desynchronises on some payloads (large ones such as the
15 KB and 26 KB programs contain packet types whose length it does not model —
prime suspect `PACKET_WREG_BULK`, `size64:16` in dword0, 8 + 8*size64 bytes).
Until that is fixed, the per-register values above are not trustworthy.

To finish the extraction: model every QMAN packet length exactly
(WRegBulk/CpDma/Repeat/Wait/Nop), then re-run the scratchpad sweep and print,
for the AUX block that belongs to `dcore0/tpc0`, the SP0/SP1/SP2 values and the
`hbm0_*`/`arc_num` writes. That yields the engine-config address+size scal
uses and the exact region encoding — the last unknowns in M3b.

## 15. Handoff (2026-10-26) — decode the scal dump, then rebuild the config

State: H4 M1/M2/M3a pass on the card; M3b is implemented but the first aux write
stalls the QMAN in all six submission/write combinations. The next move needs no
card cycles: finish decoding the captured scal payloads, then rebuild our config
program from scal's own numbers.

**Tool**: `agent-plans/llama.cpp/gaudi/tools/hl_dump_submit.c` (our code, MIT).
Build and run on the card host:

```bash
gcc -O2 -shared -fPIC -o /tmp/hl_dump.so /tmp/hl_dump_submit.c -ldl
mkdir -p /tmp/dumps && chmod 777 /tmp/dumps
docker run --rm --privileged --ipc=host \
  --device /dev/accel/accel0 --device /dev/accel/accel_controlD0 \
  -v /tmp/hl_dump.so:/hl_dump.so:ro -v /tmp/dumps:/dumps \
  -e LD_PRELOAD=/hl_dump.so -e HL_DUMP_FILE=/dumps/cb.txt \
  vault.habana.ai/gaudi-docker/1.24.2/ubuntu24.04/habanalabs/pytorch-upstream-installer-2.13.0:latest \
  python3 -u -c 'import torch, habana_frameworks.torch.hpu as h; x=torch.ones(4,4).to("hpu"); print(float(x.sum()))'
```

The dump is a text stream of `CB qid=… size=…` blocks with hex lines, then
`CPDMA src=… size=…` blocks whose `P####:` lines are the fetched program. Keep
dumps out of the repos (they are device behaviour, regenerable in one run);
only the tool is checked in.

**Packet lengths — the decoder must model all of them.** The walk desynchronises
today because bulk writes are unhandled. From `vendor/gaudi2_packets.h`, and
cross-checked against `test_stubs/hlthunk_stub.cpp`'s parser:

| opcode | packet | bytes |
|---|---|---|
| 0x1 | WREG_32 | 8 |
| 0x2 | WREG_BULK | 8 + 8·(`d0 & 0xFFFF`) |
| 0x3 | MSG_LONG | 16 |
| 0x4 | MSG_SHORT | 8 |
| 0x5 | CP_DMA | 16 |
| 0x6 | REPEAT | 8 |
| 0x7 | MSG_PROT | 8 |
| 0x8 | FENCE | 8 |
| 0x9 | LIN_DMA | 24 |
| 0xA | NOP | 8 |
| 0xB | STOP | 8 |
| 0xC | ARB_POINT | 8 |
| 0xD | WAIT | 8 |
| 0xE | CB_LIST | 24 |
| 0xF | LOAD_AND_EXE | 16 |
| 0x10 | WRITE_ARC_STREAM | 8 + 8·(`d0 & 0xFFFF`) |
| 0x12 | WREG_64_SHORT | 8 |
| 0x13 | WREG_64_LONG | 16 |

Validation rule: a correct walk consumes **exactly** the payload size; treat any
over/under-run as a decoder bug, not as data. Field positions already confirmed:
`WReg32` reg_offset = `(ctl>>8)&0xFFFF`; `MsgShort` offset = `ctl&0xFFFF`, base =
`(ctl>>22)&3`; `MsgLong` = `{value, ctl, addr_lo, addr_hi}`; `CpDma` =
`{tsize, ctl, src(u64)}`.

**What to extract** (this is the whole of M3b′):

1. For the AUX block that belongs to `dcore0/tpc0` (qid 20): the SP0/SP1/SP2
   values (offsets 0x300/0x304/0x308), `arc_num` (0x114), and `hbm0_msb/lsb/offset`
   (0x154/0x150/0x170).
2. The *block base* those writes target — our two candidates
   (0x1000007FFC008000 and 0x1000007FFCA08000) are both wrong, since neither
   accepts a write; the dump shows scal using per-QMAN blocks in the
   0x1000007FFC50xxxx / 0x7Cxxxxxx windows.
3. Whether the engine-config program is submitted on qid 20 at all in this
   workload — `torch.ones` may only exercise MME/PDMA. If TPC0 is absent, repeat
   the capture with a TPC kernel workload (e.g. a ReLU/pointwise op in eager
   mode) before drawing conclusions.

**Then**: rebuild `scal_init_build_config_program` with those addresses/values
(the stage bisect and the CpDma/msg_long knobs stay useful), card-run
`fw_config_eng` and look at the engine register window (canary 0x0, heartbeat
0x4, eng_type 0x8, assert 0x10, exception 0x14, checkpoint 0x20). A heartbeat
means M3b is done; an assert/exception names the config field. After that: the
scheduler half (its config program goes on **qid 60**, not 20), `arc_num` per
core, canary → `sched_registers_t` heartbeat/sched_type, then the §H3c ladder c/d.

Card knobs that make iteration cheap: `echo 1 | sudo tee
/sys/class/accel/accel0/device/hard_reset` + ~60 s wait between runs;
`GAUDI_SCAL_CFG_STAGES`, `GAUDI_SCAL_AUX`, `GAUDI_SCAL_CFG_SUBMIT` on
`gaudi-bringup fw_config_eng`.

> **Done — see §16.** All three extraction targets are answered there (and the
> "block base" question turned out to be a red herring: 0x1000007FFCA08000 is
> exactly what scal uses; our barrier bits were the stall). Knobs on
> `gaudi-bringup fw_config_eng` are now `GAUDI_SCAL_CFG_STAGES` (empty = full),
> `GAUDI_SCAL_CFG_SIZE` (engine config size, default 252) and
> `GAUDI_SCAL_CFG_SUBMIT=inline` (default is scal's bare-CpDma form).

## 16. The scal dump, decoded — M3b′ (2026-10-26)

§15's decode is done, and it changed the diagnosis. The walker is
`agent-plans/llama.cpp/gaudi/tools/hl_decode_dump.py` (`--walk N` decodes one
CpDma payload); with the packet-length table from §15 every payload in
`/tmp/cb2.txt` now consumes **exactly** to its end — no packet-type surprises
beyond the `WRegBulk`/`WriteArcStream` sizes already listed there.

**Shape of the capture.** 287 CBs, 93 host maps, 214 CpDma payloads. The
per-core FW config programs are payloads 90-151; each is submitted by a
**16-byte CB that is nothing but `CpDma(src = cb+128, size = program)`** with
`upper_cp = 0` — so the whole program (base2/base3, fence, every aux write,
scratchpads) is inside the fetched payload, and our old "preamble in the CB +
aux writes in the payload" split was never scal's form.

**Which QMAN gets which program** (arc_num = `CPU_ID_*` from
`gaudi2_arc_common_packets.h`, qid from the chunk's `queue_index`):

| payload | qid | arc_num | core | SP2 |
|---|---|---|---|---|
| 93 | **20** | 6 | DCORE0_TPC0 | 0xFC |
| 94-98 | 24,28,32,36,40 | 7-11 | DCORE0_TPC1-5 | 0xFC |
| 100-105 | 60,64,68,72,76,80 | 12-17 | DCORE1_TPC0-5 | 0xFC |
| 92 | 16 | 31 | DCORE0_MME0 | 0xFC |
| 90 / 91 | 0 / 4 | 41 / 42 | DCORE0_PDMA0/1 | 0xFC |
| 80-83 | 64,68,72,128 | 1,2,3,5 | ARC_FARM_ARC1..3,5 | 0x50C |

Two corrections to earlier assumptions: **the engine config goes on the core's
own QMAN** (TPC0 → qid 20, exactly what we submit), and **the scheduler config
does not go on qid 60** — 60 is DCORE1_TPC_0_0; the four ARC-farm schedulers in
this capture use qids 64/68/72/128. Their SP2 is 0x50C = 1292 B, which our
vendored `scheduler_config` matches byte-for-byte.

**dcore0/tpc0's program, verbatim** (payload 93, 584 B = 376 B core config +
208 B tail):

```
WReg32 a240/A254, a244/A258, a248/A25C, a24C/A260   cp_msg_base2[0..3] = core DCCM (0x1000007ffcc80000 for this core)
WReg32 a250/A264                                    cp_msg_base2[4]   = c_local_address 0x1000007ffca00000
WReg32 a278/A28C                                    cp_msg_base3[4]   = 0x1000007ffca08000
WReg32 a2F0  = 0                                    cp_fence0_cnt[4]
Wait(32,1,0)                                        d0 = 0x01000020
Fence(0,1,1)                                        cfg = 0x00010001
MsgShort(3) x32, in this order:
  hbm0 154=0x10016001 150=5 170=0x180000      # msb, lsb(addr/256MB), slot 6*256KB
  sram 134=0x10016001 130=5                   # GP0 19C/180, then
  hbm1 15C/158 + 174=0   hbm2 164/160 + 178=0   hbm3 16C/168 + 17C=0
  pci  13C=0xFFF07800 138=9                   # host aperture 0xfff0780090000000
  gp1..gp5 1A0/184 1A4/188 1A8/18C 1AC/190 1B0/194
  arc_num 114=6
  SP0 300=0xF4A0A2A0   SP1 304=0x52000000   SP2 308=0x000000FC
```

All `MsgShort`s use **base 3** and **no packet carries a barrier bit**. The
`0x10016001/5` pairs are `m_coresBinaryDeviceAddress` (0x10016001_50000000) —
the same value scal uses for *every* unconfigured memory extension, PCI being
the only exception.

**Why our program stalled (root cause, card-confirmed).** Our base3 `WReg32`s
carried `barrier::eng` (added earlier as a "make base3 land first" fix). A
barrier bit makes the CP hold the *following* packet until the engine acks —
and the ARC is halted, so that ack never comes: the base2/base3 packets retried
and the first aux write behind them never retired. Nothing was wrong with the
address: **0x1000007FFCA08000 is exactly what scal points base3 at**, so §15's
"both candidates are wrong" was a misdiagnosis. Two more gaps in the same area:
scal's `Fence(0,1,1)` is preceded by `Wait(32,1,0)`, which is what increments
the fence counter the fence then retires against (our bare fence could never
complete), and the region writes (SRAM/GP0/HBM1-3/PCI/GP1-5) are part of the
same program, not optional extras.

After mirroring all of that, on silicon (2026-10-26):

```
[FWC INFO] config program 376 B (aux 0x1000007ffca08000, SP0 0xf4a0a2a0)
[FWC INFO] config program (CpDma wrapper 16 B, program 376 B on qid 20) completed (status 0)
[FWC INFO] core 6 out of halt
[FWC INFO] canary 0x00010000 written to core 6 dccm+0x0
[FWC FAIL] dccm read: block map failed ...      # ~100 ms later: device already resetting
```

`dmesg`: `PCIE_ADDR_DEC_ERR ... Going to reset device`, uncorrectable 20 -> 23.
So **the QMAN half of M3b is done** — a config program now submits, retires and
runs on a fresh driver load — and the failure moved into the FW's own post-init,
which the driver kills within ~100 ms of the canary.

**The engine config buffer is 252 B, not our 176 B.** SP2 is `sizeof(the box's
engine_config_t)`; the scheduler half (1292) matches our header exactly, so the
box's *engine* struct carries 19 more dwords than
`qman_fw/engines-arc/include/gaudi2_arc_host_packets.h` at our snapshot. Not
recoverable from what ships on the box: the 1.24.2 image's hl-thunk copy is the
same 176-B header, the `engines_fw/*.so` BFM builds are stripped (no DWARF, only
`fmt` log strings), and `libscal.so` exports no symbols. The rung now writes a
zero-padded 252-B blob (`GAUDI_SCAL_CFG_SIZE` overrides) with our fields at
their vendored offsets.

**Remaining suspects for the post-init fault**, from
`Scal_Gaudi2::fillEngineConfigs` — fields scal fills that we leave zero:

1. `synapse_params = m_arc_fw_synapse_config_t` (16 dwords, `[0]` =
   `sync_scheme_mode`). scal binary-copies a struct handed to `scal_init()` by
   synapse; we write all zeros, i.e. the *legacy* sync scheme. A TPC engine
   post-initing under a scheme it does not support is the prime suspect.
2. `cmpt_csg_sob_id_base/count` — the compute completion-group SOB window.
   scal takes both from its compute-completion SOs pool; ours are 0.
3. `eng_resp_config[]` / `dccm_queue_count` per cluster ✓ (we do set queue 0),
   and `mon_start_id` = illegal index for **non-compute** engines (we set it for
   every core).

**Next (no design work left, just data):** dump scal's own config *bytes*.
`DeviceDmaBuffer::commit()` copies the config host→device through the workload,
so extending `hl_dump_submit.c` to follow LIN_DMA sources (translate src VA back
through the recorded `host_memory_map` ranges, dump min(size, 1 KB)) yields the
exact 252-B blob — layout and all — in one Synapse run. Then diff it against
`scal_init_fill_engine_config` and the PCIE_ADDR_DEC_ERR should name itself.

Also noted, not yet needed: TPC payloads carry a 13-packet `MsgLong` tail (MME
7, PDMA 0) that `createCoreConfigQmanProgram` in our local scal snapshot does not
emit — either a newer scal revision on the box or a second program merged into
the same CB. It touches the per-cluster "dup-trans"/monitor registers; it should
not be needed for a heartbeat, but expect it in the diff.

**Regression guard:** `test-gaudi-scal-init` (7 gtests) pins the whole program
against this section — packet lengths, the 13-word preamble, the Wait/Fence
pair, "no barrier bits anywhere", all 32 aux offsets/values in scal's order, the
bisect stage sizes (80/96/120 B, matching the earlier card runs) and SP0.

## 17. M3b, second pass (2026-10-26 PM) — the program and the handshake are right; the FW dies in pre-init

Follow-up session. Short version: **the config program, the aux values and the
FW image are all correct and verified against scal's own run.** What is still
missing is the *rest of scal's init* — the engine FW's pre-init trips a device
error before it sets `eng_type` when it is brought up on its own.

**The engine config blob, captured.** The oracle now follows LIN_DMA sources
(§15 tracked CpDma payloads only), and `DeviceDmaBuffer::commit()` copies every
FW config host→device with a LIN_DMA from a just-mapped host buffer — so the
config bytes fall straight out of the dump. One Synapse run gives all 62 engine
blobs (252 B each) and the 6 scheduler blobs (1292 B each, matching our struct
exactly). Layout of the box's engine config (offsets are the *box's*, not our
vendored 176-B header's):

```
0x00 version (0x1a)          0x04 soset_pool_start_sob_id   0x08 mon_start_id
0x0c soset_dbg_mon_start_id  0x10 b2b_mon_id                0x14 (per-cluster, 4 per some core)
0x18 0xfffff800  0x1c 0x1000ffff (constant, unknown)         0x20 dccm_queue_count
0x24 eng_resp_config[]       0x38 engine_count_in_asic[5]     0x4c engine_index
0x50 num_engines_in_group    0x54 cmpt_csg_sob_id_base       0x58 cmpt_csg_sob_id_count
0x5c / 0x60 / 0x64 (compute-only)   0x68 psoc_arc_intr_addr (0xfcc4b13c)
0x6c synapse_params[16]      — [0] = 1 = ARC_FW_GAUDI2_SYNC_SCHEME, [1]/[2] = 0x10001
0xac nic_edma_pm/sm/sl       0xb8..0xf0 0x7000..0x700e (constant, unknown)
```

Two runs' blobs are bit-identical, so every address in them is stable. The
complete TPC0 blob is embedded as `k_engine_config_ref` in `gaudi-scal-init.cpp`
(`GAUDI_SCAL_CFG_REF=1` selects it); the offsets above are also why our
field-based fill was wrong — `dccm_queue_count` sits at 0x20, not 0x1c, and the
synapse params start at 0x6c.

**Reference timeline from a real scal run** (new oracle feature
`HL_DUMP_DCCM_CORE=6`: a thread samples the engine ARC's `engine_arc_reg_t`
every 2 ms and logs changes):

```
ARC t=0ms     canary=0x00000000 hb=0      type=0
ENGINES t=1653ms cmd=2 n=6  ids=0..5            # RUN the schedulers
ENGINES t=1660ms cmd=2 n=62 ids=6..67           # RUN the engines
ARC   t=1660ms canary=0x00000000 hb=0      type=1     # <- pre-init done, ~0-2 ms after RUN
ARC   t=1626.. canary=0x00010000 hb=36756  type=1     # <- heartbeat starts after the canary
```

So the FW's pre-init is *fast* (eng_type within a poll tick of RUN), the FW
**does not clear the canary** (it stays 0x10000 for the process lifetime), and
the heartbeat starts only after the host writes it. Ordering matters:
`RUN → (FW pre-init, eng_type) → host writes canary → FW post-init, heartbeat`.
Writing the canary immediately after RUN is at best a no-op and at worst a race.

**Our DCCM image is right.** The oracle dumps the 32 KB DCCM at
`HL_ENGINE_CORE_RUN`, and the rung dumps its own loaded block
(`GAUDI_DUMP_DCCM=<path>`). Byte-diff: 3975 differing bytes out of 32768 — all
of them live state (canary/heartbeat/engine_type at +0, queue pointers at
0x1000, the 0x8f8f8f8f stack fill at 0x2000). The image load and parse are
correct, so §14's "DCCM sections start with zero words" is not a red flag.

**What still fails, and how.** With the program at 376 B, our aux values
(0x1000007FFCA08000, SP0 0xF4A0A2A0, regions, arc_num 6) and scal's exact
config blob, on a fresh driver load:

```
config program (CpDma 16 B, program 376 B on qid 20) completed (status 0)
core 6 out of halt
pre-init t+5ms: canary=0x00000000 hb=0 eng_type=0 assert=0x0 exc=0x0
[FWC FAIL] dccm read: block map failed          # device already resetting
```

i.e. `PCIE_ADDR_DEC_ERR` within a few ms of RUN, **before** `eng_type` is ever
written. A minimal 80-B program (base2 only) gets ~30 ms instead of ~5 ms, but
also dies. The config contents make no difference (ref blob vs our field-based
fill), so the fault is not in the config.

**Conclusion.** The queue half of M3b is finished; the FW half is blocked on
init steps we do not perform. scal's order is:
`haltCores → resetQMANs → configureSMs → loadFWImage → loadTPCNopKernel →
configSchedulers → configEngines(RUN) → activateEngines`. We do halt +
resetQMANs + loadFWImage + configEngines + activateEngines. The two skipped
steps are exactly the ones an engine FW's pre-init consumes:

1. **`configureSMs`** — the sync-manager init (its three MsgLong programs are
   already captured byte-exact in the dump: 832 B + 2×2048 B). The FW arms
   monitors and writes SOBs in pre-init; on an unconfigured SM that is the
   obvious candidate for a decode error.
2. **`loadTPCNopKernel`** — a 288-byte kernel blob in DRAM, 2 KB aligned, whose
   device address goes into the config; ours is 0 and scal's captured blob
   points at scal's (now freed) buffer, which is *also* a decode-error
   candidate for the TPC specifically.

Next probes, cheapest first:

- **PDMA control test** (non-compute, so no NOP kernel): bring up arc 41
  (`qid 0`, `eng_pdma_tx.bin`, DCCM `mmPDMA0_QM_ARC_DCCM_BASE`, HBM slot 41).
  If a PDMA engine heartbeats where the TPC does not, the environment is fine
  and M3b's engine half is done for non-compute engines.
- **Replay `configureSMs`** from the captured programs (they are pure MsgLong
  writes to absolute SM addresses, so the submitting QMAN does not matter) and
  re-run the TPC probe.
- **Load a NOP kernel** and point the config's kernel-address field at it — the
  field's offset is still unknown (candidates 0x14/0x18/0x1c, all constant or
  per-cluster in the capture), so this needs a scal run with a *second*
  NOP-kernel placement to diff against.

### 17.1 PDMA control test + the completion-queue probe (same day)

`fw_config_eng` is now target-parameterised (`GAUDI_M3B_CORE`): core 6 uses
`eng_tpc_cmpt.bin` on qid 20, **core 41 (DCORE0_PDMA0) uses `eng_pdma_rx.bin`
on qid 0** with DCCM `0x1000007FFCC80000`, and the HBM pool grew to 48 slots so
slot 41 (`0xA40000`) exists. The captured PDMA0 config blob is embedded
alongside the TPC one (non-compute: no mon ids, 2 DCCM queues, engine_index 0,
num_engines_in_group 1).

Result: **PDMA0 dies exactly like the TPC** — `PCIE_ADDR_DEC_ERR` within ~5 ms
of RUN, before `eng_type`. So the failure is not compute-specific and not the
TPC NOP kernel; every engine FW needs something we do not provide.

The obvious shared dependency is the completion path: the FW bumps its CQ
counter when work completes, and a CQ whose `cq_base_addr` points nowhere is a
decode error. `configureCQs` writes `cq_base_addr_l/h`, `cq_size_log2` and
`cq_inc_mode` in the dcore's sync-manager global block
(`block_sob_glbl`: +0x050/+0x150/+0x250/+0x850, 64 entries each;
`mmDCORE0_SYNC_MNGR_GLBL_BASE` = 0x1000007FFC11E000, stride 0x200000 per dcore,
`c_cq_size_log2` = 3). A five-packet program doing exactly that for dcore0/cq0,
pointing at a counter buffer carved out of our pool (slot 46), was added to the
rung.

**It never retires** — on qid 0 (PDMA0's own QMAN) *and* on qid 20
(dcore0/tpc0), both with a clean `resetQMANs` first: the CS times out, the
device takes another `PCIE_ADDR_DEC_ERR` (uncorrectable 37 -> 41) and
self-resets. So the SM message write itself is the decode error.

**And scal never writes that block either.** Across the whole capture, every
SM-global `MsgLong` targets 0x1000007FFC31E000 (dcore1), 0x…51E000 (dcore2) or
0x…71E000 (dcore3) — `0x1000007FFC11E000` (dcore0) appears *zero* times. Two
readings: dcore0's SM global is not reachable/present on this part, or the
engines of dcore0 are meant to use another dcore's SM (their configs' mon/sob
ids carry sm index 3: `0x6400 = 3*8192 + 1024`, `0x1828 = 3*2048 + 40` — the
same term for every TPC and PDMA core in the capture, i.e. one shared SM).

Next probes, in order:

1. Write the *same* CQ program at dcore1's global block (0x1000007FFC31E000).
   If it retires, "dcore0's SM is unreachable" is confirmed and the address was
   the whole problem; if it also faults, our QMANs cannot message SM blocks at
   all and the enablement (externals / `cp_msg_base*` seeding before the write)
   is the thing to find.
2. Port `configureSMs` properly (allocateCompletionQueues + configureCQs +
   configureMonitors) using the completion-group model, on the SM the engine
   configs actually name — this is M4's `configSchedulers`/`configureSMs` half,
   and it is now the direct prerequisite for any engine heartbeat.

### 17.2 SM addressing pinned down; a single CQ is not enough (same day)

The CQ probe is now parameterised (`GAUDI_CQ_DCORE`, `GAUDI_CQ_QID`) so the two
axes — which SM global block, which QMAN submits — can be separated. Results:

| SM block | submitting QMAN | result |
|---|---|---|
| dcore0 `0x1000007FFC11E000` | qid 0 (PDMA0) | **never retires**, PCIE decode error |
| dcore0 `0x1000007FFC11E000` | qid 20 (dcore0/tpc0) | **never retires**, PCIE decode error |
| dcore1 `0x1000007FFC31E000` | qid 60 (dcore1/tpc0) | **completes (status 0)** |
| dcore3 `0x1000007FFC71E000` | qid 132 (dcore3/tpc0) | **completes (status 0)** |

So message writes to a sync-manager global block work fine — from a QMAN of the
*same dcore*. dcore0's SM global block is simply not decodable (scal never
touches it either, §17.1), and the engines' own configs name **sm index 3**
(`cmpt_csg_sob_id_base` 0x6400, `mon_start_id` 0x1828) — i.e. dcore3's SM.

Configuring CQ 0 on **dcore3's** SM (from qid 132, completes cleanly) and then
running TPC0 still ends the same way: `PCIE_ADDR_DEC_ERR` within ~5 ms of RUN,
before `eng_type`. One CQ is not the missing piece — the engine FW's pre-init
wants the rest of scal's init, i.e. the completion-group model
(`configureCQs` for every group + `configureMonitors` + the scheduler that owns
those streams). That is M4's `configSchedulers`/`configureSMs` half, and it is
now clearly the only path to an engine heartbeat.

Two side effects worth keeping:

- **qid -> ARC mapping fixed.** The dcore blocks after dcore0 are 24 qids wide,
  not 40: dcore2's TPC block starts at **96** and dcore3's at **132**
  (dcore1's at 60 happens to equal `20 + 40`). `gaudi2_tpc_qid()` now uses a
  per-dcore start table and `gaudi2_queue_to_arc_cpu()` covers dcore2/3
  (ARC18-23 / ARC24-29). Before this, qid 132 mapped to cpu 255, which the
  driver rejected with "Invalid engine id 255 (max 68)".
- **Recovery:** that invalid-id call plus the following decode error pushed the
  driver into "Consecutive fatal errors, stopping hard reset / Device is NOT
  usable", i.e. it stopped retrying on its own. `echo 1 | sudo tee
  /sys/class/accel/accel0/device/hard_reset` *did* recover it (FW reload, ~60 s
  until hl-smi shows a temperature again) — worth trying before reaching for a
  reboot.

### 17.3 The whole CQ block is not it either — M4 is the only path left

Configuring **24 completion queues** on dcore3's SM (the block scal programs,
1920 B of `MsgLong`s: `cq_base_addr_l/h`, `cq_size_log2`, `cq_inc_mode` 0→1 per
CQ, all pointing into our own counter buffer) completes cleanly (status 0) —
and TPC0 still dies in pre-init within ~5 ms of RUN, before `eng_type`.

So the SM *completion-queue* state is not what the engine FW's pre-init is
missing. What remains in scal's init that we skip is the part with real
structure:

- `configureMonitors()` — per completion group: a long-SO reset, monitor config
  words (`MonitorG2::buildConfVal`), payload address/data pairs and a long-SO
  increment, 3+ monitors per group, plus `force_order` handling. This is where
  the SOBs and monitors the engine configs *name* (`sob_start_id` 0x4002,
  `mon_start_id` 0x1828, `cmpt_csg_sob_id_base` 0x6400) actually come alive.
- `configSchedulers()` — the scheduler ARCs (their `scheduler_config_t` matches
  ours byte-for-byte; canary at DCCM+0x180, heartbeat +0x184) and, in scal's
  order, they are RUN *before* the engines.
- `loadTPCNopKernel()` for compute engines.

Those three are M4. The engine-side probing is done: everything we could check
in isolation (image, aux program, config layout, SM addressing, CQs) is verified
correct, and the remaining dependency is the scheduler/monitor environment.

Cheap next experiments, for whoever picks M4 up:

1. **Run one scheduler** (e.g. arc 1, qid 64 per the capture) before the
   engine: halt + DCCM (64 KB, 2 chunks) + `scheduler_config` in HBM + SP0/1/2 +
   RUN + canary at DCCM+0x180, then poll the heartbeat at +0x184. If the
   scheduler FW runs, the engine probe becomes a two-step test and we learn
   whether the engine needs it.
2. **Port `configureMonitors`** — it is data-driven: the capture has the exact
   register/value stream for dcore1-3 (payloads of ~127-143 `MsgLong`s into
   0x…31E000/51E000/71E000 plus the per-cluster blocks at 0x…50a000/508000/
   50c000/510000), so it can be reconstructed value-for-value before it is
   understood.

`bringup_program` now carries 4 KB (the CQ block alone is 1.9 KB), and
`fw_config_eng` configures the CQ block via `scal_init_build_cq_program(dcore,
first, count, counter_va)`.
