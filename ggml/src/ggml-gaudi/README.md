# ggml-gaudi — Intel Gaudi (HLTHUNK route) backend

Raw command-submission backend for Habana Gaudi 2: mainline-style KMD + `libhlthunk`
(hl-thunk-open, MIT), hand-built QMAN command buffers, zero SynapseAPI. Design:
`agent-plans/llama.cpp/gaudi/ggml-gaudi-design-notes.md` + route plan
(`ggml-gaudi-plan-hlthunk.md`); the H3 evidence base lives beside them in
`agent-plans/llama.cpp/gaudi/h3-oracle-notes.md` (planning repo, not this one).

**Status (2026-10-25):** H0–H2 done (scaffold, shim+stub+mock ADD e2e, TPC kernels +
sim + CB goldens). **H3a done**: full CS/CB shim, v20 ELF decoder, session + real
LIN_DMA copies, the real `hlthunk` launcher, and the `gaudi-bringup` ladder — all
CI-green against the stub. **Rung-1 v2 (sched-ARC transport) implemented + card-tested**:
submissions ride the debug-ioctl ECB envelope + pure-HW SOB/monitor/CQ completion
(oracle-notes §11), all CI-green. Card verdict (oracle-notes §12): the transport lands
(SET_MODE, SCHED_SUBMIT_BUF, hw-block DCCM map, sync-manager info all work), but
production FW never consumes the DCCM queue — it's the pin's *own BFM FW* that polls it.
**Rung-1 v3 (scal-ccb stream transport, plan §H3c) implemented + CI-green** — its
card run (oracle-notes §14) found the real blocker: *the driver never loads the
scheduler/engine ARC firmware*, so with a fresh driver load every transport is
inert. **H4 (FW bring-up) is now the open milestone**: M1 (halt + `resetQMANs`
over the plain user-CB path) and M2's parser (vendor FW images) pass on the card;
next is getting the images onto the cores and configuring them.

## Layout

| Path | What |
|---|---|
| `ggml-gaudi.cpp` | reg/device/backend/buffer vtables, eager loop |
| `gaudi-ops.cpp` | op dispatch (ADD) |
| `gaudi-launch.{h,-mock.cpp,-hlthunk.cpp}` | launcher interface, CI mock, the real loader |
| `gaudi-kernel-loader.{h,cpp}` | kernel ELF decode + upload-once cache |
| `gaudi-hlthunk-shim.{h,cpp}` | dlopen'd libhlthunk pfns (ABI pinned to hl-thunk @ 2a06732) |
| `gaudi-hlthunk-session.{h,cpp}` | per-fd session: user CBs, submit/wait, LIN_DMA copies |
| `gaudi-arc-cmds.h` | sched-ARC dispatch envelope + queue→(cpu, group) tables (vendored MIT) |
| `gaudi-sched-arc.{h,cpp}` | rung-1 v2 transport: debug-mode gate + SCHED_SUBMIT_BUF carrier |
| `gaudi-scal-stream.{h,cpp}` | rung-1 v3 transport: ccb ring registration + ACP PI doorbell + `gaudi_dispatch_ecb()` router |
| `gaudi-ecb-list.{h,cpp}` | ECB lists + the `update_recipe_base`/`dispatch_compute_ecb_list` ring program |
| `gaudi-scal-init.{h,cpp}` | FW bring-up (plan §H4): core halt/run, `resetQMANs` program, ARC FW image parser |
| `gaudi-completion.{h,cpp}` | pure-HW completion DB: counter CQ + SOB/monitor tail patching |
| `gaudi-cb.{h,cpp}` | QMAN packet builder + golden-byte tests (`tests/cb_golden/`) |
| `gaudi-qids.h` | queue ids pinned from the driver UAPI |
| `gaudi-tpc-elf.{h,cpp}` | MIT-clean tpc-clang v20 ELF decoder (header == `.tpc_metadata`) |
| `kernels/` | TPC-C kernels + glue + sim gtests (habanatools-gated) |
| `gaudi-scal-sync.{h,cpp}` | sync-manager env: SM id allocator, CQ/monitor builders, scheduler config + program (H4 M4) |
| `test_stubs/` | CI stub libhlthunk (+ submission journal + mini sync manager + stepped FW model) |
| `tests/` | host gtests + `gaudi-bringup` |

## Environment knobs

| Knob | Meaning |
|---|---|
| `GGML_GAUDI_LAUNCH` | launcher selection: `mock` (default/auto) \| `hlthunk` (real; falls back to mock without a device) |
| `GGML_GAUDI_KERNEL_PATH` | kernel ELF dir (default `./kernels`; files `<name>_gaudi2.o`, `ggml_` prefix stripped) |
| `GAUDI_SUBMIT` | submission transport: `sched` (default — f/w scal scheduler via the ECB envelope) \| `stream` (production scal ccb ring + ACP PI doorbell, plan §H3c) \| `legacy` (direct user-CB CS chunks, stock systems) |
| `GGML_GAUDI_FAKE` | path to `libggml-gaudi-stub.so` — CI mode (fake device over an mmap pool) |
| `GGML_GAUDI_STUB_COMPUTE` | `1`: the mock launcher CPU-computes claimed ops over the stub pool |
| `GGML_GAUDI_LIBRARY` | explicit libhlthunk path (default SONAMEs `libhlthunk.so` / `libhl-thunk.so`) |
| `GGML_GAUDI_STRICT_VERSION` | `1`: fail device init when hlthunk's version lacks the pinned train (`1.24.2`) |
| `GGML_GAUDI_TPC` | launch-TPC index (default: first enabled); the FW bring-up path uses a dcore whose SM is reachable (dcore3 = index 18) |
| `GAUDI_SM_DCORE` / `GAUDI_SM_QID` | `fw_sm_config` target SM + submitting QMAN (defaults 3 / 132) |
| `GAUDI_FW_STEPS` | `fw_bringup` bitmask: 1 halt, 2 SM env, 4 scheduler, 8 scheduler handshake, 16 NOP kernel, 32 engine, 64 activate (default `0x7f`) |
| `GAUDI_FW_SCHED_ARC` | scheduler ARC to bring up (default 1 = scaleout_recv; qids 60/64/68/72 for arcs 0-3, 56/128 for the MME slaves) |
| `GAUDI_FW_SCHED_CFG` / `GAUDI_FW_SCHED_RAW` | use the ported scheduler-config fill / the plain core program instead of scal's captured ref + replay |
| `GAUDI_FW_SCHED_NO_TAIL` | `1`: skip arc 1's captured monitor head + dup-eng tail (implied for arcs other than 1) |
| `GAUDI_FW_SM_REPLAY` | `0`: skip scal's captured configureMonitors replay (default on — the FW re-arms those monitors) |
| `GAUDI_FW_SM_SNAP` | `1`: dump each SM's armed monitors right after RUN (diagnostic) |
| `GAUDI_FW_SCHED_ALL` | `0`: bring up only `GAUDI_FW_SCHED_ARC` instead of all six schedulers |
| `GAUDI_FW_SCHED_MME` | `1`: also load/RUN the two MME-slave schedulers (their two-half DCCM load is still being pinned down) |
| `GAUDI_FW_SCHED_STRICT` | `1`: a scheduler that cannot be prepared is fatal (default: MME slaves are skipped) |
| `GAUDI_FW_NOP` / `GAUDI_FW_NOP_FIELD` | load the synthesized TPC NOP kernel / the config dword to patch (default 0x14) |

## Bringing up a card (H3b)

The ladder binary ships beside the tests (`bin/gaudi-bringup`), staged to
`build_gaudi/` by the builder repo. On the card host (Docker + habanalabs DKMS
1.24.x, driver ≥ image):

```
run_device.sh --host <user@host> -- ./gaudi-bringup smoke         # rung 1: always first
run_device.sh --host <user@host> -- ./gaudi-bringup load_and_exe  # rung 2 (debugfs: sudo)
run_device.sh --host <user@host> -- ./gaudi-bringup tcl_readback  # rung 3: pins the TCL layout
run_device.sh --host <user@host> -- ./gaudi-bringup add_launch    # rung 4: ADD on device
run_device.sh --host <user@host> -- ./gaudi-bringup sob_chain     # rung 5
run_device.sh --host <user@host> -- ./gaudi-bringup scal_stream   # §H3c a/b: FW + ring probe
run_device.sh --host <user@host> -- ./gaudi-bringup qman_reset    # §H4 M1: halt + resetQMANs
run_device.sh --host <user@host> -- ./gaudi-bringup fw_image      # §H4 M2: parse the FW images
run_device.sh --host <user@host> -- ./gaudi-bringup fw_load       # §H4 M2: load DCCMs
run_device.sh --host <user@host> -- ./gaudi-bringup fw_hbm        # §H4 M3a: HBM slots
run_device.sh --host <user@host> -- ./gaudi-bringup fw_sm_config  # §H4 M4/1: SM env, actively verified
run_device.sh --host <user@host> -- ./gaudi-bringup fw_bringup    # §H4 M4/2: the whole init (GAUDI_FW_STEPS)
run_device.sh --host <user@host> -- ./gaudi-bringup gemv_perf     # H4 perf: median us/run + GB/s + GFLOPS
run_device.sh --host <user@host> --env GGML_GAUDI_LAUNCH=hlthunk  # B6: exit criteria
```

**The driver does not load the scheduler/engine ARC firmware** — `scal` does, and
until it does the ARCs are empty and *no* transport executes (oracle-notes §14).
The vendor images ship with the habanalabs suite in `/opt/habanalabs/engines_fw/`;
`run_device.sh` mounts that directory read-only into the device container.
`qman_reset` proves the substrate (halt the launch core, submit scal's
`resetQMANs` program over the plain user-CB path) and `fw_image` parses and
validates the images — the two halves of plan §H4 M1/M2 that need no config
knowledge yet.

**H4 M4 (`fw_sm_config`, `fw_bringup`)** is the FW bring-up itself. The SM
environment is verified *actively*: a monitor armed on dcore3's sync manager is
fired by an SOB increment from a dcore3 QMAN, and the CQ counter must move
(readback-shaped checks can pass while the FW still dies — §17). `fw_bringup`
runs scal's whole order in one process (halt/QMAN reset → SM env → scheduler
DCCM+HBM+config+RUN → `sched_type`/canary/heartbeat → optional NOP kernel →
engine config+handshake), with `GAUDI_FW_STEPS` selecting the last step so one
run yields one diagnostic state. The scheduler config is scal's own captured
arc-1 blob by default; `GAUDI_FW_SCHED_CFG=1` swaps in the ported fill. The
engine config is scal's captured 252-B blob (our vendored header is 176 B).
Recovery after a decode error: `echo 1 | sudo tee
/sys/class/accel/accel0/device/hard_reset` + ~60 s.

Submissions default to the **sched-ARC transport** (rung-1 v2): each CB is dispatched
to the f/w scal scheduler through the `SCHED_SUBMIT_BUF` debug ioctl as a
dispatch-static-ECB envelope, and completion rides pure-HW SOB/monitor/CQ —
`GAUDI_SUBMIT=legacy` (or `--submit legacy`) keeps the v1 direct-queue CS chunks for
stock systems. **Rung-1 v2 expected pass** = the smoke rung's CQ-counter line moves:
the envelope executed on production FW. If it hangs silently: (a) check
dmesg/`hl-smi`, (b) map sched ARC0's DCCM and watch the queue pi/ci + canary, (c) try
the PDMA copy queue (`--qid 0`), (d) driver reload, then the scal-ccb fallback task
(oracle-notes §11 risk note).

**`GAUDI_SUBMIT=stream`** is the P1 fallback (plan §H3c): the production scheduler
polls per-stream cyclic command buffers, so the same CB is launched by writing
`UPDATE_RECIPE_BASE_V2` + `DISPATCH_COMPUTE_ECB_LIST_V3` into a 64 KB ring that the
host registered in `sched_registers_t.ccb[31]`, then ringing the ACP PI doorbell.
Completion is unchanged (SOB → monitor → counter CQ). The `scal_stream` rung walks
the transport only (DCCM snapshot, heartbeat, ring registration, one NOP); on a card
start there after a **driver reload**, since the §12 session left junk dwords in
`ccb[0]`.

`--shell` drops into the device container for debugfs/root probes. Rung 3 fixes
are data edits (TCL stride/word order in `gaudi-cb`) + a golden regen
(`GAUDI_CB_GOLDEN_REGEN=1`).

## Pins

hl-thunk-open `2a06732` · habanalabs suite `1.24.2-481` (tools + DKMS UAPI) ·
host driver: DKMS 1.24.x (driver ≥ image). The full evidence trail with line
references: `agent-plans/llama.cpp/gaudi/h3-oracle-notes.md`.
