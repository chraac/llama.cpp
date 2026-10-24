# ggml-gaudi — Intel Gaudi (HLTHUNK route) backend

Raw command-submission backend for Habana Gaudi 2: mainline-style KMD + `libhlthunk`
(hl-thunk-open, MIT), hand-built QMAN command buffers, zero SynapseAPI. Design:
`agent-plans/llama.cpp/gaudi/ggml-gaudi-design-notes.md` + route plan
(`ggml-gaudi-plan-hlthunk.md`); the H3 evidence base lives in `docs/h3-oracle-notes.md`.

**Status (2026-10-24):** H0–H2 done (scaffold, shim+stub+mock ADD e2e, TPC kernels +
sim + CB goldens). **H3a done**: full CS/CB shim, v20 ELF decoder, session + real
LIN_DMA copies, the real `hlthunk` launcher, and the `gaudi-bringup` ladder — all
CI-green against the stub. Remaining: **H3b card bring-up** (rung ladder on the remote
host via `run_device.sh`), then the H4/H5 op ladder.

## Layout

| Path | What |
|---|---|
| `ggml-gaudi.cpp` | reg/device/backend/buffer vtables, eager loop |
| `gaudi-ops.cpp` | op dispatch (ADD) |
| `gaudi-launch.{h,-mock.cpp,-hlthunk.cpp}` | launcher interface, CI mock, the real loader |
| `gaudi-kernel-loader.{h,cpp}` | kernel ELF decode + upload-once cache |
| `gaudi-hlthunk-shim.{h,cpp}` | dlopen'd libhlthunk pfns (ABI pinned to hl-thunk @ 2a06732) |
| `gaudi-hlthunk-session.{h,cpp}` | per-fd session: user CBs, submit/wait, LIN_DMA copies |
| `gaudi-cb.{h,cpp}` | QMAN packet builder + golden-byte tests (`tests/cb_golden/`) |
| `gaudi-qids.h` | queue ids pinned from the driver UAPI |
| `gaudi-tpc-elf.{h,cpp}` | MIT-clean tpc-clang v20 ELF decoder (header == `.tpc_metadata`) |
| `kernels/` | TPC-C kernels + glue + sim gtests (habanatools-gated) |
| `test_stubs/` | CI stub libhlthunk (+ submission journal) |
| `tests/` | host gtests + `gaudi-bringup` |

## Environment knobs

| Knob | Meaning |
|---|---|
| `GGML_GAUDI_LAUNCH` | launcher selection: `mock` (default/auto) \| `hlthunk` (real; falls back to mock without a device) |
| `GGML_GAUDI_KERNEL_PATH` | kernel ELF dir (default `./kernels`; files `<name>_gaudi2.o`, `ggml_` prefix stripped) |
| `GGML_GAUDI_FAKE` | path to `libggml-gaudi-stub.so` — CI mode (fake device over an mmap pool) |
| `GGML_GAUDI_STUB_COMPUTE` | `1`: the mock launcher CPU-computes claimed ops over the stub pool |
| `GGML_GAUDI_LIBRARY` | explicit libhlthunk path (default SONAMEs `libhlthunk.so` / `libhl-thunk.so`) |
| `GGML_GAUDI_STRICT_VERSION` | `1`: fail device init when hlthunk's version lacks the pinned train (`1.24.2`) |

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
run_device.sh --host <user@host> --env GGML_GAUDI_LAUNCH=hlthunk  # B6: exit criteria
```

`--shell` drops into the device container for debugfs/root probes. Rung 3 fixes
are data edits (TCL stride/word order in `gaudi-cb`) + a golden regen
(`GAUDI_CB_GOLDEN_REGEN=1`).

## Pins

hl-thunk-open `2a06732` · habanalabs suite `1.24.2-481` (tools + DKMS UAPI) ·
host driver: DKMS 1.24.x (driver ≥ image). The full evidence trail with line
references: `docs/h3-oracle-notes.md`.
