# ggml-gaudi TPC kernels (H2)

Everything under this directory is gated behind `GGML_GAUDI_KERNELS` (default
OFF) and requires habanatools (`tpc-clang`, `libtpcsim_shared.so`,
`libtpc_tests_core_ext.so`, glue headers) — it is only ever built inside the
builder container (`chraac/llama-cpp-gaudi-builder`), driven by
`docker-gaudi/build_in_container.sh` in the wrapper repo.

## Layout

| Path | What |
|---|---|
| `*.c` | TPC-C kernels (`-march=gaudi2`), cross-compiled by tpc-clang into the build dir |
| `glue/` | `tpc_lib_api` glue (`GetKernelGuids` + `InstantiateTpcKernel`) embedding the compiled ELFs — **sim-harness only**: on the HLTHUNK route nothing loads the glue `.so` at runtime; the H3 loader consumes the ELFs directly |
| `tests/` | gtest sim harness (`sim_test.hpp`) + one test binary per kernel + the ELF-extract test |

## Kernels

| Kernel | Op | Index space | Notes |
|---|---|---|---|
| `add_f32_gaudi2` | ADD (f32) | dim0 = ceil(N/64), 64-lane vectors | tail lanes rely on the tensor unit's pad clamp |
| `gemv_f32_gaudi2` | MUL_MAT GEMV (f32 weights) | dim0 = N rows, K via 64 f32 lanes | row-per-work-point (1Cat control-GEMV pattern), `get_dim_size` for K |
| `gemv_bf16_gaudi2` | MUL_MAT GEMV (bf16 weights) | dim0 = N rows, K via 128 bf16 lanes | `convert_bfloat128_to_float128(SW_LINEAR)` + f32 MAC; `v_bf16_mul_acc32` upgrade deferred to H4 |

The same `sim-*` binaries run in the simulator by default and on silicon with
`TPC_RUNNER=1` — only the execution backend changes.

## Gotchas baked into the build (learned 2026-10-22)

- **Blob symbols**: tpc-clang compiles `./<name>.c` in the build dir so
  `objcopy -I binary` yields stable `_binary___<name>_o_start/end` symbols
  (the official Habana_Custom_Kernel recipe).
- **`libTpcElfReader.so` exports `main`** — `GTest::gtest_main` must precede
  it on the link line or the elf-dump tool's main wins and the gtest binary
  exits 2 parsing `--gtest_filter` as an ELF path.
- **`TensorDesc2.configuration` must be set** (elementSizeType | validDimMask
  << 8 | lastDim << 16, per HCK `tensor.h`) — a zero configuration crashes
  `RunSimulation` on 2-D tensors.
- **GetKernelGuids is capacity-based**: the caller sets `*num_kernels` to the
  buffer capacity; passing 0 with a valid buffer returns `GLUE_FAILED`.
- ~~**G1-era `tpc_elf_api.hpp` flag bitfields don't match tpc-clang v20 ELFs**~~
  **RECONCILED (H3 A3, 2026-10-23):** the v20 header is byte-for-byte the ELF's
  `.tpc_metadata` section (and v20 emits ELF32). The loader uses
  `../gaudi-tpc-elf.{h,cpp}`; the vendored G1 header stays reference-only and
  `tests/elf_extract_test.cpp` proves byte-equality vs the 1.24.2 reader .so.
