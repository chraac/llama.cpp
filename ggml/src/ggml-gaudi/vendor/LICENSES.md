# Vendored headers — provenance

Minimal self-contained header subset for the ggml-gaudi backend (route plan §4).
Each file is vendored verbatim from its pinned upstream except where a local
modification is noted in the file itself.

| File | Upstream | Upstream license | Pinned at |
|---|---|---|---|
| `gaudi2_packets.h` | [hl-thunk-open](https://github.com/HabanaAI/hl-thunk-open) `include/specs/gaudi2/gaudi2_packets.h` | MIT (SPDX) | `2a0673214b7ac03fefac5639b53d63fc3206ec49` |
| `asic_reg/gaudi2/dcore0_tpc0_cfg_regs.h` | hl-thunk-open `include/specs/gaudi2/asic_reg/` | MIT (SPDX) | `2a0673214b7ac03fefac5639b53d63fc3206ec49` |
| `asic_reg/gaudi2/dcore0_tpc0_qm_regs.h` | hl-thunk-open `include/specs/gaudi2/asic_reg/` | MIT (SPDX) | `2a0673214b7ac03fefac5639b53d63fc3206ec49` |
| `tpc_elf_api.hpp` | [SynapseAI_Core](https://github.com/HabanaAI/SynapseAI_Core) `external_includes/tpc_elf_api.hpp` | MIT (SPDX) | master (2026-10-22 clone) |

Local modifications:

- `gaudi2_packets.h` — off-Linux `__u*` typedef stand-ins replacing
  `<linux/types.h>` (comment in place); no layout change.

Notably **not** vendored (deliberate, 2026-10-22): `gc_interface.h` and
`tpc_kernel_lib_interface.h`. The copies shipped in the habanatools
`1.24.2-481` .deb are marked proprietary/unauthorized-copying, so they must not
be committed to this MIT repository. The kernels/glue and simulator-test
targets (all gated behind `GGML_GAUDI_KERNELS`, which requires habanatools and
is only ever enabled inside the builder container) include them straight from
`/usr/lib/habanatools/include` — which also guarantees the glue contract
matches the pinned `libtpcsim_shared.so` / `libtpc_tests_core_ext.so`.

The mainline-kernel `drivers/accel/habanalabs/gaudi2/gaudi2_packets.h` is
GPL-2.0 and is never used — the vendored packet header is the MIT hl-thunk-open
version above.
