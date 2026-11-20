# Vendored headers — provenance

Minimal self-contained header subset for the ggml-gaudi backend (route plan §4).
Each file is vendored verbatim from its pinned upstream except where a local
modification is noted in the file itself.

| File | Upstream | Upstream license | Pinned at |
|---|---|---|---|
| `gaudi2_packets.h` | [hl-thunk-open](https://github.com/HabanaAI/hl-thunk-open) `include/specs/gaudi2/gaudi2_packets.h` | MIT (SPDX) | `2a0673214b7ac03fefac5639b53d63fc3206ec49` |
| `asic_reg/gaudi2/dcore0_tpc0_cfg_regs.h` | hl-thunk-open `include/specs/gaudi2/asic_reg/` | MIT (SPDX) | `2a0673214b7ac03fefac5639b53d63fc3206ec49` |
| `asic_reg/gaudi2/dcore0_tpc0_qm_regs.h` | hl-thunk-open `include/specs/gaudi2/asic_reg/` | MIT (SPDX) | `2a0673214b7ac03fefac5639b53d63fc3206ec49` |
| `asic_reg/gaudi2/sob_glbl_regs.h`, `sob_objs_regs.h`, `qman_arc_aux_regs.h`, `arc_dup_eng_regs.h`, `gaudi2_blocks.h` | [Intel_Gaudi3_Software](https://github.com/intel/Intel_Gaudi3_Software) `specs/gaudi2/asic_reg_structs/` (sob_glbl, sob_objs, qman_arc_aux, arc_dup_eng) and `specs/gaudi2/asic_reg/gaudi2_blocks.h` | MIT (`COPYING.MIT` at the repo root) | local tree, 2026-10-26 (H4 M4) |
| `tpc_elf_api.hpp` | [SynapseAI_Core](https://github.com/HabanaAI/SynapseAI_Core) `external_includes/tpc_elf_api.hpp` | MIT (SPDX) | master (2026-10-22 clone) |
| `scal/gaudi2_stream_pkts.h` | [Intel_Gaudi3_Software](https://github.com/intel/Intel_Gaudi3_Software) `qman_fw/engines-arc/include/gaudi2_arc_{host,sched,eng,common}_packets.h`, `scal/{include/scal.h,src/platform/gaudi2/scal_{rt,init}_gaudi2.cpp}`, `specs/gaudi2/asic_reg/arc_farm_arc0_*_regs.h` | MIT (`COPYING.MIT` at the repo root; the `qman_fw` headers carry SPDX-MIT tags) | local tree, 2026-10-25 |
| `mme/` (h576) — the SynapseAI MME descriptor generator, verbatim: `mme/include` (43 files), `mme/src` (99), `specs` (74), `specs_external` (10), `specs_h9` (49), `3rd-parties/llvm/small_vector.h`, `3rd-parties/spdlog-1.10.0/include` (45), `habanalabs/include/uapi/drm/habanalabs_accel.h`, and the tree's `COPYING.MIT` | [Intel_Gaudi3_Software](https://github.com/intel/Intel_Gaudi3_Software) `mme/`, `specs*/`, `3rd-parties/{llvm,spdlog-1.10.0}/`, `habanalabs/include/uapi/` | MIT (`COPYING.MIT` at the repo root; the vendored `spdlog` is MIT too) | `6de1f66` (the h565 oracle pin, 2026-11-20) |

Local modifications:

- `gaudi2_packets.h` — off-Linux `__u*` typedef stand-ins replacing
  `<linux/types.h>` (comment in place); no layout change.
- `asic_reg/gaudi2/{sob_glbl,sob_objs,qman_arc_aux,arc_dup_eng}_regs.h` and
  `gaudi2_blocks.h` — **not verbatim**: the upstream headers are auto-generated
  bitfield structs under `namespace gaudi2`; these are the register subsets the
  SM environment and the scheduler program use, re-expressed as explicit
  offsets and dword encoders (`sob_obj_word`, `mon_config_word`, `mon_arm_word`,
  `sched_mon_exp_comp_fence`) so there is no bitfield/packing UB and the golden
  tests pin bytes. Each encoder is `static_assert`ed against scal's own
  captured words (h3-oracle-notes.md §18).
- `scal/gaudi2_stream_pkts.h` — **not verbatim**: a dword-explicit
  re-expression of the packet/register layouts (same approach as
  `../gaudi-arc-cmds.h`) so there is no bitfield or packing UB and the golden
  tests can pin bytes. Each constant names the source file it came from in the
  header comment; `h3-oracle-notes.md` §13 has the field-by-field
  evidence. `CPU_ID_*` deliberately stay in `../gaudi-arc-cmds.h` so a CPU id
  can never mean two things. It also carries `arc_fw_metadata_t` + the sched/
  engine FW uuids and `ARC_FW_INIT_CONFIG_VER` (same upstream header), which is
  all the §H4 firmware-image parser needs.
- `mme/` — **verbatim**, no source edit. The one change is at build time: the
  backend compiles the closure without `SWTOOLS_DEP` (the vendor tree's own
  logging-free configuration), so `mme/include/defs.h` makes every `LOG_*` a
  no-op and the `hl_logger`/`hl_gcfg` link dependency disappears. Nothing on
  the descriptor-emit path is affected: `test-gaudi-mme-desc` reproduces all
  24 h556 goldens byte for byte, and the same closure built with
  `SWTOOLS_DEP=1` was checked against those goldens first (24/24, §11.117).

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
