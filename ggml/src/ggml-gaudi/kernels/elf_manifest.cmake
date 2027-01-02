# elf_manifest.cmake -- the single source of truth for TPC ELF registration.
#
# One row per compiled TPC ELF. Every registration table is CHECKED against this
# file by elf_manifest_check.py (registered as the CTest "elf_manifest_drift"),
# which parses this file and the 11 places:
#
#   1  kernels/CMakeLists.txt list A (the foreach whose body creates
#      add_custom_target(${k}-elf))
#   2  kernels/CMakeLists.txt list B (the foreach whose body appends
#      ${k}_gaudi2_x86.o to GLUE_OBJECTS)
#   3  kernels/glue/entry_points.hpp enum (GGML_GAUDI2_KERNEL_* = id)
#   4  kernels/glue/entry_points.cpp blob array (ordered)
#   5  kernels/glue/entry_points.cpp kernel_names[] (ordered strings)
#   6  kernels/glue/entry_points.cpp instantiate switch (case -> call)
#   7  kernels/glue/kernel_blobs.h externs (_binary___<name>_gaudi2_o_*)
#   8  docker-gaudi/build_in_container.sh BUILD_TARGETS (-elf tokens)
#   9  env allowlists: ggml-gaudi.cpp reads <-> docker-compose-run.yml
#      forwarding (checker --builder), plus the claim / kernel-selector seams
#  10  kernels/CMakeLists.txt sim-target foreach (tests/<t>_test.cpp)
#  11  kernels/spill_budgets.cmake per-object budget rows
#
# Rows are sorted by NAME and carry no timestamps: a diff is always meaningful.
#
# Schema (10 pipe-separated fields, in this order):
#   NAME          ELF / object base name: build/<NAME>_gaudi2.o
#   LIST_A        1 = in the cross-compile list (place 1)
#   SIM_GLUE      1 = wrapped into the sim glue .so (places 2, 3-7)
#   GLUE_LOOP     generic (list B) | unary | block_r | - (not glue)
#   SIM_TEST      the kernels/tests/<t>_test.cpp that instantiates it, or
#                 empty (h1130's example, gemv_q4_0_blk128shuf_rot, was retired
#                 at h1253; rms_norm_scale_f32 gained one at h1245)
#   ENUM_ID       the glue enum id, or -1
#   GLUE_NAME     the kernel_names[] string, or empty. STORED EXPLICITLY:
#                 it is NOT templated. 30 strings omit the _gaudi2 suffix, and
#                 id 17's blob is gemv_q8_0_lanes_splitk but its name string is
#                 ggml_gemv_q8_0_lanes_splitk4 (the K44 dispatch name).
#   INSTANTIATE   the instantiate_* function the switch calls, or empty
#   ARGS          the switch's arguments after in_defs,out_defs (namespace
#                 stripped, comma-joined), or empty
#   BUILD_TARGET  1 = named by a BUILD_TARGETS -elf token (place 8). 0 for the
#                 5 glue ELFs built only through the ggml_gaudi_kernels_glue
#                 target: add_f32, gemv_f32, gemv_q8_0_lanes_splitk,
#                 reduce_splitk, bc_probe
#
# CARD_ONLY is not a field: it is 1 - SIM_GLUE. VLM_GATE is not a field: the
# :359 foreach is a check_no_vlm.cmake gate over names already in list A and
# contributes no ELF (plan h227 Item 0, correction 4).
#
# The 13 names in a build_gaudi/kernels/ directory that are not rows here are
# stale artifacts from older trees (rsync does not delete); they are not built
# by this tree and must not be registered.

set(ELF_MANIFEST_ROWS
    "add_bcast_f32|0|1|generic|h1213_glue_registration|72|ggml_add_bcast_f32|instantiate_mul_f32|i|1"
    "add_f32|1|1|generic|add_f32|0|ggml_add_f32_gaudi2|instantiate_add_f32|i|1"
    "add_f32_tail|1|1|generic|add_f32|57|ggml_add_f32_tail|instantiate_add_f32|i|1"
    "bc_probe|1|1|generic|bc_probe|61|ggml_bc_probe_gaudi2|instantiate_bc_probe||0"
    "bf16_probe|1|1|generic|bf16_probe|25|ggml_bf16_probe_gaudi2|instantiate_bf16_probe||1"
    # h1213: glued through the enum harness (cast, one output dtype per enum).
    "cast_f32_to_bf16|1|1|generic|h1213_glue_registration|69|ggml_cast_f32_to_bf16|instantiate_cast|i|1"
    "cast_f32_to_f16|1|1|generic|h1213_glue_registration|70|ggml_cast_f32_to_f16|instantiate_cast|i|1"
    "cast_f16_to_f32|1|1|generic|h1213_glue_registration|71|ggml_cast_f16_to_f32|instantiate_cast|i|1"
    # h1422 Job 2: the unrolled cast bodies (own ELFs, GGML_GAUDI_CAST_BODY=unroll;
    # registration bite in h1213_glue_registration_test.cpp).
    "cast_f16_to_f32_u4|1|1|generic|h1213_glue_registration|98|ggml_cast_f16_to_f32_u4|instantiate_cast|i|1"
    "cast_f32_to_bf16_u2|1|1|generic|h1213_glue_registration|99|ggml_cast_f32_to_bf16_u2|instantiate_cast|i|1"
    # h1372 candidate C1: the fused pass closer — one TPC launch that spins on
    # every queue's last published word, then stores the pass sequence into the
    # host-mapped completion page (its own ELF, selected by
    # GGML_GAUDI_BATCH_CLOSER_FUSED; card-only, no glue blob, no sim test by
    # design, like the other protocol kernels).
    # h1383: DO NOT GROW THIS KERNEL — its image size is paid per pass (the
    # in-place C-C/C-B edit grew it 10.3 KB vs 5.8 KB and cost 3.1 % tg256 with
    # every knob OFF); variants get their own ELF below.
    "closer_fused|1|0|-||-1||||1"
    # h1382 (C-C): the fused closer with its publish-on-behalf prologue
    # (5 tensors, pub_word), its own ELF so the shipped closer stays
    # byte-identical (default 40 VRF / 0 VLM / 0 SLM spill budget). Card-only,
    # selected by GGML_GAUDI_BATCH_CLOSER_TAILFOLD; no glue blob, no sim test.
    "closer_fused_tailfold|1|0|-||-1||||1"
    "concat_f32|1|1|generic|concat_f32|44|ggml_concat_f32_gaudi2|instantiate_concat_f32||1"
    "copy_f32|1|1|generic|copy_f32|29|ggml_copy_f32_gaudi2|instantiate_copy_f32||1"
    # h299: the packed conv-state copy (decode view form). Own ELF so the
    # shipped copy_f32 body stays the A/B control byte-for-byte.
    "copy_packed_f32|1|1|generic|copy_packed_f32|65|ggml_copy_packed_f32_gaudi2|instantiate_copy_packed_f32||1"
    # h325: the same body with an initialised squeeze counter (reset_sqz_cntr
    # (0,0) + counter 0). Card-only probe, loaded by name
    # (GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32_sqz0probe).
    "copy_packed_f32_sqz0probe|0|1|generic|copy_packed_f32_sqz0probe|73|ggml_copy_packed_f32_sqz0probe|instantiate_copy_packed_f32|i|1"
    # h570: the q4_K / Q8_0 -> f16 dequant pass probes (bodies live under
    # kernels/tests/). Card-only, loaded by name from the dequant_perf rung
    # (h570/h571 probes `ls kernels/dequant_pass{,_q8}_gaudi2.o`); no glue
    # blob, no sim test by design.
    "dequant_pass|1|0|-||-1||||1"
    "dequant_pass_q8|1|0|-||-1||||1"
    # h1364: the repacked-plane (blk128 q/d) -> f16 strip body (kernels/tests/).
    # Same bring-up rung pattern and direct-ELF sim twin, no glue blob.
    "dequant_q4_0_f16_blk128|1|0|-|dequant_q4_0_f16_blk128|-1||||1"
    # h1398: hoisted-delta A/B variant of the shipped dequant body (kernels/
    # tests/). Card-only probe, loaded by name from the dequant_q4_0_f16_blk128
    # or kxn_strip rung (GAUDI_DQ4B_KERNEL / GAUDI_KXN_DQ_KERNEL), no glue blob,
    # no sim test by design.
    "dequant_q4_0_f16_blk128_dhoist|1|0|-||-1||||1"
    # h1472 Item 0: the Q8_0 natural-plane -> f16 strip body (kernels/), the
    # Q8_0 MME candidate for the bring-up rung DQ8B. h1477: the product body is
    # the mac-permutation r2 body (one-directional zero sign only); direct-ELF
    # sim twin tests/dequant_q8_0_f16_test.cpp. Card-only, loaded by name from
    # dequant_q8_0_f16 (GAUDI_DQ8B_KERNEL); no glue blob.
    "dequant_q8_0_f16|1|0|-|dequant_q8_0_f16|-1||||1"
    # h1441 Item 0: the fused hyper-connection combine (GGML_OP_DSV4_HC_POST,
    # comb == nullptr). Own ELF, 3 in / 1 out; glue + sim twin
    # tests/dsv4_hc_post_f32_test.cpp; dispatched only with GGML_GAUDI_HC_POST.
    # h1440 fix: bit-exact mul/add (f32_exact_ops.h) in u32 bits; registered
    # with -mllvm -enable-misched=false (plain -O2 spills 768 B VLM).
    "dsv4_hc_post_f32|1|1|generic|dsv4_hc_post_f32|105|ggml_dsv4_hc_post_f32|instantiate_dsv4_hc_post_f32||1"
    # h1403: the native FP8 E4M3 production kernel set (activation amax
    # partials, static/dynamic fp8_143 quantizer, scaled MME C bf16 epilogue).
    # Own ELFs (h1383); direct-ELF sim twin tests/fp8_kernels_test.cpp, no glue.
    # h1450 route C: the per-column dynamic-scale pair for the MoE down
    # projection at n_tok == 1 (b_rows == 8 columns). Own ELFs, card-only,
    # no glue blob, no sim test (host twin: tests/test-gaudi-fp8-col-twin.cpp).
    "fp8_amax_cols_f32|1|0|-||-1||||1"
    "fp8_amax_f32|1|0|-|fp8_kernels|-1||||1"
    "fp8_epilogue_f32|1|0|-|fp8_kernels|-1||||1"
    "fp8_quant_dyn_cols_f32|1|0|-||-1||||1"
    "fp8_quant_dyn_f32|1|0|-|fp8_kernels|-1||||1"
    "fp8_quant_f32|1|0|-|fp8_kernels|-1||||1"
    "flash_attn_ext_f32|1|1|generic|flash_attn_ext_f32|15|ggml_flash_attn_ext_f32_gaudi2|instantiate_flash_attn_ext_f32||1"
    "flash_attn_ext_f32_cephes|0|1|generic|flash_attn_ext_f32|54|ggml_flash_attn_ext_f32_cephes|instantiate_flash_attn_ext_f32|GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES|1"
    "flash_attn_ext_f32_chains2|0|1|generic|flash_attn_ext_f32|56|ggml_flash_attn_ext_f32_chains2|instantiate_flash_attn_ext_f32|GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2|1"
    "flash_attn_ext_f32_chains2_accx2|0|0|-||-1||||1"
    "flash_attn_ext_f32_x2dot|0|0|-||-1||||1"
    "flash_attn_ext_f32_x2dot_base|0|0|-||-1||||1"
    "gated_delta_net_f32|1|1|generic|gated_delta_net_f32|30|ggml_gated_delta_net_f32_gaudi2|instantiate_gated_delta_net_f32||1"
    # h401: the registered 4-row fused GDN body (h392 form), selected by
    # GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_fused through the block's
    # descriptor. h1269: glued (own blob, id 93) with an executing-OUTPUT twin.
    "gated_delta_net_f32_fused|1|1|generic|gated_delta_net_f32_fused|91|ggml_gated_delta_net_f32_fused|instantiate_gated_delta_net_f32_fused||1"
    # h1269: the 27B delta tower's register-blocked body (16 blocks/head,
    # GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_rb16); glued (id 92).
    "gated_delta_net_f32_rb16|1|1|generic|gated_delta_net_f32_rb16|90|ggml_gated_delta_net_f32_rb16|instantiate_gated_delta_net_f32_rb16||1"
    "gated_delta_net_f32_uj8|1|1|generic|gated_delta_net_f32_uj8|59|ggml_gated_delta_net_f32_uj8_gaudi2|instantiate_gated_delta_net_f32_uj8||1"
    "gdn_block_f32|1|1|generic|gdn_block_f32|40|ggml_gdn_block_f32_gaudi2|instantiate_gdn_block_f32||1"
    "gemm_f16_wide_tok|1|1|generic|gemm_f16_wide_tok|58|ggml_gemm_f16_wide_tok_gaudi2|instantiate_gemm_f16|GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK|1"
    # h1260: the 16-bit-ACTIVATION wide GEMV bodies are shipped GEMV bodies
    # (f16/bf16 weights); glue + an executing output test.
    # h1422: the BF16 decode GEMV rows-per-item bodies (own ELFs, selected by
    # GGML_GAUDI_BF16_GEMV_BODY; sim twin tests/gemv_bf16a_variants_test.cpp).
    # r2/r6 own ceil(N/R) items and live under kernels/.
    "gemv_bf16a_r2|1|1|generic|gemv_bf16a_variants|96|ggml_gemv_bf16a_r2|instantiate_gemv|i|1"
    "gemv_bf16a_r6|1|1|generic|gemv_bf16a_variants|97|ggml_gemv_bf16a_r6|instantiate_gemv|i|1"
    "gemv_f16|1|1|generic|gemv_f16|60|ggml_gemv_f16|instantiate_gemv|i|1"
    "gemv_f16_r2|1|1|generic|gemv_f16|101|ggml_gemv_f16_r2|instantiate_gemv|i|1"
    "gemv_f16a|1|1|generic|gemv_f16a|86|ggml_gemv_f16a|instantiate_gemv|i|1"
    "gemv_f16a_r2|1|1|generic|gemv_f16a|102|ggml_gemv_f16a_r2|instantiate_gemv|i|1"
    "gemv_f16a_r6|1|1|generic|gemv_f16a|103|ggml_gemv_f16a_r6|instantiate_gemv|i|1"
    "gemv_f32|1|1|generic|gemv_f32|1|ggml_gemv_f32_gaudi2|instantiate_gemv|i|0"
    "gemv_f32_abl_act|0|0|-||-1||||1"
    "gemv_f32_abl_gone|0|0|-||-1||||1"
    "gemv_f32_abl_mac|0|0|-||-1||||1"
    "gemv_f32_abl_wts|0|0|-||-1||||1"
    "gemv_f32_r2|1|1|generic|gemv_block_f32|2|ggml_gemv_f32_r2_gaudi2|instantiate_gemv|i|1"
    "gemv_f32_r4|1|1|generic|gemv_block_f32|3|ggml_gemv_f32_r4_gaudi2|instantiate_gemv|i|1"
    "gemv_f32_r6|1|1|generic|gemv_block_f32|100|ggml_gemv_f32_r6_gaudi2|instantiate_gemv|i|1"
    "gemv_f32_tok2|0|1|generic|gemv_f32|46|ggml_gemv_f32_tok2_gaudi2|instantiate_gemv|i|1"
    "gemv_f32_tok4|0|1|generic|gemv_f32|47|ggml_gemv_f32_tok4_gaudi2|instantiate_gemv|i|1"
    # h1404: the FP8 E4M3 TPC decode GEMV (v_f8_mac_acc32 lanes-over-rows
    # body, GGML_GAUDI_FP8 scope); direct-ELF sim twin tests/gemv_f8_e4m3_test.cpp,
    # rung gemv_f8; own ELF, no glue.
    "gemv_f8_e4m3_lanes|1|0|-|gemv_f8_e4m3|-1||||1"
    "gemv_flat|1|0|-||-1||||1"
    "gemv_iq4_xs_lanes|1|1|generic|gemv_iq4_xs|38|ggml_gemv_iq4_xs_lanes|instantiate_gemv_mxfp4|GGML_GAUDI2_KERNEL_GEMV_IQ4_XS|1"
    # h1413: the CARD-ONLY, deliberately wrong-arithmetic timing control -- the
    # shipped IQ4_XS decode body with the per-block x_d scalar load replaced by
    # the constant 1.0f (source under kernels/tests/). Own ELF, loaded by name
    # through the raw-name seam GGML_GAUDI_IQX_KERNEL (decode, n_tok==1); never
    # selected by default, no glue blob, no sim test by design. Measured 33 VRF
    # / 0 VLM / 0 SLM (below the default 40/0/0 spill gate).
    "gemv_iq4_xs_lanes_constxprobe|1|0|-||-1||||1"
    "gemv_iq4_xs_lanes_tok4|0|1|generic|gemv_iq4_xs|39|ggml_gemv_iq4_xs_lanes_tok4|instantiate_gemv_mxfp4|GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4|1"
    "gemv_kdim|1|0|-||-1||||1"
    "gemv_lanes|1|0|-||-1||||1"
    "gemv_lddump|1|0|-||-1||||1"
    "gemv_mxfp4_lanes|1|1|generic|gemv_mxfp4|7|ggml_gemv_mxfp4_lanes_gaudi2|instantiate_gemv_mxfp4||1"
    "gemv_mxfp4_lanes_tok4|0|1|generic|h1213_glue_registration|74|ggml_gemv_mxfp4_lanes_tok4|instantiate_gemv_mxfp4|i|1"
    "gemv_q4_0_abl_gone|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2_u2|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2_u4|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2_u8|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2zp_u4|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2zp_u8|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2zp_u8_abl_mac|0|0|-||-1||||1"
    "gemv_q4_0_acc16c2zp_u8_abl_skel|0|0|-||-1||||1"
    # h481: the Q4_0 GEMV with the bias epilogue (W.x + b in one launch),
    # fusing the 48 in-split MUL_MAT -> ADD pairs. Own ELF; the shipped
    # gemv_q4_0_zp two-launch chain stays the A/B control by name.
    "gemv_q4_0_bias|1|1|generic|gemv_q4_0_bias|66|ggml_gemv_q4_0_bias_gaudi2|instantiate_gemv_q4_0_bias||1"
    # h971: the bias + softplus x scale epilogue probe (own ELF, by name)
    "gemv_q4_0_bias_sp|1|0|-||-1||||1"
    # h1260: the shipped log1p-softplus GEMV epilogue (rank 6) -- glue + output
    # test vs a CPU integer-dot + softplus reference.
    "gemv_q4_0_bias_splp|1|1|generic|gemv_q4_0_bias_splp|87|ggml_gemv_q4_0_bias_splp|instantiate_gemv_q4_0_bias_splp||1"
    # h1047: the garbage-body exactness arm -- the shipped log1p softplus body
    # with ONE reversed-accumulation defect (own ELF, card-only, opt-in by
    # GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_reord). Built by list A,
    # no glue blob / sim test by design.
    "gemv_q4_0_bias_splp_reord|1|0|-||-1||||1"
    # h1058: the exact gate's SECOND defect class -- the shipped log1p softplus
    # body with the per-row bias SUBTRACTED instead of added (own ELF, card-only,
    # opt-in by GGML_GAUDI_GEMV_SP_KERNEL=ggml_gemv_q4_0_bias_splp_negbias).
    "gemv_q4_0_bias_splp_negbias|1|0|-||-1||||1"
    # h1005: the bias-ONLY epilogue on the shipped blk128 decode body (own ELF,
    # opt-in by GGML_GAUDI_GEMV_BIAS_BLK128). Glue-registered so the sim can
    # instantiate it; no sim test yet (it is a card-gated fusion body).
    "gemv_q4_0_blk128bias|0|1|generic|gemv_q4_0_blk128bias|68|ggml_gemv_q4_0_blk128bias_gaudi2|instantiate_gemv_q4_0_blk128bias||0"
    # h1239 item 3: the same fused body as the READER-ONLY x_d elimination -- one
    # 64-lane x_d tensor read per 64 blocks + a lane broadcast, bitwise the
    # shipped fused body's (card-proven model-free, 3/3 geometries). Own ELF,
    # default ON (GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0 keeps the control); the producer is
    # whatever quant_pack chose (it reads the plain x_d; no state term). Glue-
    # registered so the sim instantiates it by its own id (the blob-identity test).
    "gemv_q4_0_blk128bias_xr|1|1|generic|gemv_q4_0_blk128bias_xr|84|ggml_gemv_q4_0_blk128bias_xr_gaudi2|instantiate_gemv_q4_0_blk128bias_xr||1"
    # h1345: the fused quantizer + GEMV probe bodies (named ELFs, no glue, no sim test)
    # decode-optimization-phase4 item A: the fused residual body (bias_xr) at a
    # 256-row work item with the c0 loop unrolled by 2; own ELF, no glue blob,
    # no sim test -- loaded by name from the stage_probe fixture (bias256c0x2)
    # or gated by GGML_GAUDI_GEMV_FFN_OUT_R256 for ffn_out (n 5120, k 17408).
    "gemv_q4_0_blk128bias_xr_r256_c0x2|1|0|-||-1||||1"
    # h1013: the shipped blk128 decode body with its four 2 KiB weight loads
    # issued in the per-partition rotated order (rb + k) % 4 (own ELF, opt-in by
    # GGML_GAUDI_Q4_ROT). Glue-registered so the sim can instantiate it; no sim
    # test yet (it is a card-gated load-order body, exact by construction).
    # h1234: the same body with the per-block x_d scalar load replaced by one
    # f32 shuffle from the plane (x_d-in-plane). Own ELF, opt-in by
    # GGML_GAUDI_Q4_XD_IN_PLANE (default ON; the literal 0 opts out); the producer is quantize_q8_1_pack_xp.
    # Glue-registered so the sim can instantiate both this and the shipped
    # arithmetic body on the same plane.
    "gemv_q4_0_blk128shuf_xp|1|1|generic|gemv_q4_0_blk128shuf_xp|79|ggml_gemv_q4_0_blk128shuf_xp_gaudi2|instantiate_gemv_q4_0_blk128shuf_xp||1"
    "gemv_q4_0_blk128shuf_xp_fq|1|0|-||-1||||1"
    # h1349 Item 1: the same body built with FQ_DUMP_PLANE (writes pass 1's plane
    # to a debug tensor); its own ELF, loaded by name from the fixture's fqd arm.
    "gemv_q4_0_blk128shuf_xp_fqd|1|0|-||-1||||1"
    # h1350: the fused body with its plane in a scratch tensor (the user's shape);
    # its own ELF, loaded by name from the fixture's fs arm.
    "gemv_q4_0_blk128shuf_xp_fs|1|0|-||-1||||1"
    # h1352: the same body with pass 1 hand-pipelined (one block per iteration);
    # its own ELF, loaded by name from the fixture's fr arm.
    "gemv_q4_0_blk128shuf_xp_fr|1|0|-||-1||||1"
    # h1362: the shipped xp body at a 128-row and a 256-row work item (the
    # weight plane's 128-row tiles; no re-pack); own ELFs, loaded by name from
    # the h1362 fixture.
    "gemv_q4_0_blk128shuf_xp_r128|1|0|-||-1||||1"
    "gemv_q4_0_blk128shuf_xp_r256|1|0|-||-1||||1"
    # h1362: the exact 256-row xp body with the c0 loop unrolled by 2; own ELF,
    # loaded by name from the h1362 fixture.
    "gemv_q4_0_blk128shuf_xp_r256_c0x2|1|0|-||-1||||1"
    # decode-optimization-phase4 item B: the exact 768-row (3 looped 256-row
    # tile pairs) xp body; own ELF, no glue blob, no sim test -- loaded by name
    # from the stage_probe fixture (xp768c0x2) or gated by
    # GGML_GAUDI_GEMV_GATEUP_R768 for gate/up (k 5120, n 17408).
    "gemv_q4_0_blk128shuf_xp_r768_c0x2|1|0|-||-1||||1"
    # h1362: the 256-row body as two timing ablations (the operand shuffles
    # gone; the shuffles AND the activation loads gone); own ELFs, loaded by
    # name from the h1362 fixture, wrong output by design.
    "gemv_q4_0_blk128shuf_xp_r256_noact|1|0|-||-1||||1"
    "gemv_q4_0_blk128shuf_xp_r256_noshuf|1|0|-||-1||||1"
    # h1362: the noact ablation with its c0 loop unrolled by 2 and its b loop
    # unrolled by 2; own ELFs, loaded by name from the h1362 fixture, wrong
    # output by design.
    "gemv_q4_0_blk128shuf_xp_r256_noact_c0x2|1|0|-||-1||||1"
    "gemv_q4_0_blk128shuf_xp_r256_noact_bx2|1|0|-||-1||||1"
    # h1237 item 4: the same body as a READER-ONLY x_d elimination -- one 64-lane
    # x_d tensor read per 64 blocks + a lane broadcast, bitwise the shipped
    # body's (card-proven). Own ELF, opt-in by GGML_GAUDI_Q4_XD_IN_PLANE=xr;
    # its producer is the SHIPPED quantize_q8_1_pack. Glue-registered so the
    # sim instantiates it by its own id (the blob-identity test).
    "gemv_q4_0_blk128shuf_xr|1|1|generic|gemv_q4_0_blk128shuf_xr|80|ggml_gemv_q4_0_blk128shuf_xr_gaudi2|instantiate_gemv_q4_0_blk128shuf_xr||1"
    # h1265: gemv_q4_0_blk128c4 (the h307 wright-addressing probe) and
    # gemv_q4_0_blk128half (the h1064 half-item body) were retired with their
    # sources; no dispatch name or stage-probe arm selects them.
    "gemv_q4_0_epix2|0|0|-||-1||||1"
    "gemv_q4_0_epix2_base|0|0|-||-1||||1"
    "gemv_q4_0_k2_pipe0|0|0|-||-1||||1"
    "gemv_q4_0_k2_pipe1|0|0|-||-1||||1"
    "gemv_q4_0_k2_pipe2|0|0|-||-1||||1"
    "gemv_q4_0_k2_pipe4|0|0|-||-1||||1"
    "gemv_q4_0_lanes|1|1|generic|gemv_q4_0|5|ggml_gemv_q4_0_lanes_gaudi2|instantiate_gemv_quant|i,true|1"
    "gemv_q4_0_lanes_gu|1|1|generic|h1213_glue_registration|75|ggml_gemv_q4_0_lanes_gu|instantiate_gemv_gu|true,i|1"
    # h1269: the D4 precomputed-offset walk body (GGML_GAUDI_D4_Q4_KERNEL); the
    # shipped pair's 6-in/2-out geometry; glued (id 94).
    "gemv_q4_0_lanes_tok4|0|1|generic|h1213_glue_registration|76|ggml_gemv_q4_0_lanes_tok4|instantiate_gemv_quant|i,true|1"
    "gemv_q4_0_lanes_tok_blk128probe|0|0|-||-1||||1"
    "gemv_q4_0_lanes_tok_zw4|0|1|generic|h1213_glue_registration|77|ggml_gemv_q4_0_lanes_tok_zw4|instantiate_gemv_quant|i,true|1"
    "gemv_q4_0_lanes_tok_zw4_csplit|0|0|-||-1||||1"
    "gemv_q4_0_pdpd|0|0|-||-1||||1"
    "gemv_q4_0_pf4|0|0|-||-1||||1"
    "gemv_q4_0_u4cvt|0|0|-||-1||||1"
    "gemv_q4_0_u4cvt_base|0|0|-||-1||||1"
    "gemv_q4_0_xhoist|0|0|-||-1||||1"
    "gemv_q4_0_zp|0|1|generic|gemv_q4_0_zp|83|ggml_gemv_q4_0_zp_gaudi2|instantiate_gemv_quant|i,true|1"
    "gemv_q4_k_epix2|0|0|-||-1||||1"
    "gemv_q4_k_lanes|1|1|generic|gemv_q4_k|32|ggml_gemv_q4_k_lanes|instantiate_gemv_q4_k||1"
    "gemv_q4_k_lanes_gu|1|1|generic|gemv_q4_k|53|ggml_gemv_q4_k_lanes_gu|instantiate_gemv_q4_k_gu||1"
    "gemv_q4_k_lanes_tok4|0|1|generic|gemv_q4_k|35|ggml_gemv_q4_k_lanes_tok4|instantiate_gemv_q4_k|false,GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4|1"
    "gemv_q4_k_tok2_uj2|0|0|-||-1||||1"
    "gemv_q4_k_tok2_uj4|0|0|-||-1||||1"
    "gemv_q4_k_tok4_uj2|0|0|-||-1||||1"
    "gemv_q4_k_tok4_uj8|0|0|-||-1||||1"
    "gemv_q4_k_u4cvt|0|0|-||-1||||1"
    "gemv_q4_k_u4cvt_base|0|0|-||-1||||1"
    "gemv_q4_k_u4cvt_epix2|0|0|-||-1||||1"
    "gemv_q4_k_lanes_gu_u4cvt|0|0|-||-1||||1"
    "gemv_q4_k_lanes_gu_u4cvt_base|0|0|-||-1||||1"
    "gemv_q4_k_lanes_gu_u4cvt_epix2|0|0|-||-1||||1"
    "gemv_q4_k_lanes_gu_epix2|0|0|-||-1||||1"
    "gemv_q5_k_lanes|1|1|generic|gemv_q5_k|36|ggml_gemv_q5_k_lanes|instantiate_gemv_q4_k|true,GGML_GAUDI2_KERNEL_GEMV_Q5_K|1"
    "gemv_q5_k_lanes_gu|1|1|generic|gemv_q5_k|55|ggml_gemv_q5_k_lanes_gu|instantiate_gemv_q4_k_gu|true,GGML_GAUDI2_KERNEL_GEMV_Q5_K_GU|1"
    "gemv_q5_k_lanes_tok4|0|1|generic|gemv_q5_k|37|ggml_gemv_q5_k_lanes_tok4|instantiate_gemv_q4_k|true,GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4|1"
    "gemv_q6_k_lanes|1|1|generic|gemv_q6_k|31|ggml_gemv_q6_k_lanes|instantiate_gemv_q6_k||1"
    "gemv_q6_k_lanes_c|1|1|generic|gemv_q6_k_lanes_c|85|ggml_gemv_q6_k_lanes_c|instantiate_gemv_q6_k|GGML_GAUDI2_KERNEL_GEMV_Q6_K_C|1"
    "gemv_q6_k_lanes_hoist|0|1|generic|gemv_q6_k|48|ggml_gemv_q6_k_lanes_hoist|instantiate_gemv_q6_k|GGML_GAUDI2_KERNEL_GEMV_Q6_K_HOIST|1"
    "gemv_q6_k_lanes_pre_k21|0|0|-||-1||||1"
    "gemv_q6_k_lanes_tok2|0|1|generic|gemv_q6_k|43|ggml_gemv_q6_k_lanes_tok2|instantiate_gemv_q6_k|GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK2|1"
    "gemv_q6_k_tok4_uj2|0|1|generic|gemv_q6_k|50|ggml_gemv_q6_k_tok4_uj2|instantiate_gemv_q6_k|GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4|1"
    "gemv_q6_k_tok4_uj2_diet|0|1|generic|gemv_q6_k|51|ggml_gemv_q6_k_tok4_uj2_diet|instantiate_gemv_q6_k|GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4_DIET|1"
    "gemv_q8_0_k14_both|0|0|-||-1||||1"
    "gemv_q8_0_k14_split|0|0|-||-1||||1"
    "gemv_q8_0_k14_xhoist|0|0|-||-1||||1"
    "gemv_q8_0_k2_c2|0|0|-||-1||||1"
    "gemv_q8_0_k2_c4|0|0|-||-1||||1"
    "gemv_q8_0_k2_c8|0|0|-||-1||||1"
    "gemv_q8_0_k2_noact|0|0|-||-1||||1"
    "gemv_q8_0_k2_noact_c4|0|0|-||-1||||1"
    "gemv_q8_0_k2_noact_c8|0|0|-||-1||||1"
    "gemv_q8_0_k2_noact_nowts|0|0|-||-1||||1"
    "gemv_q8_0_k2_noact_u16|0|0|-||-1||||1"
    "gemv_q8_0_k2_noact_u8|0|0|-||-1||||1"
    "gemv_q8_0_k2_nomac|0|0|-||-1||||1"
    "gemv_q8_0_k2_nowts|0|0|-||-1||||1"
    "gemv_q8_0_k2_u1|0|0|-||-1||||1"
    "gemv_q8_0_k2_u16|0|0|-||-1||||1"
    "gemv_q8_0_k2_u4|0|0|-||-1||||1"
    "gemv_q8_0_k2_u8|0|0|-||-1||||1"
    "gemv_q8_0_lanes|1|1|generic|gemv_q8_0|6|ggml_gemv_q8_0_lanes_gaudi2|instantiate_gemv_quant|i,false|1"
    "gemv_q8_0_lanes_bc|1|1|generic|gemv_q8_0_lanes_bc|62|ggml_gemv_q8_0_lanes_bc|instantiate_gemv_q8_0_lanes_bc||1"
    # h1264 item 2: the READER-ONLY C form -- one 64-lane x_d tensor read per 64
    # blocks + a lane broadcast, bitwise the shipped body's. Own ELF; dispatch
    # selects it by name (GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_lanes_c, decode).
    "gemv_q8_0_lanes_c|1|1|generic|gemv_q8_0_lanes_c|93|ggml_gemv_q8_0_lanes_c|instantiate_gemv_quant|i,false|1"
    # h1264 item 0: the model-free TIMING CONTROL -- the shipped Q8_0 decode body
    # with the per-block x_d activation-scale load replaced by xs = 1.0. Own ELF,
    # never selected by dispatch; the SPMU q8 fixture launches it under
    # GAUDI_Q8_CONST=1. A sim test proves xs=1 with x_d poisoned.
    "gemv_q8_0_lanes_const|1|1|generic|gemv_q8_0_lanes_const|92|ggml_gemv_q8_0_lanes_const|instantiate_gemv_quant|i,false|1"
    "gemv_q8_0_lanes_gu|1|1|generic|h1213_glue_registration|78|ggml_gemv_q8_0_lanes_gu|instantiate_gemv_gu|false,i|1"
    # h1269: the Q8_0 gate/up hoist sibling (h1255's live q8_0 route), the
    # shipped pair's 6-in/2-out geometry; glued (id 91).
    "gemv_q8_0_lanes_gu_hoist|1|1|generic|gemv_q8_0_lanes_gu_hoist|89|ggml_gemv_q8_0_lanes_gu_hoist|instantiate_gemv_gu|false,i|1"
    "gemv_q8_0_lanes_splitk|1|1|generic|gemv_q8_splitk|17|ggml_gemv_q8_0_lanes_splitk4|instantiate_q8_splitk||0"
    "gemv_q8_0_lanes_splitk4|0|0|-||-1||||1"
    "gemv_q8_0_lanes_splitk4_rolled|0|0|-||-1||||1"
    "gemv_q8_0_lanes_splitk4_tok1|0|1|generic|gemv_q8_splitk|41|ggml_gemv_q8_0_lanes_splitk4_tok1|instantiate_q8_splitk|GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK1|1"
    "gemv_q8_0_lanes_splitk4_tok2|0|1|generic|gemv_q8_splitk|42|ggml_gemv_q8_0_lanes_splitk4_tok2|instantiate_q8_splitk|GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2|1"
    "gemv_q8_0_lanes_splitk4_tok2_adiet|0|1|generic|gemv_q8_splitk|52|ggml_gemv_q8_0_lanes_splitk4_tok2_adiet|instantiate_q8_splitk|GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET|1"
    "gemv_q8_0_lanes_splitk4_tok2_diet|0|1|generic|gemv_q8_splitk|49|ggml_gemv_q8_0_lanes_splitk4_tok2_diet|instantiate_q8_splitk|GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET|1"
    "gemv_q8_0_lanes_tok4|0|1|generic|gemv_q8_0|20|ggml_gemv_q8_0_lanes_tok4|instantiate_gemv_quant|i,false|1"
    "gemv_q8_0_lanes_tok4_bc|1|1|generic|gemv_q8_0_lanes_tok4_bc|63|ggml_gemv_q8_0_lanes_tok4_bc|instantiate_gemv_q8_0_lanes_bc|GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4_BC|1"
    # h1413: the Q8_0 decode in-plane probe bodies (own ELFs). The shipped
    # `_lanes` operand list plus an x_pack plane inserted after x_d: xdp reads
    # the activation bytes from x_q and only the block scale from x_pack; xp
    # reads both from x_pack. Sim twins bitwise vs the shipped `_lanes` body;
    # seam-only -- none is dispatched by default, and the default dispatch
    # allocates no x_pack plane. Measured: xdp 19 VRF, xp 37 VRF, both 0 VLM /
    # 0 SLM. Own blobs (ids 97 / 96).
    "gemv_q8_0_lanes_xdp|1|1|generic|gemv_q8_0_lanes_xdp|95|ggml_gemv_q8_0_lanes_xdp|instantiate_gemv_q8_0_lanes_xp|GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP|1"
    "gemv_q8_0_lanes_xp|1|1|generic|gemv_q8_0_lanes_xp|94|ggml_gemv_q8_0_lanes_xp|instantiate_gemv_q8_0_lanes_xp|GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XP|1"
    "gemv_q8_0_splitk16|0|0|-||-1||||1"
    "gemv_q8_0_splitk2|0|0|-||-1||||1"
    "gemv_q8_0_splitk4|0|0|-||-1||||1"
    "gemv_q8_0_splitk8|0|0|-||-1||||1"
    "gemv_row|1|0|-||-1||||1"
    "gemv_stream|1|0|-||-1||||1"
    "gemv_wsel|1|0|-||-1||||1"
    "get_rows_f32|1|1|generic|get_rows_f32|28|ggml_get_rows_f32|instantiate_get_rows_f32||1"
    # h1317 Item 7: the sequence-read probe (kernels/tests/). Card-only, loaded
    # by name from the h696_mixed rung's GAUDI_H1222_UNIT 8..15 arms.
    "h1317_seqprobe|1|0|-||-1||||1"
    "imac_probe|1|0|-||-1||||1"
    "k35_probe|1|1|generic|k35_probe|34|ggml_k35_probe|instantiate_k35_probe||1"
    "ld_probe|1|1|generic|ld_probe|27|ggml_ld_probe|instantiate_ld_probe||1"
    # h572: the TPC->MME chain probe's producer body (kernels/tests/). Card-only,
    # loaded by name from the mme_chain rung (the h572 probe `ls kernels/
    # mme_chain_gaudi2.o`); no glue blob, no sim test by design.
    "mme_chain|1|0|-||-1||||1"
    # h1402 Item 2: the per-output-channel scale epilogue cost probes (bodies
    # under kernels/tests/, shared tests/mme_epilogue_probe.h). Card-only,
    # loaded by name from the widen_scale_probe rung; no glue blob, no dispatch.
    # The sim twin (kernels/tests/epilogue_probe_test.cpp) reads each ELF
    # directly by path, the dequant_q4_0_f16_blk128 pattern.
    "mme_epilogue_nop|1|0|-|epilogue_probe|-1||||1"
    "mme_epilogue_scale_bf16|1|0|-|epilogue_probe|-1||||1"
    "mme_epilogue_scale_f32|1|0|-|epilogue_probe|-1||||1"
    "mme_epilogue_sscale_bf16|1|0|-|epilogue_probe|-1||||1"
    "mme_epilogue_sscale_f32|1|0|-|epilogue_probe|-1||||1"
    "mme_epilogue_widen_bf16|1|0|-|epilogue_probe|-1||||1"
    "mme_epilogue_widen_f32|1|0|-|epilogue_probe|-1||||1"
    # h1450 route C: the fused device-routed MoE decode GEMV for FP8 E4M3
    # weights (ids read on device, one fixed-grid launch over all slots, the
    # row_mult / weight-scale / x_scale epilogue folded in). Own ELF, card-only,
    # no glue blob, no sim test (host twin:
    # tests/test-gaudi-moe-f8-slot-twin.cpp).
    "moe_f8_slot_gemv|1|0|-||-1||||1"
    # h1450 route C K-contiguous alternative: reads the existing MME expert
    # plane [n_as][N][K] (K contiguous) instead of a second N-fastest TPC
    # plane; one item per (slot, row). Own ELF, card-only, no glue blob (host
    # twin: tests/test-gaudi-moe-f8-slot-twin-kc.cpp).
    "moe_f8_slot_gemv_kc|1|0|-||-1||||1"
    # h1455 wide work-item variant of the K-contiguous MoE body (4 rows per
    # item, 2 K chunks in flight). Own ELF, card-only, no glue blob (host
    # twin: tests/test-gaudi-moe-f8-slot-twin-kc.cpp).
    "moe_f8_slot_gemv_kc_wide|1|0|-||-1||||1"
    # h1458 Q4_0 device-routed MoE decode GEMV over the contiguous per-tensor
    # natural-plane arena: ids read on device, one item per (slot, 256-row
    # block), dst column per slot. Own ELF, card-only, no glue blob (host
    # twin: tests/test-gaudi-moe-q4-slot-twin.cpp). BUILD_TARGET=1: the builder
    # list names it with an -elf token (the lane build passed it explicitly).
    "moe_q4_0_slot_gemv_kc|1|0|-||-1||||1"
    # h1458 Q8_0 sibling: device-routed MoE decode GEMV over the contiguous
    # per-tensor natural-plane arena, same ABI and item geometry as the Q4_0
    # body with gemv_q8_0_lanes_c's arithmetic. Own ELF, card-only, no glue
    # blob (host twin: tests/test-gaudi-moe-q8-slot-twin.cpp). BUILD_TARGET=1:
    # the builder list must name it with an -elf token.
    "moe_q8_0_slot_gemv_kc|1|0|-||-1||||1"
    # h1450 item 3: device-side slot gather for the static-slot MoE template
    # (ids read on device; weights + row_mult + weight scale into the compact
    # per-slot buffers). Card-only, loaded by name from the template dispatch;
    # no glue blob, no sim test (host twin: tests/test-gaudi-moe-slot-twin.cpp).
    "moe_slot_gather|1|0|-||-1||||1"
    "mul_f32|1|1|generic|mul_f32|8|ggml_mul_f32_gaudi2|instantiate_mul_f32||1"
    # h1443: the dim0-broadcast multiply (a {2048,8,1} * b {1,8,1}, the MoE
    # weighted combine). Own ELF, 2 in / 1 out; glue + sim twin
    # tests/mul_f32_dim0_bcast_test.cpp; bit-exact multiply (f32_exact_ops.h)
    # in u32 bits; dispatched only with GGML_GAUDI_CLAIM_MUL_DIM0.
    "mul_f32_dim0_bcast|1|1|generic|mul_f32_dim0_bcast|107|ggml_mul_f32_dim0_bcast|instantiate_mul_f32_dim0_bcast||1"
    # h1441 Item 1: the scalar-broadcast multiply (a {N} * b {1}). Own ELF,
    # 2 in / 1 out; glue + sim twin tests/mul_f32_scalar_bcast_test.cpp;
    # h1440 fix: bit-exact multiply (f32_exact_ops.h) in u32 bits.
    "mul_f32_scalar_bcast|1|1|generic|mul_f32_scalar_bcast|106|ggml_mul_f32_scalar_bcast|instantiate_flat_f32|i,true|1"
    # h1451 Stage A: the three bit-exact router bodies (CLAMP, DIV, SUM_ROWS).
    # Own ELFs, raw-u32 bit arithmetic; dispatched only with
    # GGML_GAUDI_ROUTER_NORM_EXACT (gaudi-router-claim.h). Host twins:
    # tests/test-gaudi-router-exact-twin.cpp (card-free).
    "clamp_f32_exact|1|0|-||-1||||1"
    "div_f32_exact|1|0|-||-1||||1"
    # h1451 Stage B: the fused SUM_ROWS -> CLAMP -> DIV router body, its own
    # ELF (raw-u32 bit arithmetic, scalar binary64 sum + 64-lane exact divide);
    # dispatched only with GGML_GAUDI_ROUTER_NORM_EXACT +
    # GGML_GAUDI_ROUTER_NORM_FUSED. Host twin:
    # tests/test-gaudi-router-fused-twin.cpp (card-free).
    "router_norm_f32_exact|1|0|-||-1||||1"
    "sum_rows_f32_exact|1|0|-||-1||||1"
    "pad_probe|1|0|-||-1||||1"
    "quantize_q8_1|1|1|generic|quantize_q8_1|4|ggml_quantize_q8_1_gaudi2|instantiate_quantize_q8_1||1"
    # h1245: glued so the sim runs it as the chain test's control arm (the
    # unstuffed plane the xp reader must reject) -- the xr state's producer.
    "quantize_q8_1_pack|0|1|generic|quantize_q8_1_pack_xp|82|ggml_quantize_q8_1_pack_gaudi2|instantiate_quantize_q8_1_pack|i|1"
    # h1234: the PACK=1 producer with x_d's exact f32 bits spliced into the
    # plane's dead bytes 8..11 of every 64-byte group (decode n_tok == 1 only).
    # h1245: glued so the sim runs the producer -> reader chain (the xp reader
    # test's plane was host-built; the h1234 producer bug passed it).
    "quantize_q8_1_pack_xp|0|1|generic|quantize_q8_1_pack_xp|81|ggml_quantize_q8_1_pack_xp_gaudi2|instantiate_quantize_q8_1_pack|i|1"
    "quantize_q8_1s|1|1|generic|quantize_q8_1s|33|ggml_quantize_q8_1s|instantiate_quantize_q8_1s||1"
    "reduce_splitk|1|1|generic|gemv_q8_splitk|18|ggml_reduce_splitk|instantiate_reduce_splitk||0"
    "rms_norm_f32|1|1|generic|rms_norm_f32|9|ggml_rms_norm_f32_gaudi2|instantiate_rms_norm_f32||1"
    "rms_norm_f32_strided|1|1|generic|rms_norm_f32|64|ggml_rms_norm_f32_strided_gaudi2|instantiate_rms_norm_f32_strided||1"
    "rms_norm_scale_f32|1|1|generic|rms_norm_scale_f32|67|ggml_rms_norm_scale_f32_gaudi2|instantiate_rms_norm_scale_f32||0"
    "rope_f32|1|1|generic|rope_f32|11|ggml_rope_f32_gaudi2|instantiate_rope_f32||1"
    "s4_probe|1|1|generic|s4_probe|26|ggml_s4_probe|instantiate_s4_probe||1"
    "scale_f32|1|1|generic|scale_f32|21|ggml_scale_f32_gaudi2|instantiate_scale_f32||1"
    # h1443: the bit-exact scalar multiply (2 in / 1 out with a {1} factor,
    # kernels/scale_f32_exact_gaudi2.c). Own ELF, flat 64-lane geometry; glue +
    # sim twin tests/scale_f32_exact_test.cpp; dispatched only with
    # GGML_GAUDI_CLAIM_SCALE_DECODE.
    "scale_f32_exact|1|1|generic|scale_f32_exact|108|ggml_scale_f32_exact|instantiate_flat_f32|i,true|1"
    "set_rows_f16|1|1|generic|set_rows_f16|12|ggml_set_rows_f16_gaudi2|instantiate_set_rows|i|1"
    "set_rows_f32|1|1|generic|set_rows_f32|13|ggml_set_rows_f32_gaudi2|instantiate_set_rows|i|1"
    "shuf_probe|1|1|generic|shuf_probe|14|ggml_shuf_probe_gaudi2|instantiate_shuf_probe||1"
    "shuffle_transpose_f32|1|1|generic|shuffle_transpose_f32|45|ggml_shuffle_transpose_f32_gaudi2|instantiate_shuffle_transpose_f32||1"
    # h1440 Item 2: the bit-exact f32 sigmoid (1 in / 1 out, flat 64-lane
    # blocks; registered with -mllvm -enable-misched=false, 36 VRF / 0 spill).
    # Exact-store: result bits (subnormal mantissa, quiet(-x) NaN) via u32 store.
    # Glue + sim twin tests/sigmoid_exact_f32_test.cpp.
    "sigmoid_exact_f32|1|1|generic|sigmoid_exact_f32|104|ggml_sigmoid_exact_f32|instantiate_unary_f32|i|1"
    "signal|1|0|-||-1||||1"
    # h1317 Item 9: the tail signal's publish that stores the same value into a
    # second spare word (its own ELF, selected by GGML_GAUDI_BATCH_SIGNAL_DUAL;
    # card-only, no glue blob, no sim test by design).
    "signal_dual|1|0|-||-1||||1"
    # h1317 Item 8: the tail signal's publish with a bounded retry on a zero
    # read (its own ELF, selected by GGML_GAUDI_BATCH_SIGNAL_RETRY; card-only,
    # no glue blob, no sim test by design).
    "signal_retry|1|0|-||-1||||1"
    # h1317 Item 10: the const protocol's publish — no load, stores the constant
    # 1 (selected by GGML_GAUDI_BATCH_PUBLISH_CONST for every mailbox-word
    # publish; card-only, no glue blob, no sim test by design).
    "signal_const|1|0|-||-1||||1"
    # h1317 Item 12d: the shipped signal with the vendor fence idiom
    # (aso(SW_INC|SW_VPU); aso(SW_DEC|SW_SPU);) between the store and the
    # trailing flush; isolated by the h1222 u19/u20 arms (card-only, no glue
    # blob, no sim test by design).
    "signal_fence|1|0|-||-1||||1"
    # h1317 Item 10: the sentinel publish — shipped load, then value into slot 0
    # and op 0 slot 21 and the constant 0x5A5A5A5A into op 0 slot 20 (selected by
    # GGML_GAUDI_BATCH_SIGNAL_SENTINEL; card-only, no glue blob, no sim test).
    "signal_sentinel|1|0|-||-1||||1"
    # h1317 Item 11: the self-witnessing publish — shipped read, store into
    # `word`, invalidate + read `word` back, store what was read into a spare
    # word (op 0 slot 21) (selected by GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS for
    # every mailbox-word publish; card-only, no glue blob, no sim test).
    "signal_selfwitness|1|0|-||-1||||1"
    # h1331: the device-advanced pass sequence for the launch queue (depth 2).
    # Loads the single sequence word, adds one and stores it back; appended last
    # in a pass's closing chunk, after the closer wait and the closer signal, so
    # it cannot race a read. Card-only, no glue blob, no sim test (the protocol
    # kernels have none by design).
    "seq_advance|1|0|-||-1||||1"
    # h1485: the bit-exact f32 SiLU of the delta-net conv output (1 in / 1 out,
    # flat 64-lane blocks; the ggml-cpu AVX2+FMA vec.h ggml_v_silu formula over
    # every f32 input, stored as u32 bit patterns). Glue + sim twin
    # tests/silu_exact_f32_test.cpp. Dispatched only with
    # GGML_GAUDI_CONV_SILU (default OFF).
    "silu_exact_f32|1|1|generic|silu_exact_f32|110|ggml_silu_exact_f32|instantiate_unary_f32|i|1"
    # h1180: the SSM_CONV depthwise conv body (d_conv == 4). Card-only: it is
    # claimed through the backend, not driven by a sim fixture, so it carries no
    # glue blob and no named sim test.
    # h1260: the shipped depthwise SSM conv (rank 8) -- glue + an output test
    # vs a CPU convolution.
    "ssm_conv_f32|1|1|generic|ssm_conv_f32|88|ggml_ssm_conv_f32|instantiate_ssm_conv_f32||1"
    # h1479 L3: the decode conv-update body (derived from GaudiRT
    # kernels/conv1d/causal_conv1d_update.c, Apache-2.0; see NOTICE).
    # Contiguous descriptors: inputs window {4*ch}, weight {4*ch}, dir_tab
    # {1536} u8 (six 256-B f32 shuffle direction vectors); outputs conv out
    # {ch} and state row {3*ch}; glue + sim twin
    # tests/ssm_conv_update_f32_test.cpp. Dispatched only with
    # GGML_GAUDI_CONV_UPDATE (default OFF).
    "ssm_conv_silu_state_f32|1|0|-||-1||||1"
    "ssm_conv_update_f32|1|1|generic|ssm_conv_update_f32|109|ggml_ssm_conv_update_f32|instantiate_ssm_conv_update_f32||1"
    # h1265: the staged blk128 load-rate probes (stage0..7, stage9, stage10)
    # were retired with their sources; the stage-probe stage arm is gone.
    "stream_load|1|0|-||-1||||1"
    "stream_stride|0|0|-||-1||||1"
    "stream_triad|1|0|-||-1||||1"
    "swiglu_f32|1|1|generic|swiglu_f32|10|ggml_swiglu_f32_gaudi2|instantiate_swiglu_f32||1"
    "unary_sigmoid|0|1|unary|unary_f32|23|ggml_unary_sigmoid_gaudi2|instantiate_unary_f32|i|1"
    "unary_silu|0|1|unary|unary_f32|22|ggml_unary_silu_gaudi2|instantiate_unary_f32|i|1"
    "unary_softplus|0|1|unary|unary_f32|24|ggml_unary_softplus_gaudi2|instantiate_unary_f32|i|1"
    "unpack_probe|1|1|generic|unpack_probe|19|ggml_unpack_probe_gaudi2|instantiate_unpack_probe||1"
    "wait_idx|1|0|-||-1||||1"
    # h1317 Item 9: wait_idx that flushes before its invalidate (its own ELF,
    # selected by GGML_GAUDI_BATCH_WAIT_FLUSH for the closer wait; card-only,
    # no glue blob, no sim test by design).
    "wait_idx_flush|1|0|-||-1||||1"
    # h1317 Item 19: wait_idx with Synapse's data-prefetcher-reset invalidate
    # (cache_invalidate(SW_D | SW_RST_D_PREF) instead of SW_D, both the target
    # read and the poll loop), selected for the closer wait by
    # GGML_GAUDI_BATCH_WAIT_RSTPREF; card-only, no glue blob, no sim test.
    "wait_idx_rstpref|1|0|-||-1||||1"
    # h1317 Item 10: wait_idx with the target READ removed — the constant 1 is
    # used for the publish-on-behalf prologue and the spin comparison (selected
    # by GGML_GAUDI_BATCH_PUBLISH_CONST for every wait chunk on the ordering
    # path; card-only, no glue blob, no sim test by design).
    "wait_idx_const|1|0|-||-1||||1"
    # h1317 Item 11: wait_idx_const with cache_flush() as its first operation —
    # the const protocol (no target read, compare >= 1) plus the flush before
    # the invalidate (selected for the closer wait by
    # GGML_GAUDI_BATCH_PUBLISH_CONST + GGML_GAUDI_BATCH_WAIT_FLUSH together;
    # card-only, no glue blob, no sim test by design).
    "wait_idx_const_flush|1|0|-||-1||||1"
    "wait_nop|1|0|-||-1||||1"
    "wait_so|1|0|-||-1||||1"
    "x2_probe|1|1|generic|x2_probe|16|ggml_x2_probe_gaudi2|instantiate_x2_probe||1"
    "x2_zp_probe|1|0|-||-1||||1"
    # h1237 item 1: the lane-order witness for the form-A 256-B f32 tensor read.
    # Card-only, loaded by name from the stage_probe rung (GAUDI_STAGE_BODY=
    # xdrow, kernels/tests/); no glue blob, no sim test -- the stage probe shape.
    "xdrow_blk128|1|0|-||-1||||1"
    # h1348 Item 1: the vector local memory size probe. Card-only, loaded by
    # name from the stage_probe rung (GAUDI_STAGE_BODY=vlm, kernels/tests/); no
    # glue blob, no sim test -- the stage probe shape.
    "vlm_size_probe|1|0|-||-1||||1"
)

# ENV_UNFORWARDED_OK -- the classification half of place 9 (P9), h231.
#
# elf_manifest_check.py scans the backend for every GGML_GAUDI_* identifier
# ("read") and docker-compose-run.yml for every knob it forwards. Every read
# knob must be one or the other; a read knob that compose does not forward is
# allowed ONLY if it is listed here with a reason. This section is the truth
# (not a checker-generated allowlist): add a row, with a reason, deliberately.
#
# Rows are sorted by NAME. Do NOT list a knob that compose forwards (the
# checker rejects the contradiction) or that nothing reads (stale entry).
# Runtime card-experiment seams belong in docker-compose-run.yml instead.
#
# h604's GAUDI_DEBUG_SKIP_LINEAR_RANGES is NOT a row (removed h629): it is a
# presence-only getenv on a vendor name (vendor/mme/mme/src/gaudi/mme_agu_stat.cpp:531)
# that SKIPS the AGU linear-range stats, so forwarding it would change the
# emitted geometry -- never a compose seam. The scan matches GGML_GAUDI_* only,
# so a `GAUDI_` name can never be a live read here; it is recorded as a comment,
# not a classification, because a classification nothing reads is stale.
set(ENV_UNFORWARDED_OK
    "GGML_GAUDI_BATCH_WAIT_TRACE | launcher per-word batch-wait trace (gaudi-launch-hlthunk.cpp:3403); the bringup test SETS it for h667, so a probe touches it -- card/probe-only per probe_registry_card_only.def:158 (h702), not a host-forwarded seam"
    "GGML_GAUDI_BUFFER_ALIGNMENT | compile-time 256-byte define (ggml-gaudi.cpp:106); not an env read"
    "GGML_GAUDI_GDN_BLOCK_ROW_BLOCKS | constexpr row-block count (kernels/glue/entry_points.hpp:219); not an env read"
    "GGML_GAUDI_GDN_FUSED_ROW_BLOCKS | constexpr row-block count (kernels/glue/entry_points.hpp; h1269 fused body); not an env read"
    "GGML_GAUDI_GDN_ROW_BLOCKS | constexpr row-block count (kernels/glue/entry_points.hpp:217); not an env read"
    "GGML_GAUDI_GDN_UJ8_ROW_BLOCKS | constexpr row-block count (kernels/glue/entry_points.hpp:218); not an env read"
    "GGML_GAUDI_KERNEL_PATH | launch-stack ELF dir, set in-container by the probe scripts (gaudi-kernel-loader.cpp:60); not a compose seam"
    "GGML_GAUDI_LIBRARY | vendor libhlthunk path override (gaudi-hlthunk-shim.cpp:278); set by the launch wrapper, not compose"
    "GGML_GAUDI_MAX_DEVICES | compile-time define 16 (ggml/include/ggml-gaudi.h:35); not an env read"
    "GGML_GAUDI_NAME | compile-time device-name string (ggml-gaudi.cpp:55); not an env read"
    "GGML_GAUDI_PROFILING | compile-time build macro, if-defined (gaudi-launch-hlthunk.cpp:3725); not an env read"
    "GGML_GAUDI_PROF_OP_STAT | compile-time perf-logger macro (gaudi-prof.h:280); not an env read"
    "GGML_GAUDI_PROF_PRINT | compile-time perf-logger macro (gaudi-prof.h:281); not an env read"
    "GGML_GAUDI_PROF_SET | compile-time perf-logger macro (gaudi-prof.h:279); not an env read"
    "GGML_GAUDI_PROF_SPAN | compile-time perf-logger macro (gaudi-prof.h:277); not an env read"
    "GGML_GAUDI_REQUIRE_DEVICE | mock/CI no-fallback guard (gaudi-launch-mock.cpp:1515); exported in-container by the probe scripts"
    "GGML_GAUDI_SM_DCORE | DEAD: comment-only (gaudi-hlthunk-session.h:80); the real knob is GAUDI_SM_DCORE (gaudi-hlthunk-session.cpp:320)"
    "GGML_GAUDI_STRICT_VERSION | presence-only getenv read (gaudi-hlthunk-session.cpp:106); forwarding ${VAR:-} would make it always-on, so it is not a compose seam"
    "GGML_GAUDI_STUB_JOURNAL_MAX_PACKETS | test-stub journal depth define (test_stubs/hlthunk_stub_journal.h:32); not an env read"
    "GGML_GAUDI_STUB_SO | test-only stub .so path (tests/test-gaudi-launch-hlthunk.cpp:63); never a compose seam"
    "GGML_GAUDI_TESTS | DEAD: comment-only (tests/test-gaudi-shim-cs.cpp:29); no getenv in the tree"
)
