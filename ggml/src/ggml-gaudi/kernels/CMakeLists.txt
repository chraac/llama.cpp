# kernels/CMakeLists.txt — TPC-C kernels, sim-harness glue and simulator
# gtests (H2). Everything here requires habanatools (tpc-clang, libtpcsim,
# test-core, glue headers) and is gated by GGML_GAUDI_KERNELS in the parent
# directory — never built outside the builder container.
#
# Build recipe follows Habana_Custom_Kernel (Apache-2.0): tpc-clang
# cross-compiles in the build dir, objcopy wraps the TPC ELF into an x86
# object, and the glue .so embeds it via objcopy's _binary__ symbols.

find_program(TPC_OBJDUMP tpc-llvm-objdump)
find_file(TPC_ELF_READER_LIB NAMES libTpcElfReader.so PATHS /usr/lib/habanatools)
find_package(GTest REQUIRED)  # parent does this too; harmless repeat
find_package(Threads REQUIRED)

set(HABANATOOLS_INCLUDE /usr/lib/habanatools/include)

# h90 (T13): capture tpc-clang's own register/spill report for EVERY kernel
# object and gate it (check_spill_counts.cmake). The wrapper adds
# -mllvm -spill-count and writes <object>.compile.txt beside the object.
#
# The flag is codegen-neutral -- .text and .llvmbc are byte-identical with and
# without it (measured on all 132 objects, tpc-clang 2.7.33, 2026-11-07) -- but
# it is NOT md5-neutral: it lands in .tpc_compiler as part of the embedded cc1
# command line (+16 bytes), so the object's md5 always moves. The object can
# never be the A/B control here; the report is what is gated.
option(GGML_GAUDI_SPILL_GATE "ggml-gaudi: capture + gate tpc-clang -spill-count per kernel" ON)

if (GGML_GAUDI_SPILL_GATE)
    set(TPC_CLANG_SPILL sh ${CMAKE_CURRENT_SOURCE_DIR}/tpc_clang_spill.sh ${TPC_CLANG})
else()
    set(TPC_CLANG_SPILL ${TPC_CLANG})
endif()

# the in-kernel S11 ordering helpers every dispatched kernel includes; must sit
# beside the copied .c files in the cross-compile dir
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
               ${CMAKE_CURRENT_BINARY_DIR}/sync_gaudi2.h COPYONLY)

# every kernel cross-compiles to a TPC ELF (+ disasm). gemv_row/gemv_kdim are
# silicon probes (§27.1): same 3-tensor launch form as gemv_f32, loaded
# by gaudi-bringup gemv_probe — no sim test, so they stay out of the glue blob
# loop below.
# h1383: do not grow closer_fused — its image size is paid per pass (10.3 KB vs
# 5.8 KB cost 3.1 % tg256); variants (closer_fused_tailfold) get their own ELF.
foreach(k gemv_q4_0_blk128bias_xr_r256_c0x2 gemv_q4_0_blk128shuf_xp_r768_c0x2 gemv_q4_0_blk128shuf_xp_r256_c0x2 gemv_q4_0_blk128shuf_xp_r256_noshuf gemv_q4_0_blk128shuf_xp_r256_noact gemv_q4_0_blk128shuf_xp_r256_noact_c0x2 gemv_q4_0_blk128shuf_xp_r256_noact_bx2 gemv_q4_0_blk128shuf_xp_r256 gemv_q4_0_blk128shuf_xp_r128 gemv_q4_0_blk128shuf_xp_fq gemv_q4_0_blk128shuf_xp_fqd gemv_q4_0_blk128shuf_xp_fs gemv_q4_0_blk128shuf_xp_fr gemv_q4_0_blk128bias_xr_fq vlm_size_probe add_f32 add_f32_tail mul_f32 scale_f32 rms_norm_f32 rms_norm_f32_strided rms_norm_scale_f32 swiglu_f32 rope_f32 set_rows_f16 set_rows_f32 shuf_probe x2_probe bc_probe x2_zp_probe unpack_probe pad_probe bf16_probe s4_probe ld_probe k35_probe get_rows_f32 copy_f32 copy_packed_f32 concat_f32 shuffle_transpose_f32 ssm_conv_f32 cast_f32_to_bf16 cast_f32_to_f16 cast_f16_to_f32 gated_delta_net_f32 gated_delta_net_f32_uj8 gated_delta_net_f32_daddr gated_delta_net_f32_rb4 gated_delta_net_f32_rb16 gdn_red_x2q gdn_red_x2q_rb4 gdn_block_f32 flash_attn_ext_f32 closer_fused closer_fused_tailfold wait_so wait_idx wait_idx_flush wait_idx_rstpref wait_nop signal signal_dual signal_retry signal_const signal_fence signal_sentinel signal_selfwitness seq_advance wait_idx_const wait_idx_const_flush reduce_splitk gemv_q8_0_lanes_splitk gemv_f32 gemv_bf16 gemv_f16 gemv_bf16a gemv_f16a gemm_f16_wide_tok gemv_q8_0_lanes gemv_q8_0_lanes_const gemv_q8_0_lanes_c gemv_q8_0_lanes_bc gemv_q8_0_lanes_tok4_bc gemv_q8_0_lanes_gu gemv_q8_0_lanes_gu_hoist gemv_q4_0_lanes gemv_q4_0_lanes_gu gemv_q4_0_lanes_gu2 gemv_q4_0_lanes_gu1p gemv_q4_0_gu1 gemv_q4_0_lanes_guw gemv_q4_0_bias gemv_q4_0_bias_sp gemv_q4_0_bias_splp gemv_q4_0_bias_splp_reord gemv_q4_0_bias_splp_negbias gemv_q4_0_blk128bias_xr gemv_q4_0_blk128shuf_xp gemv_q4_0_blk128shuf_xr gemv_q4_0_lanes_gu4 gemv_mxfp4_lanes gemv_q6_k_lanes gemv_q6_k_lanes_c gemv_q4_k_lanes gemv_q4_k_lanes_gu gemv_q5_k_lanes gemv_q5_k_lanes_gu gemv_iq4_xs_lanes quantize_q8_1 quantize_q8_1s imac_probe gemv_row gemv_kdim gemv_wsel gemv_flat gemv_lddump gemv_stream gemv_lanes stream_load stream_triad xdrow_blk128 gdn_abl_load gdn_abl_state gdn_abl_attn gdn_abl_reduce gdn_abl_skeleton gated_delta_net_f32_rb2 gated_delta_net_f32_rb1 gdn_red_x2q_rb2 gdn_red_x2q_rb1 gated_delta_net_f32_skel2 gated_delta_net_f32_noflush2 gated_delta_net_f32_abl2_load gated_delta_net_f32_abl2_state gated_delta_net_f32_abl2_attn gated_delta_net_f32_abl2_reduce gated_delta_net_f32_abl2_qk gated_delta_net_f32_abl2_kq gated_delta_net_f32_abl2_pro gated_delta_net_f32_pipe gated_delta_net_f32_cephes gated_delta_net_f32_fused dequant_pass dequant_pass_q8 mme_chain h1317_seqprobe dequant_q4_0_f16)
    # cross-compile: C -> TPC ELF (tpc-clang wants ./name.c in cwd; compile to
    # ./name_gaudi2.o so objcopy's symbol name is stable)
    #
    # h38: the delta-block kernel needs two passes disabled. Its vector lookup
    # results (exp/log/sigmoid/rsqrt LUT bases) are loop-invariant, and the TPC
    # lookup-LICM pass hoists them; combined with loop unrolling the token loop
    # then keeps 8-11 VRF values live across it and spills to VLM at -O2. A VLM
    # spill is SIM-INVISIBLE and computes garbage on the card (the h14 trap;
    # h37 measured 11-15 st_l_v with sim 6/6 green). With both passes off the
    # same source emits 0 spills and 39 VRF; the arithmetic is unchanged (a pure
    # CSE/unroll schedule difference), verified by sim-gdn_block_f32 and by the
    # card's bitwise block-vs-unfused check at nt=1/2/4/7/42.
    set(k_extra_flags)
    # h167: probe-only bodies (timing ablations) live under tests/, not beside
    # the shipped kernels; everything else compiles from this directory.
    set(k_src_dir ${CMAKE_CURRENT_SOURCE_DIR})
    # h171: probe bodies that differ only in GDN_ROW_BLOCKS live under tests/
    # too. The rb* names are probe-only (selected by GGML_GAUDI_GDN_KERNEL);
    # the shipped body keeps its own name and its own directory.
    # h170: the gdn_red_* reduction-lowering bodies also live under tests/.
    # h180: the 2-block floor/flushless ablations also live under tests/.
    # h183: the four 2-block single-class timing ablations live there too.
    # h190: the cross-token q/k load-pipeline body (opt-in by name) as well.
    # h202: the cephes-exp prologue body (C1) lives there too.
    if(k MATCHES "^gdn_abl_" OR k MATCHES "^gated_delta_net_f32_rb" OR k MATCHES "^gdn_red_"
       OR k MATCHES "^gated_delta_net_f32_skel2$" OR k MATCHES "^gated_delta_net_f32_noflush2$"
       OR k MATCHES "^gated_delta_net_f32_abl2_"
       OR k MATCHES "^gated_delta_net_f32_pipe$"
       OR k MATCHES "^gated_delta_net_f32_cephes$"
       # h401: the 4-row fused body (h392) is a probe body selected by name
       # (GGML_GAUDI_GDN_KERNEL); it lives under tests/ with the other GDN
       # probe bodies.
       OR k MATCHES "^gated_delta_net_f32_fused$"
       # h481: the Q4_0 GEMV with the bias epilogue is a probe body (own ELF,
       # opt-in by GGML_GAUDI_GEMV_BIAS); it lives under tests/ too.
       OR k MATCHES "^gemv_q4_0_bias$"
       # h971: the bias + softplus + scale epilogue variant (own ELF, opt-in
       # by GGML_GAUDI_GEMV_SP); same tests/ home as the h481 body.
       OR k MATCHES "^gemv_q4_0_bias_sp$"
       # h992: the log1p-accurate softplus variant (own ELF, opt-in by
       # GGML_GAUDI_GEMV_SP); same tests/ home.
       OR k MATCHES "^gemv_q4_0_bias_splp$"
       # h1047: the garbage-body exactness arm -- the shipped log1p softplus
       # body with one reversed-accumulation defect (own ELF, opt-in by
       # GGML_GAUDI_GEMV_SP_KERNEL); same tests/ home.
       OR k MATCHES "^gemv_q4_0_bias_splp_reord$"
       # h1058: a SECOND defect class (bias sign flip) for the exact gate's
       # coverage; own ELF under tests/, opt-in by GGML_GAUDI_GEMV_SP_KERNEL.
       OR k MATCHES "^gemv_q4_0_bias_splp_negbias$"
       # h1239 item 3: the reader-only fused body (own ELF, the shipped fused
       # residual body since h1253; same tests/ home).
       OR k MATCHES "^gemv_q4_0_blk128bias_xr$"
       # h1345: the fused quantizer + GEMV probe body (own ELF, no glue)
       OR k MATCHES "^gemv_q4_0_blk128bias_xr_fq$"
       # decode-optimization-phase4 item A: the fused residual body at a
       # 256-row work item with its c0 loop unrolled by 2 (own ELF, no glue,
       # loaded by name from the stage_probe fixture or gated by
       # GGML_GAUDI_GEMV_FFN_OUT_R256).
       OR k STREQUAL "gemv_q4_0_blk128bias_xr_r256_c0x2"
       # h1265: gemv_q4_0_blk128half (the h1064 half-item body) was retired.
       # h570: the q4_K / Q8_0 -> f16 dequant pass probes (loaded by name from
       # the dequant_perf rung; no sim test, no glue/blob entry) live under tests/.
       OR k MATCHES "^dequant_pass"
       # h1363: the original-GGUF Q4_0 -> f16 strip probe body (tests/)
       OR k MATCHES "^dequant_q4_0_f16"
       # h572: the TPC->MME chain probe's producer body (loaded by name from the
       # mme_chain rung; no sim test, no glue/blob entry) lives under tests/.
       OR k MATCHES "^mme_chain"
       # h1265: the staged blk128 load-rate probes (stage0..7/9/10_blk128) were
       # retired with their sources.
       # h1237: the xdrow_blk128 lane-order witness for the form-A f32 tensor
       # read (loaded by name from the stage_probe rung with GAUDI_STAGE_BODY=
       # xdrow; no glue blob, no sim test) lives under tests/ too.
       OR k STREQUAL "xdrow_blk128"
       # h1348 Item 1: the vector local memory size probe (loaded by name from
       # the stage_probe rung with GAUDI_STAGE_BODY=vlm; no glue blob, no sim
       # test) lives under tests/ too.
       OR k STREQUAL "vlm_size_probe"
       # h1349 Item 1: the fused body's plane write-back variant (own ELF, no glue,
       # loaded by name from the stage_probe rung with GAUDI_STAGE_BODY=fqd) lives
       # under tests/ too.
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_fqd"
       # h1350: the fused body with its plane in a scratch tensor (own ELF, no
       # glue, loaded by name from the stage_probe rung with GAUDI_STAGE_BODY=fs)
       # lives under tests/ too.
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_fs"
       # h1352: the same body with pass 1 hand-pipelined (own ELF, no glue, loaded
       # by name from the stage_probe rung with GAUDI_STAGE_BODY=fr) lives under
       # tests/ too.
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_fr"
       # h1362: the xp body at a 256-row and a 128-row work item (own ELFs, no
       # glue, loaded by name from the h1362 fixture) live under tests/ too.
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r256"
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r128"
       # h1362: the exact 256-row xp body with the c0 loop unrolled by 2 (own
       # ELF, no glue, loaded by name from the h1362 fixture).
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r256_c0x2"
       # decode-optimization-phase4 item B: the exact 768-row (6 x 128-row
       # tile, 3 looped 256-row pairs) xp body (own ELF, no glue, loaded by
       # name from the stage_probe fixture or gated by
       # GGML_GAUDI_GEMV_GATEUP_R768 for gate/up).
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r768_c0x2"
       # h1362: the same 256-row body as two timing ablations (no operand
       # shuffles; no shuffles and no activation loads); own ELFs, no glue,
       # loaded by name from the h1362 fixture, wrong output by design.
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r256_noshuf"
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r256_noact"
       # h1362: the noact ablation with its c0 loop unrolled by 2 and its b loop
       # unrolled by 2 (own ELFs, no glue, loaded by name from the h1362
       # fixture, wrong output by design).
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r256_noact_c0x2"
       OR k STREQUAL "gemv_q4_0_blk128shuf_xp_r256_noact_bx2"
       # h1317 Item 7: the sequence-read probe (loaded by name from the
       # h696_mixed rung's GAUDI_H1222_UNIT 8..15 arms; card-only, no sim test).
       OR k STREQUAL "h1317_seqprobe")
        set(k_src_dir ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    endif()
    set(k_compile_outputs ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.o)
    if(k STREQUAL "gdn_block_f32")
        set(k_extra_flags -mllvm -tpc-lookup-licm=false -fno-unroll-loops)
    endif()
    if(k STREQUAL "gemv_q4_0_blk128shuf_xp_fqd")
        # h1349 Item 1: the write-back variant includes the fused body's source
        # from the tree; the loop compiles a copy of its own file only.
        set(k_extra_flags -I${CMAKE_CURRENT_SOURCE_DIR}/..)
    endif()
    set(k_compile_cmd ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 ${k_extra_flags} -c ./${k}_gaudi2.c)
    if(k STREQUAL "gdn_block_f32" OR k STREQUAL "ssm_conv_f32")
        # h39: this kernel's compile output is a build artifact, because the
        # LUT-cache overflow it used to trip is otherwise invisible (see
        # check_no_lut_overflow.cmake below). h1180: ssm_conv_f32 carries the
        # same gate -- its conv uses no LUT function, and the gate proves it.
        set(k_compile_cmd sh ${CMAKE_CURRENT_SOURCE_DIR}/compile_capture.sh
            ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.compile.txt ${k_compile_cmd})
        set(k_compile_outputs ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.compile.txt)
    endif()
    add_custom_command(OUTPUT ${k_compile_outputs}
        COMMAND ${CMAKE_COMMAND} -E copy ${k_src_dir}/${k}_gaudi2.c ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.c
        COMMAND ${k_compile_cmd}
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${k_src_dir}/${k}_gaudi2.c ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)

    # disassembly (objdump round-trip assertion)
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./${k}_gaudi2.o > ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.o
            VERBATIM)
        set(EXTRA_ASM ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.tpcasm)
    else()
        set(EXTRA_ASM)
    endif()

    # the raw ELF as a target other builds can depend on
    add_custom_target(${k}-elf DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.o ${EXTRA_ASM})
endforeach()

# h155/W-B: the packed-broadcast q8_0 decode body. 0 VLM is a hard gate for
# this item: a wide-vector spill is sim-invisible and computes garbage on the
# card (the h14 trap), and the whole point of the body is that it fits the
# register file with the shipped budget.
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_bc_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_bc_gaudi2.tpcasm
                -DKERNEL=gemv_q8_0_lanes_bc_gaudi2
                "-DWHY=h155/W-B: the packed-broadcast body must stay in registers (0 VLM); a spill here is invisible to the sim and only breaks on the card."
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_bc_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_bc_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    add_custom_target(gemv_q8_0_lanes_bc-no-vlm
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_bc_gaudi2.vlm-ok)
    add_dependencies(gemv_q8_0_lanes_bc-elf gemv_q8_0_lanes_bc-no-vlm)
endif()

# h84 (T19): the STRIDED form of the stream_load probe. One source, two bodies:
# the `stream_load-elf` target above compiles the sequential body
# (STREAM_STRIDE defaults to 0), and this block compiles the same file with
# -DSTREAM_STRIDE=1 so one ELF sweeps every k-step (GAUDI_STREAM_STRIDE, f32
# elements). Probe ELF loaded by name through `gaudi-bringup stream_probe` --
# not a ggml op, so it is deliberately absent from the glue/x86 blob loop.
# The loader strips a `ggml_` prefix and appends `_gaudi2.o`, so kernel name
# `ggml_stream_stride` resolves to ./stream_stride_gaudi2.o.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/stream_stride_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DSTREAM_STRIDE=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/stream_load_gaudi2.c
            -o ./stream_stride_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/stream_load_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/stream_stride_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./stream_stride_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/stream_stride_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/stream_stride_gaudi2.o
        VERBATIM)
    set(STREAM_STRIDE_ASM ${CMAKE_CURRENT_BINARY_DIR}/stream_stride_gaudi2.tpcasm)
else()
    set(STREAM_STRIDE_ASM)
endif()
add_custom_target(stream_load_stride-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/stream_stride_gaudi2.o ${STREAM_STRIDE_ASM})

# h38: the delta block must stay spill-free at -O2 — the same trap as FA, and
# the exact defect h37 found (11-15 st_l_v, sim 6/6 green, garbage on the card).
# The compile line above disables the two lowering passes that created the
# pressure; this gate is what stops a future source change from reintroducing it.
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.tpcasm
                -DKERNEL=gdn_block_f32_gaudi2
                "-DWHY=this kernel computed garbage on the card while the sim passed 6/6 (h37); keep the token loop's live set small"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    add_custom_target(gdn_block_f32-no-vlm DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.vlm-ok)
    add_dependencies(gdn_block_f32-elf gdn_block_f32-no-vlm)
endif()

# h139: the GDN unroll-8 body (h21/h131 candidate). Own ELF so the shipped 2-row
# body stays the card A/B control by name (GGML_GAUDI_GDN_KERNEL). The
# single-file -spill-count gate measured 0 VLM / 200 B SLM (the SLM is the
# per-token scalar/descriptor setup, none inside either row loop; recorded in
# spill_budgets.cmake). A VLM spill here is sim-invisible and computes garbage
# on the card (the h14/h37 trap), so the built artefact is gated.
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gated_delta_net_f32_uj8_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/gated_delta_net_f32_uj8_gaudi2.tpcasm
                -DKERNEL=gated_delta_net_f32_uj8_gaudi2
                "-DWHY=h139: the unroll-8 body measured 0 VLM / 200 B SLM setup-only spill on the single-file gate; a VLM spill is sim-invisible and computes garbage on the card. Keep the row loop spill-free."
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gated_delta_net_f32_uj8_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gated_delta_net_f32_uj8_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    add_custom_target(gated_delta_net_f32_uj8-no-vlm
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gated_delta_net_f32_uj8_gaudi2.vlm-ok)
endif()

# h39: guard the delta block against a TPC LUT-cache overflow. Same shape as the
# VLM trap above and just as invisible: the simulator models LUT lookups as
# exact and the card returns garbage for the missed arguments, so the compile
# warning is the only local signal. It fired for this kernel in h38 (in-kernel
# sigmoid+exp+log+rsqrt); the gates now run as their own launches, so the block
# asks for rsqrt only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.lut-ok
    COMMAND ${CMAKE_COMMAND}
            -DLOG=${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.compile.txt
            -DKERNEL=gdn_block_f32_gaudi2
            "-DWHY=an in-kernel sigmoid/exp/log set costs one LUT table more than the cache holds (h38: 240/240 mismatched on the card, sim 6/6 green); the gates are separate launches by design"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_lut_overflow.cmake
    COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.lut-ok
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.compile.txt
            ${CMAKE_CURRENT_SOURCE_DIR}/check_no_lut_overflow.cmake
    VERBATIM)
add_custom_target(gdn_block_f32-no-lut DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gdn_block_f32_gaudi2.lut-ok)
add_dependencies(gdn_block_f32-elf gdn_block_f32-no-lut)

# h1180: the SSM_CONV body runs no special-function LUT at all; the same guard
# as the delta block so a future edit that reaches for exp/log cannot ship an
# overflow the simulator and an isolated card run would both call green.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/ssm_conv_f32_gaudi2.lut-ok
    COMMAND ${CMAKE_COMMAND}
            -DLOG=${CMAKE_CURRENT_BINARY_DIR}/ssm_conv_f32_gaudi2.compile.txt
            -DKERNEL=ssm_conv_f32_gaudi2
            "-DWHY=h1180: the depthwise conv body uses only load/shuffle/select/mul/add; any LUT use (exp/log/sigmoid) means the shape drifted and an overflow is sim-invisible"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_lut_overflow.cmake
    COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/ssm_conv_f32_gaudi2.lut-ok
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/ssm_conv_f32_gaudi2.compile.txt
            ${CMAKE_CURRENT_SOURCE_DIR}/check_no_lut_overflow.cmake
    VERBATIM)
add_custom_target(ssm_conv_f32-no-lut DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/ssm_conv_f32_gaudi2.lut-ok)
add_dependencies(ssm_conv_f32-elf ssm_conv_f32-no-lut)

# Guard the flash-attention kernel against a VLM spill. A spill in the wide body
# is invisible to the sim, the mock and an isolated card run; it only breaks
# head_dim 256 after a large op sweep (2026-10-31 — see check_no_vlm.cmake and
# FA_BODY_NV4). The disassembly is the only local signal, so
# `flash_attn_ext_f32-elf` (listed in the builder's BUILD_TARGETS) carries it.
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_gaudi2.tpcasm
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    add_custom_target(flash_attn-no-vlm DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_gaudi2.vlm-ok)
    add_dependencies(flash_attn_ext_f32-elf flash_attn-no-vlm)
endif()

# h122: the D16 tail-predicated ADD body had no static VLM gate -- only the h90
# spill-budget default covered it, and a VLM column of 0 is not a `.tpcasm`
# scan. h115 measured the body at 80 words / VLM 0 / 2 VRF, so this should pass
# immediately: it is insurance, not a fix. A spill here is sim-invisible and
# only breaks on the card, which is why every other shipped ELF carries this
# check. `add_f32_tail-elf` is already in the builder's BUILD_TARGETS, so the
# gate runs in a normal build; the kernel is NOT added to BUILD_TARGETS.
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/add_f32_tail_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/add_f32_tail_gaudi2.tpcasm
                -DKERNEL=add_f32_tail_gaudi2
                "-DWHY=h115 measured this body at 80 words / VLM 0 / 2 VRF; a VLM spill here is invisible to the sim, the mock and an isolated card run and only breaks on the card. Keep every value in a register (see check_no_vlm.cmake)."
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/add_f32_tail_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/add_f32_tail_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    add_custom_target(add_f32_tail-no-vlm DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/add_f32_tail_gaudi2.vlm-ok)
    add_dependencies(add_f32_tail-elf add_f32_tail-no-vlm)
endif()

# h109 (K50 stage (a)): the same source with the single-chain bodies' two LUT
# exps replaced by one Cephes exp + the decay select (-DFA_CEPHES=1). Own ELF
# so the shipped body stays the card A/B control by name
# (GGML_GAUDI_FA_KERNEL=ggml_flash_attn_ext_f32_cephes). Measured pre-card
# (tpc-clang 2.7.33, 2026-11-08): dk64 decode 107 -> 69 VPU-bound, dk128
# 103 -> 64, dk256 116 -> 77; VLM 0 B; 36 VRF; the shipped body's .tpcasm is
# line-identical and the prefill tile body is byte-identical (it keeps its
# clamped fast exp). The wide body needs the same spill gate as the shipped one.
if (TPC_CLANG)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DFA_CEPHES=1
                -c ${CMAKE_CURRENT_SOURCE_DIR}/flash_attn_ext_f32_gaudi2.c
                -o ./flash_attn_ext_f32_cephes_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/flash_attn_ext_f32_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    set(fa_cephes_asm "")
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./flash_attn_ext_f32_cephes_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.o
            VERBATIM)
        set(fa_cephes_asm ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.tpcasm)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.vlm-ok
            COMMAND ${CMAKE_COMMAND}
                    -DASM=${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.tpcasm
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.vlm-ok
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.tpcasm
                    ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            VERBATIM)
        add_custom_target(flash_attn_cephes-no-vlm
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.vlm-ok)
    endif()
    add_custom_target(flash_attn_ext_f32_cephes-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_cephes_gaudi2.o
                ${fa_cephes_asm})
    if (TPC_OBJDUMP)
        add_dependencies(flash_attn_ext_f32_cephes-elf flash_attn_cephes-no-vlm)
    endif()
endif()

# h113 (K50 stage (b)): the Cephes base with the prefill tile body selected at
# DECODE too (-DFA_CEPHES=1 -DFA_CHAIN2=1): two heads of one KV group per work
# item, one shared running max, the tile's clamped fast exp. The ad-hoc
# per-chain-max Cephes body was dropped: 41 VRF and a 768 B VLM spill, both
# with a shared V vector and with the chains finished sequentially. The tile
# body is 36 VRF / VLM 0; its two-chain loop is 232 words (116/chain against
# the single cephes body's 195) with the empty fraction at 32 % against 60 %.
# Own ELF so the shipped and stage-(a) bodies stay A/B controls by name.
if (TPC_CLANG)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DFA_CEPHES=1 -DFA_CHAIN2=1
                -c ${CMAKE_CURRENT_SOURCE_DIR}/flash_attn_ext_f32_gaudi2.c
                -o ./flash_attn_ext_f32_chains2_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/flash_attn_ext_f32_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    set(fa_chains2_asm "")
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./flash_attn_ext_f32_chains2_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.o
            VERBATIM)
        set(fa_chains2_asm ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.tpcasm)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.vlm-ok
            COMMAND ${CMAKE_COMMAND}
                    -DASM=${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.tpcasm
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.vlm-ok
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.tpcasm
                    ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            VERBATIM)
        add_custom_target(flash_attn_chains2-no-vlm
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.vlm-ok)
    endif()
    add_custom_target(flash_attn_ext_f32_chains2-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_gaudi2.o
                ${fa_chains2_asm})
    if (TPC_OBJDUMP)
        add_dependencies(flash_attn_ext_f32_chains2-elf flash_attn_chains2-no-vlm)
    endif()
endif()

# h256: the chains2 base with the head_dim 256 V accumulator as one x2 pair per
# 128-lane V load (-DFA_CEPHES=1 -DFA_CHAIN2=1 -DFA_ACCX2=1). Two float128
# accumulators (acc01/acc23) replace acc0..acc3: two v_f32_mul_x2_b + two
# v_f32_mac_x2_b per row against the control's four mul + four mac, with the
# shipped p*v-before-MAC per-lane order preserved. Own ELF so the deployed
# chains2 body stays the A/B control by name.
if (TPC_CLANG)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DFA_CEPHES=1 -DFA_CHAIN2=1 -DFA_ACCX2=1
                -c ${CMAKE_CURRENT_SOURCE_DIR}/flash_attn_ext_f32_gaudi2.c
                -o ./flash_attn_ext_f32_chains2_accx2_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/flash_attn_ext_f32_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    set(fa_chains2_accx2_asm "")
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./flash_attn_ext_f32_chains2_accx2_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.o
            VERBATIM)
        set(fa_chains2_accx2_asm ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.tpcasm)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.vlm-ok
            COMMAND ${CMAKE_COMMAND}
                    -DASM=${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.tpcasm
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.vlm-ok
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.tpcasm
                    ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            VERBATIM)
        add_custom_target(flash_attn_chains2_accx2-no-vlm
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.vlm-ok)
    endif()
    add_custom_target(flash_attn_ext_f32_chains2_accx2-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_chains2_accx2_gaudi2.o
                ${fa_chains2_accx2_asm})
    if (TPC_OBJDUMP)
        add_dependencies(flash_attn_ext_f32_chains2_accx2-elf flash_attn_chains2_accx2-no-vlm)
    endif()
endif()

# h35 item 0: the one-projection D4-Q4_0 bisector. It is the zp body compiled
# as its own ELF, so the only way its schedule can differ is the compiler's;
# a wide-vector spill here would make the diagnostic lie about the kernel it is
# bisecting, so it carries the same guard.
if (TPC_OBJDUMP)
    foreach(k gu1 lanes_guw lanes_gu4 lanes_gu2 lanes_gu1p)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${k}_gaudi2.vlm-ok
            COMMAND ${CMAKE_COMMAND}
                    -DASM=${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${k}_gaudi2.tpcasm
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${k}_gaudi2.vlm-ok
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${k}_gaudi2.tpcasm
                    ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            VERBATIM)
        add_custom_target(gemv_q4_0_${k}-no-vlm
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${k}_gaudi2.vlm-ok)
        add_dependencies(gemv_q4_0_${k}-elf gemv_q4_0_${k}-no-vlm)
    endforeach()
endif()

# The f32 unary ops the qwen3.5 delta-net tower runs per SSM layer (SILU /
# SIGMOID / SOFTPLUS). One source, one build per op: the variant is a compile
# define rather than a mode word, so each ELF is a straight-line loop.
# Output names follow the loader's rule, so dispatch name ggml_unary_<op>
# resolves to unary_<op>_gaudi2.o.
foreach(u silu sigmoid softplus)
    string(TOUPPER ${u} u_def)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DUNARY_${u_def}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/unary_f32_gaudi2.c
                -o ./unary_${u}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/unary_f32_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./unary_${u}_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.o
            VERBATIM)
        set(UNARY_ASM ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.tpcasm)
    else()
        set(UNARY_ASM)
    endif()
    add_custom_target(unary_${u}-elf DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.o ${UNARY_ASM})

    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2_x86.o
        COMMAND objcopy -I binary -O elf64-x86-64 -B i386:x86-64
                --add-section .note.GNU-stack=/dev/null
                --set-section-flags .note.GNU-stack=noload,readonly
                ./unary_${u}_gaudi2.o ./unary_${u}_gaudi2_x86.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.o
        VERBATIM)
    list(APPEND GLUE_OBJECTS ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2_x86.o)
    if (TPC_OBJDUMP)
        list(APPEND GLUE_ASM ${CMAKE_CURRENT_BINARY_DIR}/unary_${u}_gaudi2.tpcasm)
    endif()
endforeach()

# h36 item 1: the broadcast ADD the delta tower alpha gate needs, as a
# compile variant of mul_f32 (same shape, one float op swapped). It is the
# fallback when the block does not fire, so the claim can be unconditional.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/add_bcast_f32_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DMUL_OP_ADD
            -c ${CMAKE_CURRENT_SOURCE_DIR}/mul_f32_gaudi2.c
            -o ./add_bcast_f32_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/mul_f32_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/add_bcast_f32_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./add_bcast_f32_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/add_bcast_f32_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/add_bcast_f32_gaudi2.o
        VERBATIM)
    set(ADD_BCAST_ASM ${CMAKE_CURRENT_BINARY_DIR}/add_bcast_f32_gaudi2.tpcasm)
else()
    set(ADD_BCAST_ASM)
endif()
add_custom_target(add_bcast_f32-elf DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/add_bcast_f32_gaudi2.o ${ADD_BCAST_ASM})

# K14 falsifier: one source, three switch combinations, rung-only (no glue, no
# sim). Output names follow the loader's rule so `q8_perf` can select them with
# GAUDI_Q8_KERNEL=ggml_gemv_q8_0_k14_{xhoist,split,both}.
foreach(v xhoist split both)
    if(v STREQUAL "xhoist")
        set(K14_DEFS -DK14_XHOIST)
    elseif(v STREQUAL "split")
        set(K14_DEFS -DK14_SPLIT)
    else()
        set(K14_DEFS -DK14_XHOIST -DK14_SPLIT)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k14_${v}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 ${K14_DEFS}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k14probe_gaudi2.c
                -o ./gemv_q8_0_k14_${v}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k14probe_gaudi2.c
        VERBATIM)
    add_custom_target(gemv_q8_0_k14_${v}-elf DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k14_${v}_gaudi2.o)
endforeach()

# K2 probe: Q4_0 with a software-pipelined j loop, one ELF per window depth.
# Selected through the backend with GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_k2_pipe{N}
# so the A/B runs on the real dispatch path (test-backend-ops / llama-bench).
foreach(p 0 1 2 4)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_k2_pipe${p}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_PIPE=${p}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_k2probe_gaudi2.c
                -o ./gemv_q4_0_k2_pipe${p}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_k2probe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_k2_pipe${p}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q4_0_k2_pipe${p}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_k2_pipe${p}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_k2_pipe${p}_gaudi2.o
        VERBATIM)
    add_custom_target(gemv_q4_0_k2_pipe${p}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_k2_pipe${p}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_k2_pipe${p}_gaudi2.tpcasm)
endforeach()

# K2 unroll-factor probe for Q8_0 (its 16-way form spills). Same A/B seam:
# GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_k2_u{1,4,8,16}. h519 retired u=2 (never
# swept; the measured sweep is u1/u4/u8/u16).
foreach(u 1 4 8 16)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_u${u}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=${u}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
                -o ./gemv_q8_0_k2_u${u}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_u${u}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q8_0_k2_u${u}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_u${u}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_u${u}_gaudi2.o
        VERBATIM)
    add_custom_target(gemv_q8_0_k2_u${u}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_u${u}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_u${u}_gaudi2.tpcasm)
endforeach()

# 2026-11-09 chain probe: K2_NC=2, two int256 accumulator chains per item,
# exact-int32 merge (bit-identical). Tests whether per-item ACCUMULATOR
# parallelism (not load pipelining) is the deployed decode binder.
# A/B seam: GGML_GAUDI_Q8_KERNEL=ggml_gemv_q8_0_k2_c2.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c2_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NC=2
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_c2_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c2_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_c2_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c2_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c2_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_c2-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c2_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c2_gaudi2.tpcasm)

# 2026-11-10: the 4-chain point of the same axis (one accumulator per u4
# step). Compile-first artifact; card only if clean. GGML_GAUDI_Q8_KERNEL=
# ggml_gemv_q8_0_k2_c4.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c4_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NC=4
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_c4_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c4_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_c4_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c4_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c4_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_c4-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c4_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c4_gaudi2.tpcasm)

# 2026-11-10: the 8-chain point (the expected VRF-wall case). GGML_GAUDI_Q8_KERNEL=
# ggml_gemv_q8_0_k2_c8.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c8_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NC=8
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_c8_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c8_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_c8_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c8_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c8_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_c8-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c8_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_c8_gaudi2.tpcasm)

# 2026-11-10 blocker probe: broadcasts collapsed to one per block. WRONG
# ARITHMETIC BY DESIGN - perf-only, GAUDI_Q8_NOSCHECK=1. Name: ggml_gemv_q8_0_k2_noact.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NOACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_noact_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_noact_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_noact-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_gaudi2.tpcasm)

# 2026-11-10 interaction probe: the chain axis re-measured in the lean
# (broadcast-free) body. WRONG ARITHMETIC BY DESIGN, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c4_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NC=4 -DK2_NOACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_noact_c4_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c4_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_noact_c4_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c4_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c4_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_noact_c4-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c4_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c4_gaudi2.tpcasm)

add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c8_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NC=8 -DK2_NOACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_noact_c8_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c8_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_noact_c8_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c8_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c8_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_noact_c8-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c8_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_c8_gaudi2.tpcasm)

add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u8_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=8 -DK2_NOACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_noact_u8_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u8_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_noact_u8_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u8_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u8_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_noact_u8-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u8_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u8_gaudi2.tpcasm)

add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u16_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=16 -DK2_NOACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_noact_u16_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u16_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_noact_u16_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u16_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u16_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_noact_u16-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u16_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_u16_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: nowts (-DK2_NOWTS=1). WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nowts_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NOWTS=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_nowts_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nowts_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_nowts_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nowts_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nowts_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_nowts-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nowts_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nowts_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: noact_nowts (-DK2_NOACT=1 -DK2_NOWTS=1). WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_nowts_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NOACT=1 -DK2_NOWTS=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_noact_nowts_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_nowts_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_noact_nowts_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_nowts_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_nowts_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_noact_nowts-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_nowts_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_noact_nowts_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: nomac (-DK2_NOMAC=1). WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nomac_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_UQ=4 -DK2_NOMAC=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            -o ./gemv_q8_0_k2_nomac_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_k2probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nomac_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q8_0_k2_nomac_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nomac_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nomac_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q8_0_k2_nomac-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nomac_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_k2_nomac_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: gemv_q4_0_abl_wts. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_wts_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_WTS=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            -o ./gemv_q4_0_abl_wts_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_wts_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_abl_wts_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_wts_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_wts_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_abl_wts-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_wts_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_wts_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: gemv_q4_0_abl_act. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_act_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_ACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            -o ./gemv_q4_0_abl_act_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_act_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_abl_act_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_act_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_act_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_abl_act-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_act_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_act_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: gemv_q4_0_abl_unp. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_unp_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_UNP=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            -o ./gemv_q4_0_abl_unp_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_unp_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_abl_unp_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_unp_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_unp_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_abl_unp-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_unp_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_unp_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: gemv_q4_0_abl_mac. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_mac_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_MAC=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            -o ./gemv_q4_0_abl_mac_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_mac_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_abl_mac_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_mac_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_mac_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_abl_mac-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_mac_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_mac_gaudi2.tpcasm)

# h519: the h160 q4_0 accumulator-chain split (ABL_CHAINS=2/4) closed pre-card
# at the register wall (10496 B VLM spill, never launchable, never launched) and
# is retired. The MEASURED both-gone skeleton arm below is kept.
# 2026-11-11 h160: both load classes collapsed -> the MEASURED q4_0 skeleton
# (the ladder's 92 % was inferred as 100 - sum of classes). Wrong arithmetic.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_gone_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_WTS=1 -DABL_ACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            -o ./gemv_q4_0_abl_gone_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_gone_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_abl_gone_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_gone_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_gone_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_abl_gone-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_gone_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_abl_gone_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: gemv_f32_abl_wts. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_wts_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_WTS=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            -o ./gemv_f32_abl_wts_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_wts_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_f32_abl_wts_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_wts_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_wts_gaudi2.o
    VERBATIM)
add_custom_target(gemv_f32_abl_wts-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_wts_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_wts_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: gemv_f32_abl_act. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_act_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_ACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            -o ./gemv_f32_abl_act_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_act_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_f32_abl_act_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_act_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_act_gaudi2.o
    VERBATIM)
add_custom_target(gemv_f32_abl_act-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_act_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_act_gaudi2.tpcasm)

# 2026-11-11 ablation ladder: gemv_f32_abl_mac. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_mac_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_MAC=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            -o ./gemv_f32_abl_mac_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_mac_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_f32_abl_mac_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_mac_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_mac_gaudi2.o
    VERBATIM)
add_custom_target(gemv_f32_abl_mac-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_mac_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_mac_gaudi2.tpcasm)

# 2026-11-12 mx ablation ladder: wts. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_wts_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_WTS=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            -o ./gemv_mxfp4_abl_wts_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_wts_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_mxfp4_abl_wts_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_wts_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_wts_gaudi2.o
    VERBATIM)
add_custom_target(gemv_mxfp4_abl_wts-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_wts_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_wts_gaudi2.tpcasm)

# 2026-11-12 mx ablation ladder: act. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_act_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_ACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            -o ./gemv_mxfp4_abl_act_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_act_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_mxfp4_abl_act_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_act_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_act_gaudi2.o
    VERBATIM)
add_custom_target(gemv_mxfp4_abl_act-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_act_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_act_gaudi2.tpcasm)

# 2026-11-12 mx ablation ladder: idx. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_idx_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_IDX=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            -o ./gemv_mxfp4_abl_idx_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_idx_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_mxfp4_abl_idx_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_idx_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_idx_gaudi2.o
    VERBATIM)
add_custom_target(gemv_mxfp4_abl_idx-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_idx_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_idx_gaudi2.tpcasm)

# 2026-11-12 mx ablation ladder: lut. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_lut_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_LUT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            -o ./gemv_mxfp4_abl_lut_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_lut_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_mxfp4_abl_lut_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_lut_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_lut_gaudi2.o
    VERBATIM)
add_custom_target(gemv_mxfp4_abl_lut-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_lut_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_lut_gaudi2.tpcasm)

# 2026-11-12 mx ablation ladder: mac. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_mac_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_MAC=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            -o ./gemv_mxfp4_abl_mac_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_mxfp4_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_mac_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_mxfp4_abl_mac_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_mac_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_mac_gaudi2.o
    VERBATIM)
add_custom_target(gemv_mxfp4_abl_mac-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_mac_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_mxfp4_abl_mac_gaudi2.tpcasm)

# 2026-11-12 FA ablation ladder: kv. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_kv_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DFA_CEPHES=1 -DFA_CHAIN2=1 -DABL_KV=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_ablprobe_gaudi2.c
            -o ./flash_attn_ext_f32_abl_kv_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_kv_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./flash_attn_ext_f32_abl_kv_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_kv_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_kv_gaudi2.o
    VERBATIM)
add_custom_target(flash_attn_ext_f32_abl_kv-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_kv_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_kv_gaudi2.tpcasm)

# 2026-11-12 FA ablation ladder: red. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_red_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DFA_CEPHES=1 -DFA_CHAIN2=1 -DABL_REDUCE=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_ablprobe_gaudi2.c
            -o ./flash_attn_ext_f32_abl_red_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_red_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./flash_attn_ext_f32_abl_red_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_red_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_red_gaudi2.o
    VERBATIM)
add_custom_target(flash_attn_ext_f32_abl_red-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_red_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_red_gaudi2.tpcasm)

# 2026-11-12 FA ablation ladder: soft. WRONG ARITHMETIC, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_soft_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DFA_CEPHES=1 -DFA_CHAIN2=1 -DABL_SOFT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_ablprobe_gaudi2.c
            -o ./flash_attn_ext_f32_abl_soft_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_soft_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./flash_attn_ext_f32_abl_soft_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_soft_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_soft_gaudi2.o
    VERBATIM)
add_custom_target(flash_attn_ext_f32_abl_soft-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_soft_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/flash_attn_ext_f32_abl_soft_gaudi2.tpcasm)

# 2026-11-12: the acc16+c2 chain split (the register-wall crack). short256
# accumulators (2 VRF each), plain x2 MAC with explicit zp subs, exact int16
# merge. Correct arithmetic - the fixture spot-check gates it.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            -o ./gemv_q4_0_acc16c2_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_acc16c2_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_acc16c2-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_gaudi2.tpcasm)

# acc16+c2 at unroll 2: the register-pressure sweep (card-free gates first).
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u2_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DACC16_UQ=2
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            -o ./gemv_q4_0_acc16c2_u2_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u2_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_acc16c2_u2_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u2_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u2_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_acc16c2_u2-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u2_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u2_gaudi2.tpcasm)

# acc16+c2 at unroll 4: the register-pressure sweep (card-free gates first).
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u4_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DACC16_UQ=4
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            -o ./gemv_q4_0_acc16c2_u4_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u4_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_acc16c2_u4_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u4_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u4_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_acc16c2_u4-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u4_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u4_gaudi2.tpcasm)

# acc16+c2 at unroll 8: the register-pressure sweep (card-free gates first).
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u8_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DACC16_UQ=8
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            -o ./gemv_q4_0_acc16c2_u8_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u8_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_acc16c2_u8_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u8_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u8_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_acc16c2_u8-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u8_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2_u8_gaudi2.tpcasm)

# 2026-11-12 h208: the FAIR accumulator-width A/B -- the same int16 body with
# the Q4_0 zero point folded into the MAC (raw nibbles, no explicit subs).
# ACC16_ZP=1; no u16 (the zp shifts the weight range to [0,15]).
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DACC16_UQ=8 -DACC16_ZP=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            -o ./gemv_q4_0_acc16c2zp_u8_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_acc16c2zp_u8_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_acc16c2zp_u8-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_gaudi2.tpcasm)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u4_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DACC16_UQ=4 -DACC16_ZP=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            -o ./gemv_q4_0_acc16c2zp_u4_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u4_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_acc16c2zp_u4_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u4_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u4_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_acc16c2zp_u4-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u4_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u4_gaudi2.tpcasm)

# 2026-11-13 h209: the epilogue in the x2 f32 form (wright's syn_qmm.c uses
# v_f32_mul_x2_b / v_f32_mac_x2_b: one instruction scales 128 lanes by a
# scalar PAIR, one MACs them). EPI_X2=0 is the shipped body (the control,
# 100 cw / 16 j, VPU 81); EPI_X2=1 emits mul.f32 x2 / mac.f32 x2: 98 cw, VPU 78.
# Correct arithmetic -- the fixture spot-check gates it (no NOSCHECK).
foreach(epi_x2 0 1)
    if(epi_x2)
        set(epi_name gemv_q4_0_epix2)
    else()
        set(epi_name gemv_q4_0_epix2_base)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${epi_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DEPI_X2=${epi_x2}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_epix2probe_gaudi2.c
                -o ./${epi_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_epix2probe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${epi_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${epi_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${epi_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${epi_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${epi_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${epi_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${epi_name}_gaudi2.tpcasm)
endforeach()

# 2026-11-13 h221: the 4-bit unpack as ONE convert.u4 (wright's CHUNK_P4).
# Layout-preserving: convert.u4's .v1/.v2 are all-low / all-high nibbles, which
# is exactly this body's two weight planes, so no repack or row map changes.
# U4CVT=0 is the shipped and+shr+and (the control); U4CVT=1 removes 32 VPU ops
# per 32-element block and moves the binding slot from VPU to SPU.
foreach(u4cvt 0 1)
    if(u4cvt)
        set(u4_name gemv_q4_0_u4cvt)
    else()
        set(u4_name gemv_q4_0_u4cvt_base)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${u4_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DU4CVT=${u4cvt}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_u4cvtprobe_gaudi2.c
                -o ./${u4_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_u4cvtprobe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${u4_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${u4_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${u4_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${u4_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${u4_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${u4_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${u4_name}_gaudi2.tpcasm)
endforeach()

# 2026-11-13 h248: the SAME two seams on the q4_K decode body (single
# projection -- the one the spmu q4x fixture launches for
# GAUDI_SPMU_Q4X_BODY=q4_k). Four ELFs so each item is attributable on its
# own: U4CVT=0/EPI_X2=0 is the shipped body (the control that proves the probe
# reproduces it, 208 words / 107 cw / Load 74 / SPU 71 / VPU 89), (1,0) is the
# convert.u4 unpack (202 words / 101 cw / VPU 57), (1,1) adds the wide
# f32 epilogue (204 words / 98 cw / VPU 50), (0,1) isolates Item 2
# (210 words / 104 cw / VPU 82). All four 0 VLM / 0 SLM.
foreach(_h248 "gemv_q4_k_u4cvt_base;0;0" "gemv_q4_k_u4cvt;1;0"
              "gemv_q4_k_u4cvt_epix2;1;1" "gemv_q4_k_epix2;0;1")
    list(GET _h248 0 _h248_name)
    list(GET _h248 1 _h248_u4)
    list(GET _h248 2 _h248_epi)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${_h248_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
                -DU4CVT=${_h248_u4} -DEPI_X2=${_h248_epi}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_k_u4cvtprobe_gaudi2.c
                -o ./${_h248_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_k_u4cvtprobe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${_h248_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${_h248_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${_h248_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${_h248_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${_h248_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${_h248_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${_h248_name}_gaudi2.tpcasm)
endforeach()

# 2026-11-14 h251: the SAME two seams applied to the PRODUCTION gate+up PAIR
# body (gemv_q4_k_lanes_gu). The pair's two projection loops are EACH 111 cw
# (Load 68 / SPU 88 / VPU 89 / bound 89 -- SPU is the co-binder), and both must
# fall for a pass. Four ELFs so each item is attributable: base (0,0) is the
# shipped body verbatim and must reproduce 111/68/88/89 on both loops; u4
# (1,0) is the convert.u4 unpack (104 cw); u4_epi (1,1) adds the wide f32
# epilogue (102 cw, VPU 49); epi (0,1) isolates the epilogue (107 cw).
foreach(_h251 "gemv_q4_k_lanes_gu_u4cvt_base;0;0" "gemv_q4_k_lanes_gu_u4cvt;1;0"
              "gemv_q4_k_lanes_gu_u4cvt_epix2;1;1" "gemv_q4_k_lanes_gu_epix2;0;1")
    list(GET _h251 0 _h251_name)
    list(GET _h251 1 _h251_u4)
    list(GET _h251 2 _h251_epi)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${_h251_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
                -DU4CVT=${_h251_u4} -DEPI_X2=${_h251_epi}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_k_lanes_gu_u4cvtprobe_gaudi2.c
                -o ./${_h251_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_k_lanes_gu_u4cvtprobe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${_h251_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${_h251_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${_h251_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${_h251_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${_h251_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${_h251_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${_h251_name}_gaudi2.tpcasm)
endforeach()

# h1253: the old fused residual body is DEMOTED to a SIMULATOR-ONLY reference.
# Its manifest row is LIST_A 0 and the builder's -elf token is gone, so it is no
# longer a device dispatch target; but four sim tests compare against it
# bitwise, so the ELF is still cross-compiled here and wrapped into the sim glue
# by the list-B x86 objcopy loop. The source-copy + flags mirror the list-A form
# exactly, so the object's .text is unchanged.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_blk128bias_gaudi2.o
    COMMAND ${CMAKE_COMMAND} -E copy
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_blk128bias_gaudi2.c
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_blk128bias_gaudi2.c
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -c ./gemv_q4_0_blk128bias_gaudi2.c
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_blk128bias_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_blk128bias_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_blk128bias_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_blk128bias_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_blk128bias_gaudi2.o
    VERBATIM)

# h1265: the h307 gemv_q4_0_blk128c4 probe (wright addressing, 46 cw) was
# retired with its source; no dispatch name selects it any more.



# 2026-11-15 h323: the Q4_0 PREFILL tile on the blk128 weight plane (acc16 x2,
# no packed activation plane). The acc16 map needs a period-2 activation
# operand, so the body reads x_q through the `_bc` 4-byte view and mints the
# low/high operands with two lane-parity shuffles. Census 47 cw (VPU 42) for
# the same 8192 row-k as the shipped csplit loop's 49 cw (Load 44); 41 VRF,
# 1024 B VLM park vs the shipped tile's 4608 B. Probe by name only
# (GGML_GAUDI_Q4_TOK_KERNEL=gemv_q4_0_lanes_tok_blk128probe); nothing ships.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_blk128probe_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c
            -o ./gemv_q4_0_lanes_tok_blk128probe_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_lanes_tok_blk128probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_blk128probe_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_lanes_tok_blk128probe_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_blk128probe_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_blk128probe_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_lanes_tok_blk128probe-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_blk128probe_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_blk128probe_gaudi2.tpcasm)

# 2026-11-15 h325: the packed conv-state copy with an initialised squeeze
# counter (reset_sqz_cntr(0,0) + counter 0) -- the card arm for the h314
# 48/48-wrong wedge. Byte-identical to copy_packed_f32_gaudi2.c except the
# reset before the store and the counter index (1 -> 0). Probe by name only
# (GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32_sqz0probe); nothing ships.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/copy_packed_f32_sqz0probe_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/copy_packed_f32_sqz0probe_gaudi2.c
            -o ./copy_packed_f32_sqz0probe_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/copy_packed_f32_sqz0probe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/copy_packed_f32_sqz0probe_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./copy_packed_f32_sqz0probe_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/copy_packed_f32_sqz0probe_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/copy_packed_f32_sqz0probe_gaudi2.o
    VERBATIM)
add_custom_target(copy_packed_f32_sqz0probe-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/copy_packed_f32_sqz0probe_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/copy_packed_f32_sqz0probe_gaudi2.tpcasm)

# 2026-11-12 h208 ablation ladder: the same fair body with (a) no
# widen/merge/scale (mac-only, raw short stores) and (b) no MAC (the
# load/nibble skeleton, raw char stores). Wrong arithmetic by design;
# timing-only, the driver sets GAUDI_Q4X_NOSCHECK.
foreach(abl mac skel)
    if("${abl}" STREQUAL "mac")
        set(abl_def 1)
    else()
        set(abl_def 2)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
                -DACC16_UQ=8 -DACC16_ZP=1 -DACC16_ABL=${abl_def}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
                -o ./gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/gemv_q4_0_acc16probe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.o
        VERBATIM)
    add_custom_target(gemv_q4_0_acc16c2zp_u8_abl_${abl}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_acc16c2zp_u8_abl_${abl}_gaudi2.tpcasm)
endforeach()

# 2026-11-11 h160: both load classes collapsed -> the MEASURED f32 skeleton.
# Wrong arithmetic, perf-only.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_gone_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DABL_WTS=1 -DABL_ACT=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            -o ./gemv_f32_abl_gone_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_ablprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_gone_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_f32_abl_gone_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_gone_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_gone_gaudi2.o
    VERBATIM)
add_custom_target(gemv_f32_abl_gone-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_gone_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_abl_gone_gaudi2.tpcasm)

# Prefill token tiling for Q4_0 (h4-notes §25.2). The shipped form is 4x4:
# 4 columns share one weight load/unpack and 4 j steps are written out per group,
# which is where the token x unroll product still fits in registers
# (GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_lanes_tok4, dispatched for n_tok >= 4).
# h519: the non-shipped grid cells (1x16, 2x16, 4x8, 2x4) were never measured
# and are retired; only the shipped 4x4 point (gemv_q4_0_lanes_tok4) remains.
foreach(pair 4_4)
    string(REPLACE "_" ";" pair_list ${pair})
    list(GET pair_list 0 k2_tok)
    list(GET pair_list 1 k2_uj)
    if(pair STREQUAL "4_4")
        set(k2_name gemv_q4_0_lanes_tok4)   # production name
    else()
        set(k2_name gemv_q4_0_tok${k2_tok}_uj${k2_uj})
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k2_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${k2_tok} -DK2_UJ=${k2_uj}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_lanes_tok_gaudi2.c
                -o ./${k2_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_lanes_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k2_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${k2_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${k2_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k2_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${k2_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k2_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${k2_name}_gaudi2.tpcasm)
endforeach()

# MXFP4 token tiling: the Q4_0 tiled kernel's shape (§25.3) with MXFP4's decode.
# 4x4 is the production point; h519 retired the unmeasured 1x16/2x4/4x2 cells.
foreach(pair 4_4)
    string(REPLACE "_" ";" pair_list ${pair})
    list(GET pair_list 0 k2_tok)
    list(GET pair_list 1 k2_uj)
    if(pair STREQUAL "4_4")
        set(mx_name gemv_mxfp4_lanes_tok4)
    else()
        set(mx_name gemv_mxfp4_tok${k2_tok}_uj${k2_uj})
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${mx_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${k2_tok} -DK2_UJ=${k2_uj}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_mxfp4_lanes_tok_gaudi2.c
                -o ./${mx_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_mxfp4_lanes_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${mx_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${mx_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${mx_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${mx_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${mx_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${mx_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${mx_name}_gaudi2.tpcasm)
endforeach()

# Q8_0 token tiling: the Q4_0 tiled kernel's loop nest with Q8_0's x2-MAC
# decode. It is the *split-1* prefill kernel, so dispatch selects it only when
# split-K is off (GGML_GAUDI_SPLITK=0) -- the shipped split-K default, and with
# it the CPU bit-identity gate, is untouched (h4-notes §25.5). 4x4 is the
# production point (two payload loads and two broadcasts per column per step
# mean Q8_0 sits near the register limit at a smaller product than Q4_0).
# h519 retired the never-measured 4x2/4x8/2x4 grid cells.
foreach(pair 4_4)
    string(REPLACE "_" ";" pair_list ${pair})
    list(GET pair_list 0 k2_tok)
    list(GET pair_list 1 k2_uj)
    if(pair STREQUAL "4_4")
        set(q8_name gemv_q8_0_lanes_tok4)   # production name
    else()
        set(q8_name gemv_q8_0_tok${k2_tok}_uj${k2_uj})
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${q8_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${k2_tok} -DK2_UJ=${k2_uj}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_tok_gaudi2.c
                -o ./${q8_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${q8_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${q8_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${q8_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${q8_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${q8_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${q8_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${q8_name}_gaudi2.tpcasm)
endforeach()

# K36: Q4_K prefill token tiling — Q4_0's tiled nest plus the affine post-MAC
# line (two multiplies and a subtract per chunk, and the second fp16 plane).
# 4_4 is the production name; the rest of the grid stays buildable because the
# register budget, not the loop, decides (a TOK=4 body spends 46-60 VLM ops
# against Q4_0's shipped 36). A/B with
# GGML_GAUDI_Q4K_KERNEL=ggml_gemv_q4_k_tok{T}_uj{U}.
foreach(pair 4_4 4_2 2_4 4_8 2_2)
    string(REPLACE "_" ";" pair_list ${pair})
    list(GET pair_list 0 k36_tok)
    list(GET pair_list 1 k36_uj)
    if(pair STREQUAL "4_4")
        set(k36_name gemv_q4_k_lanes_tok4)   # production name
    else()
        set(k36_name gemv_q4_k_tok${k36_tok}_uj${k36_uj})
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k36_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${k36_tok} -DK2_UJ=${k36_uj}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_k_lanes_tok_gaudi2.c
                -o ./${k36_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_k_lanes_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k36_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${k36_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${k36_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k36_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${k36_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k36_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${k36_name}_gaudi2.tpcasm)
endforeach()

# K37: Q5_K prefill token tiling — Q4_0's tiled nest with the affine post-MAC
# line and two weight byte planes per step (one code per element, no unpack).
# It is cheaper per step than Q4_K's tile (2 shared vectors against 3), so the
# 4x4 production point is inherited. h519 retired the unmeasured alternate
# cells (4_2/2_4/4_8).
foreach(pair 4_4)
    string(REPLACE "_" ";" pair_list ${pair})
    list(GET pair_list 0 k37_tok)
    list(GET pair_list 1 k37_uj)
    if(pair STREQUAL "4_4")
        set(k37_name gemv_q5_k_lanes_tok4)   # production name
    else()
        set(k37_name gemv_q5_k_tok${k37_tok}_uj${k37_uj})
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k37_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${k37_tok} -DK2_UJ=${k37_uj}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q5_k_lanes_tok_gaudi2.c
                -o ./${k37_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q5_k_lanes_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k37_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${k37_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${k37_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k37_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${k37_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k37_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${k37_name}_gaudi2.tpcasm)
endforeach()

# K38: IQ4_XS prefill token tiling — the MXFP4 tile with kvalues_iq4nl and the
# signed f32 scale plane. 4x4 is the production point (the same one MXFP4 and
# Q4_0 chose); h519 retired the unmeasured 2x4 cell.
foreach(pair 4_4)
    string(REPLACE "_" ";" pair_list ${pair})
    list(GET pair_list 0 k38_tok)
    list(GET pair_list 1 k38_uj)
    if(pair STREQUAL "4_4")
        set(k38_name gemv_iq4_xs_lanes_tok4)   # production name
    else()
        set(k38_name gemv_iq4_xs_tok${k38_tok}_uj${k38_uj})
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k38_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${k38_tok} -DK2_UJ=${k38_uj}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_iq4_xs_lanes_tok_gaudi2.c
                -o ./${k38_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_iq4_xs_lanes_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k38_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${k38_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${k38_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k38_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${k38_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k38_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${k38_name}_gaudi2.tpcasm)
endforeach()

# K14 upper-bound probe on the unrolled Q4_0 kernel (broadcasts hoisted, so its
# arithmetic is deliberately wrong). GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_xhoist.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_xhoist_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_xhoist_gaudi2.c
            -o ./gemv_q4_0_xhoist_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_xhoist_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_xhoist_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_xhoist_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_xhoist_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_xhoist_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_xhoist-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_xhoist_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_xhoist_gaudi2.tpcasm)

# Q4_0 zero-point diet: the shipped kernel with `v_i8_mac_x2_zp_b` carrying the
# Q4_0 zero point instead of two `add.i8` per packed byte. Same repack and same
# int32 accumulator; GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_zp A/Bs it on the card.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_zp_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_zp_gaudi2.c
            -o ./gemv_q4_0_zp_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_zp_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_zp_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_zp_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_zp_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_zp_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_zp-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_zp_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_zp_gaudi2.tpcasm)

# Q4_0 prefill tile with both 2026-10-30 diets (zero point in the MAC + K21
# index walk). A/B against the shipped tile with
# GGML_GAUDI_Q4_TOK_KERNEL=ggml_gemv_q4_0_lanes_tok_zw4.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=4 -DK2_UJ=4
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_lanes_tok_zw_gaudi2.c
            -o ./gemv_q4_0_lanes_tok_zw4_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_lanes_tok_zw_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_lanes_tok_zw4_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_lanes_tok_zw4-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_gaudi2.tpcasm)

# h138: the same tile with one work item per (row block, column tile), i.e. the
# column tile folded into the launcher's dim0 index space. A/B against the
# shipped tile with
# GGML_GAUDI_Q4_TOK_KERNEL=ggml_gemv_q4_0_lanes_tok_zw4_csplit.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=4 -DK2_UJ=4
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.c
            -o ./gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.o
    VERBATIM)
add_custom_target(gemv_q4_0_lanes_tok_zw4_csplit-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_lanes_tok_zw4_csplit_gaudi2.tpcasm)

# K27 latency probes on the shipped Q4_0 decode kernel: SW_PD (prefetch disable)
# as a hardware-prefetcher diagnostic, and an explicit 4-block-ahead SW_L2
# prefetch. A/B with GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_{pdpd,pf4}.
foreach(v pdpd pf4 lshr)
    if(v STREQUAL "pdpd")
        set(K27_DEFS -DUSE_SW_PD)
    elseif(v STREQUAL "lshr")
        set(K27_DEFS -DLOGICAL_SHR)
    else()
        set(K27_DEFS -DPF_DIST=4)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${v}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 ${K27_DEFS}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_k27probe_gaudi2.c
                -o ./gemv_q4_0_${v}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q4_0_k27probe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${v}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q4_0_${v}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${v}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${v}_gaudi2.o
        VERBATIM)
    add_custom_target(gemv_q4_0_${v}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${v}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/gemv_q4_0_${v}_gaudi2.tpcasm)
endforeach()

# K22 probe: split-K variants (one ELF per slice count), rung-only
foreach(s 2 4 8 16)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_splitk${s}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DSPLITK_S=${s}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_splitk_gaudi2.c
                -o ./gemv_q8_0_splitk${s}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_splitk_gaudi2.c
        VERBATIM)
    add_custom_target(gemv_q8_0_splitk${s}-elf DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_splitk${s}_gaudi2.o)
endforeach()

# K22 production split-K kernel: one ELF named per the loader's rule so
# dispatch ("ggml_gemv_q8_0_lanes_splitk4") resolves to
# gemv_q8_0_lanes_splitk4_gaudi2.o.
# K42 (h43 item 1): the production body is the K2 step-4 form -- n=8 497.96 ->
# 392.22 us, n=512 27 617.66 -> 17 849.93 us (-21 % / -35 %), n=1 untouched.
# The rolled body survives as ..._splitk4_rolled for the same-binary A/B.
foreach(s 4)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk${s}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DSPLITK_S=${s} -DSPLITK_K2=1
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_gaudi2.c
                -o ./gemv_q8_0_lanes_splitk${s}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    # h44 side task: the shipped body had no disassembly, so K42's body and
    # K44's tile had no words/MAC number to compare against. Same rule the
    # other GEMV targets carry; the -elf target depends on it so a
    # BUILD_TARGETS build emits it.
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk${s}_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./gemv_q8_0_lanes_splitk${s}_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk${s}_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk${s}_gaudi2.o
            VERBATIM)
        set(SPLITK_SHIP_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk${s}_gaudi2.tpcasm)
    else()
        set(SPLITK_SHIP_ASM)
    endif()
    add_custom_target(gemv_q8_0_lanes_splitk${s}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk${s}_gaudi2.o ${SPLITK_SHIP_ASM})
endforeach()

# K42 A/B: the pre-K42 rolled body, kept as its own ELF (one function per
# allocation) so the diet can be re-measured on any future build with
# GGML_GAUDI_SPLITK=ggml_gemv_q8_0_lanes_splitk4_rolled.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_rolled_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DSPLITK_S=4 -DSPLITK_K2=0
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_gaudi2.c
            -o ./gemv_q8_0_lanes_splitk4_rolled_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
# h44 side task: the rolled control gets its disassembly too, so K44's
# tok1-vs-shipped-vs-rolled comparison is three `.tpcasm` files from one build.
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_rolled_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q8_0_lanes_splitk4_rolled_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_rolled_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_rolled_gaudi2.o
        VERBATIM)
    set(SPLITK_ROLLED_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_rolled_gaudi2.tpcasm)
else()
    set(SPLITK_ROLLED_ASM)
endif()
add_custom_target(gemv_q8_0_lanes_splitk4_rolled-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_rolled_gaudi2.o ${SPLITK_ROLLED_ASM})

# K44 (h44): the K22/K42 split-K body with a K2_TOK-column tile -- one source,
# one -D per point. tok1 is the control (the shipped K2 body plus the tile
# scaffolding), tok2 is the first shipping candidate. Names follow the loader's
# rule: ggml_gemv_q8_0_lanes_splitk4_tokT -> gemv_q8_0_lanes_splitk4_tokT_gaudi2.o.
#
# tok4 is deliberately NOT a target: measured 2026-11-03 at -O2 it needs
# 40 VRF and spills 2048 B to VLM (16 st_l_v, invisible to the sim); UJ=2
# does not help because the pressure is the 16 accumulator + 16 ia live set.
foreach(t 1 2)
    set(k44_name gemv_q8_0_lanes_splitk4_tok${t})
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${t} -DSPLITK_S=4
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_tok_gaudi2.c
                -o ./${k44_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./${k44_name}_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.o
            VERBATIM)
        # the K44 pre-card gate: a VLM spill is sim-invisible (the K41 class).
        # Both registered points measured 0 spill; regressing the live set must
        # fail the build, not the card.
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.vlm-ok
            COMMAND ${CMAKE_COMMAND}
                    -DASM=${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.tpcasm
                    -DKERNEL=${k44_name}_gaudi2
                    "-DWHY=the K44 tile is VRF-bound; T=4 already spills 2048 B (16 st_l_v, h44) and a VLM spill is invisible to the sim and the mock"
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.vlm-ok
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.tpcasm
                    ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            VERBATIM)
        set(K44_ASM ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.tpcasm
                    ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.vlm-ok)
    else()
        set(K44_ASM)
    endif()
    add_custom_target(${k44_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k44_name}_gaudi2.o ${K44_ASM})
endforeach()

# h82: the tok2 split-K body with the K21 walker on the weight index
# (K2_IDXWALK=1) as its own ELF, so the shipped body stays loadable as the A/B
# control and this one is selectable by name through
# GGML_GAUDI_SPLITK=ggml_gemv_q8_0_lanes_splitk4_tok2_diet.
# Measured pre-card 2026-11-06 (single-file -O2 + objdump): innermost loop
# 48 -> 44 cycle-words, SPU 47 -> 36, Load 43 -> 39, binding bound 47 -> 39,
# VLM 0. The first build used one walker advanced between the x2 pair and was
# numerically wrong (the pair is k, k+1); sim-gemv_q8_splitk caught it, and the
# pair is now two walkers offset by one NP. The dispatch string changes only if
# the card A/B clears its 5 % bar.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=2 -DSPLITK_S=4 -DK2_IDXWALK=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_tok_gaudi2.c
            -o ./gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_tok_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.o
        VERBATIM)
    # the diet must stay spill-free: the shipped tok2 body is 0 VLM and the
    # walker trades index plumbing for a live coordinate register, so any
    # growth here is a real register-pressure regression (sim-invisible).
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.tpcasm
                -DKERNEL=gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2
                "-DWHY=the h82 split-K diet adds one live int5 walker to a body that ships at 0 VLM; a spill is sim-invisible (the K41 class) and would compute garbage on the card"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    set(H82_DIET_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.tpcasm
                     ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.vlm-ok)
else()
    set(H82_DIET_ASM)
endif()
add_custom_target(gemv_q8_0_lanes_splitk4_tok2_diet-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2.o ${H82_DIET_ASM})

# h100: the activation-side K21 walker (h99's variant) as its own ELF. Same
# operands/index space/partial plane and the same recipe as the h82 weight-side
# diet (-DK2_TOK=2 -DSPLITK_S=4 -DK2_IDXWALK=1); only the source file differs,
# so the shipped bodies stay untouched (one function per ELF). Measured pre-card
# 2026-11-07 under this recipe: 44 -> 34 words, Load 39 -> 26, SPU 36 -> 25,
# VPU 8 -> 9 (26 %, one loop-rotation mov), binding Load, VLM 0. Selectable by
# name through GGML_GAUDI_SPLITK=ggml_gemv_q8_0_lanes_splitk4_tok2_adiet.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=2 -DSPLITK_S=4 -DK2_IDXWALK=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_tok_adiet_gaudi2.c
            -o ./gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q8_0_lanes_splitk_tok_adiet_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.o
        VERBATIM)
    # the activation walker must stay spill-free (h99 measured 30 VRF / 0 B).
    # A VLM spill is sim-invisible (the K41 class); the h90 spill gate also
    # reads the compiler's own report against the default 40 / 0 / 0 budget.
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.tpcasm
                -DKERNEL=gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2
                "-DWHY=h100's activation-side K21 walker adds two live int5 per column to a body that ships at 0 VLM; a spill is sim-invisible (the K41 class) and would compute garbage on the card"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    set(H100_ADIET_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.tpcasm
                       ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.vlm-ok)
else()
    set(H100_ADIET_ASM)
endif()
add_custom_target(gemv_q8_0_lanes_splitk4_tok2_adiet-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2.o ${H100_ADIET_ASM})

# K43 item 1 A/B: the pre-K21 q6_K body, same source with Q6K_K21=0, as its own
# ELF (one function per allocation). Dispatch selects it by name through
# GGML_GAUDI_Q6K_KERNEL=ggml_gemv_q6_k_lanes_pre_k21.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_pre_k21_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DQ6K_K21=0
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_gaudi2.c
            -o ./gemv_q6_k_lanes_pre_k21_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
set(q6k_pre_k21_asm "")
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_pre_k21_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q6_k_lanes_pre_k21_gaudi2.o > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_pre_k21_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_pre_k21_gaudi2.o
        VERBATIM)
    set(q6k_pre_k21_asm ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_pre_k21_gaudi2.tpcasm)
endif()
add_custom_target(gemv_q6_k_lanes_pre_k21-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_pre_k21_gaudi2.o
            ${q6k_pre_k21_asm})

# h79: the same decode source with the K21 int5 walkers lifted out of the `h`
# loop to the `b` level (-DQ6K_HOIST=1). A pure reorder: measured 71 -> 58
# hot-loop words, 15 -> 8 empty, slot bound 42 -> 37 (1.69x -> 1.57x), load-use
# min 4 held, 0 VLM. Its own ELF (one function per allocation) keeps the
# shipped gemv_q6_k_lanes loadable as the card A/B control; dispatch selects it
# by name through GGML_GAUDI_Q6K_KERNEL=ggml_gemv_q6_k_lanes_hoist, so
# promotion is a one-line change in gaudi-ops.cpp after the card measures it.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_hoist_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DQ6K_HOIST=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_gaudi2.c
            -o ./gemv_q6_k_lanes_hoist_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
set(q6k_hoist_asm "")
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_hoist_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q6_k_lanes_hoist_gaudi2.o > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_hoist_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_hoist_gaudi2.o
        VERBATIM)
    set(q6k_hoist_asm ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_hoist_gaudi2.tpcasm)
endif()
add_custom_target(gemv_q6_k_lanes_hoist-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_lanes_hoist_gaudi2.o
            ${q6k_hoist_asm})

# K43 item 2: Q6_K prefill token tiling — the Q5_K tile's nest with Q6_K's
# per-16 scale plane and no min term. Measured 2026-11-03 (single-file -O2,
# -mllvm -spill-count): 2 columns x 4 j is 0 spill / 35 VRF; the 4-column
# points spill (tok4_uj4 4352 B / 17 st_l_v, tok4_uj2 2816 B / 11). h519
# retired the 4x8 cell (it spilled 18432 B + 80 B SLM and was never measured).
# h76 (2026-11-06): the 4-column uj2 point is now the PREFILL DEFAULT
# (n_tok >= 4, gaudi-ops.cpp): 1.63x n=8 / 1.51x n=512, exact 532/532, and
# 1B Q4_K_M pp32 +5.27 % e2e; it spills 2816 B / 11 st_l_v, fewer than every
# other shipped 4-column default, so it ships under an owner-approved COUNTED
# check_no_vlm exception (ALLOW_VLM=22 — the gate fails if the spill grows).
# `2_4` stays the n_tok < 4 body and remains a zero-spill gate; 4_4 stays an
# ungated card-by-name alternate. Names follow the loader's rule:
# gemv_q6_k_lanes_tok2 -> gemv_q6_k_lanes_tok2_gaudi2.o.
foreach(pair 2_4 4_4 4_2)
    string(REPLACE "_" ";" pair_list ${pair})
    list(GET pair_list 0 k43_tok)
    list(GET pair_list 1 k43_uj)
    if(pair STREQUAL "2_4")
        set(k43_name gemv_q6_k_lanes_tok2)   # production name
    else()
        set(k43_name gemv_q6_k_tok${k43_tok}_uj${k43_uj})
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${k43_tok} -DK2_UJ=${k43_uj}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_tok_gaudi2.c
                -o ./${k43_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    set(K43_ASM)
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./${k43_name}_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.o
            VERBATIM)
        set(K43_ASM ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.tpcasm)
        if(pair STREQUAL "2_4" OR pair STREQUAL "4_2")
            # The two shipping points' pre-card gate: a VLM spill is
            # sim-invisible (the K41 class). `2_4` (n_tok < 4) must be clean;
            # `4_2` is the h76 prefill default and carries an owner-approved,
            # COUNTED exception — 2816 B / 11 st_l_v measured on the card,
            # fewer than every other shipped 4-column default (q4_K 30, q5_K 18,
            # q4_0 18, mxfp4/iq4_xs 17, q8_0 8). Passing the exact count makes
            # the exception a record, not a pass: any growth fails the build.
            if(pair STREQUAL "2_4")
                set(k43_vlm_allow 0)
                set(k43_vlm_why "the K43 q6_K tile is VRF-bound: 4 columns spill 2816/4352 B (h45); the 2-column production point measured 0 B, and a VLM spill is invisible to the sim and the mock")
            else()
                # 11 st_l_v + 11 ld_l_v = 22 VLM instructions in the dump
                set(k43_vlm_allow 22)
                set(k43_vlm_why "h76 promoted the 4-column q6_K prefill point on card measurements: 1.63x n=8 / 1.51x n=512 exact (532/532), 1B Q4_K_M pp32 +5.27 %; it spills 2816 B / 11 st_l_v + 11 ld_l_v, below every other shipped 4-column default (q4_K 30, q5_K 18, q4_0 18, mxfp4/iq4_xs 17, q8_0 8) — owner-approved 2026-11-06. The allowance is recorded so a larger spill fails the build")
            endif()
            add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.vlm-ok
                COMMAND ${CMAKE_COMMAND}
                        -DASM=${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.tpcasm
                        -DKERNEL=${k43_name}_gaudi2
                        -DALLOW_VLM=${k43_vlm_allow}
                        "-DWHY=${k43_vlm_why}"
                        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
                COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.vlm-ok
                DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.tpcasm
                        ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
                VERBATIM)
            list(APPEND K43_ASM ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.vlm-ok)
        endif()
    endif()
    add_custom_target(${k43_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k43_name}_gaudi2.o ${K43_ASM})
endforeach()

# h85: the K43 4-column prefill body with the K21 weight-index walker on the
# weight plane (-DK2_IDXWALK=1). A pure index diet: same operands, index space
# and arithmetic; single-file measured 29 -> 27 words, binding slot bound
# 26 (SPU) -> 22 (Load), VLM 22 -> 20. Its own ELF (one function per
# allocation) keeps the shipped gemv_q6_k_tok4_uj2 loadable as the card A/B
# control; the loader's name rule gives gemv_q6_k_tok4_uj2_diet_gaudi2.o.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=4 -DK2_UJ=2 -DK2_IDXWALK=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_tok_gaudi2.c
            -o ./gemv_q6_k_tok4_uj2_diet_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_q6_k_lanes_tok_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
set(H85_DIET_ASM "")
if (TPC_OBJDUMP)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./gemv_q6_k_tok4_uj2_diet_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.o
        VERBATIM)
    set(H85_DIET_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.tpcasm)
    # The diet must stay below the shipped 4-column body's counted spill (22):
    # walking the weight index frees the two set_indx/mov chains the shipped body
    # materialised, so the VLM count FALLS to 20. The exact count is the gate —
    # any growth fails the build, because a VLM spill is invisible to the sim
    # and the mock (the K41 class).
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.vlm-ok
        COMMAND ${CMAKE_COMMAND}
                -DASM=${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.tpcasm
                -DKERNEL=gemv_q6_k_tok4_uj2_diet_gaudi2
                -DALLOW_VLM=20
                "-DWHY=h85: the K21 weight-index walker on the K43 4-column body frees the two set_indx/mov chains the shipped body materialised, so its spill FALLS 22 -> 20; the allowance is counted so any growth fails, and a VLM spill is invisible to the sim (the K41 class)"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.vlm-ok
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.tpcasm
                ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
        VERBATIM)
    list(APPEND H85_DIET_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.vlm-ok)
endif()
add_custom_target(gemv_q6_k_tok4_uj2_diet-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_q6_k_tok4_uj2_diet_gaudi2.o ${H85_DIET_ASM})

# h73 item 0: f32 prefill token tiling — one source, two compile-time points.
# The shipped body re-issues the weight plane per column (its wc = {k,row} does
# not depend on c, but the launcher partitions only dim0), so at n=512 the
# weight traffic is ~4x the plane. T=4 is the shipping shape; T=2 the low-
# pressure control. The 4-column point is the register risk, so check_no_vlm
# gates it: f32 has no unpack, so any st_l_v is a real register problem, not a
# known cost. Names follow the loader's rule: gemv_f32_tok4 ->
# gemv_f32_tok4_gaudi2.o.
foreach(t 2 4)
    set(h73_name gemv_f32_tok${t})
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DK2_TOK=${t}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_tok_gaudi2.c
                -o ./${h73_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_f32_tok_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    set(H73_ASM)
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./${h73_name}_gaudi2.o
                    > ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.o
            VERBATIM)
        set(H73_ASM ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.tpcasm)
        if("${t}" STREQUAL "4")
            # the shipping point's pre-card gate (VLM is sim-invisible)
            add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.vlm-ok
                COMMAND ${CMAKE_COMMAND}
                        -DASM=${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.tpcasm
                        -DKERNEL=${h73_name}_gaudi2
                        "-DWHY=the h73 f32 tile keeps 5 f64 vectors (4 accumulators + the shared weight) live across its k loop; f32 has no unpack cost, so any st_l_v is a real register problem and is invisible to the sim"
                        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
                COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.vlm-ok
                DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.tpcasm
                        ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
                VERBATIM)
            list(APPEND H73_ASM ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.vlm-ok)
        endif()
    endif()
    add_custom_target(${h73_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${h73_name}_gaudi2.o ${H73_ASM})
endforeach()

# h83: counted check_no_vlm allowances for the six shipped prefill ELFs that
# carried no gate at all. The count is every VLM instruction in this session's
# own dump (`st_l_v` + `ld_l_v`, the family check_no_vlm.cmake matches) at the
# h83 build rev; a gate with the exact count fails only when the spill GROWS,
# which is the h76 policy. Before this, a future diet/grid edit could grow a
# spill with no build signal -- the same class as the h37 GDN defect (sim
# green, card garbage). The q6_K `4_2` prefill point already carries its own
# ALLOW_VLM=22 call site in the K43 block, so it is not repeated here.
#
# h87: the same counted treatment for every other GEMV dispatch default the
# audit found ungated (gaudi-ops.cpp:3435-3460 plus the split-K reduce and the
# D4 fused pair). Each measured 0 VLM in its build_gaudi dump at the h87 rev,
# so the allowance is 0 and the gate fires on the first spill. gemv_f32 and
# reduce_splitk are not in the builder's BUILD_TARGETS; the glue .so embeds
# their .o/.tpcasm, so their gate targets ride on it (below).
if (TPC_OBJDUMP)
    foreach(entry "gemv_q4_k_lanes_tok4:60" "gemv_q5_k_lanes_tok4:36"
                  "gemv_q8_0_lanes_tok4:16" "gemv_q4_0_lanes_tok_zw4:36"
                  # h138: the column-split body copies the zw4 tile unchanged and
                  # measures the same 36 st_l_v; the grid change adds no pressure.
                  "gemv_q4_0_lanes_tok_zw4_csplit:36"
                  # h93: the K24 production-named 4-column Q4_0 tile. It is reached
                  # by GGML_GAUDI_Q4_TOK_KERNEL (the shipped prefill default is the
                  # zero-point diet tok_zw4 above), so it is an alternate -- but it
                  # is the production name of the K24 tile and the only 4-column
                  # Q4_0 body without an instruction-count gate. 4096 B / 32 st_l_v.
                  "gemv_q4_0_lanes_tok4:32"
                  "gemv_mxfp4_lanes_tok4:34" "gemv_iq4_xs_lanes_tok4:34"
                  "gemv_q5_k_lanes:0" "gemv_q4_k_lanes:0" "gemv_q4_k_lanes_gu:0" "gemv_q5_k_lanes_gu:0" "gemv_iq4_xs_lanes:0"
                  "gemv_q6_k_lanes:0" "gemv_q6_k_lanes_c:0" "gemv_mxfp4_lanes:0" "gemv_q4_0_zp:0"
                  "gemv_q8_0_lanes:0" "gemv_q8_0_lanes_const:0" "gemv_q8_0_lanes_c:0" "gemv_q8_0_lanes_splitk4:0"
                  "gemv_q4_0_lanes_gu:0" "gemv_q8_0_lanes_gu:0"
                  "gemv_f32:0" "gemv_bf16a:0" "gemv_f16a:0"
                  "gemm_f16_wide_tok:0"
                  "cast_f32_to_bf16:0" "cast_f32_to_f16:0" "reduce_splitk:0"
                  # h350: the SQZ packed conv copy became the shipped default
                  # at h347 (GGML_GAUDI_CPY_PACKED). The h341/h344 exact form
                  # measures 0 VLM; the allowance is 0 and the gate fires on
                  # the first spill.
                  "copy_packed_f32_sqz0probe:0"
                  # h354: the seventeen shipped defaults h353's audit found with
                  # no VLM gate at all. Each measured 0 st_l_v + 0 ld_l_v in its
                  # build_rev 2f770f19b .tpcasm (read from the artifact, not
                  # estimated); allowance 0 fires on the first spill.
                  "add_f32:0" "add_bcast_f32:0" "mul_f32:0" "swiglu_f32:0"
                  "rms_norm_f32:0" "scale_f32:0" "rope_f32:0" "get_rows_f32:0"
                  "copy_f32:0" "set_rows_f16:0" "set_rows_f32:0"
                  "quantize_q8_1:0" "quantize_q8_1s:0" "quantize_q8_1_pack:0"
                  "gemv_f16:0" "gemv_bf16:0"
                  # h489: the h481 bias-epilogue GEMV body (opt-in by name)
                  # measured 0 B VLM; gate the shipped dispatch at the
                  # instruction level, not only by the spill row.
                  "gemv_q4_0_bias:0"
                  # h971: the softplus x scale epilogue variant. Allowance 0
                  # fires on the first spill; the epilogue adds exp+log to a
                  # body already at 39/40 VRF, so this gate is the point.
                  "gemv_q4_0_bias_sp:8"
                  # h992: the log1p-accurate softplus body measured 0 B VLM
                  # (29 VRF, unrolled-1 epilogue); allowance 0 fires on any spill.
                  "gemv_q4_0_bias_splp:0"
                  # h388/campaign E: the measured allowances, read from the
                  # build_rev 27c28b6d7 dump (2026-11-17 00:54) as
                  # st_l_v + ld_l_v: r8 = 16 + 9 = 25, r16 = 2 + 2 = 4, the
                  # rest 0. gemv_f32_tok4 is deliberately NOT here: it already
                  # carries its own allowance-0 gate in the h73 block above, so
                  # a second key would redeclare the same .vlm-ok output.
                  # h401: the registered 4-row fused GDN body (h392 form), a
                  # card-only probe ELF selected by GGML_GAUDI_GDN_KERNEL. The
                  # pre-card gate recorded 0 VLM / 33 VRF; allowance 0 fires on
                  # the first spill (a VLM spill is sim-invisible).
                  "gated_delta_net_f32_fused:0"
                  "gated_delta_net_f32:0" "gemv_f32_tok2:0"
                  "gemv_f32_r2:0" "gemv_f32_r4:0" "gemv_f32_r8:25" "gemv_f32_r16:4"
                  # h889/L8: the fused rms_norm×weight body is the shipped
                  # rms_norm body plus one per-channel multiply; it compiles to
                  # 16 VRF / 0 VLM / 0 spill SLM. Allowance 0 fires on a spill.
                  "rms_norm_scale_f32:0"
                  # h1180: the SSM_CONV body measured 0 B VLM in its first
                  # build; allowance 0 fires on the first spill.
                  "ssm_conv_f32:0"
                  "rms_norm_f32_strided:0")
        string(REPLACE ":" ";" vlm_pair "${entry}")
        list(GET vlm_pair 0 vlm_kernel)
        list(GET vlm_pair 1 vlm_allow)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${vlm_kernel}_gaudi2.vlm-ok
            COMMAND ${CMAKE_COMMAND}
                    -DASM=${CMAKE_CURRENT_BINARY_DIR}/${vlm_kernel}_gaudi2.tpcasm
                    -DKERNEL=${vlm_kernel}_gaudi2
                    -DALLOW_VLM=${vlm_allow}
                    "-DWHY=h83/h87: a shipped dispatch default with a measured, counted VLM allowance; the gate fails only if it grows, because a VLM spill is invisible to the sim and the mock (the K41 class)"
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            COMMAND ${CMAKE_COMMAND} -E touch ${CMAKE_CURRENT_BINARY_DIR}/${vlm_kernel}_gaudi2.vlm-ok
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${vlm_kernel}_gaudi2.tpcasm
                    ${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            VERBATIM)
        # add_dependencies takes a TARGET, not a custom-command output, so the
        # gate file gets a wrapper target. The ELF target's dependency is wired
        # in the post-definition pass at the end of this file, after every ELF
        # target exists. h359: the h354 `if (TARGET ${vlm_kernel}-elf)` form
        # here silently skipped any key whose ELF was declared later in this
        # file (quantize_q8_1_pack) -- and would silently skip a key with no
        # ELF target at all, leaving a created-but-unattached gate.
        add_custom_target(${vlm_kernel}_vlm_check DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${vlm_kernel}_gaudi2.vlm-ok)
        list(APPEND H359_VLM_KEYS ${vlm_kernel})
    endforeach()
endif()

# h87: the gate must be able to BITE. check_no_vlm.cmake is run twice on the
# same synthetic dump that carries exactly two VLM instructions (one st_l_v and
# one ld_l_v): the positive arm at the measured count (ALLOW_VLM=2) must pass,
# the count-1 arm (ALLOW_VLM=1) must fail. No card, no kernel build, one cmake
# invocation. Run with: ctest -R vlm_gate_selftest
# (or: cmake -DCHECK=<check_no_vlm.cmake> -DWORK=<dir> -P vlm_gate_selftest.cmake)
#
# The ggml subtree is added (root CMakeLists.txt:225) before the top-level
# include(CTest) (:246), so a top-level `ctest` does not descend here. Enable
# testing for this directory so the entry exists:
#   ctest --test-dir <build>/ggml/src/ggml-gaudi/kernels -R vlm_gate_selftest
enable_testing()
add_test(NAME vlm_gate_selftest
    COMMAND ${CMAKE_COMMAND}
            -DCHECK=${CMAKE_CURRENT_SOURCE_DIR}/check_no_vlm.cmake
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/vlm_gate_selftest.cmake)

# sim-harness kernels additionally wrap into an x86 object for the glue .so.
# The Q8_0 tiled kernel is in here so the simulator can check its column tail
# (nc not a multiple of 4) -- the card is not the first place it runs.
foreach(k add_f32 add_f32_tail mul_f32 scale_f32 rms_norm_f32 rms_norm_f32_strided rms_norm_scale_f32 swiglu_f32 rope_f32 set_rows_f16 set_rows_f32 shuf_probe x2_probe bc_probe unpack_probe bf16_probe s4_probe ld_probe k35_probe get_rows_f32 copy_f32 copy_packed_f32 concat_f32 shuffle_transpose_f32 gated_delta_net_f32 gated_delta_net_f32_uj8 gemv_q8_0_lanes_splitk reduce_splitk flash_attn_ext_f32 flash_attn_ext_f32_cephes flash_attn_ext_f32_chains2 gemv_f32 gemv_bf16 gemv_f16 quantize_q8_1 quantize_q8_1s gemv_q4_0_lanes gemv_q4_0_bias gemv_q4_0_blk128bias gemv_q4_0_blk128bias_xr gemv_q4_0_blk128shuf_xp gemv_q4_0_blk128shuf_xr gemv_q8_0_lanes gemv_q8_0_lanes_const gemv_q8_0_lanes_c gemv_q8_0_lanes_bc gemv_q8_0_lanes_tok4_bc gemv_q8_0_lanes_tok4 gemv_mxfp4_lanes gemv_q6_k_lanes gemv_q6_k_lanes_c gemv_q6_k_lanes_tok2 gemv_q4_k_lanes gemv_q4_k_lanes_gu gemv_q5_k_lanes_gu gemv_q4_k_lanes_tok4 gemv_q5_k_lanes gemv_q5_k_lanes_tok4 gemv_iq4_xs_lanes gemv_iq4_xs_lanes_tok4 gdn_block_f32 gemv_q8_0_lanes_splitk4_tok1 gemv_q8_0_lanes_splitk4_tok2 gemv_q8_0_lanes_splitk4_tok2_diet gemv_q8_0_lanes_splitk4_tok2_adiet gemv_f32_tok2 gemv_f32_tok4 gemv_q6_k_lanes_hoist gemv_q6_k_tok4_uj2 gemv_q6_k_tok4_uj2_diet gemm_f16_wide_tok cast_f32_to_bf16 cast_f32_to_f16 cast_f16_to_f32 add_bcast_f32 copy_packed_f32_sqz0probe gemv_mxfp4_lanes_tok4 gemv_q4_0_lanes_gu gemv_q4_0_lanes_tok4 gemv_q4_0_lanes_tok_zw4 gemv_q8_0_lanes_gu quantize_q8_1_pack quantize_q8_1_pack_xp gemv_bf16a gemv_f16a gemv_q4_0_bias_splp ssm_conv_f32 gemv_q4_0_zp gated_delta_net_f32_rb16 gated_delta_net_f32_fused gemv_q8_0_lanes_gu_hoist gemv_q4_0_lanes_guw)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2_x86.o
        COMMAND objcopy -I binary -O elf64-x86-64 -B i386:x86-64
                --add-section .note.GNU-stack=/dev/null
                --set-section-flags .note.GNU-stack=noload,readonly
                ./${k}_gaudi2.o ./${k}_gaudi2_x86.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.o
        VERBATIM)
    list(APPEND GLUE_OBJECTS ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2_x86.o)
    if (TPC_OBJDUMP)
        list(APPEND GLUE_ASM ${CMAKE_CURRENT_BINARY_DIR}/${k}_gaudi2.tpcasm)
    endif()
endforeach()

# H4 Phase 2 (K1): block GEMV — one source compiled once per R (compile-time
# R fully unrolls the accumulator chains). Output names gemv_f32_r${r}_gaudi2.o
# so dispatch ("ggml_gemv_f32_r4") resolves through the loader's naming rule.
foreach(r 2 4 8 16)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -DGEMV_BLOCK_R=${r}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/gemv_block_f32_gaudi2.c -o ./gemv_f32_r${r}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gemv_block_f32_gaudi2.c
        VERBATIM)
    if (TPC_OBJDUMP)
        add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.tpcasm
            COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                    --mcpu=gaudi2 ./gemv_f32_r${r}_gaudi2.o > ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.tpcasm
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
            DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.o
            VERBATIM)
        set(BLOCK_R_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.tpcasm)
    else()
        set(BLOCK_R_ASM)
    endif()
    add_custom_target(gemv_f32_r${r}-elf DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.o ${BLOCK_R_ASM})

    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2_x86.o
        COMMAND objcopy -I binary -O elf64-x86-64 -B i386:x86-64
                --add-section .note.GNU-stack=/dev/null
                --set-section-flags .note.GNU-stack=noload,readonly
                ./gemv_f32_r${r}_gaudi2.o ./gemv_f32_r${r}_gaudi2_x86.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.o
        VERBATIM)
    list(APPEND GLUE_OBJECTS ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2_x86.o)
    if (TPC_OBJDUMP)
        list(APPEND GLUE_ASM ${CMAKE_CURRENT_BINARY_DIR}/gemv_f32_r${r}_gaudi2.tpcasm)
    endif()
endforeach()

# sim-harness glue .so — embeds the three ELFs (never loaded at runtime)
add_library(ggml_gaudi_kernels_glue SHARED
    glue/entry_points.cpp
    glue/entry_points.hpp
    glue/kernel_blobs.h
    ${GLUE_OBJECTS}
    ${GLUE_ASM})
set_target_properties(ggml_gaudi_kernels_glue PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(ggml_gaudi_kernels_glue PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/glue ${HABANATOOLS_INCLUDE})

# h87: gemv_f32 (the f32 GEMV dispatch default) and reduce_splitk (launched
# after every split-K GEMV) are the two gated defaults whose -elf targets are
# not in the builder's BUILD_TARGETS. The glue .so embeds their .o and .tpcasm,
# so hanging the gates here makes them run in a BUILD_TARGETS build instead of
# adding two more targets to the builder.
if (TPC_OBJDUMP)
    add_dependencies(ggml_gaudi_kernels_glue gemv_f32_vlm_check reduce_splitk_vlm_check gated_delta_net_f32_uj8-no-vlm rms_norm_scale_f32_vlm_check)
endif()

# sim gtests — same binaries run on silicon later via TPC_RUNNER=1
foreach(t add_f32 mul_f32 scale_f32 rms_norm_f32 swiglu_f32 rope_f32 set_rows_f16 set_rows_f32 shuf_probe x2_probe bc_probe unpack_probe bf16_probe s4_probe ld_probe k35_probe get_rows_f32 copy_f32 copy_packed_f32 concat_f32 shuffle_transpose_f32 gated_delta_net_f32 gated_delta_net_f32_uj8 flash_attn_ext_f32 gemv_f32 gemv_bf16 gemv_f16 gemv_block_f32 quantize_q8_1 quantize_q8_1s gemv_q4_0 gemv_q4_0_bias gemv_q8_0 gemv_q8_0_lanes_const gemv_q8_0_lanes_c gemv_q8_0_lanes_bc gemv_q8_0_lanes_tok4_bc gemv_mxfp4 gemv_q6_k gemv_q6_k_lanes_c gemv_q4_k gemv_q5_k gemv_iq4_xs gemv_q8_splitk unary_f32 gemm_f16_wide_tok gemv_q4_0_blk128bias gemv_q4_0_blk128bias_xr gemv_q4_0_blk128shuf_xp gemv_q4_0_blk128shuf_xr gdn_block_f32 h1213_glue_registration rms_norm_scale_f32 copy_packed_f32_sqz0probe gemv_q4_0_zp quantize_q8_1_pack_xp gemv_bf16a gemv_f16a gemv_q4_0_bias_splp ssm_conv_f32 gemv_q8_0_lanes_gu_hoist gated_delta_net_f32_rb16 gated_delta_net_f32_fused gemv_q4_0_lanes_guw dequant_q4_0_f16)
    add_executable(sim-${t} tests/${t}_test.cpp tests/sim_test.hpp)
    target_include_directories(sim-${t} PRIVATE ${HABANATOOLS_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/glue)
    target_link_libraries(sim-${t} PRIVATE ggml_gaudi_kernels_glue
        ${TPCSIM_LIB} ${TPCTESTS_CORE_LIB} GTest::gtest_main pthread)
    if(t STREQUAL "dequant_q4_0_f16")
        # h1363 sim twin: the test reads the built kernel ELF directly and
        # calls ggml's CPU dequantize_row_q4_0 as its reference.
        target_include_directories(sim-${t} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../.. ${CMAKE_CURRENT_SOURCE_DIR}/../../../include)
        target_link_libraries(sim-${t} PRIVATE ggml-base)
        target_compile_definitions(sim-${t} PRIVATE
            DEQUANT_Q4_0_F16_ELF="${CMAKE_CURRENT_BINARY_DIR}/dequant_q4_0_f16_gaudi2.o")
        add_dependencies(sim-${t} dequant_q4_0_f16-elf)
    endif()
    # h1143: register each sim binary as a ctest case so `ctest -R 'sim-'`
    # (run in this dir, where enable_testing() above makes it discoverable)
    # actually RUNS it. The gtest binaries were built but never registered.
    add_test(NAME sim-${t} COMMAND sim-${t})
endforeach()

# ELF-extract test against the built ELFs (H3 loader's artifact path): the
# MIT-clean gaudi-tpc-elf decoder vs the libTpcElfReader oracle on same bytes
if (TPC_ELF_READER_LIB)
    add_executable(test-tpc-elf-extract tests/elf_extract_test.cpp ../gaudi-tpc-elf.cpp)
    target_include_directories(test-tpc-elf-extract PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../vendor ${HABANATOOLS_INCLUDE})
    target_compile_definitions(test-tpc-elf-extract PRIVATE
        GAUDI_KERNEL_ELF_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    # NB: GTest::gtest_main must precede libTpcElfReader — the reader .so
    # exports its own main() (an ELF-dump tool) and would otherwise win the
    # symbol resolution
    target_link_libraries(test-tpc-elf-extract PRIVATE GTest::gtest_main ${TPC_ELF_READER_LIB})
    add_dependencies(test-tpc-elf-extract add_f32-elf gemv_f32-elf gemv_bf16-elf)

    # H3 A6: the real launcher against the CI stub — factory dispatch,
    # kernel upload-once, journaled launch sequence (needs the real kernel
    # ELFs, so it lives under the kernels gate). Links the whole launch
    # stack: session + shim + cb + loader + the factory in the mock impl.
    add_executable(test-gaudi-launch-hlthunk ../tests/test-gaudi-launch-hlthunk.cpp
        ../gaudi-launch-hlthunk.cpp ../gaudi-kernel-loader.cpp ../gaudi-hlthunk-session.cpp
        ../gaudi-sched-arc.cpp ../gaudi-completion.cpp ../gaudi-scal-sync.cpp ../gaudi-scal-init.cpp
        ../gaudi-cb.cpp ../gaudi-hlthunk-shim.cpp ../gaudi-launch-mock.cpp)
    target_include_directories(test-gaudi-launch-hlthunk PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../..)
    target_compile_definitions(test-gaudi-launch-hlthunk PRIVATE
        GAUDI_KERNEL_ELF_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(test-gaudi-launch-hlthunk PRIVATE GTest::gtest_main ggml ${CMAKE_DL_LIBS})
    add_dependencies(test-gaudi-launch-hlthunk add_f32-elf ggml-gaudi-stub)

    # H3 A7: the card bring-up ladder as one executable (rungs = subcommands,
    # greppable [RUNG n PASS/FAIL] lines). CI runs `full` against the stub
    # (structure-only); the card host runs the same binary via run_device.sh.
    add_executable(gaudi-bringup ../tests/gaudi-bringup.cpp
        ../gaudi-launch-hlthunk.cpp ../gaudi-kernel-loader.cpp ../gaudi-hlthunk-session.cpp
        ../gaudi-sched-arc.cpp ../gaudi-completion.cpp ../gaudi-scal-stream.cpp ../gaudi-scal-init.cpp
        ../gaudi-scal-sync.cpp ../gaudi-ecb-list.cpp ../gaudi-host-map.cpp
        ../gaudi-cb.cpp ../gaudi-hlthunk-shim.cpp ../gaudi-launch-mock.cpp)
    target_include_directories(gaudi-bringup PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CURRENT_SOURCE_DIR}/../..)
    # the tpc_launch rung defaults GAUDI_TPC_TEXT to the add_f32 ELF built above
    target_compile_definitions(gaudi-bringup PRIVATE
        GAUDI_KERNEL_ELF_DIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(gaudi-bringup PRIVATE ggml ${CMAKE_DL_LIBS})
    add_dependencies(gaudi-bringup add_f32-elf ggml-gaudi-stub)
endif()

# h90 (T13): the spill gate. POST_BUILD on the glue library, because that target
# depends on every kernel object the default configuration ships, and because a
# plain `add_custom_target(... ALL)` is skipped by an explicit
# `cmake --build --target llama-cli ...` (which is how this tree is built).
# Objects the default build does not compile (env-only grid alternates) have no
# report and are not checked.
if (GGML_GAUDI_SPILL_GATE)
    add_custom_command(TARGET ggml_gaudi_kernels_glue POST_BUILD
        COMMAND ${CMAKE_COMMAND}
                -DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
                -DBUDGETS=${CMAKE_CURRENT_SOURCE_DIR}/spill_budgets.cmake
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_spill_counts.cmake
        COMMENT "h90: gating tpc-clang -spill-count against kernels/spill_budgets.cmake"
        VERBATIM)

    # the gate must bite: every recorded row is re-run at budget-1 and must fail
    add_custom_target(ggml_gaudi_spill_selftest
        COMMAND ${CMAKE_COMMAND}
                -DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
                -DBUDGETS=${CMAKE_CURRENT_SOURCE_DIR}/spill_budgets.cmake
                -DSELFTEST=1
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_spill_counts.cmake
        COMMENT "h90: selftest -- the spill gate must reject every recorded row at budget-1"
        VERBATIM)
    add_dependencies(ggml_gaudi_spill_selftest ggml_gaudi_kernels_glue)

    # h93: a gate that is added but unreachable is not a gate. The VLM gate's
    # selftest is already a ctest (vlm_gate_selftest above); the spill selftest
    # was a bare target that CI never runs. Register it here so
    #   ctest --test-dir <build>/ggml/src/ggml-gaudi/kernels -R spill_gate_selftest
    # runs it (top-level `ctest` does not descend into this subdirectory -- the
    # ggml subtree is added before the root include(CTest)).
    add_test(NAME spill_gate_selftest
        COMMAND ${CMAKE_COMMAND}
                -DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
                -DBUDGETS=${CMAKE_CURRENT_SOURCE_DIR}/spill_budgets.cmake
                -DSELFTEST=1
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_spill_counts.cmake)

    # h1243: the gate ITSELF as a ctest, beside its selftest. Until h1243 the
    # real check existed only as the POST_BUILD above, and the builder's h354
    # ctest block named only spill_gate_selftest -- "h354 ctest 6/6" quoted
    # the budget-1 self-test, never the gate. build_in_container.sh runs under
    # `set -e`, so a red POST_BUILD ends it at `cmake --build` before that
    # block: the two arms bite in different places. This one runs the
    # UNMODIFIED budgets over every *.spill.txt in the build dir after the
    # whole build (a report ninja wrote after the glue link is seen here and
    # nowhere else), and it is the row a ctest log can name. Fail-closed: a
    # build dir with no reports is a FATAL, never a pass.
    #   ctest --test-dir <build>/ggml/src/ggml-gaudi/kernels -R spill_gate
    add_test(NAME spill_gate
        COMMAND ${CMAKE_COMMAND}
                -DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
                -DBUDGETS=${CMAKE_CURRENT_SOURCE_DIR}/spill_budgets.cmake
                -P ${CMAKE_CURRENT_SOURCE_DIR}/check_spill_counts.cmake)
endif()

# h227: the registration-set drift check. One manifest (elf_manifest.cmake) is
# the source of truth for TPC ELF registration; elf_manifest_check.py compares
# it to the 11 places and exits non-zero naming every missing/extra entry.
#   ctest --test-dir <build>/ggml/src/ggml-gaudi/kernels -R elf_manifest_drift
# Places 8 and the compose half of 9 live in the builder repo, which is not
# mounted into the compile container; set GAUDI_BUILDER_DIR to check them too
# (a dev-box run with --builder covers all 11).
find_package(Python3 COMPONENTS Interpreter QUIET)
if (Python3_Interpreter_FOUND)
    set(GAUDI_BUILDER_DIR "" CACHE PATH
        "llama-cpp-qnn-builder root for the elf_manifest drift check (places 8-9)")
    set(_elf_manifest_args)
    if (GAUDI_BUILDER_DIR)
        list(APPEND _elf_manifest_args --builder "${GAUDI_BUILDER_DIR}")
    endif()
    add_test(NAME elf_manifest_drift
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/elf_manifest_check.py
                --kernels ${CMAKE_CURRENT_SOURCE_DIR}
                --backend ${CMAKE_CURRENT_SOURCE_DIR}/..
                ${_elf_manifest_args})
    set_tests_properties(elf_manifest_drift PROPERTIES TIMEOUT 120)
    # h272/D17: file-lifetime fd-keyed containers are illegal (the hlthunk fd is
    # process-lifetime; such a container outlives a context and hands a re-created
    # context a dead device VA). h276 wires the h272 checker into the same gate
    # block so every ctest run re-checks the rule:
    #   ctest --test-dir <build>/ggml/src/ggml-gaudi/kernels -R fd_globals_gate
    add_test(NAME fd_globals_gate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_fd_globals.py
                --root ${CMAKE_CURRENT_SOURCE_DIR}/..)
    set_tests_properties(fd_globals_gate PROPERTIES TIMEOUT 120)

    # h294: the raw-dispatch seam's byte gates. check_ecb_bytes.py re-derives
    # the two 44-byte ring programs from the field table (TPC group 1 / target
    # 25, MME group 0 / target 5), cross-checks them against the byte vectors
    # h292 pinned in tests/test-gaudi-ecb-list.cpp, and -- when gaudi-bringup is
    # built -- runs the raw_dispatch mock rung and gates the five carrier
    # fields, the CB md5, and the seam-off/seam-on TPC control identity. Every
    # comparison is proven to reject a planted one-byte / one-field regression
    # before the gate may pass (h87: a gate that cannot reject is not a gate).
    #   ctest --test-dir <build>/ggml/src/ggml-gaudi/kernels -R ecb_bytes_gate
    set(_ecb_gate_args --tree ${CMAKE_CURRENT_SOURCE_DIR}/..)
    if (TARGET gaudi-bringup)
        list(APPEND _ecb_gate_args --bringup $<TARGET_FILE:gaudi-bringup> --require-mock)
    endif()
    add_test(NAME ecb_bytes_gate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_ecb_bytes.py
                ${_ecb_gate_args})
    set_tests_properties(ecb_bytes_gate PROPERTIES TIMEOUT 180)
else()
    message(STATUS "h227: Python3 not found -- elf_manifest_drift not registered")
endif()

# h280/T5: the emitted cycle-word budget gate. One row per shipped body in
# kernels/word_budgets.cmake; check_word_counts.cmake re-derives each count from
# the object's built .tpcasm and fails a schedule regression. Pure CMake (unlike
# the Python block above), so it registers on every build:
#   ctest --test-dir <build>/ggml/src/ggml-gaudi/kernels -R "fd_globals_gate|word_count_gate"
add_test(NAME word_count_gate
    COMMAND ${CMAKE_COMMAND}
            -DBUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}
            -DBUDGETS=${CMAKE_CURRENT_SOURCE_DIR}/word_budgets.cmake
            -P ${CMAKE_CURRENT_SOURCE_DIR}/check_word_counts.cmake)
set_tests_properties(word_count_gate PROPERTIES TIMEOUT 120)

# 2026-11-14 h248 ablation: the per-row mask pick in the FA body. The shipped
# body turns mask[r] into a vector with sel_eq + a full 64-lane reduce, PER KEY
# ROW -- a second serial reduction beside the dot's. MASK_SCALAR=0 is the
# shipped body (the control, must reproduce 1504 words / 6 loops);
# MASK_SCALAR=1 reads the same element with one broadcast scalar load.
foreach(mask_scalar 0 1)
    if(mask_scalar)
        set(ms_name flash_attn_ext_f32_maskscalar)
    else()
        set(ms_name flash_attn_ext_f32_maskscalar_base)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${ms_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DMASK_SCALAR=${mask_scalar}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_maskscalar_gaudi2.c
                -o ./${ms_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_maskscalar_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${ms_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${ms_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${ms_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${ms_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${ms_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${ms_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${ms_name}_gaudi2.tpcasm)
endforeach()

# 2026-11-14 h249: the FA head_dim 256 dot chain as the x2 form. The shipped
# chain is v_f32_mul_b + three dependent v_f32_mac_b, then one reduce_add; the
# candidate pairs the four q chunks and the two K chunks into 128-lane
# registers and folds each half with one x2 op (v_f32_mul_x2_b /
# v_f32_mac_x2_b) plus one 64-lane v_f32_add_b join before the reduce.
# X2DOT=0 is token-identical to flash_attn_ext_f32_gaudi2.c (the control, must
# reproduce 1504 words / 6 loops); X2DOT=1 is the candidate (1502 words, dot
# chain 4 -> 2, 0 VLM / 0 SLM in the card-free /tmp census). Probe-only ELFs:
# the loader resolves their names by filename, nothing dispatches them.
foreach(x2dot 0 1)
    if(x2dot)
        set(x2d_name flash_attn_ext_f32_x2dot)
    else()
        set(x2d_name flash_attn_ext_f32_x2dot_base)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${x2d_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DX2DOT=${x2dot}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_x2dotprobe_gaudi2.c
                -o ./${x2d_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/flash_attn_ext_f32_x2dotprobe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${x2d_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${x2d_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${x2d_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${x2d_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${x2d_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${x2d_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${x2d_name}_gaudi2.tpcasm)
endforeach()

# h269: the device producer for the blk128 GEMV's packed activation plane.
# One work item per 32-k block: 32 natural int8 codes -> 4 x 256 B vectors
# (byte l of vector j = code[8j + (l&7)]). The host loop this replaces read
# the codes back and re-uploaded 32*K bytes after a synchronize() per dispatch;
# here the launcher's address-range dependencies order it behind the quantizer
# (x_q is its input) and the blk128 GEMV behind it (the plane is its output).
# Registered like the card-only probe ELFs (not in list A / the glue blob):
# nothing else dispatches it, and the dispatch path is opt-in by
# GGML_GAUDI_Q4_KERNEL=ggml_gemv_q4_0_blk128shuf.
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/i8_pack_blk128_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
            -c ${CMAKE_CURRENT_SOURCE_DIR}/i8_pack_blk128_gaudi2.c
            -o ./i8_pack_blk128_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/i8_pack_blk128_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/i8_pack_blk128_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./i8_pack_blk128_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/i8_pack_blk128_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/i8_pack_blk128_gaudi2.o
    VERBATIM)
add_custom_target(i8_pack_blk128-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/i8_pack_blk128_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/i8_pack_blk128_gaudi2.tpcasm)

# h270: the Q4_0 blk128 GEMV's carrier was two launches; PACK=1 folds the
# packed activation plane into the quantizer, making it one. PACK=0 is the
# shipped quantize_q8_1 body (must reproduce 762 words / 2 loops) and the A/B
# control; PACK=1 appends, per 32-k block, four 256-B plane vectors to x_pack.
# PACK=1 is dispatched by gaudi-ops only when the blk128 seam names
# ggml_gemv_q4_0_blk128shuf; PACK=0 is probe-only.
foreach(pack 0 1)
    if(pack)
        set(pack_name quantize_q8_1_pack)
    else()
        set(pack_name quantize_q8_1_pack_base)
    endif()
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${pack_name}_gaudi2.o
        COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR} -DPACK=${pack}
                -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/quantize_q8_1_packprobe_gaudi2.c
                -o ./${pack_name}_gaudi2.o
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/quantize_q8_1_packprobe_gaudi2.c
                ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
        VERBATIM)
    add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${pack_name}_gaudi2.tpcasm
        COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
                --mcpu=gaudi2 ./${pack_name}_gaudi2.o
                > ${CMAKE_CURRENT_BINARY_DIR}/${pack_name}_gaudi2.tpcasm
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${pack_name}_gaudi2.o
        VERBATIM)
    add_custom_target(${pack_name}-elf
        DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/${pack_name}_gaudi2.o
                ${CMAKE_CURRENT_BINARY_DIR}/${pack_name}_gaudi2.tpcasm)
endforeach()

# h1234: the XD_IN_PLANE producer (the PACK=1 plane plus x_d's exact f32 bits
# in the dead bytes 8..11 of every 64-byte group of every block vector).
# Card-only, loaded by name as ggml_quantize_q8_1_pack_xp when
# GGML_GAUDI_Q4_XD_IN_PLANE (default ON; the literal 0 opts out; decode
# n_tok == 1 only -- see gaudi-ops.cpp).
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/quantize_q8_1_pack_xp_gaudi2.o
    COMMAND ${TPC_CLANG_SPILL} -Wall -march=gaudi2 -O2 -I${CMAKE_CURRENT_SOURCE_DIR}
            -DPACK=1 -DXD_IN_PLANE=1
            -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/quantize_q8_1_packprobe_gaudi2.c
            -o ./quantize_q8_1_pack_xp_gaudi2.o
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/quantize_q8_1_packprobe_gaudi2.c
            ${CMAKE_CURRENT_SOURCE_DIR}/sync_gaudi2.h
    VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/quantize_q8_1_pack_xp_gaudi2.tpcasm
    COMMAND ${TPC_OBJDUMP} --triple tpc -d -j .text --no-show-raw-insn --no-leading-addr
            --mcpu=gaudi2 ./quantize_q8_1_pack_xp_gaudi2.o
            > ${CMAKE_CURRENT_BINARY_DIR}/quantize_q8_1_pack_xp_gaudi2.tpcasm
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/quantize_q8_1_pack_xp_gaudi2.o
    VERBATIM)
add_custom_target(quantize_q8_1_pack_xp-elf
    DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/quantize_q8_1_pack_xp_gaudi2.o
            ${CMAKE_CURRENT_BINARY_DIR}/quantize_q8_1_pack_xp_gaudi2.tpcasm)

# h354: quantize_q8_1_pack's vlm_pair entry lives in the block above; its ELF
# target is only declared here, so the gate dependency is wired now.
add_dependencies(quantize_q8_1_pack-elf quantize_q8_1_pack_vlm_check)

# h359: post-definition pass over every vlm_pair key. Every ELF target in this
# file has now been declared (the PACK foreach immediately above is the last),
# so a key without a `<key>-elf` target is a dangling gate, not an ordering
# effect. Attach each gate here and fail the configure loudly on a dangling key:
# a gate that is created but never attached cannot run, and a silent skip is
# the class this project has already paid for. H359_VLM_KEYS is populated only
# inside the TPC_OBJDUMP vlm_pair block; the guard keeps the configures where
# no gate targets exist (TPC_OBJDUMP off) from tripping on an empty list.
if (TPC_OBJDUMP)
    foreach(vlm_kernel IN LISTS H359_VLM_KEYS)
        if (NOT TARGET ${vlm_kernel}-elf)
            message(FATAL_ERROR
                "h359: vlm_pair key '${vlm_kernel}' has no '${vlm_kernel}-elf' target; "
                "the ${vlm_kernel}_vlm_check gate would be created but never attached, "
                "so it would silently not run. Define the ELF target or remove the "
                "vlm_pair key.")
        endif()
        add_dependencies(${vlm_kernel}-elf ${vlm_kernel}_vlm_check)
    endforeach()
endif()
