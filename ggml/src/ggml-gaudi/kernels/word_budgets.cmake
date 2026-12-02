# word_budgets.cmake — the per-body cycle-word budget table for T5 (h280).
#
# One row per shipped, dispatch-reachable (or registered as a named seam/oracle)
# TPC body: `object cycleWords`. The number is the body's binding hot loop, i.e.
# the LARGEST innermost-loop cycle-word count `docker-gaudi/tools/tpcasm_slots.py`
# reports for that object's built `.tpcasm`. The count is re-derived from the
# BUILT dump, never copied from a prose record:
#
#   py -3 docker-gaudi/tools/tpcasm_slots.py \
#       build_gaudi/kernels/<object>_gaudi2.tpcasm
#
# and a body whose `.tpcasm` is not in the tree is OMITTED and named here rather
# than guessed.
#
# Why a ceiling and not a floor: a schedule regression (more emitted words for
# the same work) is invisible to the op gate and the simulator. The gate fails
# when the re-derived count is above the row; an improvement is free.
#
# All rows below were derived 2026-11-14 from the tree built at dev 48c80c199
# (builder build_gaudi/build_rev.txt = 48c80c199, tpc-clang 2.7.33).
#
# Omitted and named (no `.tpcasm` in this tree's build): none of the bodies
# below; the six the round's plan names all resolve.

set(WORD_BUDGETS
    # q4_K gate+up decode pair. The built dump has TWO innermost loops
    # (.LBB0_7 line 188 and .LBB0_12 line 332), both 102 cw; the pair's bank is
    # the max, 102. Matches the h254/h257 shipped figure (102 cw).
    "gemv_q4_k_lanes_gu         102"

    # q4_0 blk128-shuffle decode body, one innermost loop .LBB0_6 (line 118)
    # = 51 cw. PROVENANCE: re-derived at f9c518d2d, the commit that REVERTS
    # aec57807e (h285: the plane route is retired — the card's failure is not a
    # row order). The restored body is 215 words whole; the loop moved 117 -> 118
    # but measures 51 cw again, so 51 is derived here, not carried.
    "gemv_q4_0_blk128shuf        51"

    # h1234: the same body with the per-block x_d scalar load replaced by the
    # one f32 shuffle from the plane's dead bytes (217 words whole; the loop
    # is unchanged at 51 cw).
    "gemv_q4_0_blk128shuf_xp     51"

    # h1237 item 4: the shipped body with the per-block x_d scalar load replaced
    # by ONE 64-lane x_d tensor read per group of 64 blocks (outside the counted
    # loop) + a lane broadcast. 257 words whole; the innermost loop .LBB0_8
    # (line 141) re-derived from the container tpc-clang 2.7.33 single-file
    # census at the build's exact flags = 50 cw (build_check/h1237/i4_census/),
    # .text byte-identical to the card-proven candidate xr_c_bcast.
    "gemv_q4_0_blk128shuf_xr     50"

    # h1239 item 3: the FUSED residual body (gemv_q4_0_blk128bias, the bias-only
    # epilogue on the shipped blk128 body) with the same reader-only x_d form.
    # 263 words whole; the innermost loop .LBB0_8 (line 142) re-derived from the
    # container tpc-clang 2.7.33 single-file census at the build's exact flags
    # = 51 cw (build_check/h1239/census_ship.txt; the shipped fused body's c0
    # loop is 50), .text byte-identical to the card-proven object
    # build_gaudi/kernels_h1239/bias_xr/gemv_q4_0_blk128bias_gaudi2.o.
    "gemv_q4_0_blk128bias_xr     51"

    # h307 probe: the same body with wright's addressing form (four
    # persistent row-block cursors). One innermost loop = 46 cw, derived
    # from the build that added it (2026-11-15).
    "gemv_q4_0_blk128c4          46"

    # h323 probe: the PREFILL tile on the blk128 plane (acc16 x2, `_bc` 4-byte
    # activation view). One innermost loop (4 chunks x 4 row blocks) = 47 cw,
    # derived from the build that added it (2026-11-15).
    "gemv_q4_0_lanes_tok_blk128probe 47"

    # device-side i8 packer (h269 byte-exactness oracle; registered, no live
    # launch). One innermost loop .LBB0_4 (line 83) = 19 cw.
    "i8_pack_blk128              19"

    # PACK=1 quantizer (the fused pack seam; stays OFF by default as of h270).
    # One innermost loop .LBB0_4 (line 108) = 843 cw; the base control
    # (quantize_q8_1_pack_base) measured 762 cw in the same h270 round.
    "quantize_q8_1_pack        843"

    # h1234: the same PACK=1 body plus the plane-scale splice (one f32 shuffle
    # per block, one i8 and/or per vector, 8 sel per quarter into the scale
    # table). 1024 cw / 40 printed VRF / 0 VLM, derived from the h1234 census
    # (fix: group replication is the card-proven i8 ALL form and the pattern is
    # zeroed with an explicit dead07 mask, not a shuffle half-bit trick).
    "quantize_q8_1_pack_xp    1024"

    # GDN row body (the shipped gated-delta-net kernel). One innermost loop
    # .LBB0_4 (line 262) = 136 cw (`row loop`, h199 measured 136 cw).
    "gated_delta_net_f32        136"

    # FA dk256 body (the shipped flash-attn kernel). Four innermost loops
    # (232 / 225 / 239 / 220 cw); the body's bank is the max, 239 at .LBB0_24
    # (line 888). Any of the four growing trips this row.
    "flash_attn_ext_f32         239"

    # h299 packed conv-state copy (new ELF; opt-in seam, default OFF). One
    # innermost loop .LBB0_4 (line 70) = 15 cw, whole body 86 words, 2 VRF /
    # 0 spills / 0 VLM. Derived from the container tpc-clang 2.7.33 dump of
    # copy_packed_f32_gaudi2.c with the build's exact flags
    # (-Wall -march=gaudi2 -O2 -mllvm -spill-count), not copied from prose.
    "copy_packed_f32            15"

    # h325 probe, re-derived at h347 from the h341/h344 exact form (the row was
    # still h325's 15 cw and the word gate had never run against the shipped
    # body). The body is now: reset_sqz_cntr once in the i2 preheader +
    # the constant partition base {start[0]*48, i1, i2}, counter 0.
    # Built artifact (container tpc-clang 2.7.33, build at dev c67ee12cb):
    # 89 words, innermost loop .LBB0_4 (line 72) = 16 cw / 12 ops / 8 empty,
    # slot bound 5; 2 VRF / 0 spills / 0 VLM (spill_budgets.cmake row agrees).
    "copy_packed_f32_sqz0probe   16"

    # h889/L8: rms_norm with the per-channel scale fused into its epilogue.
    # Re-derived from THIS build's artifact (container tpc-clang 2.7.33, dev
    # cdbf90e20, -Wall -march=gaudi2 -O2): 306 words, 3 loops. Innermost loops
    # are .LBB0_4 (sum of squares) = 8 cw and .LBB0_6 (normalise+scale+store)
    # = 22 cw; the binding (largest innermost) body is 22. Slot bound 6.
    "rms_norm_scale_f32         22"
)
