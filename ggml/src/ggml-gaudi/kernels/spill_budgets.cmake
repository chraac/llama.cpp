# spill_budgets.cmake — the per-object register budget table for h90 (T13).
#
# One row per object that the build's OWN counted gates already accept with a
# non-zero spill: `object VRF spillVLM spillSLM`. Every other object's budget is
# the default 40 / 0 / 0, so a new spill fails the build.
#
# The VLM byte figures are independent of the same numbers the CMake VLM gates
# count in instructions: one VLM instruction is 128 B, and
#   q4_K 7680 = 60  q5_K 4608 = 36  q4_0 zw4 4608 = 36  q8_0 2048 = 16
#   mxfp4 / iq4_xs 4352 = 34  q6_K 2816 = 22  q6_K diet 2560 = 20
# matches `ALLOW_VLM` exactly (see the foreach at the top of CMakeLists.txt and
# check_no_vlm.cmake). Measured 2026-11-07 with tpc-clang 2.7.33 at the exact
# per-target -D set the build uses.
#
# Rows are the objects whose spill is a KNOWN, accepted cost. A row here is not
# an endorsement: it is the number the build already ships.

set(SPILL_BUDGETS
    # h1382 (C-C): the tailfold closer (shipped closer_fused body + the
    # publish-on-behalf prologue, its own ELF). Budget equal to the shipped
    # closer: the default 40 VRF / 0 VLM / 0 SLM, pinned here explicitly.
    "closer_fused_tailfold       40  0  0"
    # ---- VLM spills --------------------------------------------------------
    "gemv_q8_0_k2_u16            40  2048  240"   # probe, K2_UQ=16
    "gemv_q8_0_k2_c8             40  7168  272"   # probe, K2_NC=8 - the chain axis VRF wall (u16's mirror); spills by design, not for dispatch
    "gemv_q8_0_k2_noact_c8       40  4608  128"   # probe, NOACT+c8 interaction; spills by design, not for dispatch
    "gemv_q8_0_k2_noact_u16      20     0   56"   # probe, NOACT u16 depth point; SLM-only overflow, not for dispatch; h1278 tightened VRF 40->20 to the measured report
    "gemv_q4_0_acc16c2          40  9472    0"   # probe, acc16+c2 first form - the explicit zp subs + f32 merge temps eat the accumulator savings; not for dispatch; h1278 tightened spillVLM 9728->9472 to the measured report
    # h156: the tiled packed-broadcast form -- SIM-EXACT (6/6 shapes) but 3.25x the
    # shipped tile's 2048 B allowance, which is the item closing. Recorded so the
    # negative probe stays buildable, NOT for dispatch; it is never selected by
    # default and the seam guard refuses a non-"_tok" name at the tile anyway.
    "gemv_q8_0_lanes_tok4_bc    40  6656    0"
    "gemv_q4_0_lanes_tok4        40  4096    0"   # K24 shipped 4-column tile
    # h1264 item 2: the reader-only C form of the Q8_0 decode body (one 64-lane
    # x_d tensor read per 64 blocks + a lane broadcast). The plan's static gate
    # is met -- the h1264 B2 spill gate reports the FIRST violation in
    # VRF->VLM->SLM order and named ONLY spillSLM, so printed VRF <= 40 and VLM 0
    # (the h14/h37 VLM class, sim-invisible garbage, is NOT present). What trips
    # is the default 0-B SLM budget on a 52 B SCALAR scratch spill from the
    # group-header live range (xrow + the new loop counters held across the
    # shipped j loop). Recorded at the measured figure so the body builds and the
    # bitwise sim can run; it is NOT dispatched by default and its card price
    # (the campaign's 1B A/B) is a later slot. Reduce the spill before shipping
    # if the price does not clear the bar.
    "gemv_q8_0_lanes_c           21    0   52"
    # h1413: the Q8_0 decode in-plane probe bodies (sim-tested, seam-only, not
    # dispatched by default). Measured on the single-file compile at the
    # project's exact flags (tpc-clang 2.7.33, -Wall -march=gaudi2 -O2): xp
    # 37 printed VRF (%V0..%V35 + %V_LANE_ID_32) / 0 VLM / 0 SLM; xdp 19 VRF /
    # 0 VLM / 0 SLM. Pinned to the measured figures so a schedule regression
    # cannot slide under the default 40-VRF wall.
    "gemv_q8_0_lanes_xp           37    0    0"
    "gemv_q8_0_lanes_xdp          19    0    0"
    # h1265: the h307 gemv_q4_0_blk128c4 wright-addressing probe was retired
    # (source deleted).
    # h1180: the SSM_CONV depthwise-conv body. 41 is 40 general VRF +
    # %V_LANE_ID_32 (the 16x16 register transpose selects by lane, the same
    # one-over lane-id count); 0 VLM spill and 0 SLM at the
    # 8-channel tile -- the first 16-channel tile spilled 2304 B VLM at 41 VRF.
    # Allow 0 VLM is the hard gate; the tpcasm VLM gate stays at 0.
    "ssm_conv_f32               41    0    0"
    # h1005: the SHIPPED blk128 decode body (39 VRF / 0 VLM) plus a bias-ONLY
    # epilogue (eight acc+b stores, no softplus, no scale). The budget is the
    # h982 D1 measurement for the HEAVIER bias+scale form (41 VRF / 0 VLM);
    # bias-only is strictly smaller, and 0 VLM is the hard gate -- a wide-vector
    # spill is sim-invisible and computes garbage on the card.
    "gemv_q4_0_blk128bias       41    0    0"   # h1278: LIST_A=0 sim-only body -- built for the simulator, no device .spill.txt; the row stays for the sim oracle, which the census reads as NO OBJECT (sim-only)
    # h1239 item 3: the same fused body with the per-block x_d scalar load
    # replaced by one 64-lane x_d tensor read per 64 blocks + a lane broadcast.
    # Measured 41 printed VRF (40 general + %V_LANE_ID_8) / 0 VLM / 0 SLM on the
    # single-file compile at the build's exact flags (build_check/h1239/
    # census_ship.txt) -- AT the 40-general-VRF wall, so the default budget of 40
    # would reject it; recorded at the measured figure so the h93 selftest still
    # rejects at budget-1. 0 VLM is the hard gate (sim-invisible, garbage on the
    # card); .text byte-identical to the card-proven object.
    "gemv_q4_0_blk128bias_xr    41    0    0"
    # h1349: the fused quantizer + GEMV probe body (xp form) with the producer's
    # masked reduce for the block max. 41 printed VRF = 39 general (%V0..%V38) +
    # %V_LANE_ID_8 + %V_LANE_ID_32, 0 VLM, 0 SLM; the write-back variant the same.
    "gemv_q4_0_blk128shuf_xp_fq  41    0    0"
    "gemv_q4_0_blk128shuf_xp_fqd 41    0    0"
    # h1350: the fused body with its plane in a scratch tensor (tensor stores
    # for the local-memory ones); 41 printed VRF, 0 VLM, 0 SLM as its siblings.
    "gemv_q4_0_blk128shuf_xp_fs  41    0    0"
    # h1352: the same body with pass 1 hand-pipelined; 41 printed VRF, 0 VLM,
    # 0 SLM (the U2 two-chain form spilled 1,024 B at 42).
    "gemv_q4_0_blk128shuf_xp_fr  41    0    0"
    # h323: the PREFILL probe on the blk128 plane. 41 VRF (the 4-byte
    # activation view's lane-id/dir vectors plus four weight cursors); the
    # 1024 B is the FOUR float accumulators parked around the counted loop
    # (the c4 pattern, one per 128-row block), 4.5x smaller than the shipped
    # csplit tile's own 4608 B. Probe only -- no dispatch name selects it
    # unless GGML_GAUDI_Q4_TOK_KERNEL names it.
    "gemv_q4_0_lanes_tok_blk128probe 41 1024 0"
    "gemv_mxfp4_lanes_tok4       40  4352    0"
    "gemv_q8_0_lanes_tok4        40  2048    0"
    "gemv_q4_k_lanes_tok4        40  7680    0"
    "gemv_q4_k_tok4_uj2          40  5888    0"
    "gemv_q4_k_tok2_uj4          40  1024    0"
    "gemv_q4_k_tok4_uj8          40  6656    0"
    "gemv_q5_k_lanes_tok4        40  4608    0"
    "gemv_iq4_xs_lanes_tok4      40  4352    0"
    "gemv_q4_0_lanes_tok_zw4     40  4608    0"
    # h138: the same tile body with the column tile folded into dim0; measured
    # at the same 4608 B / 36 st_l_v as its control (the grid change does not
    # touch the inner loop's register pressure).
    "gemv_q4_0_lanes_tok_zw4_csplit 40 4608  0"
    "gemv_q4_0_pf4               40  1792   52"
    "gemv_q6_k_tok4_uj2          40  2816    0"
    "gemv_q6_k_tok4_uj2_diet     40  2560    0"
    # ---- SLM-only spills ---------------------------------------------------
    # h139: the GDN unroll-8 body -- 0 VLM; the 200 B SLM is the per-token
    # scalar/descriptor setup materialized once per token pass, with zero plain
    # SLM instructions inside either binding row loop (single-file -spill-count
    # at the shipping -O2 flags, 2026-11-09). 41 VRF (default 40) is the same
    # allocator pressure; recorded so the counted gate accepts the measured body
    # instead of failing on the setup spill.
    "gated_delta_net_f32_uj8    41     0  200"
    # h401: the registered 4-row fused GDN body (h392 form). Measured on the
    # built artifact at the shipping -O2 flags: 33 VRF / 0 B VLM / 0 B SLM
    # (the shipped 4-row body is 32; the fusion's one extra live vector is the
    # hoisted inv_n). Recorded at the measured figure so the h93 selftest still
    # rejects at budget-1 (a 40 row would not bite at 33 VRF).
    "gated_delta_net_f32_fused  33     0    0"
    "gemv_q8_0_lanes_gu          20     0   28"
    # h161: the pair body's activation-index walker (keep the 4-step j loop,
    # hoist xi_lo/xi_hi). 0 VLM is the item's hard gate and holds; the 4 B SLM
    # is one scalar outside the two binding loops (the literal 16-step unroll
    # instead spilled 5 632 B VLM and is not built). Probe body: measured here,
    # shipped only if the h161 card A/B clears its bar.
    "gemv_q8_0_lanes_gu_hoist    21     0    4"
    "gemv_q4_0_lanes_gu          27     0   40"
    "gemv_q4_k_lanes_gu          29     0   40"   # h1278: tightened VRF 35->29 to the measured base (the h251 "base 35" below was the pre-h1278 headroom figure)
    # h251: the four gate+up PAIR probe arms (the h251 U4CVT/EPI_X2 A/B) carry
    # the SHIPPED pair's exact SLM baseline above -- 40 B, 0 VLM -- on every
    # arm, so neither knob adds a spill (base 35 VRF, u4 29, u4_epi 29, epi 34;
    # the 40 B is the second projection branch's setup, not a loop spill).
    # Recorded so the counted gate accepts the measured probes; the shipped
    # gemv_q4_k_lanes_gu row is unchanged.
    "gemv_q4_k_lanes_gu_u4cvt_base   35  0  40"
    "gemv_q4_k_lanes_gu_u4cvt        29  0  40"
    "gemv_q4_k_lanes_gu_u4cvt_epix2  29  0  40"
    "gemv_q4_k_lanes_gu_epix2        34  0  40"
    "gemv_q4_0_k2_pipe1          26     0    4"
    "gemv_q4_0_k2_pipe2          26     0    4"
    "gemv_q4_0_k2_pipe4          26     0    4"
    "gemv_q8_0_lanes_splitk4     19     0   60"
    "gemv_q8_0_lanes_splitk4_tok1 18    0   56"
    "gemv_q8_0_lanes_splitk4_tok2 28    0   64"
    # h256: the FA head_dim 256 accumulator PAIR (chains2_accx2). Measured
    # 2026-11-14 with tpc-clang 2.7.33 at the target's exact -D set: 36 VRF,
    # 0 VLM, 0 spill SLM -- the same register picture as the chains2 control
    # (36 VRF / 0 / 0). The row pins the measured value so a regression in the
    # new two-float128 accumulator cannot slide under the default 40.
    "flash_attn_ext_f32_chains2_accx2 36  0  0"
    # h325: reset_sqz_cntr(0,0)+counter-0 probe. Measured 2026-11-15 with
    # tpc-clang 2.7.33 at the build's exact flags: 2 VRF, 0 VLM, 0 spill SLM
    # (the same register picture as the shipped copy_packed_f32 control).
    "copy_packed_f32_sqz0probe      2  0  0"
    # h481: the Q4_0 GEMV with the bias epilogue. Measured on the single-file
    # compile artifact with tpc-clang 2.7.33 at the build's exact -O2 flags:
    # 28 VRF / 0 B VLM / 0 B SLM at (m=48, k=5120). The bias read lives in the
    # epilogue (one 64-lane load per row group), not in a register array.
    "gemv_q4_0_bias               28  0  0"
    # h971 diagnostic: the single-sweep softplus x scale epilogue spills 8 VLM
    # instructions (1024 B). Allowed HERE, for the diagnostic arm only; the
    # shipped form is the two-sweep one with budget 0.
    "gemv_q4_0_bias_sp            40  1024  0"
    # h992: the log1p-accurate softplus (six-term series + unrolled-1
    # epilogue loop). Measured 29 VRF / 0 VLM / 0 SLM; the unroll-1 is
    # load-bearing -- without it the body returns to 40 VRF / 1536 B VLM.
    "gemv_q4_0_bias_splp          29     0  0"
    # h889/L8: rms_norm with the per-channel scale fused into its epilogue.
    # Measured from THIS build's artifact (tpc-clang 2.7.33, -Wall -march=gaudi2
    # -O2): 16 VRF / 0 B VLM / 0 B SLM -- identical to the shipped rms_norm_f32
    # body, so the epilogue's extra load+mul adds no register pressure. The row
    # pins the figure so a regression cannot slide under the default 40.
    "rms_norm_scale_f32           16  0  0"
    # h1458: the Q4_0 device-routed MoE slot GEMV (own ELF). Measured on the
    # build artifact (tpc-clang 2.7.33, -Wall -march=gaudi2 -O2): 20 VRF,
    # 0 B VLM, 64 B SLM (32 SRF). The SLM spill is the scalar setup's 16
    # precomputed unrolled-j byte offsets, materialized once before the item
    # loop and reloaded per item; the binding 32-element block loop .LBB0_8
    # contains zero st_l/ld_l. 0 VLM is the hard gate and holds (same
    # SLM-setup-only class recorded for gemv_q4_0_lanes_gu / splitk4).
    "moe_q4_0_slot_gemv_kc        20  0 64"
    # h1458: the Q8_0 sibling of the device-routed MoE slot GEMV (own ELF).
    # Measured from the build artifact (container tpc-clang 2.7.33, -Wall
    # -march=gaudi2 -O2) at lane 96812dfca9: 21 VRF, 0 B VLM spill, 36 B SLM
    # spill; the dense gemv_q8_0_lanes_c body is 21 / 0 / 52. 0 VLM is the hard
    # gate and holds (no st_l/ld_l in the .tpcasm).
    "moe_q8_0_slot_gemv_kc        21  0 36"
)
