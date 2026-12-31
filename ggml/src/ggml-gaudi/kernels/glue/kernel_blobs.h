// kernels/glue/kernel_blobs.h — embedded TPC ELF blob symbols.
//
// Each kernels/<k>_gaudi2.c is cross-compiled by tpc-clang and wrapped with
// `objcopy -I binary` into an x86 object linked into this glue .so (the
// official Habana_Custom_Kernel build recipe). The symbols follow objcopy's
// path encoding for "./<name>.o": _binary___<name>_o_start/end.

#pragma once

extern "C" {
extern unsigned char _binary___add_f32_gaudi2_o_start[];
extern unsigned char _binary___add_f32_gaudi2_o_end[];
// h115/D16: the dense ADD with the last group through a partial store, so a
// non-multiple-of-64 same-shape ADD stops running as CPU splits.
extern unsigned char _binary___add_f32_tail_gaudi2_o_start[];
extern unsigned char _binary___add_f32_tail_gaudi2_o_end[];
extern unsigned char _binary___gemv_f32_gaudi2_o_start[];
extern unsigned char _binary___gemv_f32_gaudi2_o_end[];
// h140: the narrow f16 GEMV body (f16 weights, f32 activation; the
// GGML_GAUDI_WIDE_ACT=0 A/B arm)
extern unsigned char _binary___gemv_f16_gaudi2_o_start[];
extern unsigned char _binary___gemv_f16_gaudi2_o_end[];
// rows-per-item f32 decode GEMV bodies (own ELFs)
extern unsigned char _binary___gemv_f32_r2_gaudi2_o_start[];
extern unsigned char _binary___gemv_f32_r2_gaudi2_o_end[];
extern unsigned char _binary___gemv_f32_r4_gaudi2_o_start[];
extern unsigned char _binary___gemv_f32_r4_gaudi2_o_end[];
// Q2: Q8_1 activation quantizer
extern unsigned char _binary___quantize_q8_1_gaudi2_o_start[];
extern unsigned char _binary___quantize_q8_1_gaudi2_o_end[];
// N2: Q4_0 GEMV
extern unsigned char _binary___gemv_q4_0_lanes_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_lanes_gaudi2_o_end[];
// K8a: Q8_0 GEMV (sim coverage added with K16)
extern unsigned char _binary___gemv_q8_0_lanes_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_gaudi2_o_end[];
// h1264 item 0: the const-x timing control (xs = 1.0, no x_d load)
extern unsigned char _binary___gemv_q8_0_lanes_const_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_const_gaudi2_o_end[];
// h1264 item 2: the reader-only C form (x_d read as a tensor row)
extern unsigned char _binary___gemv_q8_0_lanes_c_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_c_gaudi2_o_end[];
// h1413: the Q8_0 decode in-plane probe bodies (own ELFs).
extern unsigned char _binary___gemv_q8_0_lanes_xp_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_xp_gaudi2_o_end[];
extern unsigned char _binary___gemv_q8_0_lanes_xdp_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_xdp_gaudi2_o_end[];
// K19: MXFP4 GEMV (E2M1 LUT gather)
extern unsigned char _binary___gemv_mxfp4_lanes_gaudi2_o_start[];
extern unsigned char _binary___gemv_mxfp4_lanes_gaudi2_o_end[];
// D7: elementwise MUL + RMS_NORM (f32)
extern unsigned char _binary___mul_f32_gaudi2_o_start[];
extern unsigned char _binary___mul_f32_gaudi2_o_end[];
extern unsigned char _binary___rms_norm_f32_gaudi2_o_start[];
extern unsigned char _binary___rms_norm_f32_gaudi2_o_end[];
// h192: the same norm with a 2-axis index space {ne1, ne2} and explicit
// element strides on dims 1-2 (the delta q/k conv views, the attn Q view).
// Own ELF so the shipped one-axis body and its five sim cases stay the control.
extern unsigned char _binary___rms_norm_f32_strided_gaudi2_o_start[];
extern unsigned char _binary___rms_norm_f32_strided_gaudi2_o_end[];
extern unsigned char _binary___swiglu_f32_gaudi2_o_start[];
extern unsigned char _binary___swiglu_f32_gaudi2_o_end[];
// P1b: RoPE (device cos/sin) + the KV-cache row scatter (f16 / f32 cache)
extern unsigned char _binary___rope_f32_gaudi2_o_start[];
extern unsigned char _binary___rope_f32_gaudi2_o_end[];
extern unsigned char _binary___set_rows_f16_gaudi2_o_start[];
extern unsigned char _binary___set_rows_f16_gaudi2_o_end[];
extern unsigned char _binary___set_rows_f32_gaudi2_o_start[];
extern unsigned char _binary___set_rows_f32_gaudi2_o_end[];
// probe: f32 SHUFFLE direction encoding
extern unsigned char _binary___shuf_probe_gaudi2_o_start[];
extern unsigned char _binary___shuf_probe_gaudi2_o_end[];
// P1c: fused decode flash attention
extern unsigned char _binary___flash_attn_ext_f32_gaudi2_o_start[];
extern unsigned char _binary___flash_attn_ext_f32_gaudi2_o_end[];
// h109/K50(a): the single-chain bodies' Cephes exp + decay select (own ELF)
extern unsigned char _binary___flash_attn_ext_f32_cephes_gaudi2_o_start[];
extern unsigned char _binary___flash_attn_ext_f32_cephes_gaudi2_o_end[];
// h113/K50(b): the Cephes base with the 2-chain tile body selected at decode
extern unsigned char _binary___flash_attn_ext_f32_chains2_gaudi2_o_start[];
extern unsigned char _binary___flash_attn_ext_f32_chains2_gaudi2_o_end[];
// probe: int8 MAC x2 operand -> lane map (K12)
extern unsigned char _binary___x2_probe_gaudi2_o_start[];
extern unsigned char _binary___x2_probe_gaudi2_o_end[];
// h155/W-A: wide-descriptor scalar-load broadcast + SHUFFLE mint chain
extern unsigned char _binary___bc_probe_gaudi2_o_start[];
extern unsigned char _binary___bc_probe_gaudi2_o_end[];
// K22: split-K Q8 GEMV + reduce
extern unsigned char _binary___gemv_q8_0_lanes_splitk_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_splitk_gaudi2_o_end[];
extern unsigned char _binary___reduce_splitk_gaudi2_o_start[];
extern unsigned char _binary___reduce_splitk_gaudi2_o_end[];
// probe: what SW_UNPACK | SW_UNPCK_4_TO_8 does on a load (K17)
extern unsigned char _binary___unpack_probe_gaudi2_o_start[];
extern unsigned char _binary___unpack_probe_gaudi2_o_end[];
// K25: token-tiled Q8_0 GEMV (split-1 prefill; 4 columns share each load)
extern unsigned char _binary___gemv_q8_0_lanes_tok4_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_tok4_gaudi2_o_end[];
// qwen3.5 hybrid ladder: SCALE + the three unary ops the delta-net tower runs
extern unsigned char _binary___scale_f32_gaudi2_o_start[];
extern unsigned char _binary___scale_f32_gaudi2_o_end[];
extern unsigned char _binary___unary_silu_gaudi2_o_start[];
extern unsigned char _binary___unary_silu_gaudi2_o_end[];
extern unsigned char _binary___unary_sigmoid_gaudi2_o_start[];
extern unsigned char _binary___unary_sigmoid_gaudi2_o_end[];
extern unsigned char _binary___unary_softplus_gaudi2_o_start[];
extern unsigned char _binary___unary_softplus_gaudi2_o_end[];
// probe: the 128-lane bf16 MAC, its income, the f32->bf16 rounding, and a
// 128-lane load past dims[0] (K29-M0)
extern unsigned char _binary___bf16_probe_gaudi2_o_start[];
extern unsigned char _binary___bf16_probe_gaudi2_o_end[];
// K28: Q4_0 decode GEMV with 64-row work items / four k-partitions per row
// probe: LANE_ID_1b + i8 SHUFFLE with an absolute (0x80|idx) direction
extern unsigned char _binary___s4_probe_gaudi2_o_start[];
extern unsigned char _binary___s4_probe_gaudi2_o_end[];
// probe (K28'): scalar-load broadcast granularity + vector-cast semantics
extern unsigned char _binary___ld_probe_gaudi2_o_start[];
extern unsigned char _binary___ld_probe_gaudi2_o_end[];
// h20: GET_ROWS gather (f32 table, i32 indices)
extern unsigned char _binary___get_rows_f32_gaudi2_o_start[];
extern unsigned char _binary___get_rows_f32_gaudi2_o_end[];
// h21 delta-net consumer set: flat f32 copy + the gated delta rule
extern unsigned char _binary___copy_f32_gaudi2_o_start[];
extern unsigned char _binary___copy_f32_gaudi2_o_end[];
// h299: the packed conv-state copy (view base + squeeze store); own ELF so
// copy_f32 stays the A/B control
extern unsigned char _binary___copy_packed_f32_gaudi2_o_start[];
extern unsigned char _binary___copy_packed_f32_gaudi2_o_end[];
extern unsigned char _binary___gated_delta_net_f32_gaudi2_o_start[];
extern unsigned char _binary___gated_delta_net_f32_gaudi2_o_end[];
// h139: the same op with the token pass written out for s_in/s_out and a one-row
// `#pragma unroll 8` loop. Own ELF so the shipped body stays the A/B control.
extern unsigned char _binary___gated_delta_net_f32_uj8_gaudi2_o_start[];
extern unsigned char _binary___gated_delta_net_f32_uj8_gaudi2_o_end[];
// h37: the whole delta-net tower in one launch (gates + norms + recurrence)
extern unsigned char _binary___gdn_block_f32_gaudi2_o_start[];
extern unsigned char _binary___gdn_block_f32_gaudi2_o_end[];
// D1: Q6_K GEMV (one byte per element, per-16 sub-block scale plane)
extern unsigned char _binary___gemv_q6_k_lanes_gaudi2_o_start[];
extern unsigned char _binary___gemv_q6_k_lanes_gaudi2_o_end[];
// h1254: the reader-only C form of the same body (x_d read as a tensor row)
extern unsigned char _binary___gemv_q6_k_lanes_c_gaudi2_o_start[];
extern unsigned char _binary___gemv_q6_k_lanes_c_gaudi2_o_end[];
// D1: Q4_K GEMV (packed nibbles + the affine scale/min pair) and the
// activation quantizer variant that also emits the per-block sums
extern unsigned char _binary___gemv_q4_k_lanes_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_k_lanes_gaudi2_o_end[];
extern unsigned char _binary___quantize_q8_1s_gaudi2_o_start[];
extern unsigned char _binary___quantize_q8_1s_gaudi2_o_end[];
// K36: token-tiled Q4_K GEMV (4 columns share each weight load, prefill)
extern unsigned char _binary___gemv_q4_k_lanes_tok4_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_k_lanes_tok4_gaudi2_o_end[];
// probe: REDUCE_MAX scope, MOV_DUAL_GROUP groups, vector convert order (K35)
extern unsigned char _binary___k35_probe_gaudi2_o_start[];
extern unsigned char _binary___k35_probe_gaudi2_o_end[];
// K37: Q5_K GEMV (one 5-bit code per byte) and its prefill tile
extern unsigned char _binary___gemv_q5_k_lanes_gaudi2_o_start[];
extern unsigned char _binary___gemv_q5_k_lanes_gaudi2_o_end[];
extern unsigned char _binary___gemv_q5_k_lanes_tok4_gaudi2_o_start[];
extern unsigned char _binary___gemv_q5_k_lanes_tok4_gaudi2_o_end[];
// K38: IQ4_XS GEMV (kvalues_iq4nl through the shared LUT path) and its tile
extern unsigned char _binary___gemv_iq4_xs_lanes_gaudi2_o_start[];
extern unsigned char _binary___gemv_iq4_xs_lanes_gaudi2_o_end[];
extern unsigned char _binary___gemv_iq4_xs_lanes_tok4_gaudi2_o_start[];
extern unsigned char _binary___gemv_iq4_xs_lanes_tok4_gaudi2_o_end[];
// K44: split-K GEMV with a K2_TOK-column tile (tok1 = control, tok2 = ship
// candidate; tok4 is not built -- it spills to VLM, see kernels/CMakeLists.txt)
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok1_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok1_gaudi2_o_end[];
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok2_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok2_gaudi2_o_end[];
// h82: the same tok2 split-K body with the K21 weight-index walker
// (-DK2_IDXWALK=1); its own ELF so the shipped body stays the A/B control
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2_o_end[];
// K43 item 2: Q6_K with a 2-column token tile (the 4-column points spill to
// VLM; see kernels/CMakeLists.txt)
extern unsigned char _binary___gemv_q6_k_lanes_tok2_gaudi2_o_start[];
extern unsigned char _binary___gemv_q6_k_lanes_tok2_gaudi2_o_end[];
// h54: dim-0 CONCAT (dense dim0, padded higher-axis strides)
extern unsigned char _binary___concat_f32_gaudi2_o_start[];
extern unsigned char _binary___concat_f32_gaudi2_o_end[];
// h57 item 0: 16x16 register-tile f32 transpose (SHUFFLE + sel)
extern unsigned char _binary___shuffle_transpose_f32_gaudi2_o_start[];
extern unsigned char _binary___shuffle_transpose_f32_gaudi2_o_end[];
// h73 item 0: f32 prefill token tile (T output columns share one weight load).
// Two compile-time points of one source (gemv_f32_tok_gaudi2.c).
extern unsigned char _binary___gemv_f32_tok2_gaudi2_o_start[];
extern unsigned char _binary___gemv_f32_tok2_gaudi2_o_end[];
extern unsigned char _binary___gemv_f32_tok4_gaudi2_o_start[];
extern unsigned char _binary___gemv_f32_tok4_gaudi2_o_end[];
// h79: the q6_K decode body with the K21 walkers hoisted out of the `h` loop
// (-DQ6K_HOIST=1), its own ELF so the shipped body stays the sim/A-B control
extern unsigned char _binary___gemv_q6_k_lanes_hoist_gaudi2_o_start[];
extern unsigned char _binary___gemv_q6_k_lanes_hoist_gaudi2_o_end[];
// h85: the K43 4-column q6_K prefill body (shipped n_tok >= 4 default) and the
// same body with the K21 weight-index walker (-DK2_IDXWALK=1). The shipped body
// had no sim oracle; both are registered so the diet has a control and the two
// blobs are provably distinct ELFs.
extern unsigned char _binary___gemv_q6_k_tok4_uj2_gaudi2_o_start[];
extern unsigned char _binary___gemv_q6_k_tok4_uj2_gaudi2_o_end[];
extern unsigned char _binary___gemv_q6_k_tok4_uj2_diet_gaudi2_o_start[];
extern unsigned char _binary___gemv_q6_k_tok4_uj2_diet_gaudi2_o_end[];
// h100: the q8 split-K tok2 body with the activation-side K21 walker (h99's
// variant); same recipe as the h82 weight-side diet, its own ELF
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2_o_end[];
// h104: the affine Q4_K gate/up pair — one launch covers both FFN halves
// (index-space dim0 = 2*nrb: half 0 = up, half 1 = gate); 11 operands.
extern unsigned char _binary___gemv_q4_k_lanes_gu_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_k_lanes_gu_gaudi2_o_end[];
// h112: the same pair for Q5_K (one byte per element in w_q, no unpack)
extern unsigned char _binary___gemv_q5_k_lanes_gu_gaudi2_o_start[];
extern unsigned char _binary___gemv_q5_k_lanes_gu_gaudi2_o_end[];
// h133: the f16 tokens-in-lanes prefill GEMM (K2_N=8 f16 MAC, {N,K} weight)
extern unsigned char _binary___gemm_f16_wide_tok_gaudi2_o_start[];
extern unsigned char _binary___gemm_f16_wide_tok_gaudi2_o_end[];
// h155/W-B: the q8_0 decode GEMV with the packed activation broadcast (x_q is
// a {K/4, n} i32 view; own ELF so the shipped lanes body is the control)
extern unsigned char _binary___gemv_q8_0_lanes_bc_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_bc_gaudi2_o_end[];
// h156/W-D: the 4-column prefill tile with the packed activation broadcast
// (x_q is a {K/4, n} i32 view; own ELF so the shipped tile is the control)
extern unsigned char _binary___gemv_q8_0_lanes_tok4_bc_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_tok4_bc_gaudi2_o_end[];
// h481: the Q4_0 GEMV with a bias epilogue (W.x + b in one launch). Own ELF so
// the shipped gemv_q4_0_zp two-launch chain stays the A/B control by name.
extern unsigned char _binary___gemv_q4_0_bias_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_bias_gaudi2_o_end[];
// h1005: the bias-ONLY epilogue on the shipped blk128 decode body (own ELF so
// the shipped gemv_q4_0_blk128shuf plane and the natural gemv_q4_0_bias body
// both stay A/B controls by name).
extern unsigned char _binary___gemv_q4_0_blk128bias_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_blk128bias_gaudi2_o_end[];
// h1234: the same body with the per-block scale read from the plane's dead
// bytes (own ELF so the plane-scale and x_d readers stay distinct).
extern unsigned char _binary___gemv_q4_0_blk128shuf_xp_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_blk128shuf_xp_gaudi2_o_end[];
// h1237: the reader-only blk128 decode body (own ELF so the shipped and xp
// bodies stay the A/B controls by name).
extern unsigned char _binary___gemv_q4_0_blk128shuf_xr_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_blk128shuf_xr_gaudi2_o_end[];
// h1245: the xp pair's producer (PACK=1 + XD_IN_PLANE=1), the shipped PACK=1
// packer (the xr state's producer, the chain test's control arm) and the
// zero-point-in-the-MAC Q4_0 lanes body. Own blobs so each is instantiated by
// its own id (a refused instantiate must never pass vacuously).
extern unsigned char _binary___quantize_q8_1_pack_xp_gaudi2_o_start[];
extern unsigned char _binary___quantize_q8_1_pack_xp_gaudi2_o_end[];
extern unsigned char _binary___quantize_q8_1_pack_gaudi2_o_start[];
extern unsigned char _binary___quantize_q8_1_pack_gaudi2_o_end[];
extern unsigned char _binary___gemv_q4_0_zp_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_zp_gaudi2_o_end[];
// h1239 item 3: the reader-only FUSED residual body (own ELF so the shipped
// fused body stays the A/B control by name).
extern unsigned char _binary___gemv_q4_0_blk128bias_xr_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_blk128bias_xr_gaudi2_o_end[];
// h889/L8: rms_norm with the per-channel scale fused into its epilogue. Own ELF
// so the shipped rms_norm_f32 + mul_f32 two-launch chain stays the A/B control.
extern unsigned char _binary___rms_norm_scale_f32_gaudi2_o_start[];
extern unsigned char _binary___rms_norm_scale_f32_gaudi2_o_end[];
// h1213: the 10 op-bitten shipped kernels glued through the enum harness (the
// three launcher sync primitives signal/wait_idx/wait_so stay card-only).
extern unsigned char _binary___cast_f32_to_bf16_gaudi2_o_start[];
extern unsigned char _binary___cast_f32_to_bf16_gaudi2_o_end[];
extern unsigned char _binary___cast_f32_to_f16_gaudi2_o_start[];
extern unsigned char _binary___cast_f32_to_f16_gaudi2_o_end[];
extern unsigned char _binary___cast_f16_to_f32_gaudi2_o_start[];
extern unsigned char _binary___cast_f16_to_f32_gaudi2_o_end[];
extern unsigned char _binary___add_bcast_f32_gaudi2_o_start[];
extern unsigned char _binary___add_bcast_f32_gaudi2_o_end[];
extern unsigned char _binary___copy_packed_f32_sqz0probe_gaudi2_o_start[];
extern unsigned char _binary___copy_packed_f32_sqz0probe_gaudi2_o_end[];
extern unsigned char _binary___gemv_mxfp4_lanes_tok4_gaudi2_o_start[];
extern unsigned char _binary___gemv_mxfp4_lanes_tok4_gaudi2_o_end[];
extern unsigned char _binary___gemv_q4_0_lanes_gu_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_lanes_gu_gaudi2_o_end[];
extern unsigned char _binary___gemv_q4_0_lanes_tok4_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_lanes_tok4_gaudi2_o_end[];
extern unsigned char _binary___gemv_q4_0_lanes_tok_zw4_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_lanes_tok_zw4_gaudi2_o_end[];
extern unsigned char _binary___gemv_q8_0_lanes_gu_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_gu_gaudi2_o_end[];
// h1260: the wide-act GEMV pair and the softplus / SSM-conv bodies
extern unsigned char _binary___gemv_f16a_gaudi2_o_start[];
extern unsigned char _binary___gemv_f16a_gaudi2_o_end[];
extern unsigned char _binary___gemv_q4_0_bias_splp_gaudi2_o_start[];
extern unsigned char _binary___gemv_q4_0_bias_splp_gaudi2_o_end[];
extern unsigned char _binary___ssm_conv_f32_gaudi2_o_start[];
extern unsigned char _binary___ssm_conv_f32_gaudi2_o_end[];
// h1269: twins 9-12 -- the Q8_0 gate/up hoist, the delta tower's rb16 body,
// the fused GDN block body, and the D4 walk pair
extern unsigned char _binary___gemv_q8_0_lanes_gu_hoist_gaudi2_o_start[];
extern unsigned char _binary___gemv_q8_0_lanes_gu_hoist_gaudi2_o_end[];
extern unsigned char _binary___gated_delta_net_f32_rb16_gaudi2_o_start[];
extern unsigned char _binary___gated_delta_net_f32_rb16_gaudi2_o_end[];
extern unsigned char _binary___gated_delta_net_f32_fused_gaudi2_o_start[];
extern unsigned char _binary___gated_delta_net_f32_fused_gaudi2_o_end[];
// h1422: the BF16 rows-per-item / K-unroll decode GEMV bodies
extern unsigned char _binary___gemv_bf16a_r2_gaudi2_o_start[];
extern unsigned char _binary___gemv_bf16a_r2_gaudi2_o_end[];
extern unsigned char _binary___gemv_bf16a_r6_gaudi2_o_start[];
extern unsigned char _binary___gemv_bf16a_r6_gaudi2_o_end[];
// h1422 Job 2: the unrolled cast bodies
extern unsigned char _binary___cast_f16_to_f32_u4_gaudi2_o_start[];
extern unsigned char _binary___cast_f16_to_f32_u4_gaudi2_o_end[];
extern unsigned char _binary___cast_f32_to_bf16_u2_gaudi2_o_start[];
extern unsigned char _binary___cast_f32_to_bf16_u2_gaudi2_o_end[];
// Step 1: rows-per-item f32 / f16 / f16a decode GEMV bodies (own ELFs).
extern unsigned char _binary___gemv_f32_r6_gaudi2_o_start[];
extern unsigned char _binary___gemv_f32_r6_gaudi2_o_end[];
extern unsigned char _binary___gemv_f16_r2_gaudi2_o_start[];
extern unsigned char _binary___gemv_f16_r2_gaudi2_o_end[];
extern unsigned char _binary___gemv_f16a_r2_gaudi2_o_start[];
extern unsigned char _binary___gemv_f16a_r2_gaudi2_o_end[];
extern unsigned char _binary___gemv_f16a_r6_gaudi2_o_start[];
extern unsigned char _binary___gemv_f16a_r6_gaudi2_o_end[];
// h1440 Item 2: the bit-exact f32 sigmoid (own ELF).
extern unsigned char _binary___sigmoid_exact_f32_gaudi2_o_start[];
extern unsigned char _binary___sigmoid_exact_f32_gaudi2_o_end[];
// h1441: the fused hyper-connection combine and the scalar-broadcast MUL (own ELFs).
extern unsigned char _binary___dsv4_hc_post_f32_gaudi2_o_start[];
extern unsigned char _binary___dsv4_hc_post_f32_gaudi2_o_end[];
extern unsigned char _binary___mul_f32_scalar_bcast_gaudi2_o_start[];
extern unsigned char _binary___mul_f32_scalar_bcast_gaudi2_o_end[];
// h1443: the dim0-broadcast MUL (own ELF).
extern unsigned char _binary___mul_f32_dim0_bcast_gaudi2_o_start[];
extern unsigned char _binary___mul_f32_dim0_bcast_gaudi2_o_end[];
// h1443: the bit-exact scalar multiply (own ELF).
extern unsigned char _binary___scale_f32_exact_gaudi2_o_start[];
extern unsigned char _binary___scale_f32_exact_gaudi2_o_end[];
// h1479 L3: the decode conv-update body (own ELF).
extern unsigned char _binary___ssm_conv_update_f32_gaudi2_o_start[];
extern unsigned char _binary___ssm_conv_update_f32_gaudi2_o_end[];
// h1485: the bit-exact f32 SiLU (own ELF).
extern unsigned char _binary___silu_exact_f32_gaudi2_o_start[];
extern unsigned char _binary___silu_exact_f32_gaudi2_o_end[];
}
