// kernels/glue/entry_points.cpp — tpc_lib_api glue for the three ggml
// kernels (sim-harness only; see entry_points.hpp).
//
// Structure follows src/gaudi2_src/add_f32_gaudi2.cpp from
// github.com/HabanaAI/Habana_Custom_Kernel (Apache-2.0): validate geometry →
// index space → access patterns → ELF copy. Access-pattern semantics:
// tensor coordinate range per index-space value i is [a*i + start_b,
// a*i + end_b]; a == 0 marks a constant range (whole dim per work point).

#include "entry_points.hpp"
#include "kernel_blobs.h"

#include <cstring>

namespace ggml::gaudi::glue {

namespace {

struct blob {
    unsigned char * start;
    unsigned char * end;
};

const blob blobs[GGML_GAUDI2_KERNEL_COUNT] = {
    {_binary___add_f32_gaudi2_o_start,    _binary___add_f32_gaudi2_o_end},
    {_binary___gemv_f32_gaudi2_o_start,   _binary___gemv_f32_gaudi2_o_end},
    {_binary___gemv_f32_r2_gaudi2_o_start,  _binary___gemv_f32_r2_gaudi2_o_end},
    {_binary___gemv_f32_r4_gaudi2_o_start,  _binary___gemv_f32_r4_gaudi2_o_end},
    {_binary___quantize_q8_1_gaudi2_o_start, _binary___quantize_q8_1_gaudi2_o_end},
    {_binary___gemv_q4_0_lanes_gaudi2_o_start, _binary___gemv_q4_0_lanes_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_gaudi2_o_start, _binary___gemv_q8_0_lanes_gaudi2_o_end},
    {_binary___gemv_mxfp4_lanes_gaudi2_o_start, _binary___gemv_mxfp4_lanes_gaudi2_o_end},
    {_binary___mul_f32_gaudi2_o_start, _binary___mul_f32_gaudi2_o_end},
    {_binary___rms_norm_f32_gaudi2_o_start, _binary___rms_norm_f32_gaudi2_o_end},
    {_binary___swiglu_f32_gaudi2_o_start, _binary___swiglu_f32_gaudi2_o_end},
    {_binary___rope_f32_gaudi2_o_start, _binary___rope_f32_gaudi2_o_end},
    {_binary___set_rows_f16_gaudi2_o_start, _binary___set_rows_f16_gaudi2_o_end},
    {_binary___set_rows_f32_gaudi2_o_start, _binary___set_rows_f32_gaudi2_o_end},
    {_binary___shuf_probe_gaudi2_o_start, _binary___shuf_probe_gaudi2_o_end},
    {_binary___flash_attn_ext_f32_gaudi2_o_start, _binary___flash_attn_ext_f32_gaudi2_o_end},
    {_binary___x2_probe_gaudi2_o_start, _binary___x2_probe_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_splitk_gaudi2_o_start, _binary___gemv_q8_0_lanes_splitk_gaudi2_o_end},
    {_binary___reduce_splitk_gaudi2_o_start, _binary___reduce_splitk_gaudi2_o_end},
    {_binary___unpack_probe_gaudi2_o_start, _binary___unpack_probe_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_tok4_gaudi2_o_start, _binary___gemv_q8_0_lanes_tok4_gaudi2_o_end},
    {_binary___scale_f32_gaudi2_o_start, _binary___scale_f32_gaudi2_o_end},
    {_binary___unary_silu_gaudi2_o_start, _binary___unary_silu_gaudi2_o_end},
    {_binary___unary_sigmoid_gaudi2_o_start, _binary___unary_sigmoid_gaudi2_o_end},
    {_binary___unary_softplus_gaudi2_o_start, _binary___unary_softplus_gaudi2_o_end},
    {_binary___bf16_probe_gaudi2_o_start, _binary___bf16_probe_gaudi2_o_end},
    {_binary___s4_probe_gaudi2_o_start, _binary___s4_probe_gaudi2_o_end},
    {_binary___ld_probe_gaudi2_o_start, _binary___ld_probe_gaudi2_o_end},
    {_binary___get_rows_f32_gaudi2_o_start, _binary___get_rows_f32_gaudi2_o_end},
    {_binary___copy_f32_gaudi2_o_start, _binary___copy_f32_gaudi2_o_end},
    {_binary___gated_delta_net_f32_gaudi2_o_start, _binary___gated_delta_net_f32_gaudi2_o_end},
    {_binary___gemv_q6_k_lanes_gaudi2_o_start, _binary___gemv_q6_k_lanes_gaudi2_o_end},
    {_binary___gemv_q4_k_lanes_gaudi2_o_start, _binary___gemv_q4_k_lanes_gaudi2_o_end},
    {_binary___quantize_q8_1s_gaudi2_o_start, _binary___quantize_q8_1s_gaudi2_o_end},
    {_binary___k35_probe_gaudi2_o_start, _binary___k35_probe_gaudi2_o_end},
    {_binary___gemv_q4_k_lanes_tok4_gaudi2_o_start, _binary___gemv_q4_k_lanes_tok4_gaudi2_o_end},
    {_binary___gemv_q5_k_lanes_gaudi2_o_start, _binary___gemv_q5_k_lanes_gaudi2_o_end},
    {_binary___gemv_q5_k_lanes_tok4_gaudi2_o_start, _binary___gemv_q5_k_lanes_tok4_gaudi2_o_end},
    {_binary___gemv_iq4_xs_lanes_gaudi2_o_start, _binary___gemv_iq4_xs_lanes_gaudi2_o_end},
    {_binary___gemv_iq4_xs_lanes_tok4_gaudi2_o_start, _binary___gemv_iq4_xs_lanes_tok4_gaudi2_o_end},
    {_binary___gdn_block_f32_gaudi2_o_start, _binary___gdn_block_f32_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_splitk4_tok1_gaudi2_o_start, _binary___gemv_q8_0_lanes_splitk4_tok1_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_splitk4_tok2_gaudi2_o_start, _binary___gemv_q8_0_lanes_splitk4_tok2_gaudi2_o_end},
    {_binary___gemv_q6_k_lanes_tok2_gaudi2_o_start, _binary___gemv_q6_k_lanes_tok2_gaudi2_o_end},
    {_binary___concat_f32_gaudi2_o_start, _binary___concat_f32_gaudi2_o_end},
    {_binary___shuffle_transpose_f32_gaudi2_o_start, _binary___shuffle_transpose_f32_gaudi2_o_end},
    {_binary___gemv_f32_tok2_gaudi2_o_start, _binary___gemv_f32_tok2_gaudi2_o_end},
    {_binary___gemv_f32_tok4_gaudi2_o_start, _binary___gemv_f32_tok4_gaudi2_o_end},
    {_binary___gemv_q6_k_lanes_hoist_gaudi2_o_start, _binary___gemv_q6_k_lanes_hoist_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2_o_start, _binary___gemv_q8_0_lanes_splitk4_tok2_diet_gaudi2_o_end},
    // h85: the 4-column q6_K prefill body and its weight-index-walker diet
    {_binary___gemv_q6_k_tok4_uj2_gaudi2_o_start, _binary___gemv_q6_k_tok4_uj2_gaudi2_o_end},
    {_binary___gemv_q6_k_tok4_uj2_diet_gaudi2_o_start, _binary___gemv_q6_k_tok4_uj2_diet_gaudi2_o_end},
    // h100: the q8 split-K tok2 body with the activation-side K21 walker
    {_binary___gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2_o_start, _binary___gemv_q8_0_lanes_splitk4_tok2_adiet_gaudi2_o_end},
    // h104: the affine Q4_K gate/up pair (11 operands, 2*nrb work items)
    {_binary___gemv_q4_k_lanes_gu_gaudi2_o_start, _binary___gemv_q4_k_lanes_gu_gaudi2_o_end},
    // h109/K50(a): the Cephes exp + decay select FA body
    {_binary___flash_attn_ext_f32_cephes_gaudi2_o_start, _binary___flash_attn_ext_f32_cephes_gaudi2_o_end},
    // h112: the affine Q5_K gate/up pair (same 11 operands, one-byte w_q)
    {_binary___gemv_q5_k_lanes_gu_gaudi2_o_start, _binary___gemv_q5_k_lanes_gu_gaudi2_o_end},
    // h113/K50(b): the Cephes base with the 2-chain tile body at decode
    {_binary___flash_attn_ext_f32_chains2_gaudi2_o_start, _binary___flash_attn_ext_f32_chains2_gaudi2_o_end},
    // h115/D16: the dense ADD with the tail group predicated
    {_binary___add_f32_tail_gaudi2_o_start, _binary___add_f32_tail_gaudi2_o_end},
    // h133: the f16 token-tile prefill GEMM (K2_N=8, rows in lanes)
    {_binary___gemm_f16_wide_tok_gaudi2_o_start, _binary___gemm_f16_wide_tok_gaudi2_o_end},
    // h139: the GDN unroll-8 body (own ELF; the shipped body stays the A/B control)
    {_binary___gated_delta_net_f32_uj8_gaudi2_o_start, _binary___gated_delta_net_f32_uj8_gaudi2_o_end},
    // h140: the narrow f16 GEMV body (f16 weights, f32 activation)
    {_binary___gemv_f16_gaudi2_o_start, _binary___gemv_f16_gaudi2_o_end},
    // h155/W-A: wide-descriptor scalar-load broadcast + SHUFFLE mint chain
    {_binary___bc_probe_gaudi2_o_start, _binary___bc_probe_gaudi2_o_end},
    // h155/W-B: the q8_0 decode GEMV with the packed activation broadcast
    {_binary___gemv_q8_0_lanes_bc_gaudi2_o_start, _binary___gemv_q8_0_lanes_bc_gaudi2_o_end},
    // h156/W-D: the 4-column prefill tile with the same packed broadcast
    {_binary___gemv_q8_0_lanes_tok4_bc_gaudi2_o_start, _binary___gemv_q8_0_lanes_tok4_bc_gaudi2_o_end},
    // h192: the strided RMS norm (2-axis {ne1, ne2} index space). Own ELF so
    // the shipped one-axis body stays the A/B control and the two blobs are
    // provably distinct (h79's hard-coded-blob lesson).
    {_binary___rms_norm_f32_strided_gaudi2_o_start, _binary___rms_norm_f32_strided_gaudi2_o_end},
    // h299: the packed conv-state copy (view base + squeeze store). Own ELF so
    // the shipped copy_f32 body remains the A/B control by name.
    {_binary___copy_packed_f32_gaudi2_o_start, _binary___copy_packed_f32_gaudi2_o_end},
    // h481: the Q4_0 GEMV with the bias epilogue. Own ELF so the shipped
    // gemv_q4_0_zp two-launch chain stays the A/B control.
    {_binary___gemv_q4_0_bias_gaudi2_o_start, _binary___gemv_q4_0_bias_gaudi2_o_end},
    // h889/L8: rms_norm with the per-channel scale fused into its epilogue.
    // Own ELF so the shipped rms_norm_f32 + mul_f32 two-launch chain stays the
    // A/B control.
    {_binary___rms_norm_scale_f32_gaudi2_o_start, _binary___rms_norm_scale_f32_gaudi2_o_end},
    // h1005: the bias-only epilogue on the shipped blk128 decode body (own ELF;
    // gemv_q4_0_blk128shuf and gemv_q4_0_bias stay the A/B controls by name).
    {_binary___gemv_q4_0_blk128bias_gaudi2_o_start, _binary___gemv_q4_0_blk128bias_gaudi2_o_end},
    // h1213: the 10 op-bitten shipped kernels glued through the enum harness.
    {_binary___cast_f32_to_bf16_gaudi2_o_start, _binary___cast_f32_to_bf16_gaudi2_o_end},
    {_binary___cast_f32_to_f16_gaudi2_o_start, _binary___cast_f32_to_f16_gaudi2_o_end},
    {_binary___cast_f16_to_f32_gaudi2_o_start, _binary___cast_f16_to_f32_gaudi2_o_end},
    {_binary___add_bcast_f32_gaudi2_o_start, _binary___add_bcast_f32_gaudi2_o_end},
    {_binary___copy_packed_f32_sqz0probe_gaudi2_o_start, _binary___copy_packed_f32_sqz0probe_gaudi2_o_end},
    {_binary___gemv_mxfp4_lanes_tok4_gaudi2_o_start, _binary___gemv_mxfp4_lanes_tok4_gaudi2_o_end},
    {_binary___gemv_q4_0_lanes_gu_gaudi2_o_start, _binary___gemv_q4_0_lanes_gu_gaudi2_o_end},
    {_binary___gemv_q4_0_lanes_tok4_gaudi2_o_start, _binary___gemv_q4_0_lanes_tok4_gaudi2_o_end},
    {_binary___gemv_q4_0_lanes_tok_zw4_gaudi2_o_start, _binary___gemv_q4_0_lanes_tok_zw4_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_gu_gaudi2_o_start, _binary___gemv_q8_0_lanes_gu_gaudi2_o_end},
    // h1234: the blk128 decode body with the scale read from the plane
    {_binary___gemv_q4_0_blk128shuf_xp_gaudi2_o_start, _binary___gemv_q4_0_blk128shuf_xp_gaudi2_o_end},
    // h1237: the reader-only blk128 decode body (one x_d tensor row per 64
    // blocks + a lane broadcast; the shipped packer's plane). OWN blob: a twin
    // that hard-codes the shipped or xp blob proves nothing.
    {_binary___gemv_q4_0_blk128shuf_xr_gaudi2_o_start, _binary___gemv_q4_0_blk128shuf_xr_gaudi2_o_end},
    // h1245: the xp pair's producer, the shipped packer (its control arm) and
    // the zero-point Q4_0 lanes body -- each its OWN blob.
    {_binary___quantize_q8_1_pack_xp_gaudi2_o_start, _binary___quantize_q8_1_pack_xp_gaudi2_o_end},
    {_binary___quantize_q8_1_pack_gaudi2_o_start, _binary___quantize_q8_1_pack_gaudi2_o_end},
    {_binary___gemv_q4_0_zp_gaudi2_o_start, _binary___gemv_q4_0_zp_gaudi2_o_end},
    // h1239 item 3: the reader-only FUSED residual body (the bias body's five
    // operands, x_d read as a 64-lane tensor row per 64 blocks). OWN blob: the
    // shipped fused body stays the A/B control by name.
    {_binary___gemv_q4_0_blk128bias_xr_gaudi2_o_start, _binary___gemv_q4_0_blk128bias_xr_gaudi2_o_end},
    // h1254: the reader-only Q6_K decode body (x_d read as a 64-lane tensor row
    // per 64 blocks). OWN blob: the shipped q6_K body stays the A/B control.
    {_binary___gemv_q6_k_lanes_c_gaudi2_o_start, _binary___gemv_q6_k_lanes_c_gaudi2_o_end},
    // h1260: the wide-act GEMV pair and the softplus / SSM-conv bodies
    {_binary___gemv_f16a_gaudi2_o_start, _binary___gemv_f16a_gaudi2_o_end},
    {_binary___gemv_q4_0_bias_splp_gaudi2_o_start, _binary___gemv_q4_0_bias_splp_gaudi2_o_end},
    {_binary___ssm_conv_f32_gaudi2_o_start, _binary___ssm_conv_f32_gaudi2_o_end},
    // h1269: twins 9-11 -- the Q8_0 gate/up hoist, the delta tower's rb16 body,
    // and the fused GDN block body.
    {_binary___gemv_q8_0_lanes_gu_hoist_gaudi2_o_start, _binary___gemv_q8_0_lanes_gu_hoist_gaudi2_o_end},
    {_binary___gated_delta_net_f32_rb16_gaudi2_o_start, _binary___gated_delta_net_f32_rb16_gaudi2_o_end},
    {_binary___gated_delta_net_f32_fused_gaudi2_o_start, _binary___gated_delta_net_f32_fused_gaudi2_o_end},
    // h1264 item 0: the const-x timing control (xs = 1.0, no x_d load). Own blob.
    {_binary___gemv_q8_0_lanes_const_gaudi2_o_start, _binary___gemv_q8_0_lanes_const_gaudi2_o_end},
    // h1264 item 2: the reader-only C form (x_d read as a tensor row). Own blob.
    {_binary___gemv_q8_0_lanes_c_gaudi2_o_start, _binary___gemv_q8_0_lanes_c_gaudi2_o_end},
    // h1413: the Q8_0 decode in-plane probe bodies (own blobs; sim-tested, not
    // dispatched by default).
    {_binary___gemv_q8_0_lanes_xp_gaudi2_o_start, _binary___gemv_q8_0_lanes_xp_gaudi2_o_end},
    {_binary___gemv_q8_0_lanes_xdp_gaudi2_o_start, _binary___gemv_q8_0_lanes_xdp_gaudi2_o_end},
    // h1422: the BF16 rows-per-item decode GEMV bodies (own blobs).
    {_binary___gemv_bf16a_r2_gaudi2_o_start, _binary___gemv_bf16a_r2_gaudi2_o_end},
    {_binary___gemv_bf16a_r6_gaudi2_o_start, _binary___gemv_bf16a_r6_gaudi2_o_end},
    // h1422 Job 2: the unrolled cast bodies (own blobs).
    {_binary___cast_f16_to_f32_u4_gaudi2_o_start, _binary___cast_f16_to_f32_u4_gaudi2_o_end},
    {_binary___cast_f32_to_bf16_u2_gaudi2_o_start, _binary___cast_f32_to_bf16_u2_gaudi2_o_end},
    // Step 1: rows-per-item f32 / f16 / f16a decode GEMV bodies (own blobs).
    {_binary___gemv_f32_r6_gaudi2_o_start, _binary___gemv_f32_r6_gaudi2_o_end},
    {_binary___gemv_f16_r2_gaudi2_o_start, _binary___gemv_f16_r2_gaudi2_o_end},
    {_binary___gemv_f16a_r2_gaudi2_o_start, _binary___gemv_f16a_r2_gaudi2_o_end},
    {_binary___gemv_f16a_r6_gaudi2_o_start, _binary___gemv_f16a_r6_gaudi2_o_end},
    // h1440 Item 2 / h1441: the exact sigmoid, the fused HC combine and the
    // scalar-broadcast MUL (own blobs; sim-tested, gate-dispatched).
    {_binary___sigmoid_exact_f32_gaudi2_o_start, _binary___sigmoid_exact_f32_gaudi2_o_end},
    {_binary___dsv4_hc_post_f32_gaudi2_o_start, _binary___dsv4_hc_post_f32_gaudi2_o_end},
    {_binary___mul_f32_scalar_bcast_gaudi2_o_start, _binary___mul_f32_scalar_bcast_gaudi2_o_end},
    {_binary___mul_f32_dim0_bcast_gaudi2_o_start, _binary___mul_f32_dim0_bcast_gaudi2_o_end},
    // h1443: the bit-exact scalar multiply (own blob; sim-tested, gate-dispatched).
    {_binary___scale_f32_exact_gaudi2_o_start, _binary___scale_f32_exact_gaudi2_o_end},
    // h1479 L3: the decode conv-update body (own blob; sim-tested, gate-dispatched).
    {_binary___ssm_conv_update_f32_gaudi2_o_start, _binary___ssm_conv_update_f32_gaudi2_o_end},
    // h1485: the bit-exact SiLU of the conv output (own blob; sim-tested, gate-dispatched).
    {_binary___silu_exact_f32_gaudi2_o_start, _binary___silu_exact_f32_gaudi2_o_end},
};

const char kernel_names[GGML_GAUDI2_KERNEL_COUNT][tpc_lib_api::MAX_NODE_NAME] = {
    "ggml_add_f32_gaudi2",
    "ggml_gemv_f32_gaudi2",
    "ggml_gemv_f32_r2_gaudi2",
    "ggml_gemv_f32_r4_gaudi2",
    "ggml_quantize_q8_1_gaudi2",
    "ggml_gemv_q4_0_lanes_gaudi2",
    "ggml_gemv_q8_0_lanes_gaudi2",
    "ggml_gemv_mxfp4_lanes_gaudi2",
    "ggml_mul_f32_gaudi2",
    "ggml_rms_norm_f32_gaudi2",
    "ggml_swiglu_f32_gaudi2",
    "ggml_rope_f32_gaudi2",
    "ggml_set_rows_f16_gaudi2",
    "ggml_set_rows_f32_gaudi2",
    "ggml_shuf_probe_gaudi2",
    "ggml_flash_attn_ext_f32_gaudi2",
    "ggml_x2_probe_gaudi2",
    "ggml_gemv_q8_0_lanes_splitk4",
    "ggml_reduce_splitk",
    "ggml_unpack_probe_gaudi2",
    "ggml_gemv_q8_0_lanes_tok4",
    "ggml_scale_f32_gaudi2",
    "ggml_unary_silu_gaudi2",
    "ggml_unary_sigmoid_gaudi2",
    "ggml_unary_softplus_gaudi2",
    "ggml_bf16_probe_gaudi2",
    "ggml_s4_probe",
    "ggml_ld_probe",
    "ggml_get_rows_f32",
    "ggml_copy_f32_gaudi2",
    "ggml_gated_delta_net_f32_gaudi2",
    "ggml_gemv_q6_k_lanes",
    "ggml_gemv_q4_k_lanes",
    "ggml_quantize_q8_1s",
    "ggml_k35_probe",
    "ggml_gemv_q4_k_lanes_tok4",
    "ggml_gemv_q5_k_lanes",
    "ggml_gemv_q5_k_lanes_tok4",
    "ggml_gemv_iq4_xs_lanes",
    "ggml_gemv_iq4_xs_lanes_tok4",
    "ggml_gdn_block_f32_gaudi2",
    "ggml_gemv_q8_0_lanes_splitk4_tok1",
    "ggml_gemv_q8_0_lanes_splitk4_tok2",
    "ggml_gemv_q6_k_lanes_tok2",
    "ggml_concat_f32_gaudi2",
    "ggml_shuffle_transpose_f32_gaudi2",
    "ggml_gemv_f32_tok2_gaudi2",
    "ggml_gemv_f32_tok4_gaudi2",
    "ggml_gemv_q6_k_lanes_hoist",
    "ggml_gemv_q8_0_lanes_splitk4_tok2_diet",
    "ggml_gemv_q6_k_tok4_uj2",
    "ggml_gemv_q6_k_tok4_uj2_diet",
    "ggml_gemv_q8_0_lanes_splitk4_tok2_adiet",
    "ggml_gemv_q4_k_lanes_gu",
    "ggml_flash_attn_ext_f32_cephes",
    "ggml_gemv_q5_k_lanes_gu",
    "ggml_flash_attn_ext_f32_chains2",
    "ggml_add_f32_tail",
    "ggml_gemm_f16_wide_tok_gaudi2",
    "ggml_gated_delta_net_f32_uj8_gaudi2",
    "ggml_gemv_f16",
    "ggml_bc_probe_gaudi2",
    "ggml_gemv_q8_0_lanes_bc",
    "ggml_gemv_q8_0_lanes_tok4_bc",
    // h192: the strided RMS norm (2-axis {ne1, ne2} index space, element
    // strides on dims 1-2; the shipped one-axis ELF stays the control)
    "ggml_rms_norm_f32_strided_gaudi2",
    // h299: the packed conv-state copy
    "ggml_copy_packed_f32_gaudi2",
    // h481: the Q4_0 GEMV with the bias epilogue
    "ggml_gemv_q4_0_bias_gaudi2",
    // h889/L8: rms_norm with the per-channel scale fused into its epilogue
    "ggml_rms_norm_scale_f32_gaudi2",
    // h1005: the bias-only epilogue on the shipped blk128 decode body
    "ggml_gemv_q4_0_blk128bias_gaudi2",
    // h1213: the 10 op-bitten shipped kernels glued through the enum harness
    "ggml_cast_f32_to_bf16",
    "ggml_cast_f32_to_f16",
    "ggml_cast_f16_to_f32",
    "ggml_add_bcast_f32",
    "ggml_copy_packed_f32_sqz0probe",
    "ggml_gemv_mxfp4_lanes_tok4",
    "ggml_gemv_q4_0_lanes_gu",
    "ggml_gemv_q4_0_lanes_tok4",
    "ggml_gemv_q4_0_lanes_tok_zw4",
    "ggml_gemv_q8_0_lanes_gu",
    // h1234: the blk128 decode body with the scale read from the plane
    "ggml_gemv_q4_0_blk128shuf_xp_gaudi2",
    // h1237: the reader-only blk128 decode body (x_d read as a tensor row)
    "ggml_gemv_q4_0_blk128shuf_xr_gaudi2",
    // h1245: the two PACK=1 packers and the zero-point Q4_0 lanes body
    "ggml_quantize_q8_1_pack_xp_gaudi2",
    "ggml_quantize_q8_1_pack_gaudi2",
    "ggml_gemv_q4_0_zp_gaudi2",
    // h1239 item 3: the reader-only fused residual body (x_d read as a tensor row)
    "ggml_gemv_q4_0_blk128bias_xr_gaudi2",
    // h1254: the reader-only Q6_K decode body (x_d read as a tensor row)
    "ggml_gemv_q6_k_lanes_c",
    // h1260: the wide-act GEMV pair and the softplus / SSM-conv bodies
    "ggml_gemv_f16a",
    "ggml_gemv_q4_0_bias_splp",
    "ggml_ssm_conv_f32",
    // h1269: twins 9-11
    "ggml_gemv_q8_0_lanes_gu_hoist",
    "ggml_gated_delta_net_f32_rb16",
    "ggml_gated_delta_net_f32_fused",
    // h1264 item 0: the const-x timing control
    "ggml_gemv_q8_0_lanes_const",
    // h1264 item 2: the reader-only C form
    "ggml_gemv_q8_0_lanes_c",
    // h1413: the Q8_0 decode in-plane probe bodies
    "ggml_gemv_q8_0_lanes_xp",
    "ggml_gemv_q8_0_lanes_xdp",
    // h1422: the BF16 rows-per-item decode GEMV bodies
    "ggml_gemv_bf16a_r2",
    "ggml_gemv_bf16a_r6",
    // h1422 Job 2: the unrolled cast bodies
    "ggml_cast_f16_to_f32_u4",
    "ggml_cast_f32_to_bf16_u2",
    // Step 1: rows-per-item f32 / f16 / f16a decode GEMV bodies
    "ggml_gemv_f32_r6_gaudi2",
    "ggml_gemv_f16_r2",
    "ggml_gemv_f16a_r2",
    "ggml_gemv_f16a_r6",
    // h1440 Item 2 / h1441: the exact sigmoid, fused HC combine, scalar-broadcast MUL
    "ggml_sigmoid_exact_f32",
    "ggml_dsv4_hc_post_f32",
    "ggml_mul_f32_scalar_bcast",
    "ggml_mul_f32_dim0_bcast",
    // h1443: the bit-exact scalar multiply
    "ggml_scale_f32_exact",
    // h1479 L3: the decode conv-update body
    "ggml_ssm_conv_update_f32",
    // h1485: the bit-exact SiLU of the conv output
    "ggml_silu_exact_f32",
};

// ---- shared helpers -------------------------------------------------------

bool validate_2in_1out(const tpc_lib_api::HabanaKernelParams * in_defs,
                       tpc_lib_api::TensorDataType             dtype_in,
                       tpc_lib_api::TensorDataType             dtype_w,
                       tpc_lib_api::TensorDataType             dtype_out) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2) {
        return false;
    }
    if (in_defs->outputTensorNr != 1) {
        return false;
    }
    if (in_defs->inputTensors[0].geometry.dataType != dtype_in ||
        in_defs->inputTensors[1].geometry.dataType != dtype_w ||
        in_defs->outputTensors[0].geometry.dataType != dtype_out) {
        return false;
    }
    return true;
}

// vectorized dim0: 64 elements per index-space value, f(i) = 64*i + [0, 63]
void map_dim0_vec64(tpc_lib_api::TensorAccessPattern & p) {
    p.mapping[0].indexSpaceDim = 0;
    p.mapping[0].a             = 64;
    p.mapping[0].start_b       = 0;
    p.mapping[0].end_b         = 63;
}

// constant full-range dim: every work point touches [0, size-1]
void map_dim_const(tpc_lib_api::TensorAccessPattern & p, int dim, uint64_t size) {
    p.mapping[dim].indexSpaceDim = 0;  // unused when a == 0
    p.mapping[dim].a             = 0;
    p.mapping[dim].start_b       = 0;
    p.mapping[dim].end_b         = (float) size - 1;
}

tpc_lib_api::GlueCodeReturn copy_elf(const blob &                     b,
                                     tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    const unsigned isa_size = (unsigned) (b.end - b.start);
    if (out_defs->kernel.elfSize < isa_size) {
        out_defs->kernel.elfSize = isa_size;
        return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    }
    memcpy(out_defs->kernel.kernelElf, b.start, isa_size);
    out_defs->kernel.elfSize = isa_size;
    return tpc_lib_api::GLUE_SUCCESS;
}

// ---- per-kernel instantiation --------------------------------------------

tpc_lib_api::GlueCodeReturn instantiate_add_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                uint32_t                                 kernel) {
    using namespace tpc_lib_api;
    if (!validate_2in_1out(in_defs, DATA_F32, DATA_F32, DATA_F32)) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != in_defs->inputTensors[1].geometry.maxSizes[0] ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != in_defs->inputTensors[0].geometry.maxSizes[0]) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    const uint64_t n = in_defs->outputTensors[0].geometry.maxSizes[0];

    out_defs->indexSpaceRank    = 5;
    out_defs->indexSpaceGeometry[0] = (n + 63) / 64;  // 64 f32 lanes per work point
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = in_defs->outputTensors[0].geometry.maxSizes[d];
    }

    map_dim0_vec64(out_defs->inputTensorAccessPattern[0]);
    map_dim0_vec64(out_defs->inputTensorAccessPattern[1]);
    map_dim0_vec64(out_defs->outputTensorAccessPattern[0]);

    return copy_elf(blobs[kernel], out_defs);
}

// qwen3.5 hybrid ladder: flat 1-D f32 elementwise kernels. SCALE carries a
// {1} factor as its second input; the unary ops only take the operand. Both
// are add_f32's geometry — one work point per 64 f32 lanes.
tpc_lib_api::GlueCodeReturn instantiate_flat_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                 uint32_t kernel, bool has_scalar) {
    using namespace tpc_lib_api;
    const uint32_t n_in = has_scalar ? 2u : 1u;
    if (in_defs->inputTensorNr != n_in || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (uint32_t i = 0; i < n_in; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    if (in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t n = in_defs->outputTensors[0].geometry.maxSizes[0];
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != n) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (has_scalar && in_defs->inputTensors[1].geometry.maxSizes[0] != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = (n + 63) / 64;  // 64 f32 lanes per work point
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    map_dim0_vec64(out_defs->inputTensorAccessPattern[0]);
    if (has_scalar) {
        map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 1);
    }
    map_dim0_vec64(out_defs->outputTensorAccessPattern[0]);

    return copy_elf(blobs[kernel], out_defs);
}

tpc_lib_api::GlueCodeReturn instantiate_scale_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                  tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_flat_f32(in_defs, out_defs, GGML_GAUDI2_KERNEL_SCALE_F32, /*has_scalar*/ true);
}

tpc_lib_api::GlueCodeReturn instantiate_unary_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                 uint32_t kernel) {
    return instantiate_flat_f32(in_defs, out_defs, kernel, /*has_scalar*/ false);
}

// h1441: the fused hyper-connection combine (GGML_OP_DSV4_HC_POST, comb ==
// nullptr; kernels/dsv4_hc_post_f32_gaudi2.c).
//   in  x        {n_embd, n_tok}       f32
//       post     {hc, n_tok}           f32
//       residual {n_embd, hc, n_tok}   f32
//   out out      {n_embd, hc, n_tok}   f32
// Index space: dim0 = ceil(n_embd / 64) 64-lane blocks along e, dim1 = hc,
// dim2 = n_tok. The kernel's coordinates are {base, t} on x, {h, t} on post
// and {base, h, t} on residual/out; the access patterns match the launcher's
// desc_hc_post() operands (gaudi-ops.cpp).
tpc_lib_api::GlueCodeReturn instantiate_dsv4_hc_post_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                         tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 3 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 3; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    if (in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t ne  = in_defs->inputTensors[0].geometry.maxSizes[0];  // n_embd (x)
    const uint64_t ntx = in_defs->inputTensors[0].geometry.maxSizes[1];
    const uint64_t hc  = in_defs->inputTensors[1].geometry.maxSizes[0];  // hc (post)
    const uint64_t ntp = in_defs->inputTensors[1].geometry.maxSizes[1];
    const uint64_t ner = in_defs->inputTensors[2].geometry.maxSizes[0];  // residual
    const uint64_t hcr = in_defs->inputTensors[2].geometry.maxSizes[1];
    const uint64_t ntr = in_defs->inputTensors[2].geometry.maxSizes[2];
    const uint64_t neo = in_defs->outputTensors[0].geometry.maxSizes[0];  // out
    const uint64_t hco = in_defs->outputTensors[0].geometry.maxSizes[1];
    const uint64_t nto = in_defs->outputTensors[0].geometry.maxSizes[2];
    if (ne == 0 || hc == 0 || ntr == 0 || ntx != ntr || ntp != ntr || ner != ne || hcr != hc ||
        neo != ne || hco != hc || nto != ntr) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = (uint32_t) ((ne + 63) / 64);
    out_defs->indexSpaceGeometry[1] = (uint32_t) hc;
    out_defs->indexSpaceGeometry[2] = (uint32_t) ntr;
    out_defs->indexSpaceGeometry[3] = 1;
    out_defs->indexSpaceGeometry[4] = 1;

    // x {ne, nt}: 64-lane block along dim0 (index space 0), token along dim1
    // (index space 2).
    TensorAccessPattern & px = out_defs->inputTensorAccessPattern[0];
    px.mapping[0].indexSpaceDim = 0;
    px.mapping[0].a             = 64;
    px.mapping[0].start_b       = 0;
    px.mapping[0].end_b         = 63;
    px.mapping[1].indexSpaceDim = 2;
    px.mapping[1].a             = 1;
    px.mapping[1].start_b       = 0;
    px.mapping[1].end_b         = 0;

    // post {hc, nt}: head along dim0 (index space 1), token along dim1
    // (index space 2).
    TensorAccessPattern & pp = out_defs->inputTensorAccessPattern[1];
    pp.mapping[0].indexSpaceDim = 1;
    pp.mapping[0].a             = 1;
    pp.mapping[0].start_b       = 0;
    pp.mapping[0].end_b         = 0;
    pp.mapping[1].indexSpaceDim = 2;
    pp.mapping[1].a             = 1;
    pp.mapping[1].start_b       = 0;
    pp.mapping[1].end_b         = 0;

    // residual / out {ne, hc, nt}: 64-lane block along dim0, head along dim1,
    // token along dim2.
    for (int t = 0; t < 2; t++) {
        TensorAccessPattern & p = t == 0 ? out_defs->inputTensorAccessPattern[2]
                                         : out_defs->outputTensorAccessPattern[0];
        p.mapping[0].indexSpaceDim = 0;
        p.mapping[0].a             = 64;
        p.mapping[0].start_b       = 0;
        p.mapping[0].end_b         = 63;
        p.mapping[1].indexSpaceDim = 1;
        p.mapping[1].a             = 1;
        p.mapping[1].start_b       = 0;
        p.mapping[1].end_b         = 0;
        p.mapping[2].indexSpaceDim = 2;
        p.mapping[2].a             = 1;
        p.mapping[2].start_b       = 0;
        p.mapping[2].end_b         = 0;
    }

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_DSV4_HC_POST_F32], out_defs);
}

// h1443: the dim0-broadcast multiply (GGML_OP_MUL, a {n, k} * b {1, k}):
//   in  a {n, k} f32   in b {1, k} f32   out {n, k} f32
// Index space: dim0 = ceil(n / 64) 64-lane blocks along a's dim0, dim1 = k
// (one b[0, j] scalar per column j). The access patterns match the launcher's
// dense in()/out() operands (gaudi-ops.cpp desc_mul_dim0).
tpc_lib_api::GlueCodeReturn instantiate_mul_f32_dim0_bcast(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                           tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (!validate_2in_1out(in_defs, DATA_F32, DATA_F32, DATA_F32)) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t n = in_defs->inputTensors[0].geometry.maxSizes[0];  // n_embd (a)
    const uint64_t k = in_defs->inputTensors[0].geometry.maxSizes[1];  // n_expert_used
    if (n == 0 || k == 0 || in_defs->inputTensors[1].geometry.maxSizes[0] != 1 ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != k ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != n ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != k) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = (uint32_t) ((n + 63) / 64);
    out_defs->indexSpaceGeometry[1] = (uint32_t) k;
    out_defs->indexSpaceGeometry[2] = 1;
    out_defs->indexSpaceGeometry[3] = 1;
    out_defs->indexSpaceGeometry[4] = 1;

    // a / out {n, k}: 64-lane block along dim0 (index space 0), column along
    // dim1 (index space 1).
    for (int t = 0; t < 2; t++) {
        TensorAccessPattern & p = t == 0 ? out_defs->inputTensorAccessPattern[0]
                                         : out_defs->outputTensorAccessPattern[0];
        p.mapping[0].indexSpaceDim = 0;
        p.mapping[0].a             = 64;
        p.mapping[0].start_b       = 0;
        p.mapping[0].end_b         = 63;
        p.mapping[1].indexSpaceDim = 1;
        p.mapping[1].a             = 1;
        p.mapping[1].start_b       = 0;
        p.mapping[1].end_b         = 0;
    }

    // b {1, k}: the degenerate dim0 is constant, dim1 is the column j.
    TensorAccessPattern & pb = out_defs->inputTensorAccessPattern[1];
    map_dim_const(pb, 0, 1);
    pb.mapping[1].indexSpaceDim = 1;
    pb.mapping[1].a             = 1;
    pb.mapping[1].start_b       = 0;
    pb.mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_MUL_F32_DIM0_BCAST], out_defs);
}

tpc_lib_api::GlueCodeReturn instantiate_gemv(const tpc_lib_api::HabanaKernelParams * in_defs,
                                             tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                             uint32_t                               kernel) {
    using namespace tpc_lib_api;
    const bool bf16 = kernel == GGML_GAUDI2_KERNEL_GEMV_BF16A_R2 ||
                      kernel == GGML_GAUDI2_KERNEL_GEMV_BF16A_R6;
    const bool f16  = kernel == GGML_GAUDI2_KERNEL_GEMV_F16 || kernel == GGML_GAUDI2_KERNEL_GEMV_F16_R2 ||
                      kernel == GGML_GAUDI2_KERNEL_GEMV_F16A || kernel == GGML_GAUDI2_KERNEL_GEMV_F16A_R2 ||
                      kernel == GGML_GAUDI2_KERNEL_GEMV_F16A_R6;
    // h1260: the `a` variants take a 16-bit ACTIVATION too (K15 wide MAC);
    // the f32-activation bodies keep their DATA_F32 first operand.
    const bool act16 = kernel == GGML_GAUDI2_KERNEL_GEMV_F16A || kernel == GGML_GAUDI2_KERNEL_GEMV_F16A_R2 ||
                       kernel == GGML_GAUDI2_KERNEL_GEMV_F16A_R6 || bf16;
    // rows per work item: the rows-per-item f32 / f16 / f16a / bf16 families.
    const uint32_t rows = kernel == GGML_GAUDI2_KERNEL_GEMV_F32_R2 ? 2u
                        : kernel == GGML_GAUDI2_KERNEL_GEMV_F32_R4 ? 4u
                        : kernel == GGML_GAUDI2_KERNEL_GEMV_F32_R6 ? 6u
                        : kernel == GGML_GAUDI2_KERNEL_GEMV_BF16A_R2 ? 2u
                        : kernel == GGML_GAUDI2_KERNEL_GEMV_BF16A_R6 ? 6u
                        : kernel == GGML_GAUDI2_KERNEL_GEMV_F16_R2 ? 2u
                        : kernel == GGML_GAUDI2_KERNEL_GEMV_F16A_R2 ? 2u
                        : kernel == GGML_GAUDI2_KERNEL_GEMV_F16A_R6 ? 6u
                                                                    : 1u;
    const TensorDataType w_dt  = bf16 ? DATA_BF16 : (f16 ? DATA_F16 : DATA_F32);
    const TensorDataType a_dt  = act16 ? w_dt : DATA_F32;
    if (!validate_2in_1out(in_defs, a_dt, w_dt, DATA_F32)) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k  = in_defs->inputTensors[1].geometry.maxSizes[0];  // weight dim0
    const uint64_t n  = in_defs->inputTensors[1].geometry.maxSizes[1];  // weight dim1 = rows
    const uint64_t nc = in_defs->outputTensors[0].geometry.maxSizes[1]; // columns (K16)

    // geometry sanity: activation and output are {K,nc} / {N,nc} with the same
    // column count (K16: index-space dim1 = batch tokens; 1 for decode)
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != n ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != nc) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank    = 5;
    out_defs->indexSpaceGeometry[0] = (n + rows - 1) / rows;  // h1422: one work point per R output rows
    out_defs->indexSpaceGeometry[1] = nc;  // ... over every column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // activation {K,nc}: whole K per work point (constant range), column
    // selected by index-space dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;

    // weight {K,N}: whole K, rows [i*R, i*R + R - 1] selected by index
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, k);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = rows;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = rows - 1;

    // output {N,nc}: R consecutive elements per work point per column
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = rows;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = rows - 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[kernel], out_defs);
}

// h133: f16 token-tile prefill GEMM. Operands (the dispatch's tensor order):
//   activation {K, nc} f16   (the f32 activation cast once into scratch)
//   weight     {N, K} f16    (N-fastest repack, dim0 = rows contiguous)
//   output     {N, nc} f32
// Index space: dim0 = ceil(N/128) row blocks, dim1 = ceil(nc/K2_N) column
// tiles, K2_N = 8. The kernel loops k inside each (row block, column tile).
// The dispatch gates N % 128 == 0 and nc % 8 == 0, so no tail predicate exists.
tpc_lib_api::GlueCodeReturn instantiate_gemm_f16(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                 uint32_t                                 kernel) {
    using namespace tpc_lib_api;
    if (!validate_2in_1out(in_defs, DATA_F16, DATA_F16, DATA_F32)) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t n  = in_defs->inputTensors[1].geometry.maxSizes[0];  // weight dim0 = rows
    const uint64_t k  = in_defs->inputTensors[1].geometry.maxSizes[1];  // weight dim1 = K
    const uint64_t nc = in_defs->inputTensors[0].geometry.maxSizes[1];  // columns

    // geometry sanity: activation {K,nc}, weight {N,K}, output {N,nc}
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != n ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != nc) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    constexpr uint64_t row_block = 128;
    constexpr uint64_t k2_n      = 8;

    out_defs->indexSpaceRank       = 5;
    out_defs->indexSpaceGeometry[0] = (n + row_block - 1) / row_block;
    out_defs->indexSpaceGeometry[1] = (nc + k2_n - 1) / k2_n;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // activation {K,nc}: whole K per work point; column tile = index dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = k2_n;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = (float) k2_n - 1;

    // weight {N,K}: 128 rows per work point, whole K
    out_defs->inputTensorAccessPattern[1].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[1].mapping[0].a             = row_block;
    out_defs->inputTensorAccessPattern[1].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[0].end_b         = (float) row_block - 1;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 1, k);

    // output {N,nc}: 128 rows x K2_N columns per work point
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = row_block;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = (float) row_block - 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = k2_n;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = (float) k2_n - 1;

    return copy_elf(blobs[kernel], out_defs);
}

// K19: MXFP4 GEMV. Same planes as Q4_0 except the scale plane is f32 (E8M0's
// 2^(e-128) can leave fp16's range and the kernel consumes f32 directly), plus
// the 256-byte E2M1 decode table.
//   in  x_q {K, n} i8, x_d {K/32, n} f32, w_q {(K/2)*N_pad} i8 (flat),
//       w_d {N_pad, K/32} f32, lut {256} u8
//   out out {N, n} f32
// One work point per (256-row block, column).
//
// K38 rides the same geometry: IQ4_XS has the same packed plane and a f32
// (signed) scale plane, and its table is just the LUT operand's contents. Only
// the blob differs, so the caller picks the ELF.
tpc_lib_api::GlueCodeReturn instantiate_gemv_mxfp4(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                   tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                   uint32_t blob_idx = GGML_GAUDI2_KERNEL_GEMV_MXFP4) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 5 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F32 ||
        (in_defs->inputTensors[4].geometry.dataType != DATA_U8 &&
         in_defs->inputTensors[4].geometry.dataType != DATA_I8) ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns (K16)
    if (nb == 0 || k % 32 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != (k / 2) * n_pad ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != 256) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc} and x_d {nb,nc}: whole vectors per work point (scalar loads),
    // column selected by index-space dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) ((k / 2) * n_pad) - 1;

    // w_d {N_pad, nb}: whole block axis, 256 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 255;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nb);

    // lut: constant 256-byte table
    map_dim_const(out_defs->inputTensorAccessPattern[4], 0, 256);

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[blob_idx], out_defs);
}

// D1: Q6_K GEMV. Same operand form and geometry as the Q8_0 kernel (one byte
// per element, 256-row blocks, one work point per (block, column)); the only
// difference is the weight scale plane's block size -- 16 elements, ggml's
// Q6_K sub-scale granularity, so w_d is {N_pad, K/16} fp16 and holds d * scale.
// `kernel` selects the embedded ELF; the h79 hoist body has the identical
// operand geometry, so the same instantiation serves it with its own blob.
tpc_lib_api::GlueCodeReturn instantiate_gemv_q6_k(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                  tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                  uint32_t kernel = GGML_GAUDI2_KERNEL_GEMV_Q6_K) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 4 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t nsb   = k / 16;
    const uint64_t n_pad = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns (K16)
    if (k % 256 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != k * n_pad ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nsb) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc} and x_d {nb,nc}: whole vectors per work point (scalar loads),
    // column selected by index-space dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) (k * n_pad) - 1;

    // w_d {N_pad, K/16}: whole sub-block axis, 256 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 255;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nsb);

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[kernel], out_defs);
}

// D1: Q4_K GEMV — the affine type. Operand form is Q4_0's (packed nibbles, one
// byte per two elements of the same 32-element sub-block) plus two fp16 scale
// planes per (row, sub-block) and the activation's per-block SUM:
//   in  x_q {K, n} i8, x_d {K/32, n} f32, x_s {K/32, n} f32,
//       w_q {(K/2)*N_pad} i8 (flat), w_d {N_pad, K/32} f16, w_m {N_pad, K/32} f16
//   out out {N, n} f32
// One work point per (256-row block, column).
//
// K37 rides the same operand list: Q5_K is Q4_K's affine arithmetic with 5-bit
// codes, so x_q/x_d/x_s, the w_d/w_m scale+min planes and the output are
// identical. Only w_q widens from one packed byte per two elements to one byte
// per element, which is what `q5` selects.
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_k(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                  tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                  bool     q5       = false,
                                                  uint32_t blob_idx = GGML_GAUDI2_KERNEL_GEMV_Q4_K) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 6 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[4].geometry.dataType != DATA_F16 ||
        in_defs->inputTensors[5].geometry.dataType != DATA_F16 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[4].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns (K16)
    if (k % 256 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[2].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[3].geometry.maxSizes[0] != (q5 ? k * n_pad : (k / 2) * n_pad) ||
        in_defs->inputTensors[4].geometry.maxSizes[1] != nb ||
        in_defs->inputTensors[5].geometry.maxSizes[0] != n_pad ||
        in_defs->inputTensors[5].geometry.maxSizes[1] != nb) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc}, x_d {nb,nc} and x_s {nb,nc}: whole vectors per work point
    // (scalar loads), column selected by index-space dim1
    for (int t = 0; t < 3; t++) {
        map_dim_const(out_defs->inputTensorAccessPattern[t], 0,
                      t == 0 ? k : nb);
        out_defs->inputTensorAccessPattern[t].mapping[1].indexSpaceDim = 1;
        out_defs->inputTensorAccessPattern[t].mapping[1].a             = 1;
        out_defs->inputTensorAccessPattern[t].mapping[1].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[1].end_b         = 0;
    }

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = (float) ((k / 2) * n_pad) - 1;

    // w_d / w_m {N_pad, nb}: whole block axis, 256 rows per work point
    for (int t = 4; t <= 5; t++) {
        out_defs->inputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].a             = 256;
        out_defs->inputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].end_b         = 255;
        map_dim_const(out_defs->inputTensorAccessPattern[t], 1, nb);
    }

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[blob_idx], out_defs);
}

// h104: the affine Q4_K gate/up pair (h104 item 1) — both FFN halves in one
// launch. Same per-projection arithmetic as instantiate_gemv_q4_k; only the
// operand list doubles and the index space's dim0 doubles with it.
// h112: the SAME descriptor with `q5k=true` — Q5_K's w_q plane is one byte per
// element ({K, NP}) instead of two nibbles ({K/2, NP}); pass its own blob id,
// never the Q4_K one (h83's fall-through lesson).
//   in  x_q  {K, n}      i8    (shared activation)
//   in  x_d  {K/32, n}   f32   (shared activation scale)
//   in  x_s  {K/32, n}   f32   (shared activation block sums)
//   in  wq_a {K/2|K, NP} i8  \  wd_a {NP, K/32} f16  |  wm_a {NP, K/32} f16
//   in  wq_b {K/2|K, NP} i8  |  wd_b {NP, K/32} f16  |  wm_b {NP, K/32} f16
//   out out_a {N, n} f32  /     out_b {N, n} f32
// Index space dim0 = 2 * (NP/256): work items [0, nrb) run projection 0 (up)
// into out_a, [nrb, 2*nrb) projection 1 (gate) into out_b. The kernel derives
// the half and the within-half row block from rb itself, so every tensor keeps
// the single-projection access pattern (all kernel coordinates are absolute).
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_k_gu(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                     tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                     bool     q5k    = false,
                                                     uint32_t blob_idx = GGML_GAUDI2_KERNEL_GEMV_Q4_K_GU) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 9 || in_defs->outputTensorNr != 2) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const TensorDataType want[9] = {DATA_I8,  DATA_F32, DATA_F32,
                                    DATA_I8,  DATA_F16, DATA_F16,
                                    DATA_I8,  DATA_F16, DATA_F16};
    for (int t = 0; t < 9; t++) {
        if (in_defs->inputTensors[t].geometry.dataType != want[t]) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    if (in_defs->outputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[1].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[4].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];
    if (k % 256 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[2].geometry.maxSizes[1] != nc) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int t = 0; t < 2; t++) {
        const int base = 3 + 3 * t;
        if (in_defs->inputTensors[base + 0].geometry.maxSizes[0] != (q5k ? k : k / 2) * n_pad ||
            in_defs->inputTensors[base + 1].geometry.maxSizes[0] != n_pad ||
            in_defs->inputTensors[base + 1].geometry.maxSizes[1] != nb ||
            in_defs->inputTensors[base + 2].geometry.maxSizes[0] != n_pad ||
            in_defs->inputTensors[base + 2].geometry.maxSizes[1] != nb ||
            in_defs->outputTensors[t].geometry.maxSizes[0] != n ||
            in_defs->outputTensors[t].geometry.maxSizes[1] != nc) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = 2 * (n_pad / 256);  // half 0 up, half 1 gate
    out_defs->indexSpaceGeometry[1] = nc;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc}, x_d {nb,nc} and x_s {nb,nc}: whole vectors per work point
    for (int t = 0; t < 3; t++) {
        map_dim_const(out_defs->inputTensorAccessPattern[t], 0,
                      t == 0 ? k : nb);
        out_defs->inputTensorAccessPattern[t].mapping[1].indexSpaceDim = 1;
        out_defs->inputTensorAccessPattern[t].mapping[1].a             = 1;
        out_defs->inputTensorAccessPattern[t].mapping[1].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[1].end_b         = 0;
    }

    // six weight planes: w_q is a flat byte plane, w_d/w_m the {NP, nb} pair.
    // The pair index space is doubled in dim0, so the flat form is the only
    // one that describes both halves with one affine mapping — the kernel
    // addresses rows absolutely in both cases (see the kernel's row0).
    for (int t = 3; t < 9; t++) {
        const bool flat = ((t - 3) % 3) == 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].a             = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].end_b         =
            (float) (flat ? (q5k ? k : k / 2) * n_pad : n_pad * nb) - 1;
        map_dim_const(out_defs->inputTensorAccessPattern[t], 1, nb);
    }

    // out_a / out_b {N,nc}: same window shape as the single-projection output
    for (int t = 0; t < 2; t++) {
        out_defs->outputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->outputTensorAccessPattern[t].mapping[0].a             = 1;
        out_defs->outputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->outputTensorAccessPattern[t].mapping[0].end_b         = 0;
        out_defs->outputTensorAccessPattern[t].mapping[1].indexSpaceDim = 1;
        out_defs->outputTensorAccessPattern[t].mapping[1].a             = 1;
        out_defs->outputTensorAccessPattern[t].mapping[1].start_b       = 0;
        out_defs->outputTensorAccessPattern[t].mapping[1].end_b         = 0;
    }

    return copy_elf(blobs[blob_idx], out_defs);
}

// Q2/D1: the Q8_1 quantizer WITH the per-block sum (Q4_K's companion).
//   in  x   {K, n}    f32
//   out x_q {K, n}    i8
//   out x_d {K/32, n} f32   (scale)
//   out x_s {K/32, n} f32   (sum of the quantized values)
tpc_lib_api::GlueCodeReturn instantiate_quantize_q8_1s(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                       tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 3) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->outputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[2].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k  = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb = k / 32;
    const uint64_t nc = in_defs->inputTensors[0].geometry.maxSizes[1];  // columns (K16)
    if (nb == 0 || in_defs->outputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->outputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->outputTensors[2].geometry.maxSizes[0] != nb ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->outputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->outputTensors[2].geometry.maxSizes[1] != nc) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    // K35: one work point per 256 elements (8 blocks) of a column
    out_defs->indexSpaceGeometry[0] = (nb + 7) / 8;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x and x_q: 256 consecutive elements per work point, column by dim1
    for (int t = 0; t < 2; t++) {
        TensorAccessPattern & p = t == 0 ? out_defs->inputTensorAccessPattern[0]
                                         : out_defs->outputTensorAccessPattern[0];
        p.mapping[0].indexSpaceDim = 0;
        p.mapping[0].a             = 256;
        p.mapping[0].start_b       = 0;
        p.mapping[0].end_b         = 255;
        p.mapping[1].indexSpaceDim = 1;
        p.mapping[1].a             = 1;
        p.mapping[1].start_b       = 0;
        p.mapping[1].end_b         = 0;
    }

    // x_d / x_s: 8 elements (one per block of the work point)
    for (int t = 1; t <= 2; t++) {
        out_defs->outputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->outputTensorAccessPattern[t].mapping[0].a             = 8;
        out_defs->outputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->outputTensorAccessPattern[t].mapping[0].end_b         = 7;
        out_defs->outputTensorAccessPattern[t].mapping[1].indexSpaceDim = 1;
        out_defs->outputTensorAccessPattern[t].mapping[1].a             = 1;
        out_defs->outputTensorAccessPattern[t].mapping[1].start_b       = 0;
        out_defs->outputTensorAccessPattern[t].mapping[1].end_b         = 0;
    }

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1S], out_defs);
}

// Q2: the Q8_1 activation quantizer — one work point per 32-element block.
//   in  x   {K}      f32
//   out x_q {K}      i8      (32 elements per work point)
//   out x_d {K/32}   f32     (one scale per work point)
tpc_lib_api::GlueCodeReturn instantiate_quantize_q8_1(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                      tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 2) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->outputTensors[1].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k  = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb = k / 32;
    const uint64_t nc = in_defs->inputTensors[0].geometry.maxSizes[1];  // columns (K16)
    if (nb == 0 || in_defs->outputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->outputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->outputTensors[1].geometry.maxSizes[1] != nc) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    // K35: one work point per 256 elements (8 blocks) of a column
    out_defs->indexSpaceGeometry[0] = (nb + 7) / 8;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x and x_q: 256 consecutive elements per work point, column by dim1
    out_defs->inputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].end_b         = 255;
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;

    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 256;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 255;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    // x_d: 8 elements (one per block of the work point)
    out_defs->outputTensorAccessPattern[1].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[1].mapping[0].a             = 8;
    out_defs->outputTensorAccessPattern[1].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[1].mapping[0].end_b         = 7;
    out_defs->outputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[1].mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1], out_defs);
}

// h1245: the PACK=1 quantizers -- ggml_quantize_q8_1_pack_xp (XD_IN_PLANE=1,
// the live blk128 plane producer) and ggml_quantize_q8_1_pack (the shipped
// plain plane). instantiate_quantize_q8_1's arity check widened to ONE input /
// THREE outputs: the extra output is the blk128 packed activation plane.
//   in  x      {K, nc}        f32
//   out x_q    {K, nc}        i8   (32 elements per work point x 8 blocks)
//       x_d    {K/32, nc}     f32  (one scale per block)
//       x_pack {nb*1024, nc}  i8   (4 x 256 B per 32-k block; byte l of vector
//                                 j = x_q[8j + (l & 7)], and for the xp body
//                                 the block's f32 scale at bytes 8..11, 72..75,
//                                 136..139, 200..203 of every vector)
// Index space, x / x_q / x_d maps: the shipped quantizer's exactly.
tpc_lib_api::GlueCodeReturn instantiate_quantize_q8_1_pack(
    const tpc_lib_api::HabanaKernelParams * in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs, uint32_t blob_idx) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 3) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->outputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[2].geometry.dataType != DATA_I8) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k  = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb = k / 32;
    const uint64_t nc = in_defs->inputTensors[0].geometry.maxSizes[1];  // columns (K16)
    if (nb == 0 || in_defs->outputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->outputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->outputTensors[2].geometry.maxSizes[0] != nb * 1024 ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->outputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->outputTensors[2].geometry.maxSizes[1] != nc) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    // K35: one work point per 256 elements (8 blocks) of a column
    out_defs->indexSpaceGeometry[0] = (nb + 7) / 8;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x and x_q: 256 consecutive elements per work point, column by dim1
    out_defs->inputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].end_b         = 255;
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;

    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 256;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 255;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    // x_d: 8 elements (one per block of the work point)
    out_defs->outputTensorAccessPattern[1].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[1].mapping[0].a             = 8;
    out_defs->outputTensorAccessPattern[1].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[1].mapping[0].end_b         = 7;
    out_defs->outputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // x_pack: the work point's 8 blocks x 1024 B of the column's plane
    out_defs->outputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[2].mapping[0].a             = 8192;
    out_defs->outputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[2].mapping[0].end_b         = 8191;
    out_defs->outputTensorAccessPattern[2].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[2].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[2].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[2].mapping[1].end_b         = 0;

    return copy_elf(blobs[blob_idx], out_defs);
}

// N2 / K8a: Q4_0 and Q8_0 GEMV over the repacked planes.
//   in  x_q {K, n} i8, x_d {K/32, n} f32, w_q {(K/2 | K)*N_pad} i8 (flat),
//       w_d {N_pad, K/32} f16
//   out out {N, n} f32
// One work point per (256-row block, column); the kernel reads the real N from
// the output descriptor for its tail store.
tpc_lib_api::GlueCodeReturn instantiate_gemv_quant(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                   tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                   uint32_t kernel, bool q4) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 4 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns (K16)
    const uint64_t wq_sz = (q4 ? (k / 2) : k) * n_pad;
    if (nb == 0 || k % 32 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc} and x_d {nb,nc}: whole vectors per work point (scalar loads),
    // column selected by index-space dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) wq_sz - 1;

    // w_d {N_pad, nb}: whole block axis, 256 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 255;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nb);

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[kernel], out_defs);
}

// h1413: the Q8_0 decode GEMV probe bodies (gemv_q8_0_lanes_xp /
// gemv_q8_0_lanes_xdp): the shipped `_lanes` operand list with one activation
// plane tensor inserted after x_d. ARITHMETIC NOTE (sim twin's target): the
// xp body reads BOTH the activation bytes and the block scale from x_pack;
// the xdp body reads the activation bytes from x_q and ONLY the block scale
// from x_pack. Neither reads the x_d tensor, which stays in the signature for
// drop-in geometry.
//   in  x_q    {K, nc} i8
//       x_d    {nb, nc} f32 (unused by both bodies)
//       x_pack {nb*1024, nc} i8 contiguous (4 x 256 B per 32-k block; byte l
//              of vector j = x_q[8j + (l & 7)]; the block's x_d f32 bits at
//              f32 element 2 of every 64-B group: bytes 8..11, 72..75,
//              136..139, 200..203)
//       w_q    {K * N_pad} i8 flat
//       w_d    {N_pad, nb} f16
//   out out {N, nc} f32
// One work point per (256-row block, column); the caller's `kernel` selects
// that body's OWN blob id (the h83 fall-through lesson).
tpc_lib_api::GlueCodeReturn instantiate_gemv_q8_0_lanes_xp(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs,
    uint32_t                                 kernel) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 5 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[4].geometry.dataType != DATA_F16 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[4].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns (K16)
    const uint64_t wq_sz = k * n_pad;
    if (nb == 0 || k % 32 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != nb * 1024 ||
        in_defs->inputTensors[2].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[3].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[4].geometry.maxSizes[1] != nb) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc}, x_d {nb,nc} and x_pack {nb*1024,nc}: whole planes per work
    // point, column selected by index-space dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[2], 0, nb * 1024);
    out_defs->inputTensorAccessPattern[2].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[2].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[2].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = (float) wq_sz - 1;

    // w_d {N_pad, nb}: whole block axis, 256 rows per work point
    out_defs->inputTensorAccessPattern[4].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[4].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[4].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[4].mapping[0].end_b         = 255;
    map_dim_const(out_defs->inputTensorAccessPattern[4], 1, nb);

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[kernel], out_defs);
}

// h481: the Q4_0 GEMV with a bias epilogue — y = W.x + b in one launch.
// Operands are instantiate_gemv_quant(q4) plus a fifth input:
//   in  x_q {K, n} i8, x_d {K/32, n} f32, w_q {K/2 * N_pad} i8 flat,
//       w_d {N_pad, K/32} f16, bias {N} f32
//   out out {N, n} f32
// The bias is a 1-D plane read once per 64-row group in the epilogue, so its
// access pattern is the output's dim0 (row) map with a constant dim1.
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_bias(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 5 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->inputTensors[4].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns (K16)
    const uint64_t wq_sz = (k / 2) * n_pad;
    if (nb == 0 || k % 32 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != n) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank       = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc} and x_d {nb,nc}: the same two maps as instantiate_gemv_quant
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) wq_sz - 1;

    // w_d {N_pad, nb}: whole block axis, 256 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 255;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nb);

    // bias {N}: the output's row map on dim0, a constant dim1 (1-D plane)
    out_defs->inputTensorAccessPattern[4].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[4].mapping[0].a             = 1;
    out_defs->inputTensorAccessPattern[4].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[4].mapping[0].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[4], 1, 1);

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS], out_defs);
}

// h1260: the shipped Q4_0 GEMV with the log1p-softplus x scale epilogue.
// Operands are instantiate_gemv_q4_0_bias's five plus a sixth 1-D scale {N}:
//   in  x_q {K,n} i8, x_d {K/32,n} f32, w_q {K/2 * N_pad} i8 flat,
//       w_d {N_pad, K/32} f16, bias {N} f32, scale {N} f32
//   out out {N,n} f32 ; y[row] = softplus_log1p(acc[row] + bias[row]) * scale[row]
// The epilogue reads bias and scale once per 64-row group; both use the
// output's row map on dim0 with a constant dim1 (the bias body's form).
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_bias_splp(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 6 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->inputTensors[4].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[5].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns (K16)
    const uint64_t wq_sz = (k / 2) * n_pad;
    if (nb == 0 || k % 32 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != n ||
        in_defs->inputTensors[5].geometry.maxSizes[0] != n) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank       = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc} and x_d {nb,nc}: whole vectors per work point, column on dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) wq_sz - 1;

    // w_d {N_pad, nb}: whole block axis, 256 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 255;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nb);

    // bias {N} and scale {N}: the output's row map on dim0, constant dim1
    for (int t = 4; t <= 5; t++) {
        out_defs->inputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].a             = 1;
        out_defs->inputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].end_b         = 0;
        map_dim_const(out_defs->inputTensorAccessPattern[t], 1, 1);
    }

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP], out_defs);
}

// h1260: the shipped depthwise SSM conv (GGML_OP_SSM_CONV, d_conv == 4).
//   in  sx {d_conv-1+n_t, d_inner, n_s} f32 (the conv-state | qkv concat)
//       w  {d_conv, d_inner}           f32 (the depthwise conv weight)
//   out dst {d_inner, n_t, n_s}        f32
// Index space dim0 = ceil(d_inner/8) channel blocks, dim1 = n_s. The body walks
// channels and time itself, so every tensor dim is a constant range (the
// gdn_block access-pattern form).
tpc_lib_api::GlueCodeReturn instantiate_ssm_conv_f32(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 2; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    if (in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t ncs     = in_defs->inputTensors[0].geometry.maxSizes[0];  // d_conv-1+n_t
    const uint64_t d_inner = in_defs->inputTensors[0].geometry.maxSizes[1];
    const uint64_t n_s     = in_defs->inputTensors[0].geometry.maxSizes[2];
    const uint64_t n_t     = ncs >= 4 ? ncs - 3 : 0;
    if (d_inner == 0 || n_s == 0 || n_t == 0 ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 4 ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != d_inner ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != d_inner ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != n_t ||
        in_defs->outputTensors[0].geometry.maxSizes[2] != n_s) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank        = 5;
    out_defs->indexSpaceGeometry[0] = (d_inner + 7) / 8;
    out_defs->indexSpaceGeometry[1] = n_s;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    for (int i = 0; i < 2; i++) {
        for (int d = 0; d < 3; d++) {
            const uint64_t sz = in_defs->inputTensors[i].geometry.maxSizes[d];
            if (sz > 1) {
                map_dim_const(out_defs->inputTensorAccessPattern[i], d, sz);
            }
        }
    }
    for (int d = 0; d < 3; d++) {
        const uint64_t sz = in_defs->outputTensors[0].geometry.maxSizes[d];
        if (sz > 1) {
            map_dim_const(out_defs->outputTensorAccessPattern[0], d, sz);
        }
    }

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_SSM_CONV_F32], out_defs);
}

// h1479 L3: the decode conv-update body (kernels/ssm_conv_update_f32_gaudi2.c,
// derived from GaudiRT's causal_conv1d_update, Apache-2.0; see NOTICE).
// Contiguous 1-D descriptors (a 64-lane load always walks contiguous elements;
// strides only scale the coordinate offset), 16 channels x 4 taps per vector,
// shuffles under the card's f32 rule: the compaction and the state gather are
// each TWO disjoint-lane shuffles summed together, from a 1536-byte direction
// table (r1, r2, cA, cB, snA, snB).
//   in  v        {4*ch}   f32   window [h0,h1,h2,x] per channel ({4, ch} flat)
//       weight   {4*ch}   f32   ggml conv weight {4, ch} flattened
//       dir_tab  {1536}   u8    six 256-B shuffle direction vectors
//   out out      {ch}     f32   conv output
//       state_wr {3*ch}   f32   shifted state [h1, h2, x] ({3, ch} flat)
// Index space dim0 = ceil(ch / 64); dim1..4 = 1.
tpc_lib_api::GlueCodeReturn instantiate_ssm_conv_update_f32(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 3 || in_defs->outputTensorNr != 2) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        (in_defs->inputTensors[2].geometry.dataType != DATA_U8 &&
         in_defs->inputTensors[2].geometry.dataType != DATA_I8) ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[1].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t ch = in_defs->outputTensors[0].geometry.maxSizes[0];
    if (ch == 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[0] != 4 * ch ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 4 * ch ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != 1536 ||
        in_defs->outputTensors[1].geometry.maxSizes[0] != 3 * ch) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank        = 5;
    out_defs->indexSpaceGeometry[0] = (ch + 63) / 64;
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // one 64-lane vector per work item over the flat operands
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, 4 * ch);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 4 * ch);
    map_dim_const(out_defs->inputTensorAccessPattern[2], 0, 1536);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, ch);
    map_dim_const(out_defs->outputTensorAccessPattern[1], 0, 3 * ch);

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_SSM_CONV_UPDATE_F32], out_defs);
}

// h1005: the bias-only epilogue on the shipped blk128 decode body.
// Operands are the shipped blk128 body's four (packed 512-row weight plane +
// packed activation plane) plus a fifth bias input:
//   in  x_q  {nb*1024, n} i8 (the 4 x 256 B packed activation plane),
//       x_d  {nb, n} f32, w_q {w_pad * K/2} i8 flat (512-row items),
//       w_d  {w_pad, nb} f16, bias {N} f32
//   out out {N, n} f32
// One work point per (512-row block, column). The bias is read once per 64-row
// group in the epilogue, so its access pattern is the output's row map on
// dim0 with a constant dim1 -- the same form instantiate_gemv_q4_0_bias uses.
// h1239: the body is shared with the reader-only twin through blob_id -- the
// twin reads x_d as one 64-lane tensor row per group of 64 blocks, which the
// SAME x_d descriptor ({nb, nc} f32, dim0 mapped whole) serves exactly as it
// serves the blk128shuf_xr reader (lanes past dims[0] return the padding value
// and are never broadcast). Geometry, index space and access patterns are
// therefore the bias body's for both.
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_blk128bias_impl(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs, uint32_t blob_id) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 5 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->inputTensors[4].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t nb     = in_defs->inputTensors[1].geometry.maxSizes[0];  // x_d dim0
    const uint64_t k      = nb * 32;
    const uint64_t n_pad  = in_defs->inputTensors[3].geometry.maxSizes[0];  // 512-row padded
    const uint64_t n      = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc     = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns
    const uint64_t wq_sz  = (k / 2) * n_pad;
    if (nb == 0 || n == 0 || n > n_pad || n_pad % 512 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[0] != nb * 1024 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != n) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank       = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 512;  // one work point per 512-row block
    out_defs->indexSpaceGeometry[1] = nc;           // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {nb*1024, nc}: the whole packed plane per work point; column by dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, nb * 1024);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    // x_d {nb, nc}
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) wq_sz - 1;

    // w_d {n_pad, nb}: whole block axis, 512 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 512;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 511;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nb);

    // bias {N}: the output's row map on dim0, a constant dim1 (1-D plane)
    out_defs->inputTensorAccessPattern[4].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[4].mapping[0].a             = 1;
    out_defs->inputTensorAccessPattern[4].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[4].mapping[0].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[4], 1, 1);

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[blob_id], out_defs);
}

// h1005: the shipped fused residual body (per-block x_d scalar load + the
// bias-only epilogue) on the blk128 plane -- the A/B control by name.
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_blk128bias(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gemv_q4_0_blk128bias_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS);
}

// h1239 item 3: the reader-only fused residual body -- the same five operands,
// geometry and index space, its own blob id (a twin that hard-codes the shipped
// blob proves nothing; the sim twin pins the identity by dlsym).
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_blk128bias_xr(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gemv_q4_0_blk128bias_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS_XR);
}

// h1013: the shipped blk128 decode body with its four 2 KiB weight loads issued
// in the per-partition rotated order (rb + k) % 4. The descriptor is the
// shipped body's exactly -- four operands and one output; only the load issue
// order inside the body differs, so this instantiate is
// instantiate_gemv_q4_0_blk128bias minus its fifth (bias) input and with the
// output moved back to slot 4:
//   in  x_q  {nb*1024, n} i8 (the 4 x 256 B packed activation plane),
//       x_d  {nb, n} f32, w_q {w_pad * K/2} i8 flat (512-row items),
//       w_d  {w_pad, nb} f16
//   out out {N, n} f32
// One work point per (512-row block, column).
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_blk128shuf_impl(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs, uint32_t blob_id) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 4 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t nb     = in_defs->inputTensors[1].geometry.maxSizes[0];  // x_d dim0
    const uint64_t k      = nb * 32;
    const uint64_t n_pad  = in_defs->inputTensors[3].geometry.maxSizes[0];  // 512-row padded
    const uint64_t n      = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc     = in_defs->outputTensors[0].geometry.maxSizes[1];  // columns
    const uint64_t wq_sz  = (k / 2) * n_pad;
    if (nb == 0 || n == 0 || n > n_pad || n_pad % 512 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[0] != nb * 1024 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank       = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 512;  // one work point per 512-row block
    out_defs->indexSpaceGeometry[1] = nc;           // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {nb*1024, nc}: the whole packed plane per work point; column by dim1
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, nb * 1024);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    // x_d {nb, nc}
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) wq_sz - 1;

    // w_d {n_pad, nb}: whole block axis, 512 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 512;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 511;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nb);

    // out {N,nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[blob_id], out_defs);
}

// h1234: the same blk128 body with the per-block scale read from the plane's
// dead bytes instead of x_d. Operand order, dtypes, geometry and the index
// space are the shipped body's exactly (x_d stays a descriptor operand, unused
// by this body). Own blob so the plane-scale reader stays distinct from the
// x_d reader below.
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_blk128shuf_xp(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gemv_q4_0_blk128shuf_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP);
}

// h1237: the reader-only blk128 body. Unlike the xp body it READS x_d -- as one
// 64-lane f32 tensor row per group of 64 blocks at {64*g, c} -- so the x_d
// operand is live here, not a placeholder: its descriptor is the shipped
// body's ({nb, nc} f32, dim0 mapped whole), which is exactly what the body's
// group read needs (lanes past dims[0] come back as the padding value and are
// never broadcast). Everything else -- plane, weights, index space, output --
// is the shipped body's, so this is instantiate_gemv_q4_0_blk128shuf_impl with
// its own blob id.
tpc_lib_api::GlueCodeReturn instantiate_gemv_q4_0_blk128shuf_xr(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gemv_q4_0_blk128shuf_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR);
}

// h155/W-B: the Q8_0 decode GEMV with the packed activation broadcast.
// Operand geometry is instantiate_gemv_quant (Q8_0) except for x_q: the kernel
// reads it as an i32 VIEW of the same buffer (dim0 = K/4 words, 4-byte
// elements), because the descriptor's element size is what makes one
// `v_i32_ld_g` deliver a whole packed word per lane. Arithmetic is unchanged.
//   in  x_q {K/4, n} i32-view, x_d {K/32, n} f32, w_q {K*N_pad} i8 flat,
//       w_d {N_pad, K/32} f16
//   out out {N, n} f32
tpc_lib_api::GlueCodeReturn instantiate_gemv_q8_0_lanes_bc(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs,
    uint32_t                                 blob_idx = GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_BC) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 4 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t k_words = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t k       = k_words * 4;  // the same K-byte activation buffer
    const uint64_t nb      = k / 32;
    const uint64_t n_pad   = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t n       = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc      = in_defs->outputTensors[0].geometry.maxSizes[1];
    const uint64_t wq_sz   = k * n_pad;
    if (nb == 0 || k % 32 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank       = 5;
    out_defs->indexSpaceGeometry[0] = n_pad / 256;
    out_defs->indexSpaceGeometry[1] = nc;  // one work point per column
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K/4, nc}: the whole WORD axis per work point (scalar loads of a
    // 4-byte element), column selected by index-space dim1 -- the i32 view of
    // instantiate_gemv_quant's {K, nc} byte view.
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k_words);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    // x_d {nb, nc}
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, nb);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = 0;

    // w_q: flat byte plane, one element per coordinate
    out_defs->inputTensorAccessPattern[2].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].a             = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[2].mapping[0].end_b         = (float) wq_sz - 1;

    // w_d {N_pad, nb}: whole block axis, 256 rows per work point
    out_defs->inputTensorAccessPattern[3].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].a             = 256;
    out_defs->inputTensorAccessPattern[3].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[0].end_b         = 255;
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, nb);

    // out {N, nc}: one row per (row-block, column)
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[blob_idx], out_defs);
}

// D7: f32 elementwise multiply. dim0 = K (the 64-lane axis), dim1 = rows;
// `b` is either the same shape or rank-1 {K} (row broadcast).
// h1213: `blob_idx` selects the embedded ELF -- the mul body (id 11) shares the
// operand geometry, index space and access patterns with add_bcast_f32 (the
// same source compiled with -DMUL_OP_ADD), so the same instantiation serves it
// with its own blob.
tpc_lib_api::GlueCodeReturn instantiate_mul_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                uint32_t blob_idx = GGML_GAUDI2_KERNEL_MUL_F32) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t k    = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t rows = in_defs->outputTensors[0].geometry.maxSizes[1];
    const uint64_t bk   = in_defs->inputTensors[1].geometry.maxSizes[0];
    const uint64_t br   = in_defs->inputTensors[1].geometry.maxSizes[1];
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != rows || bk != k ||
        (br != rows && br != 1)) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = rows;
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // a and out: whole K per work point (the kernel walks dim0 itself)
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, k);
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    // b: whole K either way; the row is selected by index space when not broadcast
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, k);
    out_defs->inputTensorAccessPattern[1].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].a             = br == rows ? 1 : 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[1].end_b         = br == rows ? 0 : (float) (rows - 1);

    return copy_elf(blobs[blob_idx], out_defs);
}

// D7: f32 RMS norm. dim0 = rows; every work point owns one row.
//   in  x {K, rows} f32, eps {1} f32
//   out out {K, rows} f32
tpc_lib_api::GlueCodeReturn instantiate_rms_norm_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                     tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t k    = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t rows = in_defs->outputTensors[0].geometry.maxSizes[1];
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != rows ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = rows;
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 1);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, k);
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_RMS_NORM_F32], out_defs);
}

// h889/L8: f32 RMS norm with the per-channel scale fused into its epilogue.
// dim0 = rows; every work point owns one row. Same index space as the shipped
// rms_norm; the extra input is the static rank-1 {K} weight the model-norm MUL
// reads (one row, broadcast over every work point).
//   in  x {K, rows} f32, w {K} f32, eps {1} f32
//   out out {K, rows} f32
tpc_lib_api::GlueCodeReturn instantiate_rms_norm_scale_f32(
        const tpc_lib_api::HabanaKernelParams * in_defs,
        tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 3 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t k    = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t rows = in_defs->outputTensors[0].geometry.maxSizes[1];
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != rows ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[1].geometry.maxSizes[1] > 1 ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = rows;
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x and out: whole K per work point (the kernel walks dim0 itself)
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    // w: whole K, row 0 for every work point (the rank-1 broadcast)
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, k);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 1, 1);
    map_dim_const(out_defs->inputTensorAccessPattern[2], 0, 1);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, k);
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_RMS_NORM_SCALE_F32], out_defs);
}

// h192: the strided RMS norm. dim0 = ne1 (heads), dim1 = ne2 (tokens); every
// work point owns one {K, h, t} row. The operand is the same {K, ne1, ne2}
// view the dispatch describes with explicit element strides on dims 1-2; the
// output is dense. Index-space dim0 is the only one the launcher partitions.
//   in  x {K, ne1, ne2} f32 (strided view), eps {1} f32
//   out out {K, ne1, ne2} f32 (dense)
tpc_lib_api::GlueCodeReturn instantiate_rms_norm_f32_strided(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                             tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t k   = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t ne1 = in_defs->outputTensors[0].geometry.maxSizes[1];
    const uint64_t ne2 = in_defs->outputTensors[0].geometry.maxSizes[2];
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != ne1 ||
        in_defs->inputTensors[0].geometry.maxSizes[2] != ne2 ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank     = 5;
    out_defs->indexSpaceGeometry[0] = ne1;
    out_defs->indexSpaceGeometry[1] = ne2;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // Each work point touches the whole K range of one (h, t) row: dim0 is the
    // constant k range; dim1 walks index-space dim0 (heads); dim2 walks
    // index-space dim1 (tokens). The same mapping on the dense output.
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, k);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    out_defs->inputTensorAccessPattern[0].mapping[2].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[2].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[2].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[2].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 1);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, k);
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[2].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[2].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[2].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[2].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_RMS_NORM_F32_STRIDED], out_defs);
}

// D7: fused SwiGLU for ggml_swiglu_split (a = gate, b = up). dim0 = K,
// dim1 = rows; every work point owns one row.
tpc_lib_api::GlueCodeReturn instantiate_swiglu_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                   tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t k    = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t rows = in_defs->outputTensors[0].geometry.maxSizes[1];
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != k ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != rows ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != rows) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = rows;
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    for (int t = 0; t < 2; t++) {
        map_dim_const(out_defs->inputTensorAccessPattern[t], 0, k);
        out_defs->inputTensorAccessPattern[t].mapping[1].indexSpaceDim = 0;
        out_defs->inputTensorAccessPattern[t].mapping[1].a             = 1;
        out_defs->inputTensorAccessPattern[t].mapping[1].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[1].end_b         = 0;
    }
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, k);
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_SWIGLU_F32], out_defs);
}

// P1b: f32 RoPE (GGML_ROPE_TYPE_NORMAL) with the tables the dispatcher builds.
//   in  x   {n_rot, n_head, n_tok} f32, pos {n_tok} i32, tab {2*n_rot} f32,
//       af {1} f32, dir {256} u8 (pair-exchange shuffle directions)
//   out out {n_rot, n_head, n_tok} f32
// Index space: dim0 = heads (the partitioned axis), dim1 = tokens,
// dim2 = 64-lane chunks of the row.
tpc_lib_api::GlueCodeReturn instantiate_rope_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 5 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_I32 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[4].geometry.dataType != DATA_U8 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t nd = in_defs->inputTensors[0].geometry.maxSizes[0];  // n_rot
    const uint64_t nh = in_defs->inputTensors[0].geometry.maxSizes[1];  // heads
    const uint64_t nt = in_defs->inputTensors[0].geometry.maxSizes[2];  // tokens
    if (nd == 0 || nd % 64 != 0 || nh == 0 || nt == 0 ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nt ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != 2 * nd ||
        in_defs->inputTensors[3].geometry.maxSizes[0] != 1 ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != 256 ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != nd ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != nh ||
        in_defs->outputTensors[0].geometry.maxSizes[2] != nt) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = nh;
    out_defs->indexSpaceGeometry[1] = nt;
    out_defs->indexSpaceGeometry[2] = nd / 64;  // 64-lane chunks of the row
    for (int d = 3; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x / out {n_rot, n_head, n_tok}: 64 lanes per (chunk, head, token)
    for (int i = 0; i < 2; i++) {
        TensorAccessPattern & p = i == 0 ? out_defs->inputTensorAccessPattern[0]
                                         : out_defs->outputTensorAccessPattern[0];
        p.mapping[0].indexSpaceDim = 2;
        p.mapping[0].a             = 64;
        p.mapping[0].start_b       = 0;
        p.mapping[0].end_b         = 63;
        p.mapping[1].indexSpaceDim = 0;
        p.mapping[1].a             = 1;
        p.mapping[1].start_b       = 0;
        p.mapping[1].end_b         = 0;
        p.mapping[2].indexSpaceDim = 1;
        p.mapping[2].a             = 1;
        p.mapping[2].start_b       = 0;
        p.mapping[2].end_b         = 0;
    }

    // pos {n_tok}: one position per token
    out_defs->inputTensorAccessPattern[1].mapping[0].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[0].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[0].end_b         = 0;

    // tab / af: constant, read whole by every work point
    map_dim_const(out_defs->inputTensorAccessPattern[2], 0, 2 * nd);
    map_dim_const(out_defs->inputTensorAccessPattern[3], 0, 1);
    map_dim_const(out_defs->inputTensorAccessPattern[4], 0, 256);

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_ROPE_F32], out_defs);
}

// P1c / D8: fused flash attention.
//   in  q {DK, n_tok, n_head_q} f32, k {DK, n_head_kv, n_kv} f16,
//       v {DV, n_head_kv, n_kv} f16, mask {n_kv, n_tok or 1} f16, scale {1} f32
//   out {DV, n_tok, n_head_q} f32
// Index space: dim0 = q heads × tokens, flat (item = h * n_tok + t), so a
// prefill launch partitions evenly over heads and tokens alike.
tpc_lib_api::GlueCodeReturn instantiate_flash_attn_ext_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                           tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                           uint32_t kernel = GGML_GAUDI2_KERNEL_FATTN_F32) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 5 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F16 ||
        in_defs->inputTensors[2].geometry.dataType != DATA_F16 ||
        in_defs->inputTensors[3].geometry.dataType != DATA_F16 ||
        in_defs->inputTensors[4].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t dk = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t ntok = in_defs->inputTensors[0].geometry.maxSizes[1];
    const uint64_t nq = in_defs->inputTensors[0].geometry.maxSizes[2];
    const uint64_t nkv_heads = in_defs->inputTensors[1].geometry.maxSizes[1];
    const uint64_t n_kv = in_defs->inputTensors[1].geometry.maxSizes[2];
    // the mask carries one row per q token (the dispatcher never declares a
    // broadcast token axis)
    const uint64_t mrows = in_defs->inputTensors[3].geometry.maxSizes[1];
    // the kernel walks the head row in 64-lane chunks: 1, 2 or 4 of them
    if (dk == 0 || dk % 64 != 0 || dk > 256 || nq == 0 || nkv_heads == 0 || n_kv == 0 ||
        ntok == 0 || mrows != ntok ||
        nq % nkv_heads != 0 ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != dk ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != in_defs->outputTensors[0].geometry.maxSizes[0] ||
        in_defs->inputTensors[2].geometry.maxSizes[1] != nkv_heads ||
        in_defs->inputTensors[2].geometry.maxSizes[2] != n_kv ||
        in_defs->inputTensors[3].geometry.maxSizes[0] != n_kv ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != 1 ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != ntok ||
        in_defs->outputTensors[0].geometry.maxSizes[2] != nq) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = nq * ntok;  // item = h * ntok + t
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // q {DK, ntok, nq}: whole head row per work point; the token advances with
    // the item, the head every ntok items
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, dk);
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;
    out_defs->inputTensorAccessPattern[0].mapping[2].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[2].a             = ntok;
    out_defs->inputTensorAccessPattern[0].mapping[2].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[2].end_b         = 0;

    // k / v: whole row, same head group
    for (int i = 1; i <= 2; i++) {
        map_dim_const(out_defs->inputTensorAccessPattern[i], 0,
                      in_defs->inputTensors[i].geometry.maxSizes[0]);
    }

    // mask {n_kv, mrows}: the row plane is walked whole; the token row follows
    // the item unless the mask is broadcast (mrows == 1)
    map_dim_const(out_defs->inputTensorAccessPattern[3], 0, n_kv);
    out_defs->inputTensorAccessPattern[3].mapping[1].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[3].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[3].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[3].mapping[1].end_b         = 0;
    map_dim_const(out_defs->inputTensorAccessPattern[4], 0, 1);

    // out {DV, ntok, nq}: whole row, token by item, head every ntok items
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0,
                  in_defs->outputTensors[0].geometry.maxSizes[0]);
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;
    out_defs->outputTensorAccessPattern[0].mapping[2].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[2].a             = ntok;
    out_defs->outputTensorAccessPattern[0].mapping[2].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[2].end_b         = 0;

    return copy_elf(blobs[kernel], out_defs);
}

// probe (K12): one `v_i8_mac_x2_b` on four staged int8 windows; the int32
// accumulator comes back as f32 so the test can name the operand -> lane map.
// Shape: a,b,c,d {256} i8 -> out {256} f32, a single work item.
tpc_lib_api::GlueCodeReturn instantiate_x2_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 4 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 4; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_I8) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
        if (in_defs->inputTensors[i].geometry.maxSizes[0] != 256) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }
    if (in_defs->outputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != 256) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    for (int i = 0; i < 4; i++) {
        map_dim_const(out_defs->inputTensorAccessPattern[i], 0, 256);
    }
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, 256);
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_X2_PROBE], out_defs);
}

// K17 probe: one 256-lane int8 load with SW_UNPACK|SW_UNPCK_4_TO_8, stored
// verbatim. in {512} int8 (only the consumed window matters), out {256} int8.
tpc_lib_api::GlueCodeReturn instantiate_unpack_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                     tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_I8) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, 512);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, 256);
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_UNPACK_PROBE], out_defs);
}

// K29 probe: the 128-lane bf16 path. in {128} f16 x3 + {64,2} f16, out
// {128} f32 x5. One work point; every arm reads whole tensors.
tpc_lib_api::GlueCodeReturn instantiate_bf16_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                   tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 4 || in_defs->outputTensorNr != 5) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 4; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_F16) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
        if (in_defs->inputTensors[i].geometry.maxSizes[0] != (i == 3 ? 64u : 128u)) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }
    for (int i = 0; i < 5; i++) {
        if (in_defs->outputTensors[i].geometry.dataType != DATA_F32 ||
            in_defs->outputTensors[i].geometry.maxSizes[0] != 128) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    for (int i = 0; i < 3; i++) {
        map_dim_const(out_defs->inputTensorAccessPattern[i], 0, 128);
    }
    // the load-past-dim0 probe: a genuinely two-row tensor, 64 wide
    map_dim_const(out_defs->inputTensorAccessPattern[3], 0, 64);
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, 2);
    for (int i = 0; i < 5; i++) {
        map_dim_const(out_defs->outputTensorAccessPattern[i], 0, 128);
    }
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_BF16_PROBE], out_defs);
}

// K22: split-K Q8 GEMV. Same geometry as instantiate_gemv_quant (Q8_0) except
// the output is the {N, S, n} partial plane and the index space is N_pad/256*S.
// K44: the column tile shares this geometry exactly (the tile is internal to
// the kernel's own loop nest), so the blob index is the only difference.
tpc_lib_api::GlueCodeReturn instantiate_q8_splitk(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                  tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                  uint32_t blob_idx = GGML_GAUDI2_KERNEL_Q8_SPLITK) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 4 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const uint64_t n_pad = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[2];
    out_defs->indexSpaceRank = 5;
    out_defs->indexSpaceGeometry[0] = (n_pad / 256) * 4;  // SPLITK_S
    out_defs->indexSpaceGeometry[1] = nc;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, in_defs->inputTensors[0].geometry.maxSizes[0]);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, in_defs->inputTensors[1].geometry.maxSizes[0]);
    map_dim_const(out_defs->inputTensorAccessPattern[2], 0, in_defs->inputTensors[2].geometry.maxSizes[0]);
    map_dim_const(out_defs->inputTensorAccessPattern[3], 0, n_pad);
    map_dim_const(out_defs->inputTensorAccessPattern[3], 1, in_defs->inputTensors[3].geometry.maxSizes[1]);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, in_defs->outputTensors[0].geometry.maxSizes[0]);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 1, 4);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 2, nc);
    return copy_elf(blobs[blob_idx], out_defs);
}

// K22 reduce: {N, S, n} partials -> {N, n}.
tpc_lib_api::GlueCodeReturn instantiate_reduce_splitk(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                      tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const uint64_t n  = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc = in_defs->outputTensors[0].geometry.maxSizes[1];
    out_defs->indexSpaceRank = 5;
    out_defs->indexSpaceGeometry[0] = (n + 63) / 64;
    out_defs->indexSpaceGeometry[1] = nc == 0 ? 1 : nc;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, n);
    map_dim_const(out_defs->inputTensorAccessPattern[0], 1, 4);
    map_dim_const(out_defs->inputTensorAccessPattern[0], 2, nc);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, n);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 1, nc);
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_REDUCE_SPLITK], out_defs);
}

// probe: out = shuffle(x, dir) over one 64-lane vector.
tpc_lib_api::GlueCodeReturn instantiate_shuf_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                   tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_U8 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != 64 ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 256 ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != 64) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, 64);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 256);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, 64);
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_SHUF_PROBE], out_defs);
}

// K35 probe: one work point. x {64} f32 + t {256} f32 in; reduce scope,
// MOV_DUAL_GROUP layouts, and the 256-lane vector convert out.
tpc_lib_api::GlueCodeReturn instantiate_k35_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                  tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 5) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    if (in_defs->inputTensors[0].geometry.maxSizes[0] != 64 ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 256) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const TensorDataType dt[5]  = { DATA_F32, DATA_F32, DATA_F32, DATA_I8, DATA_F32 };
    const uint64_t        sz[5] = { 128, 256, 128, 256, 192 };
    for (int i = 0; i < 5; i++) {
        if (in_defs->outputTensors[i].geometry.dataType != dt[i] ||
            in_defs->outputTensors[i].geometry.maxSizes[0] != sz[i]) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, 64);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 256);
    for (int i = 0; i < 5; i++) {
        map_dim_const(out_defs->outputTensorAccessPattern[i], 0, sz[i]);
    }
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_K35_PROBE], out_defs);
}

// P1b: KV-cache row scatter.
//   in  src {NC, nr} f32, idx {2*nr} i32 (the low word of each i64 index)
//   out dst {NC, n_kv} f16 or f32
// Index space: dim0 = 64-lane column blocks (the partitioned axis),
// dim1 = source rows.
tpc_lib_api::GlueCodeReturn instantiate_set_rows(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                 uint32_t                               kernel) {
    using namespace tpc_lib_api;
    const bool f16 = (kernel == GGML_GAUDI2_KERNEL_SET_ROWS_F16);
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        (in_defs->inputTensors[1].geometry.dataType != DATA_I32 &&
         in_defs->inputTensors[1].geometry.dataType != DATA_U32) ||
        in_defs->outputTensors[0].geometry.dataType != (f16 ? DATA_F16 : DATA_F32)) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t nc = in_defs->outputTensors[0].geometry.maxSizes[0];  // row width
    const uint64_t nr = in_defs->inputTensors[0].geometry.maxSizes[1];   // rows to store
    if (nc == 0 || nr == 0 || in_defs->inputTensors[0].geometry.maxSizes[0] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 2 * nr) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    // f16 stores are 128 elements wide (one converted pair of 64-lane f32
    // vectors fills the register), f32 stores are 64
    const uint64_t chunk = f16 ? 128 : 64;
    out_defs->indexSpaceGeometry[0] = (nc + chunk - 1) / chunk;
    out_defs->indexSpaceGeometry[1] = nr;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // src {NC, nr}: one column chunk per work point, row by index dim1
    out_defs->inputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].a             = (float) chunk;
    out_defs->inputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].end_b         = (float) chunk - 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->inputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[1].end_b         = 0;

    // idx: one element per source row (the i64 low word = element 2t)
    out_defs->inputTensorAccessPattern[1].mapping[0].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[0].a             = 2;
    out_defs->inputTensorAccessPattern[1].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[0].end_b         = 1;

    // dst: the written row is data-dependent, so the pattern is the whole plane
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, nc);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 1,
                  in_defs->outputTensors[0].geometry.maxSizes[1]);

    return copy_elf(blobs[kernel], out_defs);
}

// K28 probe: LANE_ID_1b and the per-lane-group i8 SHUFFLE direction.
tpc_lib_api::GlueCodeReturn instantiate_s4_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 3) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_U8 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->outputTensors[1].geometry.dataType != DATA_I8 ||
        in_defs->outputTensors[2].geometry.dataType != DATA_I8) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    for (int t = 0; t < 2; t++) {
        if (in_defs->inputTensors[t].geometry.maxSizes[0] != 256) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }
    for (int t = 0; t < 3; t++) {
        if (in_defs->outputTensors[t].geometry.maxSizes[0] != 256) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, 256);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 256);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, 256);
    map_dim_const(out_defs->outputTensorAccessPattern[1], 0, 256);
    map_dim_const(out_defs->outputTensorAccessPattern[2], 0, 256);
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_S4_PROBE], out_defs);
}

// K28' probe: one work point. x {256} i8 in; the 32-bit / 16-bit / 8-bit
// global scalar broadcasts and the byte-cast of the 32-bit one out, stored with
// their own widths so nothing is truncated by a cast.
tpc_lib_api::GlueCodeReturn instantiate_ld_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 4) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[0].geometry.maxSizes[0] != 256) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const TensorDataType dt[4]  = { DATA_I32, DATA_I16, DATA_I8, DATA_I8 };
    const uint64_t        sz[4] = { 64, 128, 256, 256 };
    for (int i = 0; i < 4; i++) {
        if (in_defs->outputTensors[i].geometry.dataType != dt[i] ||
            in_defs->outputTensors[i].geometry.maxSizes[0] != sz[i]) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, 256);
    for (int i = 0; i < 4; i++) {
        map_dim_const(out_defs->outputTensorAccessPattern[i], 0, sz[i]);
    }
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_LD_PROBE], out_defs);
}

// h155/W-A probe: one work point. x32 {64} i32 carries the packed test word;
// x8 {256} i8 is the h19 byte-broadcast control. Outputs: o32 {64} i32 (the
// wide load, no cast), then eight {256} i8 arms (cast, three shifts, the i8
// control, and four SHUFFLE mints).
tpc_lib_api::GlueCodeReturn instantiate_bc_probe(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 10) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_I32 ||
        in_defs->inputTensors[0].geometry.maxSizes[0] != 64 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_I8 ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != 256) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    if (in_defs->outputTensors[0].geometry.dataType != DATA_I32 ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != 64) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    for (int i = 1; i < 10; i++) {
        if (in_defs->outputTensors[i].geometry.dataType != DATA_I8 ||
            in_defs->outputTensors[i].geometry.maxSizes[0] != 256) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, 64);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, 256);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, 64);
    for (int i = 1; i < 10; i++) {
        map_dim_const(out_defs->outputTensorAccessPattern[i], 0, 256);
    }
    return copy_elf(blobs[GGML_GAUDI2_KERNEL_BC_PROBE], out_defs);
}

// h20: GET_ROWS gather, f32 table + i32 indices -> f32 rows.
//   in  table {NC, nrows} f32, idx {nr} i32
//   out dst {NC, nr} f32
// Index space: dim0 = 64-lane column blocks, dim1 = output rows. The source row
// is data-dependent, so the table's row axis is a whole-plane range (the kernel
// resolves it from the index) and only its width is a per-work-point bound.
tpc_lib_api::GlueCodeReturn instantiate_get_rows_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                     tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->inputTensors[1].geometry.dataType != DATA_I32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t nc = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nr = in_defs->outputTensors[0].geometry.maxSizes[1];
    if (nc == 0 || nr == 0 || in_defs->inputTensors[0].geometry.maxSizes[0] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nr) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = (nc + 63) / 64;
    out_defs->indexSpaceGeometry[1] = nr;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // table: width per work point, rows whole (the row comes from the index)
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, nc);
    map_dim_const(out_defs->inputTensorAccessPattern[0], 1,
                  in_defs->inputTensors[0].geometry.maxSizes[1]);

    // idx: one element per output row
    out_defs->inputTensorAccessPattern[1].mapping[0].indexSpaceDim = 1;
    out_defs->inputTensorAccessPattern[1].mapping[0].a             = 1;
    out_defs->inputTensorAccessPattern[1].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[1].mapping[0].end_b         = 0;

    // dst: a 64-lane column block per work point, row by index-space dim1
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 64;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 63;
    out_defs->outputTensorAccessPattern[0].mapping[1].indexSpaceDim = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].a             = 1;
    out_defs->outputTensorAccessPattern[0].mapping[1].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[1].end_b         = 0;

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_GET_ROWS_F32], out_defs);
}

// h21/h42: f32 copy (GGML_OP_CPY's delta-net state write-back and the conv
// state update).
//   in {N0,N1,N2} f32, out {N0,N1,N2} f32 (dense or explicit element strides).
// Index space: dim0 = 64-lane blocks, dim1/dim2 = the remaining axes (flat
// copies leave them at 1).
tpc_lib_api::GlueCodeReturn instantiate_copy_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t n  = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t n1 = in_defs->outputTensors[0].geometry.maxSizes[1];
    const uint64_t n2 = in_defs->outputTensors[0].geometry.maxSizes[2];
    if (n == 0 || in_defs->inputTensors[0].geometry.maxSizes[0] != n) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = (n + 63) / 64;
    out_defs->indexSpaceGeometry[1] = n1 == 0 ? 1 : n1;
    out_defs->indexSpaceGeometry[2] = n2 == 0 ? 1 : n2;
    for (int d = 3; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim0_vec64(out_defs->inputTensorAccessPattern[0]);
    map_dim0_vec64(out_defs->outputTensorAccessPattern[0]);
    // dims 1/2 advance one element per index-space step (flat: both are 1)
    for (int d = 1; d < 3; d++) {
        out_defs->inputTensorAccessPattern[0].mapping[d].indexSpaceDim  = d;
        out_defs->inputTensorAccessPattern[0].mapping[d].a              = 1;
        out_defs->outputTensorAccessPattern[0].mapping[d].indexSpaceDim = d;
        out_defs->outputTensorAccessPattern[0].mapping[d].a              = 1;
    }

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_COPY_F32], out_defs);
}

// h299: the packed conv-state copy (decode form only).
//   in  flat {4C-1, 1, S} f32 (the concat VIEW, base one element in)
//   out flat {3C, 1, S} f32 (the dense cache row)
// Index space: dim0 = C/16 work items (one 64-lane load = 16 channels x 4 taps),
// dim1 = 1, dim2 = S. The kernel stores 48 squeezed lanes per item.
// h1213: `blob_idx` selects the embedded ELF -- the sqz0probe body shares this
// geometry (it is the same squeeze store with the counter initialised), so the
// same instantiation serves it with its own blob.
tpc_lib_api::GlueCodeReturn instantiate_copy_packed_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                        tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                        uint32_t blob_idx = GGML_GAUDI2_KERNEL_COPY_PACKED_F32) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t nsrc = in_defs->inputTensors[0].geometry.maxSizes[0];   // 4C-1
    const uint64_t ndst = in_defs->outputTensors[0].geometry.maxSizes[0];  // 3C
    const uint64_t n2   = in_defs->outputTensors[0].geometry.maxSizes[2];  // S
    // 4C-1 mod 64 == 63 pins C % 16 == 0; items*48 == 3C then follows.
    if (nsrc == 0 || ndst == 0 || (nsrc % 64) != 63) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const uint64_t items = (nsrc + 63) / 64;   // C/16
    if (items * 48 != ndst) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = items;
    out_defs->indexSpaceGeometry[1] = 1;
    out_defs->indexSpaceGeometry[2] = n2 == 0 ? 1 : n2;
    for (int d = 3; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    // one 64-lane block per item on the input, one 48-lane squeeze block on
    // the output; dims 1/2 advance one element per index-space step (dense: 1)
    out_defs->inputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].a             = 64;
    out_defs->inputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->inputTensorAccessPattern[0].mapping[0].end_b         = 63;
    out_defs->outputTensorAccessPattern[0].mapping[0].indexSpaceDim = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].a             = 48;
    out_defs->outputTensorAccessPattern[0].mapping[0].start_b       = 0;
    out_defs->outputTensorAccessPattern[0].mapping[0].end_b         = 47;
    for (int d = 1; d < 3; d++) {
        out_defs->inputTensorAccessPattern[0].mapping[d].indexSpaceDim  = d;
        out_defs->inputTensorAccessPattern[0].mapping[d].a              = 1;
        out_defs->outputTensorAccessPattern[0].mapping[d].indexSpaceDim = d;
        out_defs->outputTensorAccessPattern[0].mapping[d].a              = 1;
    }

    return copy_elf(blobs[blob_idx], out_defs);
}

// h54: dim-0 CONCAT with explicit source strides.
//   in  a {N0, D1, D2, D3} f32, b {N1, D1, D2, D3} f32
//   out {N0+N1, D1, D2, D3} f32
// Index space: dim0 = D1, dim1 = D2, dim2 = D3 — one work item per row. The
// kernel walks each row as two 64-lane runs, so every operand's dim0 is a
// whole-range access (a == 0) and the strides arrive from the descriptors.
tpc_lib_api::GlueCodeReturn instantiate_concat_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                   tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 2 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 2; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    if (in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t n0 = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t n1 = in_defs->inputTensors[1].geometry.maxSizes[0];
    const uint64_t nd = in_defs->outputTensors[0].geometry.maxSizes[0];
    if (n0 == 0 || n1 == 0 || nd != n0 + n1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int d = 1; d < 4; d++) {
        if (in_defs->inputTensors[0].geometry.maxSizes[d] != in_defs->inputTensors[1].geometry.maxSizes[d] ||
            in_defs->outputTensors[0].geometry.maxSizes[d] != in_defs->inputTensors[0].geometry.maxSizes[d]) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }

    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 3; d++) {
        const uint64_t g = in_defs->outputTensors[0].geometry.maxSizes[d + 1];
        out_defs->indexSpaceGeometry[d] = (uint32_t) (g == 0 ? 1 : g);
    }
    for (int d = 3; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, n0);
    map_dim_const(out_defs->inputTensorAccessPattern[1], 0, n1);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, nd);
    for (int d = 1; d < 4; d++) {
        tpc_lib_api::TensorAccessPattern * p[3] = { &out_defs->inputTensorAccessPattern[0],
                                                    &out_defs->inputTensorAccessPattern[1],
                                                    &out_defs->outputTensorAccessPattern[0] };
        for (int t = 0; t < 3; t++) {
            p[t]->mapping[d].indexSpaceDim = d - 1;
            p[t]->mapping[d].a             = 1;
            p[t]->mapping[d].start_b       = 0;
            p[t]->mapping[d].end_b         = 0;
        }
    }

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_CONCAT_F32], out_defs);
}

// h57 item 0: f32 transpose, 16x16 register tiles.
//   in  src {N, M} f32   (dim0 = N source columns)
//   out dst {M, N} f32   (dim0 = M destination columns)
// dst[c][r] = src[r][c].
// Index space: ONE work item (all geometry 1) — the kernel walks the whole tile
// grid itself, so there is no per-work-item coordinate to map. Both tensors are
// declared whole-plane (a == 0) because the kernel's lane loads/stores cover
// dim0 ranges rather than slices; the m/M guard is inside the kernel.
tpc_lib_api::GlueCodeReturn instantiate_shuffle_transpose_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                             tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }

    const uint64_t n = in_defs->inputTensors[0].geometry.maxSizes[0];   // source columns
    const uint64_t m = in_defs->inputTensors[0].geometry.maxSizes[1];   // source rows
    if (n == 0 || m == 0 ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != m ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != n) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank = 5;
    for (int d = 0; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }
    map_dim_const(out_defs->inputTensorAccessPattern[0], 0, n);
    map_dim_const(out_defs->inputTensorAccessPattern[0], 1, m);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 0, m);
    map_dim_const(out_defs->outputTensorAccessPattern[0], 1, n);

    return copy_elf(blobs[GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32], out_defs);
}

// h21: gated delta net (GDA gate form, K = 1).
//   in  q {S_v,H_q,T}, k {S_v,H_k,T}, v {S_v,H,T}, g {1,H,T}, beta {1,H,T},
//       s_in {S_v,S_v,H}
//   out attn {S_v*H*T} FLAT (the scalar store honours dim0 only), s_out {S_v,S_v,H}
// Index space: dim0 = heads. Every operand is declared whole-plane: a work
// point reads its head's full state plane and the q/k rows the head group maps
// to, so the access pattern is a range, not a slice (the h19 trap).
//
// h139: `blob_idx` selects the embedded ELF (the shipped 2-row body or the
// unroll-8 body). The shape validation and index space are identical -- the two
// sources differ only in the row-loop structure -- so they share this body.
static tpc_lib_api::GlueCodeReturn instantiate_gated_delta_net_f32_impl(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs,
    uint32_t                                 blob_idx,
    uint32_t                                 row_blocks) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 6 || in_defs->outputTensorNr != 2) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 6; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (in_defs->outputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }

    const uint64_t sv = in_defs->inputTensors[5].geometry.maxSizes[0];  // state dim0
    const uint64_t h  = in_defs->inputTensors[2].geometry.maxSizes[1];  // v heads
    const uint64_t nt = in_defs->inputTensors[2].geometry.maxSizes[2];  // tokens
    if (sv == 0 || h == 0 || nt == 0 || (sv % 64) != 0 || sv > 128) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 3; i++) {
        if (in_defs->inputTensors[i].geometry.maxSizes[0] != sv ||
            in_defs->inputTensors[i].geometry.maxSizes[2] != nt) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
    }
    if (in_defs->inputTensors[2].geometry.maxSizes[1] != h ||
        in_defs->inputTensors[3].geometry.maxSizes[0] != 1 ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != h ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != 1 ||
        in_defs->inputTensors[4].geometry.maxSizes[1] != h ||
        in_defs->inputTensors[5].geometry.maxSizes[1] != sv ||
        in_defs->inputTensors[5].geometry.maxSizes[2] != h ||
        // h41: attn is declared flat -- the scalar store honours dim0 only
        in_defs->outputTensors[0].geometry.maxSizes[0] != sv * h * nt ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != 1 ||
        in_defs->outputTensors[1].geometry.maxSizes[0] != sv ||
        in_defs->outputTensors[1].geometry.maxSizes[1] != sv ||
        in_defs->outputTensors[1].geometry.maxSizes[2] != h) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = h * row_blocks;
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    for (int i = 0; i < 6; i++) {
        map_dim_const(out_defs->inputTensorAccessPattern[i], 0,
                      in_defs->inputTensors[i].geometry.maxSizes[0]);
        map_dim_const(out_defs->inputTensorAccessPattern[i], 1,
                      in_defs->inputTensors[i].geometry.maxSizes[1]);
        if (in_defs->inputTensors[i].geometry.maxSizes[2] > 1) {
            map_dim_const(out_defs->inputTensorAccessPattern[i], 2,
                          in_defs->inputTensors[i].geometry.maxSizes[2]);
        }
    }
    for (int i = 0; i < 2; i++) {
        map_dim_const(out_defs->outputTensorAccessPattern[i], 0,
                      in_defs->outputTensors[i].geometry.maxSizes[0]);
        map_dim_const(out_defs->outputTensorAccessPattern[i], 1,
                      in_defs->outputTensors[i].geometry.maxSizes[1]);
        if (in_defs->outputTensors[i].geometry.maxSizes[2] > 1) {
            map_dim_const(out_defs->outputTensorAccessPattern[i], 2,
                          in_defs->outputTensors[i].geometry.maxSizes[2]);
        }
    }

    return copy_elf(blobs[blob_idx], out_defs);
}

// h139: the shipped body stays the default; the unroll-8 body is selectable by
// name (GGML_GAUDI_GDN_KERNEL) and by the sim's own enum. Both run the same
// arithmetic and the same descriptors.
tpc_lib_api::GlueCodeReturn instantiate_gated_delta_net_f32(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gated_delta_net_f32_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32,
        GGML_GAUDI_GDN_ROW_BLOCKS);
}

tpc_lib_api::GlueCodeReturn instantiate_gated_delta_net_f32_uj8(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gated_delta_net_f32_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_UJ8,
        GGML_GAUDI_GDN_UJ8_ROW_BLOCKS);
}

// h1269: the register-blocked sibling (16 row blocks per head) selected by
// GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_rb16. Same operand order,
// geometry and arithmetic as the shipped body; only the row split (and so the
// index-space dim0) differs.
tpc_lib_api::GlueCodeReturn instantiate_gated_delta_net_f32_rb16(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gated_delta_net_f32_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_RB16, 16);
}

// h37: the whole delta-net tower as one launch.
//   in  q {S_v,H_q,T}, k {S_v,H_k,T}, v {S_v,H,T}, beta {1,H,T}, gate {1,H,T},
//       s_in {S_v,S_v,H}, invn {1}
//   out attn {S_v*H*T} FLAT (the scalar store honours dim0 only), s_out {S_v,S_v,H}
// h39: beta/gate are the tower's own SIGMOID and MUL(SOFTPLUS(ADD)), already
// computed by their own device launches -- the block evaluates no special
// function beyond the recurrence's rsqrt (the LUT-cache overflow that made the
// in-kernel gates compute garbage on the card; see check_no_lut_overflow.cmake).
// Same index-space contract as gated_delta_net_f32: dim0 = H * ROW_BLOCKS.
// h1269: parameterized by the ELF and its row split so the shipped block body
// (8 blocks/head) and the fused sibling (2 blocks/head) share one validator.
static tpc_lib_api::GlueCodeReturn instantiate_gdn_block_f32_impl(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs,
    uint32_t                                 blob_idx,
    uint32_t                                 row_blocks) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 7 || in_defs->outputTensorNr != 2) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    for (int i = 0; i < 7; i++) {
        if (in_defs->inputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (in_defs->outputTensors[i].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }

    const uint64_t sv = in_defs->inputTensors[5].geometry.maxSizes[0];  // state dim0
    const uint64_t h  = in_defs->inputTensors[2].geometry.maxSizes[1];  // v heads
    const uint64_t nt = in_defs->inputTensors[2].geometry.maxSizes[2];  // tokens
    if (sv == 0 || h == 0 || nt == 0 || (sv % 64) != 0 || sv > 128) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    if (in_defs->inputTensors[2].geometry.maxSizes[0] != sv ||
        in_defs->inputTensors[5].geometry.maxSizes[1] != sv ||
        in_defs->inputTensors[5].geometry.maxSizes[2] != h ||
        // h41: flat attn, same convention as gated_delta_net_f32
        in_defs->outputTensors[0].geometry.maxSizes[0] != sv * h * nt ||
        in_defs->outputTensors[0].geometry.maxSizes[1] != 1 ||
        in_defs->outputTensors[1].geometry.maxSizes[0] != sv ||
        in_defs->outputTensors[1].geometry.maxSizes[1] != sv ||
        in_defs->outputTensors[1].geometry.maxSizes[2] != h) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank        = 5;
    out_defs->indexSpaceGeometry[0] = h * row_blocks;
    for (int d = 1; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    for (int i = 0; i < 7; i++) {
        const uint64_t d0 = in_defs->inputTensors[i].geometry.maxSizes[0];
        const uint64_t d1 = in_defs->inputTensors[i].geometry.maxSizes[1];
        const uint64_t d2 = in_defs->inputTensors[i].geometry.maxSizes[2];
        map_dim_const(out_defs->inputTensorAccessPattern[i], 0, d0);
        map_dim_const(out_defs->inputTensorAccessPattern[i], 1, d1);
        if (d2 > 1) {
            map_dim_const(out_defs->inputTensorAccessPattern[i], 2, d2);
        }
    }
    for (int i = 0; i < 2; i++) {
        const uint64_t d0 = in_defs->outputTensors[i].geometry.maxSizes[0];
        const uint64_t d1 = in_defs->outputTensors[i].geometry.maxSizes[1];
        const uint64_t d2 = in_defs->outputTensors[i].geometry.maxSizes[2];
        map_dim_const(out_defs->outputTensorAccessPattern[i], 0, d0);
        map_dim_const(out_defs->outputTensorAccessPattern[i], 1, d1);
        if (d2 > 1) {
            map_dim_const(out_defs->outputTensorAccessPattern[i], 2, d2);
        }
    }

    return copy_elf(blobs[blob_idx], out_defs);
}

tpc_lib_api::GlueCodeReturn instantiate_gdn_block_f32(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                      tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gdn_block_f32_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GDN_BLOCK_F32,
        GGML_GAUDI_GDN_BLOCK_ROW_BLOCKS);
}

// h1269: the fused GDN body selected by
// GGML_GAUDI_GDN_KERNEL=ggml_gated_delta_net_f32_fused. Same 7-in/2-out operand
// order and validation as the block tower, but the body keeps the shipped
// 2-block grid (kernels/gated_delta_net_f32_fused_gaudi2.c).
tpc_lib_api::GlueCodeReturn instantiate_gated_delta_net_f32_fused(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    return instantiate_gdn_block_f32_impl(
        in_defs, out_defs, GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_FUSED,
        GGML_GAUDI_GDN_FUSED_ROW_BLOCKS);
}

// h1213: the f32 <-> 16-bit casts (own ELF each; one input + one output).
//   cast_f32_to_bf16 / cast_f32_to_f16: src {K, n_tok} f32 -> dst {K, n_tok}
//     16-bit. Index space {ceil(K/128), n_tok}; each work point owns a
//     128-element block (two 64-lane loads, one 128-lane store).
//   cast_f16_to_f32: src {64, nb, n_tok} f16 -> dst {64, nb, n_tok} f32 with
//     nb = ceil(n/64). Index space {nb, n_tok}; each work point owns one
//     64-lane line (dim0 is the whole 64 within the point).
tpc_lib_api::GlueCodeReturn instantiate_cast(const tpc_lib_api::HabanaKernelParams * in_defs,
                                             tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                             uint32_t kernel) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 1 || in_defs->outputTensorNr != 1) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    out_defs->indexSpaceRank = 5;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    const bool cast_bf16_u2 = kernel == GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16_U2;
    if (kernel == GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16 || cast_bf16_u2 ||
        kernel == GGML_GAUDI2_KERNEL_CAST_F32_TO_F16) {
        const TensorDataType want_dst =
            (kernel == GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16 || cast_bf16_u2) ? DATA_BF16 : DATA_F16;
        const uint64_t block = cast_bf16_u2 ? 256u : 128u;
        if (in_defs->inputTensors[0].geometry.dataType != DATA_F32 ||
            in_defs->outputTensors[0].geometry.dataType != want_dst) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
        const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];  // K
        const uint64_t n_tok = in_defs->outputTensors[0].geometry.maxSizes[1];
        if (n == 0 || in_defs->inputTensors[0].geometry.maxSizes[0] != n) {
            return GLUE_INCOMPATIBLE_INPUT_SIZE;
        }
        out_defs->indexSpaceGeometry[0] = (n + block - 1) / block;
        out_defs->indexSpaceGeometry[1] = n_tok == 0 ? 1 : n_tok;
        for (int t = 0; t < 2; t++) {
            TensorAccessPattern & p = (t == 0) ? out_defs->inputTensorAccessPattern[0]
                                               : out_defs->outputTensorAccessPattern[0];
            p.mapping[0].indexSpaceDim = 0;
            p.mapping[0].a             = block;
            p.mapping[0].start_b       = 0;
            p.mapping[0].end_b         = (float) block - 1;
            p.mapping[1].indexSpaceDim = 1;
            p.mapping[1].a             = 1;
            p.mapping[1].start_b       = 0;
            p.mapping[1].end_b         = 0;
        }
        return copy_elf(blobs[kernel], out_defs);
    }

    // cast_f16_to_f32 (and the u4 four-chain variant)
    if (kernel != GGML_GAUDI2_KERNEL_CAST_F16_TO_F32 && kernel != GGML_GAUDI2_KERNEL_CAST_F16_TO_F32_U4) {
        return GLUE_FAILED;
    }
    if (in_defs->inputTensors[0].geometry.dataType != DATA_F16 ||
        in_defs->outputTensors[0].geometry.dataType != DATA_F32) {
        return GLUE_INCOMPATIBLE_DATA_TYPE;
    }
    const uint64_t nb    = in_defs->outputTensors[0].geometry.maxSizes[1];
    const uint64_t n_tok = in_defs->outputTensors[0].geometry.maxSizes[2];
    if (in_defs->outputTensors[0].geometry.maxSizes[0] != 64 || nb == 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[0] != 64) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const bool     u4    = kernel == GGML_GAUDI2_KERNEL_CAST_F16_TO_F32_U4;
    const uint32_t blk   = u4 ? 4u : 1u;
    out_defs->indexSpaceGeometry[0] = (nb + blk - 1) / blk;
    out_defs->indexSpaceGeometry[1] = n_tok == 0 ? 1 : n_tok;
    for (int t = 0; t < 2; t++) {
        TensorAccessPattern & p = (t == 0) ? out_defs->inputTensorAccessPattern[0]
                                           : out_defs->outputTensorAccessPattern[0];
        map_dim_const(p, 0, 64);
        p.mapping[1].indexSpaceDim = 0;
        p.mapping[1].a             = blk;
        p.mapping[1].start_b       = 0;
        p.mapping[1].end_b         = (float) blk - 1;
        p.mapping[2].indexSpaceDim = 1;
        p.mapping[2].a             = 1;
        p.mapping[2].start_b       = 0;
        p.mapping[2].end_b         = 0;
    }
    return copy_elf(blobs[kernel], out_defs);
}

// h1213: the Q4_0 / Q8_0 gate/up pair -- both FFN projections in one launch.
//   in  x_q   {K, n}      i8   (shared activation)
//       x_d   {K/32, n}   f32  (shared activation scale)
//       wq_a  {(K/2|K)*NP} i8  (projection 0 packed weights, flat)
//       wd_a  {NP, K/32}   f16 (projection 0 scales)
//       wq_b  {(K/2|K)*NP} i8  (projection 1 packed weights, flat)
//       wd_b  {NP, K/32}   f16 (projection 1 scales)
//   out out_a {N, n} f32  /   out_b {N, n} f32
// Index space dim0 = 2 * (NP/256): work items [0, nrb) run projection 0 (up)
// into out_a, [nrb, 2*nrb) projection 1 (gate) into out_b -- the kernel derives
// the half and the within-half row block from rb itself, so every tensor keeps
// the single-projection access pattern. `q4` selects the packed-plane width
// (K/2 nibbles for Q4_0, K bytes for Q8_0); `blob_idx` selects the ELF.
tpc_lib_api::GlueCodeReturn instantiate_gemv_gu(const tpc_lib_api::HabanaKernelParams * in_defs,
                                                tpc_lib_api::HabanaKernelInstantiation * out_defs,
                                                bool     q4,
                                                uint32_t blob_idx) {
    using namespace tpc_lib_api;
    if (in_defs->inputTensorNr != 6 || in_defs->outputTensorNr != 2) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }
    const TensorDataType want_in[6] = {DATA_I8,  DATA_F32, DATA_I8,
                                       DATA_F16, DATA_I8,  DATA_F16};
    for (int t = 0; t < 6; t++) {
        if (in_defs->inputTensors[t].geometry.dataType != want_in[t]) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }
    for (int t = 0; t < 2; t++) {
        if (in_defs->outputTensors[t].geometry.dataType != DATA_F32) {
            return GLUE_INCOMPATIBLE_DATA_TYPE;
        }
    }

    const uint64_t k     = in_defs->inputTensors[0].geometry.maxSizes[0];
    const uint64_t nb    = k / 32;
    const uint64_t n_pad = in_defs->inputTensors[3].geometry.maxSizes[0];
    const uint64_t n     = in_defs->outputTensors[0].geometry.maxSizes[0];
    const uint64_t nc    = in_defs->outputTensors[0].geometry.maxSizes[1];
    const uint64_t wq_sz = (q4 ? (k / 2) : k) * n_pad;
    if (k % 32 != 0 || n == 0 || n > n_pad || n_pad % 256 != 0 ||
        in_defs->inputTensors[0].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[1].geometry.maxSizes[0] != nb ||
        in_defs->inputTensors[1].geometry.maxSizes[1] != nc ||
        in_defs->inputTensors[2].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[3].geometry.maxSizes[1] != nb ||
        in_defs->inputTensors[4].geometry.maxSizes[0] != wq_sz ||
        in_defs->inputTensors[5].geometry.maxSizes[0] != n_pad ||
        in_defs->inputTensors[5].geometry.maxSizes[1] != nb ||
        in_defs->outputTensors[0].geometry.maxSizes[0] != n ||
        in_defs->outputTensors[1].geometry.maxSizes[0] != n ||
        in_defs->outputTensors[1].geometry.maxSizes[1] != nc) {
        return GLUE_INCOMPATIBLE_INPUT_SIZE;
    }

    out_defs->indexSpaceRank      = 5;
    out_defs->indexSpaceGeometry[0] = 2 * (n_pad / 256);  // half 0 up, half 1 gate
    out_defs->indexSpaceGeometry[1] = nc;
    for (int d = 2; d < 5; d++) {
        out_defs->indexSpaceGeometry[d] = 1;
    }

    // x_q {K,nc} and x_d {nb,nc}: whole vectors per work point
    for (int t = 0; t < 2; t++) {
        map_dim_const(out_defs->inputTensorAccessPattern[t], 0, t == 0 ? k : nb);
        out_defs->inputTensorAccessPattern[t].mapping[1].indexSpaceDim = 1;
        out_defs->inputTensorAccessPattern[t].mapping[1].a             = 1;
        out_defs->inputTensorAccessPattern[t].mapping[1].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[1].end_b         = 0;
    }
    // wq_a / wq_b: flat packed byte planes, one element per coordinate
    for (int t = 2; t <= 4; t += 2) {
        out_defs->inputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].a             = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].end_b         = (float) wq_sz - 1;
    }
    // wd_a / wd_b {n_pad, nb}: whole block axis, 256 rows per work point
    for (int t = 3; t <= 5; t += 2) {
        out_defs->inputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].a             = 256;
        out_defs->inputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->inputTensorAccessPattern[t].mapping[0].end_b         = 255;
        map_dim_const(out_defs->inputTensorAccessPattern[t], 1, nb);
    }
    // out_a / out_b {N,nc}: one row per (row-block, column)
    for (int t = 0; t < 2; t++) {
        out_defs->outputTensorAccessPattern[t].mapping[0].indexSpaceDim = 0;
        out_defs->outputTensorAccessPattern[t].mapping[0].a             = 1;
        out_defs->outputTensorAccessPattern[t].mapping[0].start_b       = 0;
        out_defs->outputTensorAccessPattern[t].mapping[0].end_b         = 0;
        out_defs->outputTensorAccessPattern[t].mapping[1].indexSpaceDim = 1;
        out_defs->outputTensorAccessPattern[t].mapping[1].a             = 1;
        out_defs->outputTensorAccessPattern[t].mapping[1].start_b       = 0;
        out_defs->outputTensorAccessPattern[t].mapping[1].end_b         = 0;
    }

    return copy_elf(blobs[blob_idx], out_defs);
}

}  // namespace

}  // namespace ggml::gaudi::glue

extern "C" tpc_lib_api::GlueCodeReturn GetKernelGuids(tpc_lib_api::DeviceId device_id,
                                                      uint32_t *            num_kernels,
                                                      tpc_lib_api::GuidInfo kernel_ids[]) {
    using namespace tpc_lib_api;
    if (num_kernels == nullptr) {
        return GLUE_FAILED;
    }
    if (device_id != DEVICE_ID_GAUDI2) {
        *num_kernels = 0;
        return GLUE_SUCCESS;
    }
    if (kernel_ids == nullptr) {
        *num_kernels = ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COUNT;
        return GLUE_SUCCESS;
    }
    if (*num_kernels < ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COUNT) {
        *num_kernels = ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COUNT;
        return GLUE_FAILED;
    }
    *num_kernels = ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COUNT;
    for (uint32_t i = 0; i < ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COUNT; i++) {
        strcpy(kernel_ids[i].name, ggml::gaudi::glue::kernel_names[i]);
    }
    return GLUE_SUCCESS;
}

extern "C" tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(
    const tpc_lib_api::HabanaKernelParams *  in_defs,
    tpc_lib_api::HabanaKernelInstantiation * out_defs) {
    using namespace tpc_lib_api;
    if (in_defs == nullptr || out_defs == nullptr) {
        return GLUE_FAILED;
    }

    for (uint32_t i = 0; i < ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COUNT; i++) {
        if (strcmp(in_defs->guid.name, ggml::gaudi::glue::kernel_names[i]) == 0) {
            switch (i) {
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ADD_F32:
                    return ggml::gaudi::glue::instantiate_add_f32(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ADD_F32_TAIL:
                    return ggml::gaudi::glue::instantiate_add_f32(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32:
                    return ggml::gaudi::glue::instantiate_gemv(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16:
                    return ggml::gaudi::glue::instantiate_gemv(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R2:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R4:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_R6:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16_R2:
                    return ggml::gaudi::glue::instantiate_gemv(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1:
                    return ggml::gaudi::glue::instantiate_quantize_q8_1(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0:
                    return ggml::gaudi::glue::instantiate_gemv_quant(in_defs, out_defs, i, /*q4*/ true);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0:
                    return ggml::gaudi::glue::instantiate_gemv_quant(in_defs, out_defs, i, /*q4*/ false);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_CONST:
                    // h1264 item 0: the const-x timing control. Same five-operand
                    // geometry as the shipped body; pass its OWN blob id.
                    return ggml::gaudi::glue::instantiate_gemv_quant(in_defs, out_defs, i, /*q4*/ false);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_C:
                    // h1264 item 2: the reader-only C form (one 64-lane x_d tensor
                    // read per 64 blocks + a lane broadcast). Same operands and
                    // index space; pass its OWN blob id (the h83 fall-through rule).
                    return ggml::gaudi::glue::instantiate_gemv_quant(in_defs, out_defs, i, /*q4*/ false);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XP:
                    // h1413: the Q8_0 decode in-plane probe (reads x_q bytes and
                    // x_d scale from x_pack). Five operands; pass its OWN blob id.
                    return ggml::gaudi::glue::instantiate_gemv_q8_0_lanes_xp(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XP);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP:
                    // h1413: the Q8_0 decode in-plane probe (x_q bytes from x_q,
                    // scale from x_pack). Five operands; pass its OWN blob id.
                    return ggml::gaudi::glue::instantiate_gemv_q8_0_lanes_xp(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_BC:
                    // h155/W-B: same geometry and arithmetic as the shipped
                    // Q8_0 body; x_q is a {K/4, n} i32 view so one packed load
                    // feeds four broadcasts through the W-A shuffle chain.
                    return ggml::gaudi::glue::instantiate_gemv_q8_0_lanes_bc(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4_BC:
                    // h156/W-D: the 4-column prefill tile with the same packed
                    // broadcast. Same operand geometry as the decode bc body
                    // (the tile lives inside the loop nest); pass its OWN blob
                    // id -- a fall-through would run the decode ELF (h83).
                    return ggml::gaudi::glue::instantiate_gemv_q8_0_lanes_bc(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4_BC);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_MXFP4:
                    return ggml::gaudi::glue::instantiate_gemv_mxfp4(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K:
                    return ggml::gaudi::glue::instantiate_gemv_q6_k(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_C:
                    // h1254: the reader-only C form (one 64-lane x_d tensor
                    // read per 64 blocks + a lane broadcast). Same operands and
                    // index space as the shipped body; pass its OWN blob id
                    // (the h83 fall-through lesson).
                    return ggml::gaudi::glue::instantiate_gemv_q6_k(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_C);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK2:
                    // h83: this fell through to the Q6_K case and so
                    // instantiated the SHIPPED decode blob -- the Tok2* sim
                    // cases were proving nothing about the tok2 body. Same
                    // operands and index space as the untiled kernel; the tile
                    // is internal to the loop nest, so only the blob differs.
                    return ggml::gaudi::glue::instantiate_gemv_q6_k(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK2);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_HOIST:
                    // h79: same operands and index space, only the loop nest
                    // differs; the blob is its own ELF so the check runs the
                    // hoisted body, not the shipped one
                    return ggml::gaudi::glue::instantiate_gemv_q6_k(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_HOIST);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4:
                    // h85: the shipped 4-column prefill body (n_tok >= 4). It
                    // had no sim oracle before; same operands and index space
                    // as the decode body, only the loop nest differs.
                    return ggml::gaudi::glue::instantiate_gemv_q6_k(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4_DIET:
                    // h85: the K21 weight-index walker on the 4-column body.
                    // Pass its OWN blob id explicitly -- h83's tok2 case fell
                    // through and instantiated the shipped decode ELF, so its
                    // sim cases proved nothing about the tok2 body.
                    return ggml::gaudi::glue::instantiate_gemv_q6_k(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4_DIET);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_K:
                    return ggml::gaudi::glue::instantiate_gemv_q4_k(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_K_GU:
                    // h104: both FFN halves in one launch (9 in / 2 out)
                    return ggml::gaudi::glue::instantiate_gemv_q4_k_gu(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K_GU:
                    // h112: the same pair for Q5_K; pass its OWN blob id (the
                    // h83 fall-through trap)
                    return ggml::gaudi::glue::instantiate_gemv_q4_k_gu(
                        in_defs, out_defs, true, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K_GU);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1S:
                    return ggml::gaudi::glue::instantiate_quantize_q8_1s(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4:
                    // same operands and index space as the untiled kernel;
                    // the tile is internal to the loop nest
                    return ggml::gaudi::glue::instantiate_gemv_q4_k(in_defs, out_defs, false,
                                                                    ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K:
                    return ggml::gaudi::glue::instantiate_gemv_q4_k(in_defs, out_defs, true,
                                                                    ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4:
                    return ggml::gaudi::glue::instantiate_gemv_q4_k(in_defs, out_defs, true,
                                                                    ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_IQ4_XS:
                    return ggml::gaudi::glue::instantiate_gemv_mxfp4(in_defs, out_defs,
                                                                     ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_IQ4_XS);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4:
                    return ggml::gaudi::glue::instantiate_gemv_mxfp4(in_defs, out_defs,
                                                                     ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_MUL_F32:
                    return ggml::gaudi::glue::instantiate_mul_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_F32:
                    return ggml::gaudi::glue::instantiate_rms_norm_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_F32_STRIDED:
                    // h192: its own 2-axis index space and its own ELF. Pass the
                    // strided instantiate explicitly so the sim cannot be handed
                    // the shipped blob (h79's hard-coded-blob lesson).
                    return ggml::gaudi::glue::instantiate_rms_norm_f32_strided(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SWIGLU_F32:
                    return ggml::gaudi::glue::instantiate_swiglu_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ROPE_F32:
                    return ggml::gaudi::glue::instantiate_rope_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SET_ROWS_F16:
                    return ggml::gaudi::glue::instantiate_set_rows(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SET_ROWS_F32:
                    return ggml::gaudi::glue::instantiate_set_rows(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SHUF_PROBE:
                    return ggml::gaudi::glue::instantiate_shuf_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_K35_PROBE:
                    return ggml::gaudi::glue::instantiate_k35_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32:
                    return ggml::gaudi::glue::instantiate_flash_attn_ext_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES:
                    // h109: same operands/index space; only the blob differs
                    // (the decay-select body). Pass the index explicitly — the
                    // FA instantiate used to hard-code the shipped blob (h83's
                    // fall-through lesson).
                    return ggml::gaudi::glue::instantiate_flash_attn_ext_f32(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2:
                    // h113: same operands/index space; the tile body is
                    // selected at decode inside the kernel. Pass its own id.
                    return ggml::gaudi::glue::instantiate_flash_attn_ext_f32(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_X2_PROBE:
                    return ggml::gaudi::glue::instantiate_x2_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_BC_PROBE:
                    return ggml::gaudi::glue::instantiate_bc_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK:
                    return ggml::gaudi::glue::instantiate_q8_splitk(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK1:
                    return ggml::gaudi::glue::instantiate_q8_splitk(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK1);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2:
                    return ggml::gaudi::glue::instantiate_q8_splitk(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET:
                    // h82: same geometry/partial plane as TOK2, only the loop
                    // nest differs (walked weight index); the blob is its own
                    // ELF so the sim checks the diet body, not the shipped one
                    return ggml::gaudi::glue::instantiate_q8_splitk(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET:
                    // h100: same geometry/partial plane as the diet; the
                    // activation loads walk their coordinates instead of
                    // rebuilding them per j step. Own ELF -> own blob.
                    return ggml::gaudi::glue::instantiate_q8_splitk(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_REDUCE_SPLITK:
                    return ggml::gaudi::glue::instantiate_reduce_splitk(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNPACK_PROBE:
                    return ggml::gaudi::glue::instantiate_unpack_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4:
                    // same geometry and operands as the untiled Q8_0 kernel;
                    // the tile is internal to the kernel's own loop nest
                    return ggml::gaudi::glue::instantiate_gemv_quant(in_defs, out_defs, i, /*q4*/ false);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SCALE_F32:
                    return ggml::gaudi::glue::instantiate_scale_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNARY_SILU:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNARY_SIGMOID:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNARY_SOFTPLUS:
                    return ggml::gaudi::glue::instantiate_unary_f32(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_BF16_PROBE:
                    return ggml::gaudi::glue::instantiate_bf16_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_S4_PROBE:
                    return ggml::gaudi::glue::instantiate_s4_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_LD_PROBE:
                    return ggml::gaudi::glue::instantiate_ld_probe(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GET_ROWS_F32:
                    return ggml::gaudi::glue::instantiate_get_rows_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_F32:
                    return ggml::gaudi::glue::instantiate_copy_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_PACKED_F32:
                    return ggml::gaudi::glue::instantiate_copy_packed_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS:
                    // h481: the Q4_0 GEMV with the bias epilogue. Own operand
                    // set (five inputs) and own geometry, so its own blob.
                    return ggml::gaudi::glue::instantiate_gemv_q4_0_bias(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_RMS_NORM_SCALE_F32:
                    // h889/L8: the fused rms_norm + rank-1 scale body. Own
                    // operand set (three inputs) and own ELF.
                    return ggml::gaudi::glue::instantiate_rms_norm_scale_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32:
                    return ggml::gaudi::glue::instantiate_gated_delta_net_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_UJ8:
                    return ggml::gaudi::glue::instantiate_gated_delta_net_f32_uj8(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GDN_BLOCK_F32:
                    return ggml::gaudi::glue::instantiate_gdn_block_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_RB16:
                    // h1269: same 6-in/2-out recurrence as the shipped body,
                    // 16 row blocks per head; own blob.
                    return ggml::gaudi::glue::instantiate_gated_delta_net_f32_rb16(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_FUSED:
                    // h1269: the fused block body (7 in / 2 out, 2 row blocks);
                    // own blob.
                    return ggml::gaudi::glue::instantiate_gated_delta_net_f32_fused(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CONCAT_F32:
                    return ggml::gaudi::glue::instantiate_concat_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32:
                    return ggml::gaudi::glue::instantiate_shuffle_transpose_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_TOK2:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F32_TOK4:
                    // same operands and index space as the shipped f32 GEMV
                    // ({N rows, n columns}); the token tile is internal to the
                    // kernel's own loop nest (its c0 step is K2_TOK).
                    return ggml::gaudi::glue::instantiate_gemv(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK:
                    // h133: its own geometry (128-row blocks x K2_N column
                    // tiles) and a DATA_F16 activation, so it takes its own
                    // instantiate. Own ELF -> own blob.
                    return ggml::gaudi::glue::instantiate_gemm_f16(
                        in_defs, out_defs, ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS:
                    // h1005: the blk128 bias body. Its own operand geometry
                    // (packed activation plane + 512-row items + a fifth bias
                    // input), so its own instantiate and its own blob.
                    return ggml::gaudi::glue::instantiate_gemv_q4_0_blk128bias(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP:
                    // h1234: the same body with x_d read from the plane; same
                    // four-operand geometry, own instantiate and own blob.
                    return ggml::gaudi::glue::instantiate_gemv_q4_0_blk128shuf_xp(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR:
                    // h1237: the reader-only body (x_d read as a tensor row);
                    // same four-operand geometry, own instantiate and own blob.
                    return ggml::gaudi::glue::instantiate_gemv_q4_0_blk128shuf_xr(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK_XP:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK:
                    // h1245: the PACK=1 quantizers (1 in / 3 out: the blk128
                    // plane); pass its OWN blob id so the xp and shipped
                    // packers never share an ELF (h83 lesson).
                    return ggml::gaudi::glue::instantiate_quantize_q8_1_pack(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_ZP:
                    // h1245: the zero-point Q4_0 lanes body; the shipped
                    // body's 4-operand geometry and index space, own blob.
                    return ggml::gaudi::glue::instantiate_gemv_quant(in_defs, out_defs, i, /*q4*/ true);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS_XR:
                    // h1239 item 3: the reader-only fused residual body; the
                    // bias body's 5-operand geometry, own instantiate and own blob.
                    return ggml::gaudi::glue::instantiate_gemv_q4_0_blk128bias_xr(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CAST_F32_TO_F16:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CAST_F16_TO_F32:
                    // h1213: one output dtype per cast; the instantiate infers
                    // the geometry from the enum.
                    return ggml::gaudi::glue::instantiate_cast(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_ADD_BCAST_F32:
                    // h1213: same operand geometry as mul_f32 (the same source
                    // with -DMUL_OP_ADD); pass its OWN blob id (h83 lesson).
                    return ggml::gaudi::glue::instantiate_mul_f32(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_PACKED_F32_SQZ0PROBE:
                    // h1213: the same squeeze store with the counter initialised;
                    // pass its OWN blob id.
                    return ggml::gaudi::glue::instantiate_copy_packed_f32(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_MXFP4_LANES_TOK4:
                    // h1213: same 5-operand geometry as the untiled MXFP4 body;
                    // the 4-column tile is internal to the loop nest.
                    return ggml::gaudi::glue::instantiate_gemv_mxfp4(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_TOK4:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_TOK_ZW4:
                    // h1213: same 4-operand q4 geometry as the untiled Q4_0 body;
                    // the 4-column tile is internal to the loop nest.
                    return ggml::gaudi::glue::instantiate_gemv_quant(in_defs, out_defs, i, /*q4*/ true);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GU:
                    // h1213: the Q4_0 gate/up pair (6 in / 2 out).
                    return ggml::gaudi::glue::instantiate_gemv_gu(in_defs, out_defs, /*q4*/ true, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU:
                    // h1213: the Q8_0 gate/up pair (6 in / 2 out, K-byte w_q).
                    return ggml::gaudi::glue::instantiate_gemv_gu(in_defs, out_defs, /*q4*/ false, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU_HOIST:
                    // h1269: the same Q8_0 pair with the K21 activation walker
                    // hoisted; same 6-in/2-out geometry, own blob.
                    return ggml::gaudi::glue::instantiate_gemv_gu(in_defs, out_defs, /*q4*/ false, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16A:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16A_R2:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_F16A_R6:
                    // h1260: the wide-activation f16 GEMV(s); instantiate_gemv
                    // infers the 16-bit activation dtype from the enum.
                    return ggml::gaudi::glue::instantiate_gemv(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_BF16A_R2:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_BF16A_R6:
                    // h1422: the BF16 rows-per-item bodies; wide-activation
                    // operands, index space ceil(N/R).
                    return ggml::gaudi::glue::instantiate_gemv(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CAST_F16_TO_F32_U4:
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16_U2:
                    // h1422 Job 2: the unrolled cast bodies.
                    return ggml::gaudi::glue::instantiate_cast(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP:
                    // h1260: the log1p-softplus x scale epilogue (6 in / 1 out).
                    return ggml::gaudi::glue::instantiate_gemv_q4_0_bias_splp(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SSM_CONV_F32:
                    // h1260: the depthwise f32 SSM conv (2 in / 1 out).
                    return ggml::gaudi::glue::instantiate_ssm_conv_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SSM_CONV_UPDATE_F32:
                    // h1479 L3: the decode conv-update body (3 in / 2 out:
                    // window {4*ch}, weight {4*ch}, dir_tab {1536} u8 ->
                    // out {ch}, state_wr {3*ch}; contiguity + two-shuffle
                    // decomposition of the compaction and state gather).
                    return ggml::gaudi::glue::instantiate_ssm_conv_update_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SIGMOID_EXACT_F32:
                    // h1440 Item 2: the bit-exact f32 sigmoid (1 in / 1 out,
                    // flat 64-lane blocks; same geometry as the unary bodies).
                    return ggml::gaudi::glue::instantiate_unary_f32(in_defs, out_defs, i);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_DSV4_HC_POST_F32:
                    // h1441: the fused hyper-connection combine (3 in / 1 out).
                    return ggml::gaudi::glue::instantiate_dsv4_hc_post_f32(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_MUL_F32_SCALAR_BCAST:
                    // h1441: a {N} * b {1} scalar broadcast (2 in / 1 out); the
                    // flat-f32 geometry with the {1} second operand.
                    return ggml::gaudi::glue::instantiate_flat_f32(in_defs, out_defs, i, /*has_scalar*/ true);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_MUL_F32_DIM0_BCAST:
                    // h1443: a {n,k} * b {1,k} dim0 broadcast (2 in / 1 out);
                    // index space {ceil(n/64), k, 1}.
                    return ggml::gaudi::glue::instantiate_mul_f32_dim0_bcast(in_defs, out_defs);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SCALE_F32_EXACT:
                    // h1443: the bit-exact scalar multiply (2 in / 1 out); the
                    // same flat-f32 geometry as scale_f32.
                    return ggml::gaudi::glue::instantiate_flat_f32(in_defs, out_defs, i, /*has_scalar*/ true);
                case ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SILU_EXACT_F32:
                    // h1485: the bit-exact f32 SiLU of the conv output (1 in /
                    // 1 out, flat 64-lane blocks; same geometry as the unary
                    // bodies).
                    return ggml::gaudi::glue::instantiate_unary_f32(in_defs, out_defs, i);
            }
        }
    }
    return GLUE_FAILED;
}
