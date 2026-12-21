// kernels/glue/entry_points.hpp — glue declarations (sim-harness only).
//
// This glue implements the tpc_lib_api contract (gc_interface.h from the
// pinned habanatools deb) so the TPC simulator / test-core can instantiate
// our kernels. On the HLTHUNK route it is NEVER loaded at runtime — no GUIDs,
// no GC_KERNEL_PATH; the H3 loader consumes the ELF blobs directly.

#pragma once

#include <cstdint>

// proprietary-marked vendor headers — never edit them; the anonymous-struct
// pedantic noise they emit under -Wpedantic is suppressed at the include site
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <gc_interface.h>
#include <tpc_kernel_lib_interface.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace ggml::gaudi::glue {

// stable GUID indices into GetKernelGuids' output — tests and any future
// consumer reference kernels by position
enum ggml_gaudi2_kernel : uint32_t {
    GGML_GAUDI2_KERNEL_ADD_F32    = 0,
    GGML_GAUDI2_KERNEL_GEMV_F32   = 1,
    GGML_GAUDI2_KERNEL_GEMV_BF16  = 2,
    // H4 Phase 2 (K1): block GEMV, R rows per work item
    GGML_GAUDI2_KERNEL_GEMV_F32_R2  = 3,
    GGML_GAUDI2_KERNEL_GEMV_F32_R4  = 4,
    GGML_GAUDI2_KERNEL_GEMV_F32_R8  = 5,
    GGML_GAUDI2_KERNEL_GEMV_F32_R16 = 6,
    // Q2: symmetric Q8_1 activation quantizer (f32 -> i8 + f32 block scales)
    GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1 = 7,
    // N2: Q4_0 GEMV (packed nibble weights, same int8 MAC machinery)
    GGML_GAUDI2_KERNEL_GEMV_Q4_0 = 8,
    // K8a: Q8_0 GEMV (int8 weights on the same machinery; sim coverage added
    // with K16, when the kernel gained its token axis)
    GGML_GAUDI2_KERNEL_GEMV_Q8_0 = 9,
    // K19: MXFP4 GEMV (E2M1 nibbles gathered through a 256-byte LUT, E8M0 scale)
    GGML_GAUDI2_KERNEL_GEMV_MXFP4 = 10,
    // D7: f32 elementwise multiply (same-shape or row-broadcast)
    GGML_GAUDI2_KERNEL_MUL_F32      = 11,
    // D7: f32 RMS norm (LUT reduce + shuffle broadcast + special-function rsqrt)
    GGML_GAUDI2_KERNEL_RMS_NORM_F32 = 12,
    // D7: fused SwiGLU (silu(gate) * up), one op for the FFN's gate/up -> down
    GGML_GAUDI2_KERNEL_SWIGLU_F32 = 13,
    // P1b: RoPE (NORMAL, f32) — device-side cos/sin plus the pair exchange
    GGML_GAUDI2_KERNEL_ROPE_F32 = 14,
    // P1b: KV-cache row scatter, f32 rows into an f16 / f32 cache
    GGML_GAUDI2_KERNEL_SET_ROWS_F16 = 15,
    GGML_GAUDI2_KERNEL_SET_ROWS_F32 = 16,
    // probe (not a ggml op): pins the f32 SHUFFLE direction encoding
    GGML_GAUDI2_KERNEL_SHUF_PROBE = 17,
    // P1c: fused decode flash attention (one query token, f16 K/V, mask)
    GGML_GAUDI2_KERNEL_FATTN_F32 = 18,
    // probe (not a ggml op): pins the int8 MAC x2 operand -> lane map (K12)
    GGML_GAUDI2_KERNEL_X2_PROBE = 19,
    // K22: split-K Q8 GEMV + its partial reduce
    GGML_GAUDI2_KERNEL_Q8_SPLITK = 20,
    GGML_GAUDI2_KERNEL_REDUCE_SPLITK = 21,
    // probe (not a ggml op): what SW_UNPACK | SW_UNPCK_4_TO_8 does on a load (K17)
    GGML_GAUDI2_KERNEL_UNPACK_PROBE = 22,
    // K25: token-tiled Q8_0 GEMV (split-1 prefill, 4 columns share each load)
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4 = 23,
    // qwen3.5 hybrid ladder: SCALE (dst = src * scalar) + the unary ops the
    // delta-net tower runs per SSM layer, one ELF each
    GGML_GAUDI2_KERNEL_SCALE_F32    = 24,
    GGML_GAUDI2_KERNEL_UNARY_SILU   = 25,
    GGML_GAUDI2_KERNEL_UNARY_SIGMOID  = 26,
    GGML_GAUDI2_KERNEL_UNARY_SOFTPLUS = 27,
    // probe (not a ggml op): the 128-lane bf16 MAC, its income, the f32->bf16
    // rounding and a 128-lane load past dims[0] (K29-M0)
    GGML_GAUDI2_KERNEL_BF16_PROBE = 28,
    // probe (not a ggml op): LANE_ID_1b, and the i8 SHUFFLE's direction
    // encoding (it gathers inside the lane's own 64-lane group)
    GGML_GAUDI2_KERNEL_S4_PROBE = 29,
    // probe (not a ggml op): global scalar-load broadcast granularity, and what
    // a wide->byte vector cast does (K28' operand assembly, h19)
    GGML_GAUDI2_KERNEL_LD_PROBE = 30,
    // h20: GET_ROWS gather (f32 table, i32 indices) — the 27B delta-net
    // tower's largest CPU-side byte mover
    GGML_GAUDI2_KERNEL_GET_ROWS_F32 = 31,
    // h21 delta-net consumer set: flat f32 copy (CPY) and the gated delta
    // rule, the consumer that keeps the recurrent state device-resident
    GGML_GAUDI2_KERNEL_COPY_F32 = 32,
    GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32 = 33,
    // D1: Q6_K GEMV (6-bit super-block decoded on the host, per-16 sub-scale)
    GGML_GAUDI2_KERNEL_GEMV_Q6_K = 34,
    // D1: Q4_K GEMV (affine: d*sc*q - dmin*m, min term via the block sums) and
    // its activation quantizer variant that emits those sums
    GGML_GAUDI2_KERNEL_GEMV_Q4_K      = 35,
    GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1S = 36,
    // probe (not a ggml op): REDUCE_MAX/ADD scope, MOV_DUAL_GROUP src/dest
    // group semantics, and convert_float256_to_char256's order + rounding (K35)
    GGML_GAUDI2_KERNEL_K35_PROBE = 37,
    // K36: token-tiled Q4_K GEMV (prefill, 4 columns share each weight load)
    GGML_GAUDI2_KERNEL_GEMV_Q4_K_TOK4 = 38,
    // K37: Q5_K GEMV (Q4_K's affine split with 5-bit codes in a byte plane)
    // and its prefill tile
    GGML_GAUDI2_KERNEL_GEMV_Q5_K      = 39,
    GGML_GAUDI2_KERNEL_GEMV_Q5_K_TOK4 = 40,
    // K38: IQ4_XS GEMV (kvalues_iq4nl through the shuffle LUT, signed f32
    // scale plane) and its prefill tile
    GGML_GAUDI2_KERNEL_GEMV_IQ4_XS      = 41,
    GGML_GAUDI2_KERNEL_GEMV_IQ4_XS_TOK4 = 42,
    // h36/h37: the whole qwen3.5 delta-net tower as one launch (both gates,
    // both L2 norms, the recurrence, both writes). Its 12 operands + 3
    // ordering tensors are why the sim harness' tensor cap is 16, not 8.
    GGML_GAUDI2_KERNEL_GDN_BLOCK_F32 = 43,
    // K44: split-K Q8 GEMV with a column tile (prefill; tok1 is the control,
    // tok2 the ship candidate). Appended at the end so the h45/h46 plans do not
    // renumber each other; tok4 is deliberately absent (VLM spill).
    GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK1 = 44,
    GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2 = 45,
    // K43 item 2: token-tiled Q6_K GEMV. Two columns share each weight load
    // (the 4-column grid points spill to VLM; the production point is 2x4).
    GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK2 = 46,
    // h54: dim-0 CONCAT, dense dim0 only (the delta tower's transposed-src1
    // form is not claimable -- the tensor unit does not walk a non-unit dim0
    // stride; see gaudi-ops.cpp:50-52)
    GGML_GAUDI2_KERNEL_CONCAT_F32    = 47,
    // h57 item 0: f32 16x16 register-tile transpose (SHUFFLE broadcast + sel).
    // Not claimed by a ggml op yet -- item 1 wires it into the CONCAT src1 form.
    GGML_GAUDI2_KERNEL_SHUFFLE_TRANSPOSE_F32 = 48,
    // h73 item 0: f32 prefill token tile — K2_TOK output columns share one
    // weight load (the shipped body re-issues the plane per column). T=4 is the
    // shipping shape, T=2 the low-pressure control.
    GGML_GAUDI2_KERNEL_GEMV_F32_TOK2 = 49,
    GGML_GAUDI2_KERNEL_GEMV_F32_TOK4 = 50,
    // h79: q6_K decode body with the K21 int5 walkers hoisted to the b level
    // (same operands and index space as GEMV_Q6_K; only the loop nest differs).
    // Own ELF so the shipped body stays loadable as the A/B control.
    GGML_GAUDI2_KERNEL_GEMV_Q6_K_HOIST = 51,
    // h82: the q8_0 split-K tok2 prefill body with the K21 int5 walker on the
    // weight index. Same operands/index space; own ELF so the shipped body is
    // still the A/B control and the sim can prove the diet exact.
    GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_DIET = 52,
    // h85: the K43 4-column prefill body (the shipped n_tok >= 4 default) and
    // the same body with the K21 weight-index walker (-DK2_IDXWALK=1). The
    // 4-column body never had a sim oracle; registering both gives the diet a
    // control and lets the sim prove the walker exact against the CPU
    // reference. The two blobs must be distinct ELFs (h83's fall-through bug).
    GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4      = 53,
    GGML_GAUDI2_KERNEL_GEMV_Q6_K_TOK4_DIET = 54,
    // h100: the h99 activation-side K21 walker on the q8 split-K tok2 body.
    // Same operands/index space as Q8_SPLITK_TOK2_DIET (only the activation
    // loads walk their coordinates); own ELF so the shipped diet stays the A/B
    // control and the sim can prove the walker exact.
    GGML_GAUDI2_KERNEL_Q8_SPLITK_TOK2_ADIET = 55,
    // h104: the affine Q4_K gate/up pair — two 256-row projections in one
    // launch. 11 operands (3 activation, 6 weight, 2 output); half 0 is up,
    // half 1 gate. Own ELF so the single body stays the A/B control.
    GGML_GAUDI2_KERNEL_GEMV_Q4_K_GU = 56,
    // h109/K50 stage (a): the FA single-chain bodies with one Cephes exp + the
    // decay select instead of two LUT exps. Same operands/index space as
    // FATTN_F32; own ELF so the shipped body stays the A/B control and the sim
    // can prove the swap exact. The prefill tile body is unchanged in this ELF.
    GGML_GAUDI2_KERNEL_FATTN_F32_CEPHES = 57,
    // h112: the affine Q5_K gate/up pair — Q4_K's 11-operand pair with the
    // one-byte q5_K code plane (no unpack). Own ELF so the two-launch path and
    // the Q4_K pair's ELF stay the A/B controls.
    GGML_GAUDI2_KERNEL_GEMV_Q5_K_GU = 58,
    // h113/K50 stage (b): the Cephes base with the 2-chain tile body selected
    // at decode (even gqa). Own ELF so the shipped and stage-(a) bodies stay
    // the card A/B controls by name.
    GGML_GAUDI2_KERNEL_FATTN_F32_CHAINS2 = 59,
    // h115/D16: the dense ADD with the tail group stored through
    // v_f32_st_tnsr_partial. Own ELF so the dense body and its dispatch prefix
    // stay the A/B control; selected by name only when nelements % 64 != 0.
    GGML_GAUDI2_KERNEL_ADD_F32_TAIL = 60,
    // h133: the f16 token-tile prefill GEMM — 128 output rows in the lanes of
    // one f16 weight load, K2_N=8 column accumulators (f16 MAC, f32 acc).
    // Own ELF; the decode GEMV stays the control by name.
    GGML_GAUDI2_KERNEL_GEMM_F16_WIDE_TOK = 61,
    // h139: the gated-delta body with the token pass written out for s_in/s_out
    // and a one-row `#pragma unroll 8` loop (h21/h131 candidate: 327,810 vs
    // 371,206 sim cycles). Own ELF so the shipped 2-row body stays the A/B
    // control by name (GGML_GAUDI_GDN_KERNEL).
    GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_UJ8 = 62,
    // h140: the narrow f16 GEMV body (f16 weights, f32 activation) — the
    // GGML_GAUDI_WIDE_ACT=0 A/B arm. h133 measured the 128-lane f16 tensor
    // load de-interleaves; this body may not compensate for it.
    GGML_GAUDI2_KERNEL_GEMV_F16 = 63,
    // h155/W-A: what a global scalar load broadcasts when the descriptor's
    // element size is 4 B (h19 only ever declared the input i8 — the runtime
    // element-size field was the one untested degree of freedom), and the
    // SHUFFLE mint chain that would turn one packed load into 4 broadcasts.
    GGML_GAUDI2_KERNEL_BC_PROBE = 64,
    // h155/W-B: the q8_0 decode GEMV whose activation broadcasts are minted
    // from packed 4-byte loads (W-A's chain) instead of one scalar load per
    // byte. Same operands/arithmetic; x_q is a {K/4, n} i32 view. Own ELF so
    // the shipped lanes body stays the A/B control by name.
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_BC = 65,
    // h156/W-D: the 4-column q8_0 prefill tile with the h155 packed activation
    // broadcast (own ELF; the shipped tile stays the A/B control by name). Same
    // operands/index space as the shipped tile, except x_q is the {K/4, n} i32
    // view (the `_bc` descriptor seam in gaudi-ops.cpp).
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_TOK4_BC = 66,
    // h192: the strided RMS norm (a 2-axis {ne1, ne2} index space and explicit
    // element strides on dims 1-2). Own ELF so the shipped one-axis body and
    // its five dense sim cases stay the control, and the sim can prove the
    // strided body is a different ELF (h79's hard-coded-blob lesson).
    GGML_GAUDI2_KERNEL_RMS_NORM_F32_STRIDED = 67,
    // h299: the packed conv-state copy — one 64-lane load (16 channels x 4
    // taps, the view starting one element into the concat) + one squeeze store
    // of the 48 kept lanes (lane & 3 != 3). Own ELF so the shipped copy_f32
    // strided body stays the A/B control byte-for-byte.
    GGML_GAUDI2_KERNEL_COPY_PACKED_F32 = 68,
    // h481: the Q4_0 GEMV with a bias epilogue (y = W.x + b in one launch).
    // Fuses the delta tower's 48 in-split MUL_MAT -> ADD pairs; the matmul is
    // the shipped gemv_q4_0_zp body unchanged and the bias is read once in the
    // epilogue. Own ELF so the two-launch chain stays the A/B control.
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS = 69,
    // h889/L8: rms_norm with the per-channel scale fused into its epilogue —
    // the shipped rms_norm_f32 body plus one load and multiply, writing the
    // model-norm MUL's bytes in one launch. Own ELF so the two-launch chain
    // (rms_norm_f32 then mul_f32) stays the A/B control.
    GGML_GAUDI2_KERNEL_RMS_NORM_SCALE_F32 = 70,
    // h1005: the bias-ONLY epilogue on the shipped blk128 decode body — the
    // 512-row item, packed activation plane and acc16 zp MAC of
    // gemv_q4_0_blk128shuf plus one `acc + b` per output row. Own ELF so the
    // shipped blk128 plane and the natural-plane gemv_q4_0_bias body stay the
    // A/B controls by name.
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS = 71,
    // h1213: sim glue for the 13 op-bitten shipped kernels. 10 are glueable
    // through the enum harness (the casts, add_bcast, the packed-copy probe,
    // the MXFP4 tile, both Q4_0/Q8_0 gate/up pairs and both Q4_0 prefill
    // tiles); the 3 launcher sync primitives (signal / wait_idx / wait_so) are
    // NOT enum-instantiable and stay card-only (see the manifest exclusion note).
    GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16          = 72,
    GGML_GAUDI2_KERNEL_CAST_F32_TO_F16           = 73,
    GGML_GAUDI2_KERNEL_CAST_F16_TO_F32           = 74,
    GGML_GAUDI2_KERNEL_ADD_BCAST_F32             = 75,
    GGML_GAUDI2_KERNEL_COPY_PACKED_F32_SQZ0PROBE = 76,
    GGML_GAUDI2_KERNEL_GEMV_MXFP4_LANES_TOK4     = 77,
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GU        = 78,
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_TOK4      = 79,
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_TOK_ZW4   = 80,
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU        = 81,
    // h1234: the shipped blk128 decode body with its per-block x_d scalar load
    // replaced by one f32 shuffle from the packed plane's dead bytes (the
    // producer is quantize_q8_1_pack with XD_IN_PLANE=1). Own ELF, opt-in by
    // GGML_GAUDI_Q4_XD_IN_PLANE=1.
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XP = 82,
    // h1237: the shipped blk128 decode body with the per-block x_d scalar load
    // replaced by ONE 64-lane x_d tensor read per group of 64 blocks plus a
    // documented lane broadcast (the reader-only body; the producer is the
    // SHIPPED quantize_q8_1_pack). Bitwise the shipped body's. Own ELF so the
    // shipped and xp bodies stay the A/B controls by name; opt-in by
    // GGML_GAUDI_Q4_XD_IN_PLANE=xr.
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128SHUF_XR = 83,
    // h1245: the xp pair's PRODUCER -- the PACK=1 activation quantizer that
    // also writes the blk128 packed plane with the block scale spliced into
    // the dead bytes (tests/quantize_q8_1_packprobe_gaudi2.c, -DPACK=1
    // -DXD_IN_PLANE=1). The live plane producer since c7fe10a43; glued so the
    // sim can run the producer -> reader chain instead of a host-built plane.
    GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK_XP = 84,
    // h1245: the SHIPPED PACK=1 packer (-DPACK=1, plain plane: the dead bytes
    // carry replicated codes, no scale) -- the xr state's producer and the
    // chain test's control arm. Own blob so the two packers stay distinct.
    GGML_GAUDI2_KERNEL_QUANTIZE_Q8_1_PACK = 85,
    // h1245: the shipped Q4_0 lanes GEMV with the zero point moved into the
    // MAC (v_i8_mac_x2_zp_b, zp = -8). Same 4-operand geometry and index space
    // as GEMV_Q4_0; own blob so the nibble-unpack body stays the control.
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_ZP = 86,
    // h1239 item 3: the shipped FUSED residual body (GEMV_Q4_0_BLK128BIAS: the
    // blk128 decode body + the bias-only epilogue) with the per-block x_d
    // scalar load replaced by ONE 64-lane x_d tensor read per group of 64
    // blocks plus a lane broadcast (the reader-only form; the producer is
    // unchanged, the plain x_d tensor is read). Bitwise the shipped fused
    // body's (card-proven model-free). Own ELF so the shipped fused body stays
    // the A/B control by name; default ON, GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=0
    // restores the control. Five operands like the bias body, own blob.
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_BLK128BIAS_XR = 87,
    // h1254: the shipped Q6_K decode body with the per-block x_d scalar load
    // replaced by ONE 64-lane x_d tensor read per group of 64 blocks plus a
    // documented lane broadcast (the reader-only C form; the producer is the
    // shipped activation quantizer, the ordinary x_d tensor is read). Bitwise
    // the shipped body's. Own ELF so the shipped body stays the A/B control by
    // name; dispatch stays on the shipped body until the model-free card probe
    // prices this one.
    GGML_GAUDI2_KERNEL_GEMV_Q6_K_C = 88,
    // h1260: the shipped 16-bit-ACTIVATION GEMV bodies (K3 bf16 / K15 f16). The
    // 2-operand geometry of GEMV_BF16/F16 but BOTH operands 16-bit; own blobs.
    GGML_GAUDI2_KERNEL_GEMV_BF16A = 89,
    GGML_GAUDI2_KERNEL_GEMV_F16A = 90,
    // h1260: the shipped Q4_0 GEMV with the log1p-softplus epilogue
    // (softplus(acc + bias) * scale); six inputs / one output, own blob.
    GGML_GAUDI2_KERNEL_GEMV_Q4_0_BIAS_SPLP = 91,
    // h1260: the shipped depthwise SSM conv (GGML_OP_SSM_CONV, d_conv == 4); two
    // inputs / one output, own blob.
    GGML_GAUDI2_KERNEL_SSM_CONV_F32 = 92,
    // h1269: three shipped bodies with an executing-OUTPUT twin. The gate/up
    // hoist sibling (own blob, same 6-in/2-out pair geometry), the delta
    // tower's 16-block register-blocked body, and the fused GDN block body
    // (7-in/2-out, 2 blocks/head). h1390 retired the D4 walk-pair body (id 96)
    // and renumbered the two Q8_0 control blobs.
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU_HOIST = 93,
    GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_RB16 = 94,
    GGML_GAUDI2_KERNEL_GATED_DELTA_NET_F32_FUSED = 95,
    // h1264 item 0: the shipped Q8_0 decode body with the per-block x_d
    // activation-scale load replaced by the constant 1.0 (the model-free timing
    // control for the scale-load route). Own ELF, never selected by dispatch;
    // the SPMU q8 fixture launches it under GAUDI_Q8_CONST=1.
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_CONST = 96,
    // h1264 item 2: the reader-only C form of the Q8_0 decode body (one 64-lane
    // x_d tensor read per 64 blocks + a lane broadcast). Bitwise the shipped
    // body's. Own ELF so the shipped body stays the A/B control by name; decode
    // dispatch names it through GGML_GAUDI_Q8_KERNEL.
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_C = 97,
    // h1413: the Q8_0 decode in-plane probe bodies (the shipped `_lanes` operand
    // list plus an x_pack activation plane inserted after x_d). xp reads the
    // activation bytes AND the block scale from x_pack; xdp reads the bytes from
    // x_q and only the scale from x_pack. Own ELFs, sim twins bitwise vs the
    // shipped body; reached only through the sim and the model-free probe rung
    // by name -- NOT dispatched by default (the default allocate no x_pack).
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XP = 98,
    GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_XDP = 99,
    // h1422: the dense BF16 decode GEMV body family (own ELFs, selected by
    // GGML_GAUDI_BF16_GEMV_BODY). Same operands as GEMV_BF16A; r2/r4/r6 own
    // ceil(N/R) work items (two / four / six output rows per item), r2g/r4g are
    // the guarded-only snapshot twins of r2/r4, and k2 is the one-row K-unroll-2
    // control (N items). The sealed gemv_bf16a_r8 spilled to VLM and is not
    // registered.
    GGML_GAUDI2_KERNEL_GEMV_BF16A_R2  = 100,
    GGML_GAUDI2_KERNEL_GEMV_BF16A_R4  = 101,
    GGML_GAUDI2_KERNEL_GEMV_BF16A_R6  = 102,
    GGML_GAUDI2_KERNEL_GEMV_BF16A_R2G = 103,
    GGML_GAUDI2_KERNEL_GEMV_BF16A_R4G = 104,
    GGML_GAUDI2_KERNEL_GEMV_BF16A_K2  = 105,
    // h1422 Job 2: the unrolled cast bodies (GGML_GAUDI_CAST_BODY=unroll):
    // f16->f32 four-chain widen and f32->bf16 two-group cast.
    GGML_GAUDI2_KERNEL_CAST_F16_TO_F32_U4 = 106,
    GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16_U2 = 107,
    GGML_GAUDI2_KERNEL_COUNT    = 108,
};

// gated_delta_net row ranges per head: the launch's index-space dim0 is
// heads * this. Keep in sync with GDN_ROW_BLOCKS in the kernel and the
// dispatch (gaudi-ops.cpp). The shipped body is 2 blocks since h173; the
// uj8 probe body and the fused block kernel are still compiled at 8, so
// they carry their own constants.
constexpr uint32_t GGML_GAUDI_GDN_ROW_BLOCKS = 2;
constexpr uint32_t GGML_GAUDI_GDN_UJ8_ROW_BLOCKS = 8;
constexpr uint32_t GGML_GAUDI_GDN_BLOCK_ROW_BLOCKS = 8;
// h1269: the fused GDN body (tests/gated_delta_net_f32_fused_gaudi2.c) keeps
// the shipped 2-block grid, not the block tower's 8.
constexpr uint32_t GGML_GAUDI_GDN_FUSED_ROW_BLOCKS = 2;

}  // namespace ggml::gaudi::glue

extern "C" {

tpc_lib_api::GlueCodeReturn GetKernelGuids(tpc_lib_api::DeviceId device_id,
                                           uint32_t *            num_kernels,
                                           tpc_lib_api::GuidInfo kernel_ids[]);

tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(const tpc_lib_api::HabanaKernelParams *     in_defs,
                                                 tpc_lib_api::HabanaKernelInstantiation *    out_defs);

}  // extern "C"
