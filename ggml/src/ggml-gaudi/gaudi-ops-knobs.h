#pragma once

// h1327: the gaudi-ops dispatch knobs, read ONCE per process.
//
// Every knob read in gaudi-ops.cpp used to sit behind a function-local static
// (or worse, a per-dispatch knob_getenv), which is an environment lookup on
// the per-op decode path. The environment cannot change during a run, so the
// constructor reads every value once and each getter below is a plain member
// read: no lookup, no branch, no first-call initialisation.
//
// Header-only so any file that needs a dispatch knob can ask for it. A host
// test that changes a knob with setenv / unsetenv calls
// ops_knobs::instance().reset() before the next dispatch.
//
// Semantics are the ones the old inline reads had, family by family:
//   on         — set and non-empty (the env_on convention; "0" is ON)
//   not_zero   — ON unless exactly "0" (unset and empty are ON)
//   set_nonzero— set, non-empty and not exactly "0" (unset is OFF)
// GGML_GAUDI_MME_DT is none of these: it is a three-state dtype selector
// (auto_ / fp16 / bf16) defined in gaudi-ops.h.
// GGML_GAUDI_Q4_KXN is the other three-state selector (auto / off / force),
// kxn_mode in gaudi-kxn-strip.h: unset/empty/"auto" = auto, "0" = off, any
// other non-empty value = force.
// GGML_GAUDI_Q8_KXN is the Q8_0 strip sibling's three-state selector
// (h1472): unset/empty/"auto" = auto (engage only when n_tok >= 8, the
// kKxnQ8AutoMinTok = 8 floor), exactly "0" = off, any other non-empty value
// = force for every n_tok > 1.
// GGML_GAUDI_Q4_KXN_STRIP_ROWS is the strip width (uint32_t): unset/empty/
// "auto"/"full"/"0" = 0 (one strip over all n rows, the h1397 default); the
// literal "half" = kKxnStripRowsHalf (two equal n/2 strips run as one K=2
// cumulative-SOB pair pass, h1400); a positive decimal multiple of 512 = that
// strip width (4096 restores the legacy split); anything else warns once and
// falls back to 0.
// Strings are the environment's pointers (stable for the process lifetime).

#include "gaudi-q8-xp-gate.h"  // h1462: GGML_GAUDI_Q8_XP parse/predicate/name choice
#include "gaudi-d4-kernel-name.h"  // d4_pair_kernel_name, copy_packed_kernel_name, the xd predicates
#include "gaudi-bf16-gemv-gate.h"  // h1422: the pure BF16 decode GEMV shape gate (auto default)
#include "gaudi-f32-gemv-gate.h"
#include "gaudi-f16a-gemv-gate.h"
#include "gaudi-f16-gemv-gate.h"
#include "gaudi-kxn-strip.h"       // kxn_mode, kKxnAutoMinTok
#include "gaudi-ops.h"             // knob_getenv
#include "gaudi-fp8.h"             // h1403: GGML_GAUDI_FP8 parse
#include "gaudi-moe-id.h"          // h1407: GGML_GAUDI_MUL_MAT_ID parse (same tri-state rule)

#include "../ggml-impl.h"  // GGML_LOG_WARN (ggml.h declares the function, not the macro)

#include <cstddef>  // size_t (kHostActStageMinBytes)
#include <cstdint>
#include <cstdlib>  // std::strtoul
#include <cstring>  // std::strcmp

namespace ggml::gaudi {

// The two-state Q4_0 xd-in-plane reader (h1253: xp | xr).
enum class q4_xd_in_plane_t : uint8_t { xp, xr };

// h1493 (Phase 3 Item 2): the host-buffer activation staging floor. A wide-act
// cast stages its f32 activation into device scratch only when the source
// tensor holds at least this many bytes (1 MiB: skips decode and the small
// prefill rows, where the staged copy cannot pay for itself).
inline constexpr size_t kHostActStageMinBytes = size_t(1) << 20;

class ops_knobs {
  public:
    static ops_knobs & instance() {
        // never deleted: teardown code can read a knob after static destruction
        static ops_knobs * const k = new ops_knobs();
        return *k;
    }

    // D6: the cross-op quantized-activation cache. Default ON; exactly "0" is
    // the same-binary A/B.
    bool d6() const { return d6_; }
    // h1359 Item 0(b): D6_ACROSS_SPLITS: default ON; exactly "0" is the
    // same-binary A/B. The D6 records persist across the Gaudi graph_compute
    // splits of one decode token (27B decode = 257 splits) and are dropped per
    // activation by the producer op's dispatch, on a pass-cache replay hit, on
    // host writes/buffer frees (the invalidation hub), and at the token
    // boundary (get_tensor_async); with it off the single-entry
    // per-graph_compute reset runs unchanged. Read once in the constructor.
    bool d6_across_splits() const { return d6_across_splits_; }
    // D6_SLOT: probe slot modes. `on` is any value but "0"; per-shape is "2".
    bool d6_slot() const { return d6_slot_; }
    bool d6_slot_per_shape() const { return d6_slot_per_shape_; }
    bool batch_drain() const { return batch_drain_; }
    bool dump_gemv() const { return dump_gemv_; }
    bool dump_gemv_hex() const { return dump_gemv_hex_; }
    bool dump_gemv_hash() const { return dump_gemv_hash_; }
    // GEMV_SP / GEMV_BIAS / GEMV_BIAS_BLK128: default ON, exactly "0" is OFF.
    bool gemv_sp() const { return gemv_sp_; }
    bool gemv_bias() const { return gemv_bias_; }
    bool gemv_bias_blk128() const { return gemv_bias_blk128_; }
    // gemv_bias_blk128_all: unset, empty or the literal "all" widen the gate.
    bool gemv_bias_blk128_all() const { return gemv_bias_blk128_all_; }
    // Q4_XD_IN_PLANE: the state (xp | xr), plus the raw values the removed-knob
    // refusal quotes back.
    q4_xd_in_plane_t q4_xd_in_plane() const { return q4_xd_in_plane_; }
    const char *     q4_xd() const { return q4_xd_; }
    const char *     q4_xd_bias() const { return q4_xd_bias_; }
    const char *     q4_rot() const { return q4_rot_; }
    bool             q4_removed() const { return q4_removed_; }
    uint32_t         q4_decode_parts() const { return q4_decode_parts_; }
    uint32_t         q6_decode_parts() const { return q6_decode_parts_; }
    // h1353: the fused quantizer + GEMV route for the q4 blk128 xp decode GEMV.
    // 0 (unset / empty) is OFF: the shipped two-dispatch chain. A value K fuses
    // every xp decode GEMV (n_tok == 1) whose k is <= K. Off by default; the
    // default flip is the user's after the h1353 gate.
    uint32_t q4_fuse_kmax() const { return q4_fuse_kmax_; }
    // h1356: the skip-quantizer timing probe. Off by default. When on, a q4
    // blk128 xp decode GEMV the fused route could take skips its quantizer
    // launch and reads the plane an earlier launch left behind: the output is
    // WRONG by design. It prices one quantizer launch; never a shipping
    // setting.
    bool q4_skip_quant() const { return q4_skip_quant_; }
    // decode-optimization-phase4 item A: the 256-row unrolled (c0x2) form of
    // the fused blk128 residual body, taken by the 27B ffn_out launch (Q4_0,
    // n_tok == 1, n == 5120, k == 17408). Default ON; exactly "0" opts out.
    // Read once in the constructor; no dispatch path reads the environment.
    bool gemv_ffn_out_r256() const { return gemv_ffn_out_r256_; }
    // decode-optimization-phase4 item A, K=6144 arm: opt-in (default OFF)
    // select for the same 256-row unrolled fused body on the 27B k == 6144
    // fused launches (Q4_0, n_tok == 1, n == 5120: linear_attn_out and
    // attn_output). Read once in the constructor.
    bool gemv_k6144_r256() const { return gemv_k6144_r256_; }
    // decode-optimization-phase4 item B: opt-in (default OFF) select for the
    // 768-row (6 x 128-row tile, 3 looped pairs) exact xp body on the 27B
    // gate/up launches (Q4_0, n_tok == 1, k == 5120, n == 17408). Read once in
    // the constructor; no dispatch path reads the environment.
    bool gemv_gateup_r768() const { return gemv_gateup_r768_; }
    bool             chain_dump() const { return chain_dump_; }
    bool             rms_norm_scale() const { return rms_norm_scale_; }
    bool             rms_norm_scale_s() const { return rms_norm_scale_s_; }
    bool             d4() const { return d4_; }
    bool             d4_q4() const { return d4_q4_; }
    bool             d4_q4k() const { return d4_q4k_; }
    bool             d4_q5k() const { return d4_q5k_; }
    const char *     d4_q4_kernel() const { return d4_q4_kernel_; }
    const char *     d4_q8_kernel() const { return d4_q8_kernel_; }
    bool             d4_vk() const { return d4_vk_; }
    bool             d4_check_sync() const { return d4_check_sync_; }
    bool             d4_check_on() const { return d4_check_on_; }
    bool             d4_check_s8() const { return d4_check_s8_; }
    const char *     gemv_bias_perturb() const { return gemv_bias_perturb_; }
    bool             op_trace() const { return op_trace_; }
    bool             q8_trace() const { return q8_trace_; }
    bool             gdn_block() const { return gdn_block_; }
    int              gdn_block_check() const { return gdn_block_check_; }
    bool             gdn_fused() const { return gdn_fused_; }
    uint32_t         gdn_row_blocks() const { return gdn_row_blocks_; }
    const char *     gdn_kernel() const { return gdn_kernel_; }
    bool             gdn_trace() const { return gdn_trace_; }
    const char *     cpy_packed_kernel() const { return cpy_packed_kernel_; }
    bool             add_tail() const { return add_tail_; }
    bool             add_bcast() const { return add_bcast_; }
    // h1357: the three-state MME seam selector (GGML_GAUDI_MME_DT): auto_ when
    // unset/empty (follow the weight), the literal "bf16", or fp16 for any
    // other non-empty value.
    mme_dt_t         mme_dt() const { return mme_dt_; }
    bool             mme_cg() const { return mme_cg_; }
    // h1357: the MME claim gate is DEFAULT ON: unset/empty (and any value but
    // exactly "0") engages it; GGML_GAUDI_MME_MUL_MAT=0 is the opt-out.
    bool             mme_mul_mat() const { return mme_mul_mat_; }
    // h1357: DEFAULT ON like mme_mul_mat: the claim's MME dispatch rides the
    // pass's scheduler program unless GGML_GAUDI_MME_IN_PASS is exactly "0".
    bool             mme_in_pass() const { return mme_in_pass_; }
    // h1403: GGML_GAUDI_FP8, the native FP8 E4M3 MUL_MAT claim gate. Default
    // ON since h1411: unset/empty/"1" are ON, exactly "0" is the same-binary
    // opt-out (OFF), anything else stays ON and warns once per process at
    // parse time.
    bool             fp8() const { return fp8_; }
    // h1407: GGML_GAUDI_MUL_MAT_ID, the MoE MUL_MAT_ID / ADD_ID dispatch gate.
    // Same default-ON tri-state rule as backend_knobs (default ON since h1411).
    bool             mul_mat_id() const { return mul_mat_id_; }
    // h1417 (FP8 #1): opt-in hoist of the F8 MoE MUL_MAT_ID activation gather,
    // amax and quantise once per op when n_tok == 1 && b_rows == 1: every
    // record's MME reads the one shared fp8 plane and scale, and the pass
    // drops the h1412 cast chain in favour of one shared cast SOB. Default
    // OFF: set_nonzero (unset / empty / "0" off; any other non-empty on).
    bool             fp8_moe_hoist() const { return fp8_moe_hoist_; }
    // h1421: the dense BF16 decode GEMV cast-plane cache (the D6 state's x16
    // plane, plane kind cast16: one f32->bf16 cast per activation). Default OFF
    // at this stage: set_nonzero (unset / empty / "0" off; any other non-empty
    // on, e.g. "1"). Read once in the constructor; no dispatch path reads the
    // environment. It was the default from h1442 (53f99a0da6) until the h1444
    // gate of 2026-12-23: with the seven island claims on, the cache takes the
    // L10 pass-cache hit rate from 75 % to 40 % and the decode from 10.800 to
    // 9.447 t/s against 9.866 with it off (-4.24 %, no overlap), and the greedy
    // text differs. Back to opt-in by the user's decision; do not flip it again
    // without a gate on the combination.
    bool             bf16_cast_cache() const { return bf16_cast_cache_; }
    // h1422: the dense BF16 decode GEMV body selector (GGML_GAUDI_BF16_GEMV_BODY):
    // "auto" (default; the shape gate in gaudi-bf16-gemv-gate.h picks from
    // (k, n)) | "bf16a_r2" | "bf16a_r6" (force). The old one-row body
    // ggml_gemv_bf16a was removed (git history at 387b841da9). Parsed once in
    // the constructor; unknown text warns once and falls back to auto. No
    // dispatch path reads the environment.
    const char * bf16_gemv_kernel(uint32_t k, uint32_t n) const {
        return bf16_gemv_auto_ ? bf16_gemv_gate(k, n).kernel : bf16_gemv_kernel_;
    }
    uint32_t bf16_gemv_rows(uint32_t k, uint32_t n) const {
        return bf16_gemv_auto_ ? bf16_gemv_gate(k, n).rows : bf16_gemv_rows_;
    }
    // Step 1/3 knobs: the f32 / f16a / f16 decode GEMV body selectors.
    // f32: "auto" (default; gaudi-f32-gemv-gate.h) | "f32" | "f32_r2" |
    //      "f32_r4" | "f32_r6";
    // f16a: "auto" (default; gaudi-f16a-gemv-gate.h) | "f16a" | "f16a_r2" |
    //       "f16a_r6";
    // f16: "auto" (default; gaudi-f16-gemv-gate.h) | "f16" | "f16_r2".
    // The named old body stays the A/B force value. Read once in the
    // constructor; unknown text warns once and falls back to auto. No dispatch
    // path reads the environment.
    const char * f32_gemv_kernel(uint32_t k, uint32_t n) const {
        return f32_gemv_auto_ ? f32_gemv_gate(k, n).kernel : f32_gemv_kernel_;
    }
    uint32_t f32_gemv_rows(uint32_t k, uint32_t n) const {
        return f32_gemv_auto_ ? f32_gemv_gate(k, n).rows : f32_gemv_rows_;
    }
    const char * f16a_gemv_kernel(uint32_t k, uint32_t n) const {
        return f16a_gemv_auto_ ? f16a_gemv_gate(k, n).kernel : f16a_gemv_kernel_;
    }
    uint32_t f16a_gemv_rows(uint32_t k, uint32_t n) const {
        return f16a_gemv_auto_ ? f16a_gemv_gate(k, n).rows : f16a_gemv_rows_;
    }
    const char * f16_gemv_kernel(uint32_t k, uint32_t n) const {
        return f16_gemv_auto_ ? f16_gemv_gate(k, n).kernel : f16_gemv_kernel_;
    }
    uint32_t f16_gemv_rows(uint32_t k, uint32_t n) const {
        return f16_gemv_auto_ ? f16_gemv_gate(k, n).rows : f16_gemv_rows_;
    }
    // h1422 Job 2: the cast body selector (GGML_GAUDI_CAST_BODY): "shipped"
    // (default; unset/empty too) | "unroll". unroll selects
    // ggml_cast_f32_to_bf16_u2 for every f32->bf16 wide-activation cast and
    // ggml_cast_f16_to_f32_u4 for the MME seam's f16->f32 widen. Parsed once
    // in the constructor; unknown text warns once and falls back to shipped.
    bool cast_unroll() const { return cast_unroll_; }
    // h1392: the Q4_0 multi-token KxN on-the-fly strip route, three-state and
    // DEFAULT AUTO: unset, empty or exactly "auto" is auto_ (strips only when
    // n_tok >= kKxnAutoMinTok = 128, the auto floor where the single-strip
    // route beats the resident copy on the 27B shapes); exactly
    // "0" is off; any other non-empty value is force (strips for every
    // n_tok > 1, the A/B control override). Read once in the constructor; the
    // dispatch seam and the host tests read only this member. q4_kxn() is the
    // "not off" helper.
    kxn_mode         q4_kxn_mode() const { return q4_kxn_mode_; }
    bool             q4_kxn() const { return q4_kxn_mode_ != kxn_mode::off; }
    // h1472: the Q8_0 multi-token KxN on-the-fly strip route, three-state and
    // DEFAULT AUTO: unset, empty or exactly "auto" is auto_ (strips only when
    // n_tok >= 8, kKxnQ8AutoMinTok = 8; the user's floor); exactly "0" is
    // off; any other non-empty value is force (strips for every n_tok > 1, the
    // A/B control override). Read once in the constructor; the dispatch seam
    // reads only this member. q8_kxn() is the "not off" helper.
    kxn_mode         q8_kxn_mode() const { return q8_kxn_mode_; }
    bool             q8_kxn() const { return q8_kxn_mode_ != kxn_mode::off; }
    // h1492 (Phase 3 Item 1): GGML_GAUDI_Q8_STRIP_STORE_PARTS, the TPC partition
    // hint of the Q8_0 strip claim's MME->TPC f16->f32 widen store. Default 8
    // when unset/empty (explicit "1" selects single-partition store); a decimal
    // integer in 1..24 selects that many store partitions and makes the strip's
    // widen fence use the fan-out form. Read once in the constructor; no
    // dispatch path reads the environment.
    uint32_t         q8_strip_store_parts() const { return q8_strip_store_parts_; }
    // h1492 Q4 sibling: GGML_GAUDI_Q4_STRIP_STORE_PARTS, the TPC partition hint
    // of the Q4_0 strip claim's MME->TPC f16->f32 widen store. Default 8 when
    // unset/empty (explicit "1" selects the shipped single-partition store); a
    // decimal integer in 1..24 selects that many store partitions and makes the
    // serial strip's widen fence use the fan-out form. The cumulative K=2 pair
    // path stays single-partition (see mme_mul_mat_kxn_claim). Read once in the
    // constructor; no dispatch path reads the environment.
    uint32_t         q4_strip_store_parts() const { return q4_strip_store_parts_; }
    // h1493 (Phase 3 Item 2): GGML_GAUDI_HOST_ACT_STAGE, the host-buffer
    // activation cast staging route (desc_cast_wide_act copies a large f32
    // host activation into device scratch with a blocking h2d and points the
    // cast's descriptor at the scratch). STRICT OPT-IN, DEFAULT OFF: only the
    // exact literal "1" enables it; unset, empty, "0" and every other text are
    // OFF (not env_on, whose "0" arm is ON). Read once in the constructor
    // through knob_getenv (listed in the [gaudi-knobs] line); the cast guard
    // reads only this cached member.
    bool             host_act_stage() const { return host_act_stage_; }
    // h1397: the strip width for the KxN strip route. 0 is one full-M strip
    // (the default: the single strip dominates 4096-row strips at every
    // n_tok); kKxnStripRowsHalf ("half", h1400) is the two-equal-strip K=2
    // cumulative pair; a value W > 0 (a multiple of 512) splits the weight
    // rows into W-row strips (4096 restores the legacy split). Read once in
    // the constructor; the dispatch seam reads only this member.
    uint32_t         q4_kxn_strip_rows() const { return q4_kxn_strip_rows_; }
    const char *     gemv_sp_kernel() const { return gemv_sp_kernel_; }
    bool             cpy_packed() const { return cpy_packed_; }
    const char *     fa_kernel() const { return fa_kernel_; }
    // h1365: head-parallel FA decode fill. DEFAULT ON (unset/empty and any
    // value but exactly "0"): the decode FA dispatch sets parts_hint to the
    // head count and marks its items streams, so 24 heads fill 24 TPCs instead
    // of the launcher floor's 3. Exactly "0" restores the old partition policy
    // (the same-binary A/B). Read once in the constructor.
    bool             fa_head_parallel() const { return fa_head_parallel_; }
    bool             claim_trace() const { return claim_trace_; }
    const char *     splitk() const { return splitk_; }
    const char *     q4_kernel() const { return q4_kernel_; }
    const char *     q4_tok_kernel() const { return q4_tok_kernel_; }
    const char *     mx_kernel() const { return mx_kernel_; }
    const char *     q8_kernel() const { return q8_kernel_; }
    // h1462: GGML_GAUDI_Q8_XP, the Q8_0 packed-activation-plane decode pair
    // (producer ggml_quantize_q8_1_pack_xp + reader ggml_gemv_q8_0_lanes_xp).
    // DEFAULT ON since the flagless flip (not_zero, as
    // GGML_GAUDI_MOE_SLOT_QUANT_Q8): unset / empty / any value but exactly
    // "0" are ON; exactly "0" is the same-binary opt-out (OFF). Decode only
    // (n_tok == 1) and only when the shipped choice would be the single-slot
    // `_c` body; see gaudi-q8-xp-gate.h.
    bool             q8_xp() const { return q8_xp_; }
    const char *     q4k_kernel() const { return q4k_kernel_; }
    const char *     q5k_kernel() const { return q5k_kernel_; }
    const char *     q6k_kernel() const { return q6k_kernel_; }
    const char *     iqx_kernel() const { return iqx_kernel_; }
    bool             gemv_lanes() const { return gemv_lanes_; }
    bool             f16_gemm() const { return f16_gemm_; }
    // GGML_GAUDI_WIDE_ACT: now F16-only (unset/empty = ON; literal "0" = OFF,
    // selecting the narrow ggml_gemv_f16 body). BF16 has no upconvert body and
    // always runs the cast + BF16 wide-activation r2/r6 path.
    bool             wide_act() const { return wide_act_; }
    const char *     f32_kernel() const { return f32_kernel_; }

    // Test-only: re-read every value from the environment.
    // No production caller invokes it.
    void reset() { load(); }
    // Print the three state lines the dispatch path used to print on first use.
    // Called once, at device init: a test that re-reads the table prints nothing.
    void report() const {
        if (q4_xd_in_plane_ == q4_xd_in_plane_t::xr) {
            GGML_LOG_INFO("ggml-gaudi: Q4 xd-in-plane XR (GGML_GAUDI_Q4_XD_IN_PLANE=xr): reader "
                          "ggml_gemv_q4_0_blk128shuf_xr + producer ggml_quantize_q8_1_pack "
                          "(the shipped packer; plain x_d, plain plane)\n");
        } else {
            GGML_LOG_INFO("ggml-gaudi: Q4 xd-in-plane ON (default): reader ggml_gemv_q4_0_blk128shuf_xp + "
                          "producer ggml_quantize_q8_1_pack_xp (GGML_GAUDI_Q4_XD_IN_PLANE; \"xr\" = "
                          "the reader-only body; \"0\" was removed at h1253 and refuses)\n");
        }
        GGML_LOG_INFO("ggml-gaudi: Q4 decode GEMV parts hint = %u (GGML_GAUDI_Q4_DECODE_PARTS)\n",
                      q4_decode_parts_);
        GGML_LOG_INFO("ggml-gaudi: Q6 decode GEMV parts hint = %u (GGML_GAUDI_Q6_DECODE_PARTS)\n",
                      q6_decode_parts_);
    }

  private:
    ops_knobs() { load(); }

    // Read every knob now. The constructor calls this, so nothing on the
    // dispatch path reads the environment.
    void load() {
        d6_       = not_zero("GGML_GAUDI_D6");
        d6_slot_  = set_nonzero("GGML_GAUDI_D6_SLOT");
        // h1359 Item 0(b): D6_ACROSS_SPLITS: default ON (unset/empty/"0"[no] ...
        // on; exactly "0" is the same-binary OFF A/B; see d6_across_splits()).
        d6_across_splits_ = not_zero("GGML_GAUDI_D6_ACROSS_SPLITS");
        {
            const char * v     = str("GGML_GAUDI_D6_SLOT");
            d6_slot_per_shape_ = v != nullptr && std::strcmp(v, "2") == 0;
        }
        batch_drain_    = on("GGML_GAUDI_BATCH_DRAIN");
        dump_gemv_      = on("GGML_GAUDI_DUMP_GEMV");
        dump_gemv_hex_  = on("GGML_GAUDI_DUMP_GEMV_HEX");
        dump_gemv_hash_ = on("GGML_GAUDI_DUMP_GEMV_HASH");

        gemv_sp_                = not_zero("GGML_GAUDI_GEMV_SP");
        gemv_bias_              = not_zero("GGML_GAUDI_GEMV_BIAS");
        gemv_bias_blk128_       = not_zero("GGML_GAUDI_GEMV_BIAS_BLK128");
        {
            const char * v          = str("GGML_GAUDI_GEMV_BIAS_BLK128");
            gemv_bias_blk128_all_   = v == nullptr || v[0] == '\0' || std::strcmp(v, "all") == 0;
        }

        // Q4 xd-in-plane: two-state, plus the three removed control spellings
        // the refusal still quotes. The state is logged once per process,
        // exactly as the old magic static did on first use.
        q4_xd_      = str("GGML_GAUDI_Q4_XD_IN_PLANE");
        q4_xd_bias_ = str("GGML_GAUDI_Q4_XD_IN_PLANE_BIAS");
        q4_rot_     = str("GGML_GAUDI_Q4_ROT");
        {
            const bool xr    = q4_xd_plane_is_xr(q4_xd_);
            q4_xd_in_plane_  = xr ? q4_xd_in_plane_t::xr : q4_xd_in_plane_t::xp;
        }
        q4_removed_ = q4_xd_in_plane_removed(q4_xd_) || q4_xd_bias_removed(q4_xd_bias_) ||
                      q4_rot_removed(q4_rot_);

        // Q4_DECODE_PARTS: unset/empty is 24; any other text is used as given.
        {
            const char * v       = str("GGML_GAUDI_Q4_DECODE_PARTS");
            q4_decode_parts_     = (v != nullptr && v[0] != '\0') ? (uint32_t) std::strtoul(v, nullptr, 0) : 24u;
        }
        // Q6_DECODE_PARTS: unset/empty is 0 (the launcher's per-graph policy).
        {
            const char * v   = str("GGML_GAUDI_Q6_DECODE_PARTS");
            q6_decode_parts_ = (v != nullptr && v[0] != '\0') ? (uint32_t) std::strtoul(v, nullptr, 0) : 0u;
        }
        // h1353: Q4_FUSE_KMAX: unset/empty is 0 (OFF, the two-dispatch chain);
        // any other text is the largest k the fused route takes.
        {
            const char * v = str("GGML_GAUDI_Q4_FUSE_KMAX");
            q4_fuse_kmax_  = (v != nullptr && v[0] != '\0') ? (uint32_t) std::strtoul(v, nullptr, 0) : 0u;
        }
        // h1356: Q4_SKIP_QUANT: unset, empty or "0" is OFF; any other text is
        // ON (the timing probe; see q4_skip_quant()).
        q4_skip_quant_ = set_nonzero("GGML_GAUDI_Q4_SKIP_QUANT");
        // phase4 item A: GEMV_FFN_OUT_R256: ON by default (unset/empty/any
        // non-"0"); exactly "0" opts out (restores the shipped 512-row body).
        gemv_ffn_out_r256_ = not_zero("GGML_GAUDI_GEMV_FFN_OUT_R256");
        // phase4 item A, K=6144 arm: GEMV_K6144_R256: unset/empty/"0" is OFF;
        // any other text is ON (opt-in 256-row unrolled body for k == 6144).
        gemv_k6144_r256_ = set_nonzero("GGML_GAUDI_GEMV_K6144_R256");
        // phase4 item B: GEMV_GATEUP_R768: unset/empty/"0" is OFF; any other
        // text is ON (opt-in 768-row exact xp body for k == 5120, n == 17408).
        gemv_gateup_r768_ = set_nonzero("GGML_GAUDI_GEMV_GATEUP_R768");

        chain_dump_        = on("GGML_GAUDI_CHAIN_DUMP");
        rms_norm_scale_    = not_zero("GGML_GAUDI_RMS_NORM_SCALE");
        rms_norm_scale_s_  = not_zero("GGML_GAUDI_RMS_NORM_SCALE_S");
        d4_                = not_zero("GGML_GAUDI_D4");
        d4_q4_             = set_nonzero("GGML_GAUDI_D4_Q4");
        d4_q4k_            = not_zero("GGML_GAUDI_D4_Q4K");
        d4_q5k_            = not_zero("GGML_GAUDI_D4_Q5K");
        {
            const seam_kernel_choice c =
                d4_pair_kernel_name(true, str("GGML_GAUDI_D4_Q4_KERNEL"));
            if (c.refused) {
                GGML_LOG_WARN("ggml-gaudi: d4: GGML_GAUDI_D4_Q4_KERNEL names a single-slot body; "
                              "the fused gate+up pair needs a `_gu` body, refusing the seam\n");
            }
            d4_q4_kernel_ = c.name;
        }
        {
            const seam_kernel_choice c =
                d4_pair_kernel_name(false, str("GGML_GAUDI_D4_Q8_KERNEL"));
            if (c.refused) {
                GGML_LOG_WARN("ggml-gaudi: d4: GGML_GAUDI_D4_Q8_KERNEL names a single-slot body; "
                              "the fused gate+up / v+k pair needs a `_gu` body, refusing the seam\n");
            }
            d4_q8_kernel_ = c.name;
        }
        d4_vk_ = not_zero("GGML_GAUDI_D4_VK");
        {
            const char * v   = str("GGML_GAUDI_D4_Q4_CHECK");
            d4_check_sync_   = v != nullptr && v[0] == '2' && v[1] == '\0';
            d4_check_on_     = v != nullptr && v[0] != '\0';
            d4_check_s8_     = v != nullptr && v[0] == '3' && v[1] == '\0';
        }
        gemv_bias_perturb_ = str("GGML_GAUDI_GEMV_BIAS_PERTURB");

        op_trace_        = on("GGML_GAUDI_OP_TRACE");
        q8_trace_        = on("GGML_GAUDI_Q8_TRACE");
        {
            const char * v = str("GGML_GAUDI_GDN_BLOCK");
            gdn_block_     = v != nullptr && v[0] == '1' && v[1] == '\0';
        }
        {
            const char * v    = str("GGML_GAUDI_GDN_BLOCK_CHECK");
            gdn_block_check_  = v != nullptr && v[0] >= '0' && v[0] <= '2' ? v[0] - '0' : 0;
        }
        gdn_kernel_ = str("GGML_GAUDI_GDN_KERNEL");
        gdn_fused_  = gdn_kernel_ != nullptr && std::strcmp(gdn_kernel_, "ggml_gated_delta_net_f32_fused") == 0;
        gdn_row_blocks_ = gdn_row_blocks_from(gdn_kernel_);
        gdn_trace_      = on("GGML_GAUDI_GDN_TRACE");
        {
            const seam_kernel_choice c = copy_packed_kernel_name(str("GGML_GAUDI_CPY_PACKED_KERNEL"));
            if (c.refused) {
                GGML_LOG_WARN("ggml-gaudi: cpy: GGML_GAUDI_CPY_PACKED_KERNEL names a body that is not "
                              "the packed conv-state copy; refusing the seam (needs copy_packed_f32"
                              " or copy_packed_f32_sqz0probe)\n");
            }
            cpy_packed_kernel_ = c.name;
        }
        cpy_packed_ = not_zero("GGML_GAUDI_CPY_PACKED");
        add_tail_   = not_zero("GGML_GAUDI_ADD_TAIL");
        add_bcast_  = not_zero("GGML_GAUDI_ADD_BCAST");

        // h1357: GGML_GAUDI_MME_DT is a three-state seam selector: unset/empty
        // is AUTO (follow the weight: BF16 -> bf16, F16 -> fp16); the literal
        // "bf16" is the bf16 seam only; any other non-empty value is the fp16
        // seam only (the pre-flip meaning kept for an explicit value).
        {
            const char * v = str("GGML_GAUDI_MME_DT");
            mme_dt_        = v == nullptr || v[0] == '\0' ? mme_dt_t::auto_
                          : std::strcmp(v, "bf16") == 0   ? mme_dt_t::bf16
                                                          : mme_dt_t::fp16;
        }
        mme_cg_      = set_nonzero("GGML_GAUDI_MME_CG");
        // h1357: DEFAULT ON (unset/empty and any value but exactly "0"); the
        // literal "0" is the opt-out (not_zero, not on).
        mme_mul_mat_ = not_zero("GGML_GAUDI_MME_MUL_MAT");
        mme_in_pass_ = not_zero("GGML_GAUDI_MME_IN_PASS");
        {
            const char * v = str("GGML_GAUDI_FP8");
            const fp8::knob_parse_result r = fp8::knob_parse(v);
            fp8_ = r.enabled;
            if (!r.ok) {
                fp8::knob_warn_invalid_once(v);
            }
        }
        {
            const char * v = str("GGML_GAUDI_MUL_MAT_ID");
            const moe::knob_parse_result r = moe::knob_parse(v);
            mul_mat_id_ = r.enabled;
            if (!r.ok) {
                moe::knob_warn_invalid_once(v);
            }
        }
        // h1417 (FP8 #1) introduced the F8 MoE hoist as opt-in; h1438 makes it
        // the default (not_zero: unset/empty/"anything but exactly 0" are ON,
        // exactly "0" is OFF). Decode only: the claim also requires is_f8,
        // n_tok == 1 and b_rows == 1 (gaudi-ops.cpp, hoist_want).
        fp8_moe_hoist_ = not_zero("GGML_GAUDI_FP8_MOE_HOIST");
        // h1421: dense BF16 decode GEMV cast-plane cache. Default OFF
        // (set_nonzero: unset/empty/"0" off; any other non-empty on).
        bf16_cast_cache_ = set_nonzero("GGML_GAUDI_BF16_CAST_CACHE");
        // h1422: dense BF16 decode GEMV body selector. Unset/empty/"auto" is
        // the shape gate (gaudi-bf16-gemv-gate.h); the named force values
        // (bf16a_r2 / bf16a_r6) bypass it. The old one-row force value
        // "bf16a" was removed with its body (git history 387b841da9).
        // Unknown text warns once at parse and falls back to auto.
        {
            const char * v = str("GGML_GAUDI_BF16_GEMV_BODY");
            bf16_gemv_auto_   = true;
            bf16_gemv_kernel_ = "ggml_gemv_bf16a_r2";
            bf16_gemv_rows_   = 2u;
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) {
                // auto: gate decides per (k, n)
            } else if (std::strcmp(v, "bf16a_r2") == 0) {
                bf16_gemv_auto_   = false;
                bf16_gemv_kernel_ = "ggml_gemv_bf16a_r2";
                bf16_gemv_rows_   = 2u;
            } else if (std::strcmp(v, "bf16a_r6") == 0) {
                bf16_gemv_auto_   = false;
                bf16_gemv_kernel_ = "ggml_gemv_bf16a_r6";
                bf16_gemv_rows_   = 6u;
            } else {
                GGML_LOG_WARN("ggml-gaudi: unknown GGML_GAUDI_BF16_GEMV_BODY='%s'; using auto\n", v);
            }
        }
        // Step 3: f32 / f16a / f16 decode GEMV body selectors. Unset/empty/
        // "auto" selects the pure shape gate in gaudi-{f32,f16a,f16}-gemv-gate.h;
        // the named old body stays the A/B force value; unknown warns and auto.
        {
            const char * v = str("GGML_GAUDI_F32_GEMV_BODY");
            f32_gemv_auto_   = true;
            f32_gemv_kernel_ = "ggml_gemv_f32";
            f32_gemv_rows_   = 1u;
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) {
            } else if (std::strcmp(v, "f32") == 0) {
                f32_gemv_auto_ = false;
            } else if (std::strcmp(v, "f32_r2") == 0) {
                f32_gemv_auto_   = false;
                f32_gemv_kernel_ = "ggml_gemv_f32_r2"; f32_gemv_rows_ = 2u;
            } else if (std::strcmp(v, "f32_r4") == 0) {
                f32_gemv_auto_   = false;
                f32_gemv_kernel_ = "ggml_gemv_f32_r4"; f32_gemv_rows_ = 4u;
            } else if (std::strcmp(v, "f32_r6") == 0) {
                f32_gemv_auto_   = false;
                f32_gemv_kernel_ = "ggml_gemv_f32_r6"; f32_gemv_rows_ = 6u;
            } else {
                GGML_LOG_WARN("ggml-gaudi: unknown GGML_GAUDI_F32_GEMV_BODY='%s'; using auto\n", v);
            }
        }
        {
            const char * v = str("GGML_GAUDI_F16A_GEMV_BODY");
            f16a_gemv_auto_   = true;
            f16a_gemv_kernel_ = "ggml_gemv_f16a";
            f16a_gemv_rows_   = 1u;
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) {
            } else if (std::strcmp(v, "f16a") == 0) {
                f16a_gemv_auto_ = false;
            } else if (std::strcmp(v, "f16a_r2") == 0) {
                f16a_gemv_auto_   = false;
                f16a_gemv_kernel_ = "ggml_gemv_f16a_r2"; f16a_gemv_rows_ = 2u;
            } else if (std::strcmp(v, "f16a_r6") == 0) {
                f16a_gemv_auto_   = false;
                f16a_gemv_kernel_ = "ggml_gemv_f16a_r6"; f16a_gemv_rows_ = 6u;
            } else {
                GGML_LOG_WARN("ggml-gaudi: unknown GGML_GAUDI_F16A_GEMV_BODY='%s'; using auto\n", v);
            }
        }
        {
            const char * v = str("GGML_GAUDI_F16_GEMV_BODY");
            f16_gemv_auto_   = true;
            f16_gemv_kernel_ = "ggml_gemv_f16";
            f16_gemv_rows_   = 1u;
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) {
            } else if (std::strcmp(v, "f16") == 0) {
                f16_gemv_auto_ = false;
            } else if (std::strcmp(v, "f16_r2") == 0) {
                f16_gemv_auto_   = false;
                f16_gemv_kernel_ = "ggml_gemv_f16_r2"; f16_gemv_rows_ = 2u;
            } else {
                GGML_LOG_WARN("ggml-gaudi: unknown GGML_GAUDI_F16_GEMV_BODY='%s'; using auto\n", v);
            }
        }
        // h1422 Job 2: GGML_GAUDI_CAST_BODY: "shipped" (default) | "unroll".
        // unroll picks ggml_cast_f32_to_bf16_u2 / ggml_cast_f16_to_f32_u4 at
        // the wide-activation and MME-seam dispatch sites. Read once here.
        {
            const char * v = str("GGML_GAUDI_CAST_BODY");
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "shipped") == 0) {
                cast_unroll_ = false;
            } else if (std::strcmp(v, "unroll") == 0) {
                cast_unroll_ = true;
            } else {
                GGML_LOG_WARN("ggml-gaudi: unknown GGML_GAUDI_CAST_BODY='%s'; using shipped\n", v);
                cast_unroll_ = false;
            }
        }
        // h1392: Q4_KXN: three-state, default AUTO. Unset, empty or exactly
        // "auto" is auto_ (strips only from kKxnAutoMinTok = 128 tokens);
        // exactly "0" is off; any other non-empty text is force (strips for
        // every n_tok > 1, the A/B override). Read through knob_getenv once,
        // so the `[gaudi-knobs]` line lists the knob and the raw value.
        {
            const char * v = str("GGML_GAUDI_Q4_KXN");
            q4_kxn_mode_   = v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 ? kxn_mode::auto_
                           : std::strcmp(v, "0") == 0                                   ? kxn_mode::off
                                                                                        : kxn_mode::force;
        }
        // h1472: Q8_KXN: three-state, default AUTO, with the n_tok >= 8
        // floor in kxn_q8_claim_guards. Unset, empty or exactly "auto" is
        // auto_; exactly "0" is off; any other non-empty text is force.
        {
            const char * v = str("GGML_GAUDI_Q8_KXN");
            q8_kxn_mode_   = v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 ? kxn_mode::auto_
                           : std::strcmp(v, "0") == 0                                   ? kxn_mode::off
                                                                                        : kxn_mode::force;
        }
        // h1397: Q4_KXN_STRIP_ROWS: unset/empty/"auto"/"full"/"0" is 0 (one
        // full-M strip, the default); the literal "half" is the h1400 two-equal
        // strip K=2 pair sentinel; a positive decimal multiple of 512 is that
        // strip width; anything else warns once and falls back to 0.
        q4_kxn_strip_rows_ = kxn_strip_rows_from(str("GGML_GAUDI_Q4_KXN_STRIP_ROWS"));
        // h1492: Q8_STRIP_STORE_PARTS: unset/empty is 1 (the shipped store); a
        // decimal integer in 1..24 is that partition hint; anything else warns
        // once and falls back to 1.
        q8_strip_store_parts_ = q8_strip_store_parts_from(str("GGML_GAUDI_Q8_STRIP_STORE_PARTS"));
        // h1492 Q4 sibling: Q4_STRIP_STORE_PARTS, same 8 default, 1..24 range
        // and invalid-warns-then-8 rule as the Q8 knob above.
        q4_strip_store_parts_ = q4_strip_store_parts_from(str("GGML_GAUDI_Q4_STRIP_STORE_PARTS"));
        // h1493: HOST_ACT_STAGE: strict opt-in, default OFF. Only the exact
        // literal "1" enables; unset, empty, "0" and every other text are OFF
        // (not env_on, whose "0" arm is ON). Read once here via knob_getenv.
        {
            const char * v  = str("GGML_GAUDI_HOST_ACT_STAGE");
            host_act_stage_ = v != nullptr && std::strcmp(v, "1") == 0;
        }
        gemv_sp_kernel_ = str("GGML_GAUDI_GEMV_SP_KERNEL");
        {
            const char * v = str("GGML_GAUDI_FA_KERNEL");
            fa_kernel_     = (v != nullptr && v[0] != '\0') ? v : "ggml_flash_attn_ext_f32_chains2";
        }
        // h1365: FA_HEAD_PARALLEL: ON by default (unset/empty/any non-"0");
        // exactly "0" opts out (the same-binary A/B).
        fa_head_parallel_ = not_zero("GGML_GAUDI_FA_HEAD_PARALLEL");
        claim_trace_ = on("GGML_GAUDI_CLAIM_TRACE");
        splitk_      = str("GGML_GAUDI_SPLITK");
        q4_kernel_   = str("GGML_GAUDI_Q4_KERNEL");
        q4_tok_kernel_ = str("GGML_GAUDI_Q4_TOK_KERNEL");
        mx_kernel_     = str("GGML_GAUDI_MX_KERNEL");
        q8_kernel_     = str("GGML_GAUDI_Q8_KERNEL");
        // h1462: Q8_XP is DEFAULT ON (not_zero: unset/empty/any value but
        // exactly "0" on; exactly "0" off), read once here through the table's
        // knob_getenv, as GGML_GAUDI_MOE_SLOT_QUANT_Q8 is; no env read on the
        // dispatch path.
        q8_xp_         = not_zero("GGML_GAUDI_Q8_XP");
        q4k_kernel_    = str("GGML_GAUDI_Q4K_KERNEL");
        q5k_kernel_    = str("GGML_GAUDI_Q5K_KERNEL");
        q6k_kernel_    = str("GGML_GAUDI_Q6K_KERNEL");
        iqx_kernel_    = str("GGML_GAUDI_IQX_KERNEL");
        {
            const char * v = str("GGML_GAUDI_GEMV_LANES");
            gemv_lanes_    = v != nullptr && std::strcmp(v, "1") == 0;
        }
        f16_gemm_ = set_nonzero("GGML_GAUDI_F16_GEMM");
        // GGML_GAUDI_WIDE_ACT is F16-only now (BF16 always takes the wide path).
        wide_act_ = not_zero("GGML_GAUDI_WIDE_ACT");
        f32_kernel_ = str("GGML_GAUDI_F32_KERNEL");
    }

    // h1397: the GGML_GAUDI_Q4_KXN_STRIP_ROWS value (see the header comment).
    // Read once in the constructor; the warning also fires there (reset()
    // re-reads, test-only).
    static uint32_t kxn_strip_rows_from(const char * v) {
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0 || std::strcmp(v, "full") == 0) {
            return 0u;
        }
        // h1400: two equal strips (K=2 cumulative pair); case-sensitive like auto/full.
        if (std::strcmp(v, "half") == 0) {
            return kKxnStripRowsHalf;
        }
        bool digits = true;
        for (const char * p = v; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                digits = false;
                break;
            }
        }
        unsigned long long val = 0;
        if (digits) {
            char * end = nullptr;
            val        = std::strtoull(v, &end, 10);
            if (end == nullptr || *end != '\0') {
                digits = false;
            }
        }
        if (!digits || val > 0xFFFFFFFFull || (val != 0 && (val % 512ull) != 0)) {
            GGML_LOG_WARN("ggml-gaudi: kxn: GGML_GAUDI_Q4_KXN_STRIP_ROWS=\"%s\" is not a multiple of "
                          "512 (or full/auto/0/half); falling back to one full-M strip\n", v);
            return 0u;
        }
        return (uint32_t) val;
    }

    // h1492: the GGML_GAUDI_Q8_STRIP_STORE_PARTS value. Unset/empty is 8
    // (h1492 flagless default flip; explicit "1" keeps single-partition store);
    // a decimal integer in 1..24 is that partition hint; invalid warns + 8.
    static uint32_t q8_strip_store_parts_from(const char * v) {
        if (v == nullptr || v[0] == '\0') {
            return 8u;
        }
        bool digits = true;
        for (const char * p = v; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                digits = false;
                break;
            }
        }
        unsigned long long val = 0;
        if (digits) {
            char * end = nullptr;
            val        = std::strtoull(v, &end, 10);
            if (end == nullptr || *end != '\0') {
                digits = false;
            }
        }
        if (!digits || val < 1ull || val > 24ull) {
            GGML_LOG_WARN("ggml-gaudi: q8 strip: GGML_GAUDI_Q8_STRIP_STORE_PARTS=\"%s\" is not an "
                          "integer in 1..24; using 8\n", v);
            return 8u;
        }
        return (uint32_t) val;
    }

    // h1492 Q4 sibling: the GGML_GAUDI_Q4_STRIP_STORE_PARTS value. Unset/empty
    // is 8 (explicit "1" keeps the single-partition store); a decimal integer
    // in 1..24 is that partition hint; invalid warns + 8.
    static uint32_t q4_strip_store_parts_from(const char * v) {
        if (v == nullptr || v[0] == '\0') {
            return 8u;
        }
        bool digits = true;
        for (const char * p = v; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                digits = false;
                break;
            }
        }
        unsigned long long val = 0;
        if (digits) {
            char * end = nullptr;
            val        = std::strtoull(v, &end, 10);
            if (end == nullptr || *end != '\0') {
                digits = false;
            }
        }
        if (!digits || val < 1ull || val > 24ull) {
            GGML_LOG_WARN("ggml-gaudi: q4 strip: GGML_GAUDI_Q4_STRIP_STORE_PARTS=\"%s\" is not an "
                          "integer in 1..24; using 8\n", v);
            return 8u;
        }
        return (uint32_t) val;
    }

    // The GDN kernel name's row decomposition (see the GDN dispatch comment).    // h1390: the GDN timing/ablation probe variants were retired; the live
    // names are the shipped body, the fused body, the unroll-8 body (8 blocks)
    // and rb16.
    static uint32_t gdn_row_blocks_from(const char * gdn_env) {
        if (gdn_env == nullptr || gdn_env[0] == '\0' || std::strcmp(gdn_env, "ggml_gated_delta_net_f32") == 0 ||
            // h401: the fused body's grid is the shipped 2-block one.
            std::strcmp(gdn_env, "ggml_gated_delta_net_f32_fused") == 0) {
            return 2;
        }
        if (std::strcmp(gdn_env, "ggml_gated_delta_net_f32_rb16") == 0) {
            return 16;
        }
        // h139: the unroll-8 body (and an unrecognised name) keeps 8 blocks.
        return 8;
    }

    // The env-value families (see the header comment).
    static bool on(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0';
    }
    static bool not_zero(const char * n) {
        const char * v = knob_getenv(n);
        return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
    }
    static bool set_nonzero(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }
    static const char * str(const char * n) { return knob_getenv(n); }

    bool             d6_                   = false;
    bool             d6_slot_              = false;
    bool             d6_slot_per_shape_    = false;
    bool             d6_across_splits_     = true;
    bool             batch_drain_          = false;
    bool             dump_gemv_            = false;
    bool             dump_gemv_hex_        = false;
    bool             dump_gemv_hash_       = false;
    bool             gemv_sp_              = true;
    bool             gemv_bias_            = true;
    bool             gemv_bias_blk128_     = true;
    bool             gemv_bias_blk128_all_ = true;
    q4_xd_in_plane_t q4_xd_in_plane_       = q4_xd_in_plane_t::xp;
    const char *     q4_xd_                = nullptr;
    const char *     q4_xd_bias_           = nullptr;
    const char *     q4_rot_               = nullptr;
    bool             q4_removed_           = false;
    uint32_t         q4_decode_parts_      = 24u;
    uint32_t         q6_decode_parts_      = 0u;
    uint32_t         q4_fuse_kmax_         = 0u;
    bool             q4_skip_quant_        = false;
    bool             gemv_ffn_out_r256_    = true;
    bool             gemv_k6144_r256_      = false;
    bool             gemv_gateup_r768_     = false;
    bool             chain_dump_           = false;
    bool             rms_norm_scale_       = true;
    bool             rms_norm_scale_s_     = true;
    bool             d4_                   = true;
    bool             d4_q4_                = false;
    bool             d4_q4k_               = true;
    bool             d4_q5k_               = true;
    const char *     d4_q4_kernel_         = "ggml_gemv_q4_0_lanes_gu";
    const char *     d4_q8_kernel_         = "ggml_gemv_q8_0_lanes_gu";
    bool             d4_vk_                = true;
    bool             d4_check_sync_        = false;
    bool             d4_check_on_          = false;
    bool             d4_check_s8_          = false;
    const char *     gemv_bias_perturb_    = nullptr;
    bool             op_trace_             = false;
    bool             q8_trace_             = false;
    bool             gdn_block_            = false;
    int              gdn_block_check_      = 0;
    bool             gdn_fused_            = false;
    uint32_t         gdn_row_blocks_       = 8u;
    const char *     gdn_kernel_           = nullptr;
    bool             gdn_trace_            = false;
    const char *     cpy_packed_kernel_    = "ggml_copy_packed_f32_sqz0probe";
    bool             add_tail_             = true;
    bool             add_bcast_            = true;
    mme_dt_t         mme_dt_               = mme_dt_t::auto_;
    bool             mme_cg_               = false;
    bool             mme_mul_mat_          = true;
    bool             mme_in_pass_          = true;
    bool             fp8_                  = true;
    bool             mul_mat_id_           = true;
    bool             fp8_moe_hoist_        = true;
    bool             bf16_cast_cache_      = false;
    bool             bf16_gemv_auto_       = true;
    const char *     bf16_gemv_kernel_     = "ggml_gemv_bf16a_r2";
    uint32_t         bf16_gemv_rows_       = 2u;
    bool             f32_gemv_auto_        = true;
    const char *     f32_gemv_kernel_      = "ggml_gemv_f32";
    uint32_t         f32_gemv_rows_        = 1u;
    bool             f16a_gemv_auto_       = true;
    const char *     f16a_gemv_kernel_     = "ggml_gemv_f16a";
    uint32_t         f16a_gemv_rows_       = 1u;
    bool             f16_gemv_auto_        = true;
    const char *     f16_gemv_kernel_      = "ggml_gemv_f16";
    uint32_t         f16_gemv_rows_        = 1u;
    bool             cast_unroll_          = false;
    kxn_mode         q4_kxn_mode_         = kxn_mode::auto_;
    uint32_t         q4_kxn_strip_rows_   = 0u;
    kxn_mode         q8_kxn_mode_         = kxn_mode::auto_;
    uint32_t         q8_strip_store_parts_ = 8u;
    uint32_t         q4_strip_store_parts_ = 8u;
    bool             host_act_stage_       = false;
    const char *     gemv_sp_kernel_       = nullptr;
    bool             cpy_packed_           = true;
    const char *     fa_kernel_            = "ggml_flash_attn_ext_f32_chains2";
    bool             fa_head_parallel_     = true;
    bool             claim_trace_          = false;
    const char *     splitk_               = nullptr;
    const char *     q4_kernel_            = nullptr;
    const char *     q4_tok_kernel_        = nullptr;
    const char *     mx_kernel_            = nullptr;
    const char *     q8_kernel_            = nullptr;
    bool             q8_xp_                = true;
    const char *     q4k_kernel_           = nullptr;
    const char *     q5k_kernel_           = nullptr;
    const char *     q6k_kernel_           = nullptr;
    const char *     iqx_kernel_           = nullptr;
    bool             gemv_lanes_           = false;
    bool             f16_gemm_             = false;
    bool             wide_act_             = true;
    const char *     f32_kernel_           = nullptr;
};

}  // namespace ggml::gaudi
