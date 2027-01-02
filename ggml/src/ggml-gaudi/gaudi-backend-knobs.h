#pragma once

// h1327: the backend's claim knobs, read ONCE per process.
//
// supports_op runs for every node of every decode graph, and it used to scan
// the environment (one knob_getenv per knob per node -- now a hash lookup plus
// the first-use registry, formerly a full libc getenv scan). The environment
// cannot change during a run, so every value is read in the constructor below
// and a getter is a plain member read: no lookup, no branch, no first-call
// initialisation.
//
// One instance per process, NEVER deleted: teardown code can read a knob after
// static destruction has begun (the launcher's destructor, the fold clock's
// exit print, the backend context's free), and a function-local static object
// would already be gone. A host test that changes a knob with setenv /
// unsetenv calls backend_knobs::instance().reset() before the next read.
//
// Header-only so any file in the backend can ask for a backend knob.

#include "gaudi-ops.h"  // knob_getenv
#include "gaudi-fp8.h"   // h1403: GGML_GAUDI_FP8 parse + contract
#include "gaudi-moe-id.h"  // h1406: GGML_GAUDI_MUL_MAT_ID parse + MoE contract

#include <cstddef>  // std::size_t, SIZE_MAX
#include <cstdint>
#include <cstdlib>  // std::strtoull
#include <cstring>  // std::strcmp

namespace ggml::gaudi {

// h1381/h1382: the parse the two batch-closer knobs share.
//
// closer_opt_in_parse (h1382 C-C, tailfold): strict opt-in. Unset, empty and
// exactly "0" are OFF; exactly "1" is ON; anything else is OFF and flagged
// `invalid` so the launcher can print its one warning.
//
// closer_default_on_parse (h1381 C-A, early queue, default ON since h1386):
// unset, empty and exactly "1" are ON; exactly "0" is the same-binary opt-out
// (OFF); anything else is ON and flagged `invalid` so the launcher can print
// its one warning. Only the literal "0" disarms C-A.
//
// Unlike strict_on() (ON for any value but exactly "0"), tailfold arms only
// on the literal "1".
enum class closer_opt_in : uint8_t {
    off     = 0,
    on      = 1,
    invalid = 2,
};

inline closer_opt_in closer_opt_in_parse(const char * v) {
    if (v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0')) {
        return closer_opt_in::off;
    }
    if (v[0] == '1' && v[1] == '\0') {
        return closer_opt_in::on;
    }
    return closer_opt_in::invalid;
}

inline closer_opt_in closer_default_on_parse(const char * v) {
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        return closer_opt_in::off;
    }
    if (v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) {
        return closer_opt_in::on;
    }
    return closer_opt_in::invalid;
}

class backend_knobs {
  public:
    static backend_knobs & instance() {
        // Never deleted: a teardown path may read a knob after static
        // destruction (see the header comment).
        static backend_knobs * const k = new backend_knobs();
        return *k;
    }

    // GGML_GAUDI_Q8_TRACE: per-copy/per-init trace lines. ON when set and
    // non-empty (compose forwards an unset knob as "").
    bool q8_trace() const { return q8_trace_; }

    // GGML_GAUDI_CONCAT_DECODE (h1293): Route A, the decode-only conv-cluster
    // claim. OFF when unset, empty, or exactly "0"; ON for any other value.
    bool concat_decode() const { return concat_decode_; }

    // GGML_GAUDI_PASS_CACHE_FILL (h1191): default-ON. OFF only for an explicit
    // "0"; unset/empty counts as ON.
    bool pass_cache_fill() const { return pass_cache_fill_; }

    // GGML_GAUDI_RMS_STRIDED (h192): STRICT opt-in. OFF when unset, empty or
    // exactly "0"; ON otherwise.
    bool rms_strided() const { return rms_strided_; }

    // GGML_GAUDI_RMS_NORM_SCALE (h1201): the SCALE fold's hold half. Default
    // ON; exactly "0" is the same-binary OFF A/B arm.
    bool rms_norm_scale() const { return rms_norm_scale_; }
    // GGML_GAUDI_RMS_NORM_SCALE_S: the fold half. Same semantics.
    bool rms_norm_scale_s() const { return rms_norm_scale_s_; }

    // GGML_GAUDI_WEIGHT_ON_DEVICE (h747): STRICT opt-in device-resident BF16
    // weights. OFF when unset, empty or exactly "0".
    bool weight_on_device() const { return weight_on_device_; }

    // GGML_GAUDI_MME_DT (h783, h1357): the MME seam operand-dtype selector.
    // auto_ when unset/empty (follow the weight: BF16 -> bf16 seam, F16 ->
    // fp16), the literal "bf16", or fp16 for any other non-empty value. The
    // string parse lives in load(); this is the same three-state type the
    // claim's ops_knobs returns.
    mme_dt_t mme_dt() const { return mme_dt_; }

    // GGML_GAUDI_DEVICE_MAX_ALLOC_MB (h758): the DEVICE buffer type's
    // per-allocation ceiling, in bytes. Unset/empty/0/garbage keeps 12 GiB
    // (the zero-page-waste pick at the KMD's 768 MiB page).
    std::size_t device_max_alloc_bytes() const { return device_max_alloc_bytes_; }

    // GGML_GAUDI_CLAIM_OFF: the raw comma list of op names to reject, or
    // nullptr. The per-node string comparison stays at the call site.
    const char * claim_off() const { return claim_off_str_; }

    // GGML_GAUDI_FOLD_TIME (h908): price the per-pass key fold. OFF unless
    // set to a non-empty value other than exactly "0".
    bool fold_time() const { return fold_time_; }

    // GGML_GAUDI_PASS_KEY_FAST (h1369): the fast L10 prepared-pass key fold.
    // Default ON since h1385: OFF only for exactly "0" (unset and empty are ON).
    bool pass_key_fast() const { return pass_key_fast_; }

    // GGML_GAUDI_PIPELINE: the launcher's pipeline mode. OFF unless set to a
    // non-empty value other than exactly "0".
    bool pipeline() const { return pipeline_; }

    // GGML_GAUDI_WAIT_CLOCK_THROTTLE (h1377): the batch wait loops read the
    // timeout clock on every failed poll. STRICT opt-in: OFF when unset, empty
    // or exactly "0"; ON otherwise. When ON the word/state load and completion
    // check still run every poll; the clock is read on the first failed poll
    // and then every k_wait_clock_throttle_polls failed polls.
    bool wait_clock_throttle() const { return wait_clock_throttle_; }

    // h1381 (C-A): GGML_GAUDI_BATCH_CLOSER_EARLY. Default ON since h1386:
    // unset, empty and anything but exactly "0" are ON; exactly "0" is the
    // same-binary opt-out (OFF); other non-"1" values stay ON and are kept
    // `invalid` so the launcher prints one warning.
    // h1382 (C-C): GGML_GAUDI_BATCH_CLOSER_TAILFOLD. Strict opt-in: OFF when
    // unset, empty or exactly "0"; ON only for exactly "1"; any other value is
    // OFF and kept `invalid` so the launcher prints one warning. The launcher
    // copies the resolved state into members in ensure_batch(); nothing on the
    // per-pass / per-launch path reads these.
    closer_opt_in batch_closer_early_state() const { return batch_closer_early_; }
    closer_opt_in batch_closer_tailfold_state() const { return batch_closer_tailfold_; }

    // GGML_GAUDI_PC_DIFF (h878): the key-diff census. ON when set and
    // non-empty.
    bool pc_diff() const { return pc_diff_; }

    // h1331: install the fault reporter at backend registration (the card
    // image has no debugger and apport drops a container process's core).
    bool fault_trace() const { return fault_trace_; }

    // GGML_GAUDI_HOST_BUFT (P1a/P1b): default-ON host-buffer placement. OFF
    // only for an explicit "0".
    bool host_buft() const { return host_buft_; }

    // GGML_GAUDI_SET_ROWS_STRIDED (h1418): admit a SET_ROWS destination whose
    // row stride is larger than the row (llama's indexer cache stores key and
    // pooled key side by side, so the pooled view is the second half of each
    // row). Default ON: unset, empty and any value but exactly "0" are ON;
    // the literal "0" is the same-binary opt-out.
    bool set_rows_strided() const { return set_rows_strided_; }

    // The quantized-weight type gates. Each is OFF (the claim refused) only
    // for an explicit "0"; unset/empty keeps the type claimed.
    bool q6k_off() const { return q6k_off_; }
    bool q4k_off() const { return q4k_off_; }
    bool q5k_off() const { return q5k_off_; }
    bool iq4_xs_off() const { return iq4_xs_off_; }

    // GGML_GAUDI_F16_GEMM (h133): the opt-in f16 prefill GEMM. OFF unless set
    // to a non-empty value other than exactly "0".
    bool f16_gemm() const { return f16_gemm_; }

    // GGML_GAUDI_MME_MUL_MAT (h774, h1357): the MME seam's claim gate. DEFAULT
    // ON: unset/empty (and any value but exactly "0") claims; "0" is the
    // opt-out.
    bool mme_mul_mat() const { return mme_mul_mat_; }

    // GGML_GAUDI_FP8 (h1403, default ON since h1411): the native FP8 E4M3
    // MUL_MAT path (acceptance, weight plane, claim, NATIVE_FP8 feature).
    // Default-ON tri-state parse: unset/empty/"1" are ON; exactly "0" is the
    // same-binary opt-out (OFF); anything else stays ON and warns once per
    // process at parse time.
    bool fp8() const { return fp8_; }

    // GGML_GAUDI_FP8_TPC_PLANE (h1409): also build the h1404 TPC decode GEMV
    // N-fastest weight image (a second plane, 2× weight bytes resident; n_tok
    // == 1 then runs the TPC GEMV body). STRICT opt-in, default OFF: without
    // it the plane is one MME `abt` image (1× weight bytes) + row_mult and
    // n_tok == 1 uses the h1403 MME fp8 claim. Parsed with fp8::knob_parse_opt_in.
    bool fp8_tpc_plane() const { return fp8_tpc_plane_; }

    // GGML_GAUDI_MUL_MAT_ID (h1406, default ON since h1411): the MoE
    // MUL_MAT_ID / ADD_ID claim seam. Same default-ON tri-state parse as
    // GGML_GAUDI_FP8: unset/empty/"1" ON, exactly "0" OFF, anything else stays
    // ON with one warning per process at parse time.
    bool mul_mat_id() const { return mul_mat_id_; }

    // GGML_GAUDI_CLAIM_EXTRA: the broad claim family. ON when set and
    // non-empty (empty is the OFF arm).
    bool claim_extra() const { return claim_extra_; }

    // GGML_GAUDI_CLAIM_SCALE: read in two forms, kept separate because they
    // differ on an unset knob:
    //   off: env_off semantics -- true only for exactly "0";
    //   on : STRICT -- true only when set, non-empty and not exactly "0".
    bool claim_scale_off() const { return claim_scale_off_; }
    bool claim_scale_on() const { return claim_scale_on_; }

    // GGML_GAUDI_GEMV_SP (h1240): the softplus x scale fusion, default ON.
    // OFF only for exactly "0".
    bool gemv_sp() const { return gemv_sp_; }

    // Per-op OFF knobs (h1190 bisect). Each is true only for exactly "0".
    bool claim_silu_off() const { return claim_silu_off_; }
    bool claim_sigmoid_off() const { return claim_sigmoid_off_; }
    bool claim_softplus_off() const { return claim_softplus_off_; }

    // GGML_GAUDI_CLAIM_TRACE: the claim census lines. ON when set and
    // non-empty.
    bool claim_trace() const { return claim_trace_; }

    // GGML_GAUDI_ATTN: the fused-attention claim, default ON. OFF only for
    // exactly "0".
    bool attn_off() const { return attn_off_; }
    // GGML_GAUDI_ATTN_PREFILL: admit n_tok > 1. ON when set and non-empty.
    bool attn_prefill() const { return attn_prefill_; }
    // GGML_GAUDI_ATTN_D256 (h1204): the 256-wide head claim, default ON.
    // OFF only for exactly "0".
    bool attn_d256_off() const { return attn_d256_off_; }

    // GGML_GAUDI_CLAIM_CPY / _DELTA / _DELTA_CPY (h42). The first three are
    // off-form (true only for exactly "0"); DELTA_CPY is on-form.
    bool claim_cpy_off() const { return claim_cpy_off_; }
    bool claim_delta_off() const { return claim_delta_off_; }
    bool claim_delta_cpy() const { return claim_delta_cpy_; }

    // GGML_GAUDI_CLAIM_CONCAT / _SSM_CONV (h54/h1180). Off-form.
    bool claim_concat_off() const { return claim_concat_off_; }
    bool claim_ssm_conv_off() const { return claim_ssm_conv_off_; }

    // h1441: the compound sigmoid islands' claims (Item 0: the fused
    // hyper-connection combine GGML_OP_DSV4_HC_POST and its {4,1} x2.0 SCALE
    // operand; Item 1: the scalar-broadcast MUL of the shared-expert / PLE
    // gates; Item 2: the attention gate's strided 3-D->2-D CONT). Default ON,
    // `=0` off (not_zero form): unset, empty and any value but exactly "0" are
    // ON; the literal "0" is the opt-out.
    bool hc_post() const { return hc_post_; }
    bool claim_mul_scalar() const { return claim_mul_scalar_; }
    bool claim_cont_attn() const { return claim_cont_attn_; }
    // h1443: the dim0-broadcast MUL of the MoE weighted combine (a {2048,8,1}
    // * b {1,8,1}). Default ON, `=0` off, the same not_zero form.
    bool claim_mul_dim0() const { return claim_mul_dim0_; }

    // h1443: GGML_GAUDI_CLAIM_CONCAT_DECODE — the NARROW decode-only CONCAT
    // claim (the 10 Qwen4 indexer packed-row islands; form predicate
    // gaudi-h1443-claims.h). Default ON, `=0` off (not_zero form, as the h1441
    // knobs): unset, empty and any value but exactly "0" are ON; the literal
    // "0" is the opt-out. It does NOT enable the SSM_CONV claim (the
    // broad GGML_GAUDI_CONCAT_DECODE knob does, and that breaks `-lm mmap`
    // loads via the loader's 512-token SSM_CONV placement probe).
    bool claim_concat_decode() const { return claim_concat_decode_; }

    // h1479 L3: GGML_GAUDI_CONV_UPDATE — the decode conv-update claim. Strict
    // opt-in: OFF when unset, empty or exactly "0"; ON for any other
    // non-empty value. ON claims the 27B delta tower's decode conv-state
    // CONCAT, SSM_CONV and conv-state store CPY on the device; the CONCAT and
    // the store keep running their normal device bodies (nothing is folded),
    // and the SSM_CONV is dispatched as the update kernel
    // kernels/ssm_conv_update_f32_gaudi2.c (GaudiRT causal_conv1d_update
    // port, f32). The claim predicates live in gaudi-conv-update-claims.h; the
    // dispatch reads this getter, never the environment. Prefill and every
    // other shape stay on the CPU.
    bool conv_update() const { return conv_update_; }

    // h1485: GGML_GAUDI_CONV_SILU — the device SiLU of the delta-net conv
    // output (strict opt-in, default OFF: OFF when unset, empty or exactly
    // "0"; ON for any other non-empty value). ON claims the 27B decode
    // delta tower's SILU over the SSM_CONV conv-output row
    // (gaudi-conv-update-claims.h conv_update_silu_form: f32, one token,
    // src[0] the claimed-or-unclaimed conv-update SSM_CONV form at the
    // 10240-channel decode shape — never a blanket SILU) and selects the
    // bit-exact body kernels/silu_exact_f32_gaudi2.c in the UNARY SILU
    // dispatch (the ggml-cpu AVX2+FMA vec.h ggml_v_silu formula, bit-exact
    // over every f32 input). It does not require GGML_GAUDI_CONV_UPDATE and
    // does not claim the CONCAT / SSM_CONV / CPY; the two knobs are meant to
    // be used together (both A/B arms CONV_UPDATE=1) so the conv output
    // stays on the device and its 40,960-B d2h read-back disappears. The
    // dispatch reads this getter, never the environment.
    bool conv_silu() const { return conv_silu_; }
    // GGML_GAUDI_CONV_FUSED — default ON (not_zero form: unset, empty and any
    // value but exactly "0" are ON; literal "0" opts out). Single fused
    // conv+SiLU+shifted-state kernel absorbs store CPY + SSM_CONV + conv SILU.
    bool conv_fused() const { return conv_fused_; }
    // csu_fused_active(): csu_hold CPY-absorbing chain is active by default and
    // yields to the explicit legacy L1 opt-in knobs (CONV_UPDATE / CONV_SILU =1)
    // so those flags reproduce their original bodies unchanged.
    bool csu_fused_active() const { return conv_fused_ && !conv_update_ && !conv_silu_; }

    // h1443 (port of the h1431 candidate): GGML_GAUDI_CLAIM_CONT — the
    // hyper-connection stream mean's decode 2-D strided f32 CONT. Default ON,
    // `=0` off (not_zero form): unset, empty and any value but exactly "0" are
    // ON; the literal "0" is the opt-out.
    bool claim_cont() const { return claim_cont_; }

    // h1440 Item 2: GGML_GAUDI_SIGMOID_EXACT — claim the standalone decode
    // SIGMOID islands with the bit-exact body
    // (kernels/sigmoid_exact_f32_gaudi2.c, shape-gated by
    // gaudi-sigmoid-exact-gate.h: the three large forms only). Default ON,
    // `=0` off (not_zero form): unset, empty and any value but exactly "0" are
    // ON; the literal "0" is the opt-out. Independent of GGML_GAUDI_CLAIM_EXTRA,
    // sp_fusable and the per-op off knobs (SILU and SOFTPLUS stay unclaimed
    // by this knob). Flipped 2026-12-23 by the user's decision: the narrowed
    // gate read -0.74 % tg128 with overlapping ranges on the card (no gain;
    // the 50 KB exact body is the cost).
    bool sigmoid_exact() const { return sigmoid_exact_; }

    // h1443: GGML_GAUDI_CLAIM_SCALE_DECODE — claim the 91 standalone decode
    // SCALE islands (the hyper-connection mixes and the indexer pooled-key
    // mean) with the bit-exact body (kernels/scale_f32_exact_gaudi2.c,
    // shape-gated by gaudi-scale-decode-gate.h). Default ON, `=0` off (not_zero
    // form): unset, empty and any value but exactly "0" are ON; the literal
    // "0" is the opt-out. Kept separate from the broad scale claim family and
    // from the h1441 hyper-connection combine weight claim.
    bool claim_scale_decode() const { return claim_scale_decode_; }

    // h1451 Stage A: GGML_GAUDI_ROUTER_NORM_EXACT — claim the decode router's
    // SUM_ROWS / CLAMP / DIV chain with the three bit-exact bodies
    // (kernels/sum_rows_f32_exact_gaudi2.c, clamp_f32_exact_gaudi2.c,
    // div_f32_exact_gaudi2.c; forms in gaudi-router-claim.h). Default ON,
    // `=0` off (not_zero form): unset, empty and any value but exactly "0" are
    // ON; the literal "0" is the same-binary opt-out. Prefill and every other
    // shape stay on the CPU.
    bool router_norm_exact() const { return router_norm_exact_; }

    // h1451 Stage B: GGML_GAUDI_ROUTER_NORM_FUSED — switch a recognised
    // SUM_ROWS -> CLAMP -> DIV router chain to the single fused launch
    // (kernels/router_norm_f32_exact_gaudi2.c) instead of the three exact
    // kernels. Default ON, `=0` off (not_zero form), and honoured ONLY when
    // GGML_GAUDI_ROUTER_NORM_EXACT is also on (router_norm_fused_armed() in
    // gaudi-router-chain.h combines the two). Unset, empty and any value but
    // exactly "0" are ON; the literal "0" is the opt-out. Prefill and every
    // non-chain op are unchanged.
    bool router_norm_fused() const { return router_norm_fused_; }

    // h1450 route C: GGML_GAUDI_MOE_SLOT_TPC — the static-slot device-routed
    // TPC MoE path for F8 MUL_MAT_ID at n_tok == 1 (one fused launch per op,
    // no host read of the ids; the pass becomes cacheable). The fused kernel
    // reads the existing MME expert plane directly; no second TPC plane is
    // built. Default ON: not_zero (unset, empty and any value but exactly "0"
    // are on; "0" off), the seven-claim form.
    // Read once here; the dispatch and the pass-cache fold go through
    // gaudi-moe-slot-gate.h, never the environment.
    bool moe_slot_tpc() const { return moe_slot_tpc_; }

    // h1455/h1456: GGML_GAUDI_MOE_SLOT_WIDE — default ON (not_zero form,
    // h1456 flagless flip): unset, empty and any value but exactly "0" are ON;
    // exactly "0" is the same-binary opt-out. When ON, a route-C MoE GEMV
    // launch whose shape qualifies (K >= 1024 and N >= 4; the wide kernel's
    // work item owns 4 rows and puts two 256-B K chunks in flight) dispatches
    // `ggml_moe_f8_slot_gemv_kc_wide` with index space n_used * ceil(N/4);
    // every other shape (down at K=512) and the "=0" arm launch
    // `ggml_moe_f8_slot_gemv_kc` unchanged.
    // Read once here; the dispatch reads the getter, never the environment.
    bool moe_slot_wide() const { return moe_slot_wide_; }

    // h1458: GGML_GAUDI_MOE_SLOT_QUANT — the Q4_0 / Q8_0 device-routed MoE
    // decode path (gaudi-moe-slot-gate.h moe_slot_quant_node; Q4_0 under this
    // knob, Q8_0 under GGML_GAUDI_MOE_SLOT_QUANT_Q8). DEFAULT ON since the
    // flagless flip (not_zero form): unset, empty and any value but exactly
    // "0" are ON; the literal "0" is the same-binary opt-out. Read once here;
    // the dispatch and the pass-cache fold go through the shared predicate,
    // never the environment.
    bool moe_slot_quant() const { return moe_slot_quant_; }

    // h1458: GGML_GAUDI_MOE_SLOT_QUANT_Q8 — the Q8_0 sibling of the Q4_0
    // device-routed MoE decode path (gaudi-moe-slot-gate.h
    // moe_slot_quant_node over a Q8_0 weight). Default ON since the flagless
    // flip (not_zero form): unset, empty and any value but exactly "0" are
    // ON; the literal "0" is the same-binary opt-out. Independent of
    // GGML_GAUDI_MOE_SLOT_QUANT: neither knob admits the other's type. Read
    // once here; the dispatch and the pass-cache fold go through the shared
    // predicate, never the environment.
    bool moe_slot_quant_q8() const { return moe_slot_quant_q8_; }

    // h1452: GGML_GAUDI_MOE_SLOT_MERGE — let a route-C MoE op join the
    // surrounding pass instead of flushing the pass before and after itself.
    // Default ON (not_zero form, h1452 lane): unset, empty and any value but
    // exactly "0" are ON; the literal "0" is the same-binary OFF arm and keeps
    // the entry/exit flush_pass() pair and up-front ensure_batch_arena()
    // reservation. ON skips both flushes and reserves the arena lazily (fits ->
    // no-op; short -> flush the open pass and reset). The merge relies on the
    // launcher's range dependencies, i.e. GGML_GAUDI_BATCH_WAR ON (the default),
    // for the shared scratch slots. Read once here; the dispatch never reads the
    // environment.
    bool moe_slot_merge() const { return moe_slot_merge_; }

    // h1452: GGML_GAUDI_BATCH_CUT_TAIL_MERGE — when the decode op-count cut is
    // about to fire and the burst has at most 2 launches left (including the
    // arriving one), skip the cut and let the tail join the previous pass.
    // Default ON (not_zero form): unset, empty and any value but exactly "0" are
    // ON; exactly "0" is the same-binary OFF arm (today's cut, byte for byte).
    // Read once here; the launcher copies it at construction and neither the
    // pass nor the launch path reads the environment.
    bool batch_cut_tail_merge() const { return batch_cut_tail_merge_; }

    // Test-only: re-read every value from the environment. No production
    // caller invokes it.
    void reset() { load(); }

  private:
    backend_knobs() { load(); }

    // Read every knob now. The constructor calls this, so nothing on the
    // per-node path reads the environment.
    void load() {
        q8_trace_         = on("GGML_GAUDI_Q8_TRACE");
        concat_decode_    = strict_on("GGML_GAUDI_CONCAT_DECODE");
        pass_cache_fill_  = not_zero("GGML_GAUDI_PASS_CACHE_FILL");
        rms_strided_      = strict_on("GGML_GAUDI_RMS_STRIDED");
        rms_norm_scale_   = not_zero("GGML_GAUDI_RMS_NORM_SCALE");
        rms_norm_scale_s_ = not_zero("GGML_GAUDI_RMS_NORM_SCALE_S");
        weight_on_device_ = strict_on("GGML_GAUDI_WEIGHT_ON_DEVICE");
        // h1357: three-state seam selector: unset/empty = AUTO (follow the
        // weight's type), "bf16" = bf16 only, any other non-empty = fp16 only.
        {
            const char * v = knob_getenv("GGML_GAUDI_MME_DT");
            mme_dt_        = v == nullptr || v[0] == '\0' ? mme_dt_t::auto_
                          : std::strcmp(v, "bf16") == 0   ? mme_dt_t::bf16
                                                          : mme_dt_t::fp16;
        }

        // h758: the same parse and validation as the original helper:
        // unset/empty/0/garbage keeps the default, and the MiB->byte multiply
        // is guarded.
        device_max_alloc_bytes_ = (std::size_t) 12288 << 20;  // 12 GiB
        if (const char * v = knob_getenv("GGML_GAUDI_DEVICE_MAX_ALLOC_MB"); v != nullptr && v[0] != '\0') {
            const unsigned long long parsed = std::strtoull(v, nullptr, 10);
            if (parsed > 0 && parsed <= (SIZE_MAX >> 20)) {
                device_max_alloc_bytes_ = (std::size_t) parsed << 20;
            }
        }

        claim_off_str_      = str("GGML_GAUDI_CLAIM_OFF");
        fold_time_          = strict_on("GGML_GAUDI_FOLD_TIME");
        pass_key_fast_      = not_zero("GGML_GAUDI_PASS_KEY_FAST");
        pipeline_           = strict_on("GGML_GAUDI_PIPELINE");
        wait_clock_throttle_ = strict_on("GGML_GAUDI_WAIT_CLOCK_THROTTLE");
        batch_closer_early_    = closer_default_on_parse(knob_getenv("GGML_GAUDI_BATCH_CLOSER_EARLY"));
        batch_closer_tailfold_ = closer_opt_in_parse(knob_getenv("GGML_GAUDI_BATCH_CLOSER_TAILFOLD"));
        pc_diff_            = on("GGML_GAUDI_PC_DIFF");
        fault_trace_        = strict_on("GGML_GAUDI_FAULT_TRACE");
        host_buft_          = not_zero("GGML_GAUDI_HOST_BUFT");
        set_rows_strided_   = not_zero("GGML_GAUDI_SET_ROWS_STRIDED");
        q6k_off_            = off("GGML_GAUDI_Q6_K");
        q4k_off_            = off("GGML_GAUDI_Q4_K");
        q5k_off_            = off("GGML_GAUDI_Q5_K");
        iq4_xs_off_         = off("GGML_GAUDI_IQ4_XS");
        f16_gemm_           = strict_on("GGML_GAUDI_F16_GEMM");
        mme_mul_mat_        = not_zero("GGML_GAUDI_MME_MUL_MAT");
        {
            const char * v = knob_getenv("GGML_GAUDI_FP8");
            const fp8::knob_parse_result r = fp8::knob_parse(v);
            fp8_ = r.enabled;
            if (!r.ok) {
                fp8::knob_warn_invalid_once(v);
            }
        }
        {
            const char * v = knob_getenv("GGML_GAUDI_FP8_TPC_PLANE");
            const fp8::knob_parse_result r = fp8::knob_parse_opt_in(v);
            fp8_tpc_plane_ = r.enabled;
            if (!r.ok) {
                GGML_LOG_WARN("ggml-gaudi: ignoring GGML_GAUDI_FP8_TPC_PLANE=\"%s\" (want \"0\" or \"1\"); "
                              "the fp8 plane stays one image (no TPC GEMV plane)\n", v);
            }
        }
        {
            const char * v = knob_getenv("GGML_GAUDI_MUL_MAT_ID");
            const moe::knob_parse_result r = moe::knob_parse(v);
            mul_mat_id_ = r.enabled;
            if (!r.ok) {
                moe::knob_warn_invalid_once(v);
            }
        }
        claim_extra_        = on("GGML_GAUDI_CLAIM_EXTRA");
        claim_scale_off_    = off("GGML_GAUDI_CLAIM_SCALE");
        claim_scale_on_     = strict_on("GGML_GAUDI_CLAIM_SCALE");
        gemv_sp_            = not_zero("GGML_GAUDI_GEMV_SP");
        claim_silu_off_     = off("GGML_GAUDI_CLAIM_SILU");
        claim_sigmoid_off_  = off("GGML_GAUDI_CLAIM_SIGMOID");
        claim_softplus_off_ = off("GGML_GAUDI_CLAIM_SOFTPLUS");
        claim_trace_        = on("GGML_GAUDI_CLAIM_TRACE");
        attn_off_           = off("GGML_GAUDI_ATTN");
        attn_prefill_       = on("GGML_GAUDI_ATTN_PREFILL");
        attn_d256_off_      = off("GGML_GAUDI_ATTN_D256");
        claim_cpy_off_      = off("GGML_GAUDI_CLAIM_CPY");
        claim_delta_off_    = off("GGML_GAUDI_CLAIM_DELTA");
        claim_delta_cpy_    = on("GGML_GAUDI_CLAIM_DELTA_CPY");
        claim_concat_off_   = off("GGML_GAUDI_CLAIM_CONCAT");
        claim_ssm_conv_off_ = off("GGML_GAUDI_CLAIM_SSM_CONV");
        // h1441: default ON, "0" off (see the getters).
        hc_post_          = not_zero("GGML_GAUDI_HC_POST");
        claim_mul_scalar_ = not_zero("GGML_GAUDI_CLAIM_MUL_SCALAR");
        claim_cont_attn_  = not_zero("GGML_GAUDI_CLAIM_CONT_ATTN");
        // h1443: default ON, "0" off (see the getter).
        claim_mul_dim0_   = not_zero("GGML_GAUDI_CLAIM_MUL_DIM0");
        // h1443: narrow CONCAT decode claim; default ON, "0" off.
        claim_concat_decode_ = not_zero("GGML_GAUDI_CLAIM_CONCAT_DECODE");
        // h1479 L3: decode conv-update claim; strict opt-in (unset/empty OFF).
        conv_update_         = strict_on("GGML_GAUDI_CONV_UPDATE");
        // h1485: device SiLU on the conv output; strict opt-in (unset/empty OFF).
        conv_silu_           = strict_on("GGML_GAUDI_CONV_SILU");
        conv_fused_          = not_zero("GGML_GAUDI_CONV_FUSED");
        // h1443 (h1431 candidate): default ON, "0" off (see the getter).
        claim_cont_        = not_zero("GGML_GAUDI_CLAIM_CONT");
        // h1440 Item 2: default ON, "0" off (see the getter).
        sigmoid_exact_    = not_zero("GGML_GAUDI_SIGMOID_EXACT");
        // h1443: default ON, "0" off (see the getter).
        claim_scale_decode_ = not_zero("GGML_GAUDI_CLAIM_SCALE_DECODE");
        // h1450 route C: default ON, "0" off (see the getter).
        moe_slot_tpc_       = not_zero("GGML_GAUDI_MOE_SLOT_TPC");
        // h1455/h1456: default ON, "0" off (see the getter).
        moe_slot_wide_      = not_zero("GGML_GAUDI_MOE_SLOT_WIDE");
        // h1451 Stage A: default ON, "0" off (see the getter).
        router_norm_exact_  = not_zero("GGML_GAUDI_ROUTER_NORM_EXACT");
        // h1451 Stage B: default ON, "0" off, needs the Stage A knob.
        router_norm_fused_  = not_zero("GGML_GAUDI_ROUTER_NORM_FUSED");

        // h1458: default ON, exactly "0" off (see the getter).
        moe_slot_quant_     = not_zero("GGML_GAUDI_MOE_SLOT_QUANT");
        // h1458: Q8_0 sibling, default ON, exactly "0" off (see the getter).
        moe_slot_quant_q8_  = not_zero("GGML_GAUDI_MOE_SLOT_QUANT_Q8");
        // h1452: default ON, "0" off (see the getter).
        moe_slot_merge_     = not_zero("GGML_GAUDI_MOE_SLOT_MERGE");
        // h1452: default ON, "0" off (see the getter).
        batch_cut_tail_merge_ = not_zero("GGML_GAUDI_BATCH_CUT_TAIL_MERGE");
    }

    // set and non-empty (compose forwards an unset knob as "")
    static bool on(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0';
    }

    // exactly "0"
    static bool off(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] == '0' && v[1] == '\0';
    }

    // unset, empty or any value except exactly "0"
    static bool not_zero(const char * n) {
        const char * v = knob_getenv(n);
        return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
    }

    // set, non-empty, and not exactly "0"
    static bool strict_on(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }

    // set, non-empty, and not exactly "0" (unset and empty are OFF) — the
    // h1421 cast-cache form; ops_knobs keeps its own copy of the same parse.
    static bool set_nonzero(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }

    static const char * str(const char * n) { return knob_getenv(n); }

    bool        q8_trace_         = false;
    bool        concat_decode_    = false;
    bool        pass_cache_fill_  = true;
    bool        rms_strided_      = false;
    bool        rms_norm_scale_   = true;
    bool        rms_norm_scale_s_ = true;
    bool        weight_on_device_ = false;
    mme_dt_t    mme_dt_           = mme_dt_t::auto_;
    std::size_t device_max_alloc_bytes_ = (std::size_t) 12288 << 20;
    const char * claim_off_str_   = nullptr;
    bool        fold_time_        = false;
    bool        pass_key_fast_    = true;
    bool        pipeline_         = false;
    bool        wait_clock_throttle_ = false;
    closer_opt_in batch_closer_early_    = closer_opt_in::on;
    closer_opt_in batch_closer_tailfold_ = closer_opt_in::off;
    bool        pc_diff_          = false;
    bool        fault_trace_      = false;
    bool        host_buft_        = true;
    bool        set_rows_strided_ = true;
    bool        q6k_off_          = false;
    bool        q4k_off_          = false;
    bool        q5k_off_          = false;
    bool        iq4_xs_off_       = false;
    bool        f16_gemm_         = false;
    bool        mme_mul_mat_      = true;
    bool        fp8_              = true;
    bool        fp8_tpc_plane_    = false;
    bool        mul_mat_id_       = true;
    bool        claim_extra_      = false;
    bool        claim_scale_off_  = false;
    bool        claim_scale_on_   = false;
    bool        gemv_sp_          = true;
    bool        claim_silu_off_   = false;
    bool        claim_sigmoid_off_ = false;
    bool        claim_softplus_off_ = false;
    bool        claim_trace_      = false;
    bool        attn_off_         = false;
    bool        attn_prefill_     = false;
    bool        attn_d256_off_    = false;
    bool        claim_cpy_off_    = false;
    bool        claim_delta_off_  = false;
    bool        claim_delta_cpy_  = false;
    bool        claim_concat_off_ = false;
    bool        claim_ssm_conv_off_ = false;
    bool        hc_post_          = true;
    bool        claim_mul_scalar_ = true;
    bool        claim_cont_attn_  = true;
    bool        claim_mul_dim0_   = true;
    bool        claim_concat_decode_ = true;
    bool        conv_update_      = false;
    bool        conv_silu_        = false;
    bool        conv_fused_       = true;
    bool        claim_cont_        = true;
    bool        sigmoid_exact_    = true;
    bool        claim_scale_decode_ = true;
    bool        moe_slot_tpc_     = true;
    bool        moe_slot_wide_    = true;
    bool        moe_slot_quant_   = true;
    bool        moe_slot_quant_q8_ = true;
    bool        router_norm_exact_ = true;
    bool        router_norm_fused_ = true;

    bool        moe_slot_merge_   = true;
    bool        batch_cut_tail_merge_ = true;
};

// h1377: the wait-loop timeout clock throttle interval. A power of two keeps
// the per-poll decision a mask and bounds the timeout overrun to one interval:
// a hung wait times out within `bud + k_wait_clock_throttle_polls * per_poll`.
inline constexpr std::size_t k_wait_clock_throttle_polls = 1024;
static_assert(k_wait_clock_throttle_polls > 0 &&
              (k_wait_clock_throttle_polls & (k_wait_clock_throttle_polls - 1)) == 0,
              "the wait-clock throttle interval must be a power of two");

// `polls` is the 1-based count of failed polls so far. With the throttle OFF
// the clock is due on every failed poll (the exact pre-h1377 behavior); with it
// ON the first failed poll is always checked (so the budget still measures from
// the same t0) and then every k_wait_clock_throttle_polls polls.
constexpr bool wait_clock_due(std::size_t polls, bool throttle) {
    return !throttle || polls == 1 || (polls & (k_wait_clock_throttle_polls - 1)) == 0;
}

}  // namespace ggml::gaudi
