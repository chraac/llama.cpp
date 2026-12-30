#pragma once

// h1327: the session/transport knobs, read ONCE per process.
//
// The submit, wait, staging and per-op paths used to scan the environment
// (knob_getenv is a lookup in the process's environment view) on every call,
// and several of them cached the value in a function-local static. The
// environment cannot change during a run, so every value is read once, in the
// constructor of this class, and kept as a member: a getter is a plain member
// read, with no lookup, branch or first-call initialisation.
//
// One instance per process, never deleted: teardown code can read a knob after
// static destruction has begun (the same lifetime rule as env_snapshot). The
// hlthunk session builds it in its constructor and the launcher touches it in
// its own constructor, so the table exists before any pass. A host test that
// changes a knob with setenv / unsetenv calls session_knobs::instance().reset()
// before the next submit.
//
// Header-only so every file that needs a session knob can ask for it.

#include "gaudi-ops.h"                       // knob_getenv
#include "gaudi-qids.h"                      // GAUDI2_NUM_TPCS
#include "vendor/scal/gaudi2_stream_pkts.h"  // SCHED_ARC_MAX_STREAMS, CCB_DEFAULT_STREAM_ID

#include "../ggml-impl.h"  // GGML_LOG_WARN (ggml.h declares the function, not the macro)

#include <cstdint>
#include <cstdlib>  // std::strtoul, std::strtoll
#include <cstring>  // std::strcmp

namespace ggml::gaudi {

// h1466: GGML_GAUDI_ARC_DEBUG, the ARC debug-mode opt-in (SET_MODE enable=1
// for scal_init and the sched-arc transport). Strict opt-in: unset, empty and
// exactly "0" are OFF; any other non-empty value is ON. Pure parse so the host
// test can pin every arm; the table reads it once in its constructor.
inline bool arc_debug_knob_on(const char * v) {
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

class session_knobs {
  public:
    static session_knobs & instance() {
        // Never deleted: a teardown path may read a knob after static
        // destruction has begun.
        static session_knobs * const k = new session_knobs();
        return *k;
    }

    // ---- gaudi-hlthunk-session.cpp ----------------------------------------

    // GGML_GAUDI_CS_TRACE: the live-CS registry. Set and non-empty is ON.
    bool cs_trace() const { return cs_trace_; }

    // GGML_GAUDI_GROUP_SKIP_RESET: set, non-empty and not exactly "0".
    bool group_skip_reset() const { return group_skip_reset_; }

    // GGML_GAUDI_CS_TIMEOUT_S: integer seconds; unset/empty/0 = driver default.
    uint32_t cs_timeout_s() const { return cs_timeout_s_; }

    // GAUDI_SUBMIT: 0 legacy (default), 1 stream, 2 sched_arc. The enum lives
    // in gaudi-hlthunk-session.h, so the table keeps the small integer and
    // gaudi_submit_transport_from_env() maps it.
    uint32_t submit_kind() const { return submit_kind_; }

    // GGML_GAUDI_STRICT_VERSION: PRESENT in the environment (even empty) is ON.
    bool strict_version() const { return strict_version_; }

    // GGML_GAUDI_TPC: launch TPC index; UINT32_MAX = no override (first enabled).
    uint32_t tpc() const { return tpc_; }

    // GGML_GAUDI_STAGE_CHUNK: staging packet size in bytes, 4 KiB..4 MiB;
    // 0 = no override (the 64 KiB default).
    uint32_t stage_chunk() const { return stage_chunk_; }

    // GGML_GAUDI_QMAN_RESTORE: set, non-empty and not exactly "0".
    bool qman_restore() const { return qman_restore_; }

    // GGML_GAUDI_QMAN_RESTORE_QID: unset/empty/"copy" -> the copy qid,
    // "auto" -> next stream of the same QMAN, otherwise an integer qid.
    const char * qman_restore_qid() const { return qman_restore_qid_; }

    // GAUDI_SM_DCORE: completion dcore override 0..3; -1 = no override.
    int32_t sm_dcore() const { return sm_dcore_; }

    // GGML_GAUDI_CB_MSG_BARRIER: set, non-empty and not exactly "0".
    bool cb_msg_barrier() const { return cb_msg_barrier_; }

    // GGML_GAUDI_BOUNCE: ON unless exactly "0" (unset/empty are ON).
    bool bounce() const { return bounce_; }

    // GGML_GAUDI_STAGING_CG: set, non-empty and not exactly "0".
    bool staging_cg() const { return staging_cg_; }

    // GGML_GAUDI_STAGING_CG_WAIT: set, non-empty and not exactly "0".
    bool staging_cg_wait() const { return staging_cg_wait_; }

    // GGML_GAUDI_STAGING_QID: fixed PDMA qid (0 = use copy_qid()) or "rr".
    uint32_t staging_qid() const { return staging_qid_; }
    bool     staging_qid_rr() const { return staging_qid_rr_; }

    // ---- gaudi-scal-stream.cpp --------------------------------------------

    // GGML_GAUDI_LIST_AREA / GGML_GAUDI_CCB_AREA: exactly "host_shared".
    bool list_area_host_shared() const { return list_area_host_shared_; }
    bool ccb_area_host_shared() const { return ccb_area_host_shared_; }

    // GGML_GAUDI_MME_STREAM: ccb ring stream id 0..SCHED_ARC_MAX_STREAMS-1;
    // CCB_DEFAULT_STREAM_ID when unset, empty or invalid.
    uint32_t mme_stream_id() const { return mme_stream_id_; }

    // GGML_GAUDI_MME_SHAPE / GGML_GAUDI_MME_STATIC_OPCODE: raw strings. SHAPE
    // is nullptr when unset; STATIC_OPCODE defaults to "sfg" (nibble 5, the
    // carrier every measured run used) when unset or empty, and any non-empty
    // value keeps its old meaning (the scal-stream mapping).
    const char * mme_shape() const { return mme_shape_; }
    const char * mme_static_opcode() const { return mme_static_opcode_; }

    // GGML_GAUDI_MME_TRANSPORT: exactly "sched".
    bool mme_transport_sched() const { return mme_transport_sched_; }

    // GGML_GAUDI_SCAL_COPY: unset or empty is ON; exactly "0" is OFF; any other
    // value is ON. GGML_GAUDI_MME_STREAM_SUBMIT: set, non-empty and not exactly
    // "0".
    bool scal_copy() const { return scal_copy_; }
    bool mme_stream_submit() const { return mme_stream_submit_; }

    // GGML_GAUDI_ARC_DEBUG: ARC debug mode (SET_MODE enable=1) for scal_init
    // (scal_operands::open), the scal stream's ARC block mapping and the
    // sched-arc transport. STRICT OPT-IN, default OFF: unset, empty and
    // exactly "0" are OFF; any other non-empty value is ON. Read once here;
    // no pass or launch path reads the environment.
    bool arc_debug() const { return arc_debug_; }

    // h1479 L2: GGML_GAUDI_TPC_CODE_SRAM stages TPC kernel text in scal's
    // on-chip SRAM code pool (the top 2 MiB of the SRAM aperture, below scal's
    // 2 KiB nop slot: the same 4 GiB HI window as the idle-core nop kernel and
    // the faster instruction fetch) instead of hbm_shared / global_hbm.
    // DEFAULT ON (h1479 L2 flip after bar-2 and decode perplexity PASS):
    // not_zero semantics — unset, empty (compose ${VAR:-} forwards an unset
    // knob as "") and values other than "0" are ON; exactly "0" is OFF.
    // Read once here (the load path and the launcher's one-time SRAM sizing
    // read the cached member, never the env); an unavailable/exhausted pool
    // falls back to today's placement.
    bool tpc_code_sram() const { return tpc_code_sram_; }

    // ---- gaudi-launch-hlthunk.cpp -----------------------------------------

    // GGML_GAUDI_LPRE_SPLIT: raw string; nullptr/empty = the timer is off.
    const char * lpre_split() const { return lpre_split_; }

    // GGML_GAUDI_REQUIRE_LUTS: set and non-empty is ON.
    bool require_luts() const { return require_luts_; }

    // GGML_GAUDI_ALLOC_PROBE: raw string; nullptr/empty = off.
    const char * alloc_probe() const { return alloc_probe_; }

    // GGML_GAUDI_TPC_DCORE_MASK: dcore mask (default 0xF, masked to 4 bits).
    uint32_t tpc_dcore_mask() const { return tpc_dcore_mask_; }

    // GGML_GAUDI_IMG_SLOT: slot granule 64..0x4000 rounded up to a power of
    // two; 0 = no override (the 64 B default).
    uint32_t img_slot() const { return img_slot_; }

    // GGML_GAUDI_PASS_CACHE_MULTI: ON unless exactly "0".
    bool pass_cache_multi() const { return pass_cache_multi_; }

    // Test-only: re-read every value from the environment.
    // No production caller invokes it.
    void reset() { load(); }

  private:
    session_knobs() { load(); }

    // Read every knob now. The constructor calls this, so nothing on the
    // submit/wait/staging/pass path reads the environment.
    void load() {
        cs_trace_         = on("GGML_GAUDI_CS_TRACE");
        group_skip_reset_ = set_not_zero("GGML_GAUDI_GROUP_SKIP_RESET");
        cs_timeout_s_     = u32("GGML_GAUDI_CS_TIMEOUT_S");

        submit_kind_ = 0;
        if (const char * v = knob_getenv("GAUDI_SUBMIT"); v != nullptr) {
            if (std::strcmp(v, "stream") == 0) {
                submit_kind_ = 1;
            } else if (std::strcmp(v, "sched") == 0) {
                submit_kind_ = 2;
            }
        }

        strict_version_ = str("GGML_GAUDI_STRICT_VERSION") != nullptr;

        tpc_ = UINT32_MAX;
        if (const char * v = knob_getenv("GGML_GAUDI_TPC"); v != nullptr && v[0] != '\0') {
            const unsigned long n = std::strtoul(v, nullptr, 0);
            if (n < GAUDI2_NUM_TPCS) {
                tpc_ = static_cast<uint32_t>(n);
            }
        }

        stage_chunk_ = 0;
        if (const char * v = knob_getenv("GGML_GAUDI_STAGE_CHUNK"); v != nullptr && v[0] != '\0') {
            const unsigned long n = std::strtoul(v, nullptr, 0);
            if (n >= 0x1000 && n <= 0x400000) {
                stage_chunk_ = static_cast<uint32_t>(n);
            }
        }

        qman_restore_     = set_not_zero("GGML_GAUDI_QMAN_RESTORE");
        qman_restore_qid_ = str("GGML_GAUDI_QMAN_RESTORE_QID");

        sm_dcore_ = -1;
        if (const char * v = knob_getenv("GAUDI_SM_DCORE"); v != nullptr && v[0] != '\0') {
            const unsigned long n = std::strtoul(v, nullptr, 0);
            if (n < 4) {
                sm_dcore_ = static_cast<int32_t>(n);
            }
        }

        cb_msg_barrier_  = set_not_zero("GGML_GAUDI_CB_MSG_BARRIER");
        bounce_          = not_zero("GGML_GAUDI_BOUNCE");
        staging_cg_      = set_not_zero("GGML_GAUDI_STAGING_CG");
        staging_cg_wait_ = set_not_zero("GGML_GAUDI_STAGING_CG_WAIT");

        staging_qid_    = 0;
        staging_qid_rr_ = false;
        if (const char * s = knob_getenv("GGML_GAUDI_STAGING_QID"); s != nullptr && s[0] != '\0') {
            if (std::strcmp(s, "rr") == 0) {
                staging_qid_rr_ = true;
            } else {
                const long long q = std::strtoll(s, nullptr, 0);
                if (q > 0) {
                    staging_qid_ = static_cast<uint32_t>(q);
                }
            }
        }

        list_area_host_shared_ = is_host_shared("GGML_GAUDI_LIST_AREA");
        ccb_area_host_shared_  = is_host_shared("GGML_GAUDI_CCB_AREA");

        mme_stream_id_ = CCB_DEFAULT_STREAM_ID;
        if (const char * v = knob_getenv("GGML_GAUDI_MME_STREAM"); v != nullptr && v[0] != '\0') {
            char *              end = nullptr;
            const unsigned long id  = std::strtoul(v, &end, 0);
            if (end != v && id < SCHED_ARC_MAX_STREAMS) {
                mme_stream_id_ = static_cast<uint32_t>(id);
            } else {
                GGML_LOG_WARN("ggml-gaudi: scal-stream: ignoring GGML_GAUDI_MME_STREAM='%s' (need 0..%u)\n", v,
                              SCHED_ARC_MAX_STREAMS - 1);
            }
        }

        mme_shape_         = str("GGML_GAUDI_MME_SHAPE");
        // h1357: DEFAULT "sfg" (nibble 5, the shipped carrier) when unset or
        // empty; any non-empty value keeps its meaning (including the "6" /
        // "sfg6" negative control).
        mme_static_opcode_ = str("GGML_GAUDI_MME_STATIC_OPCODE");
        if (mme_static_opcode_ == nullptr || mme_static_opcode_[0] == '\0') {
            mme_static_opcode_ = "sfg";
        }

        mme_transport_sched_ = false;
        if (const char * t = knob_getenv("GGML_GAUDI_MME_TRANSPORT"); t != nullptr) {
            mme_transport_sched_ = std::strcmp(t, "sched") == 0;
        }

        // h1332: unset/empty is ON (the default); exactly "0" is OFF; any
        // other value is ON.
        scal_copy_         = scal_knob_follows_pass("GGML_GAUDI_SCAL_COPY");
        mme_stream_submit_ = set_not_zero("GGML_GAUDI_MME_STREAM_SUBMIT");
        arc_debug_         = arc_debug_knob_on(str("GGML_GAUDI_ARC_DEBUG"));
        tpc_code_sram_     = not_zero("GGML_GAUDI_TPC_CODE_SRAM");

        lpre_split_ = str("GGML_GAUDI_LPRE_SPLIT");

        require_luts_     = on("GGML_GAUDI_REQUIRE_LUTS");
        alloc_probe_      = str("GGML_GAUDI_ALLOC_PROBE");

        tpc_dcore_mask_ = 0xFu;
        if (const char * v = knob_getenv("GGML_GAUDI_TPC_DCORE_MASK"); v != nullptr && v[0] != '\0') {
            tpc_dcore_mask_ = static_cast<uint32_t>(std::strtoul(v, nullptr, 0)) & 0xFu;
        }

        img_slot_ = 0;
        if (const char * v = knob_getenv("GGML_GAUDI_IMG_SLOT"); v != nullptr && v[0] != '\0') {
            const unsigned long n = std::strtoul(v, nullptr, 0);
            if (n >= 64 && n <= 0x4000) {
                uint32_t g = 64;
                while (g < n) {
                    g <<= 1;
                }
                img_slot_ = g;
            }
        }

        pass_cache_multi_ = not_zero("GGML_GAUDI_PASS_CACHE_MULTI");
    }

    // set and non-empty
    static bool on(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0';
    }
    // ON unless exactly "0" (unset and empty are ON)
    static bool not_zero(const char * n) {
        const char * v = knob_getenv(n);
        return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
    }
    // set, non-empty and not exactly "0"
    static bool set_not_zero(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }
    // unsigned value from a non-empty string, 0 when unset/empty
    static uint32_t u32(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && v[0] != '\0' ? static_cast<uint32_t>(std::strtoul(v, nullptr, 0)) : 0u;
    }
    static bool is_host_shared(const char * n) {
        const char * v = knob_getenv(n);
        return v != nullptr && std::strcmp(v, "host_shared") == 0;
    }
    static const char * str(const char * n) { return knob_getenv(n); }

    bool     cs_trace_         = false;
    bool     group_skip_reset_ = false;
    uint32_t cs_timeout_s_     = 0;
    uint32_t submit_kind_      = 0;
    bool     strict_version_   = false;
    uint32_t tpc_              = UINT32_MAX;
    uint32_t stage_chunk_      = 0;
    bool     qman_restore_     = false;
    const char * qman_restore_qid_ = nullptr;
    int32_t  sm_dcore_         = -1;
    bool     cb_msg_barrier_   = false;
    bool     bounce_           = true;
    bool     staging_cg_       = false;
    bool     staging_cg_wait_  = false;
    uint32_t staging_qid_      = 0;
    bool     staging_qid_rr_   = false;

    bool     list_area_host_shared_ = false;
    bool     ccb_area_host_shared_  = false;
    uint32_t mme_stream_id_         = CCB_DEFAULT_STREAM_ID;
    const char * mme_shape_         = nullptr;
    const char * mme_static_opcode_ = "sfg";
    bool     mme_transport_sched_   = false;
    bool     scal_copy_             = false;
    bool     mme_stream_submit_     = false;
    bool     arc_debug_             = false;
    bool     tpc_code_sram_         = true;

    const char * lpre_split_        = nullptr;
    bool     require_luts_          = false;
    const char * alloc_probe_       = nullptr;
    uint32_t tpc_dcore_mask_        = 0xFu;
    uint32_t img_slot_              = 0;
    bool     pass_cache_multi_      = true;
};

}  // namespace ggml::gaudi
