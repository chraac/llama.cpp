#pragma once

// h1327: the scal-pass knobs, read ONCE per process.
//
// Every pass submit used to scan the environment eight times (knob_getenv is
// getenv, a linear scan of the whole environment), which is microseconds on a
// carrier that submits one pass per launch. The environment cannot change
// during a run, so each value is read on first use and kept.
//
// One instance per process. The launcher builds it during its own
// initialisation, so a getter on the pass path is a member read and never
// an environment read. A host test that changes a knob with setenv /
// unsetenv calls scal_pass_knobs::instance().reset() before the next submit.
//
// Header-only so any file that needs a scal-pass knob can ask for it.

#include "gaudi-ops.h"            // knob_getenv
#include "gaudi-scal-tpc-pass.h"  // the enums, scal_list_cache_cfg and its parser, the stream constants

#include "../ggml-impl.h"  // GGML_LOG_WARN (ggml.h declares the function, not the macro)

#include <cstdint>
#include <cstdlib>  // std::strtoul
#include <cstring>  // std::strcmp

namespace ggml::gaudi {

class scal_pass_knobs {
  public:
    static scal_pass_knobs & instance() {
        static scal_pass_knobs knobs;
        return knobs;
    }

    // h1317 Item 2: GGML_GAUDI_SCAL_PASS_LIST_HOME=ecb selects the pre-h1317 ECB
    // area (the card-proven failing control), so the same binary can reproduce
    // the old form. OFF when unset, empty, or exactly "0" — a string compare,
    // not env_on (which reads "0" as ON). Any other value keeps `opts.list_home`.
    bool uses_ecb_area() {
        return read(uses_ecb_area_, []() -> bool {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_LIST_HOME");
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) {
                return false;
            }
            if (std::strcmp(v, "ecb") == 0 || std::strcmp(v, "ecb_area") == 0) {
                return true;
            }
            if (std::strcmp(v, "scal_dram") != 0) {
                GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: ignoring GGML_GAUDI_SCAL_PASS_LIST_HOME='%s' "
                              "(want 'ecb' or 'scal_dram'); keeping the option's home\n", v);
            }
            return false;
        });
    }

    // h1317 Item 3: GGML_GAUDI_SCAL_PASS_STREAM. Unset or empty -> the raw ring's
    // default id (CCB_DEFAULT_STREAM_ID = 31, today's behaviour). Otherwise an
    // integer 0..31: scal's compute set is ids 0..2 and stream 31 is outside every
    // configured set (§11.118), so this lets the ring follow a configured compute
    // stream (compute0 = 0, the stream every proven TPC arm went out on). Out of
    // range or non-numeric is a named warn and the default.
    uint32_t ring_stream_id() {
        return read(ring_stream_id_, []() -> uint32_t {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_STREAM");
            if (v == nullptr || v[0] == '\0') {
                return CCB_DEFAULT_STREAM_ID;
            }
            char *              end = nullptr;
            const unsigned long id  = std::strtoul(v, &end, 0);
            if (end != v && end != nullptr && *end == '\0' && id < SCHED_ARC_MAX_STREAMS) {
                return (uint32_t) id;
            }
            GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: ignoring GGML_GAUDI_SCAL_PASS_STREAM='%s' (need 0..%u)\n", v,
                          SCHED_ARC_MAX_STREAMS - 1);
            return CCB_DEFAULT_STREAM_ID;
        });
    }

    // h1317/h1332: GGML_GAUDI_SCAL_PASS_ROUTE selects the submit transport.
    // Unset or empty -> the pass DEFAULT, vendor (2026-12-10). It follows
    // GGML_GAUDI_SCAL_PASS for the opt-out: under GGML_GAUDI_SCAL_PASS=0 (and
    // this knob unset) the route is the raw ccb ring, exactly as before the
    // flip. Exactly "0" -> the raw ring (explicit). "vendor" -> the vendor's
    // own scal_stream_submit on compute0 (the card-proven route for this
    // program shape, §11.213). Any other value is a named warning and the new
    // default (vendor). A string compare, not env_on (which reads "0" as ON).
    scal_pass_route submit_route() {
        return read(submit_route_, []() -> scal_pass_route {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_ROUTE");
            if (v == nullptr || v[0] == '\0') {
                return scal_pass_knob_off() ? scal_pass_route::raw_ring : scal_pass_route::vendor;
            }
            if (std::strcmp(v, "0") == 0) {
                return scal_pass_route::raw_ring;
            }
            if (std::strcmp(v, "vendor") == 0) {
                return scal_pass_route::vendor;
            }
            GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: ignoring GGML_GAUDI_SCAL_PASS_ROUTE='%s' "
                          "(want 'vendor', or unset/empty for the pass default, or 0 for the raw ring); "
                          "keeping the vendor route\n", v);
            return scal_pass_route::vendor;
        });
    }

    // h1317 Item 26 / h1331: GGML_GAUDI_SCAL_PASS_BARRIERS selects the program's
    // bracket shape. Unset, empty or exactly "0" -> none (today's byte-identical
    // barrier-less program). "launch" -> the per-launch single
    // ALLOC_BARRIER_V2 + DISPATCH_BARRIER pair Synapse's RecipeLauncher emits
    // (h1331). Any other value -> dispatch: the historical per-dispatch bracket,
    // exactly today's "1" behaviour.
    scal_pass_bracket bracket() {
        return read(bracket_, []() -> scal_pass_bracket {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_BARRIERS");
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0) {
                return scal_pass_bracket::none;
            }
            if (std::strcmp(v, "launch") == 0) {
                return scal_pass_bracket::launch;
            }
            return scal_pass_bracket::dispatch;
        });
    }

    // The historical boolean view: true for the per-dispatch bracket only.
    // "launch" is a different shape and returns false here; the submit path
    // reads bracket() for the full value.
    bool adds_barriers() { return bracket() == scal_pass_bracket::dispatch; }

    // h1317 Item 38: GGML_GAUDI_SCAL_PASS_SPLIT lets a pass be scheduled as
    // several one-window programs. ON when unset, empty, or any value EXCEPT
    // exactly "0" (a string compare, not env_on, so "0" is the only OFF); off
    // keeps the pre-Item-38 single program and its refusal byte for byte.
    bool splits() {
        return read(splits_, []() -> bool {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_SPLIT");
            return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
        });
    }

    // h1331: GGML_GAUDI_SCAL_PASS_ROUNDING selects the grouping rule. Unset,
    // empty, exactly "split" or exactly "0" -> split (today's rule, byte for
    // byte). "merge" -> merge (segment-wise: each round-start wait opens a
    // list and the chunks after it up to the next wait merge into one list).
    // Any other value is a named warning and split. A string compare, not
    // env_on (which reads "0" as ON).
    scal_pass_rounding rounding() {
        return read(rounding_, []() -> scal_pass_rounding {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_ROUNDING");
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "split") == 0 || std::strcmp(v, "0") == 0) {
                return scal_pass_rounding::split;
            }
            if (std::strcmp(v, "merge") == 0) {
                return scal_pass_rounding::merge;
            }
            GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: ignoring GGML_GAUDI_SCAL_PASS_ROUNDING='%s' "
                          "(want 'merge', or unset/empty/split/0); keeping the split rounding\n", v);
            return scal_pass_rounding::split;
        });
    }

    // h1317 Item 29/30: GGML_GAUDI_SCAL_PASS_LIST_END selects the NOP that ends
    // each static list. Unset / empty / "switch" -> Synapse's switch_cq=1 end
    // (ecb::build_static_ecb_list_2chunk), the DEFAULT that completes the pass;
    // "pad" -> the padding-only end (ecb::build_static_ecb_list_2chunk_padend),
    // the A/B control that stalls at pass 4. Any other value is a named warning
    // and the switch end. The pure builder stays env-free.
    scal_pass_list_end list_end() {
        return read(list_end_, []() -> scal_pass_list_end {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_LIST_END");
            if (v == nullptr || v[0] == '\0' || std::strcmp(v, "switch") == 0) {
                return scal_pass_list_end::switch_cq;
            }
            if (std::strcmp(v, "pad") == 0) {
                return scal_pass_list_end::pad;
            }
            GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: ignoring GGML_GAUDI_SCAL_PASS_LIST_END='%s' "
                          "(want 'pad', or unset/empty/switch); keeping the switch end\n", v);
            return scal_pass_list_end::switch_cq;
        });
    }

    // h1317 Item 29: GGML_GAUDI_SCAL_PASS_CPU_ALL names every static descriptor's
    // engine CPU_INDEX_ALL (0xFE). OFF when unset, empty or exactly "0" (a string
    // compare, not env_on); any other value is ON. The one-partition guard lives
    // in the builder, which sees the distinct engines of the whole pass.
    bool cpu_all() {
        return read(cpu_all_, []() -> bool {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_CPU_ALL");
            return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
        });
    }

    // h1322 lever E2 (h1324: ON BY DEFAULT): GGML_GAUDI_SCAL_PASS_LIST_CACHE.
    // Unset or empty turns the cache ON with the default byte budget; exactly "0"
    // keeps today's list path byte for byte (OFF, the A/B control); any other
    // value turns it on and is the device byte budget. A value that does not
    // parse, or is below one 64 KiB list area (including the natural "1"),
    // selects the default budget. The parse itself is pure
    // (scal_list_cache_parse) so the host test can exercise every arm.
    scal_list_cache_cfg list_cache_cfg() {
        return read(list_cache_cfg_, []() -> scal_list_cache_cfg {
            return scal_list_cache_parse(knob_getenv("GGML_GAUDI_SCAL_PASS_LIST_CACHE"));
        });
    }

    // h1457: GGML_GAUDI_MME_LIST_CACHE — allow dense single-record MME passes
    // into the scal list cache. Default ON (the backend's not-zero convention):
    // unset, empty and any value other than exactly "0" are ON; exactly "0" is
    // the opt-out (the pre-h1457 path byte for byte). The parse is the pure
    // scal_mme_list_cache_value_on so the host test can exercise every arm;
    // read ONCE here, like every other scal-pass knob.
    bool mme_list_cache() {
        return read(mme_list_cache_, []() -> bool {
            return scal_mme_list_cache_value_on(knob_getenv("GGML_GAUDI_MME_LIST_CACHE"));
        });
    }

    // h1320 Item 3: GGML_GAUDI_SCAL_PASS_TIMING, the pass's own host cost.
    // OFF when unset, empty or exactly "0" (a string compare, not env_on,
    // which reads "0" as ON).
    bool timing() {
        return read(timing_, []() -> bool {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_TIMING");
            return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
        });
    }

    // h1322 lever A: GGML_GAUDI_SCAL_PASS_TRACE, the per-pass line. The parse
    // is the pure scal_pass_trace_value_on (unset/empty/exactly "0" = OFF).
    bool trace() {
        return read(trace_, []() -> bool {
            return scal_pass_trace_value_on(knob_getenv("GGML_GAUDI_SCAL_PASS_TRACE"));
        });
    }

    // h1331/R2: GGML_GAUDI_SCAL_PASS_QUEUE, the launch queue's depth on the
    // scal pass route. `1` (unset, empty, or exactly "1") is today's behaviour:
    // retire the previous pass before submitting the next one. `2` submits
    // pass N before retiring N-1, with at most two passes in flight, and forces
    // the per-launch barrier bracket on every program. Any other value is a
    // named warning and 1.
    uint32_t queue_depth() {
        return read(queue_depth_, []() -> uint32_t {
            const char * v = knob_getenv("GGML_GAUDI_SCAL_PASS_QUEUE");
            if (v == nullptr || v[0] == '\0') {
                return 1;
            }
            char *              end = nullptr;
            const unsigned long d   = std::strtoul(v, &end, 0);
            if (end != v && end != nullptr && *end == '\0' && (d == 1 || d == 2)) {
                return (uint32_t) d;
            }
            GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: ignoring GGML_GAUDI_SCAL_PASS_QUEUE='%s' (want 1 or 2); "
                          "keeping depth 1\n", v);
            return 1;
        });
    }

    // Test-only: re-read every value from the environment.
    // No production caller invokes it.
    void reset() {
        uses_ecb_area_  = {};
        ring_stream_id_ = {};
        submit_route_   = {};
        bracket_        = {};
        splits_         = {};
        rounding_       = {};
        list_end_       = {};
        cpu_all_        = {};
        list_cache_cfg_ = {};
        mme_list_cache_ = {};
        timing_         = {};
        trace_          = {};
        queue_depth_    = {};
        load();
    }

  private:
    scal_pass_knobs() { load(); }

    // Read every knob now. The constructor calls this, so nothing on the pass
    // path reads the environment.
    void load() {
        (void) uses_ecb_area();
        (void) ring_stream_id();
        (void) submit_route();
        (void) bracket();
        (void) splits();
        (void) rounding();
        (void) list_end();
        (void) cpu_all();
        (void) list_cache_cfg();
        (void) mme_list_cache();
        (void) timing();
        (void) trace();
        (void) queue_depth();
    }

    template <typename T> struct once {
        bool loaded = false;
        T    value  = T{};
    };

    template <typename T, typename F> static T read(once<T> & slot, F && fn) {
        if (!slot.loaded) {
            slot.value  = fn();
            slot.loaded = true;
        }
        return slot.value;
    }

    once<bool>                uses_ecb_area_;
    once<uint32_t>            ring_stream_id_;
    once<scal_pass_route>     submit_route_;
    once<scal_pass_bracket>   bracket_;
    once<bool>                splits_;
    once<scal_pass_rounding>  rounding_;
    once<scal_pass_list_end>  list_end_;
    once<bool>                cpu_all_;
    once<scal_list_cache_cfg> list_cache_cfg_;
    once<bool>                mme_list_cache_;
    once<bool>                timing_;
    once<bool>                trace_;
    once<uint32_t>            queue_depth_;
};

}  // namespace ggml::gaudi
