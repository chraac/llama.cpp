/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// gaudi-pass-table.h — L10's prepared-pass table and its rules, as one object.
//
// It owns no device state and reaches into nothing: every question the launcher
// asks arrives as an argument (the arena generation and base, the repack
// generation, the live arena window), so the liveness rule and the eviction
// rule can be read -- and, as the host tests now do, exercised -- without a
// card or a launcher. Hoisted out of gaudi-launch-hlthunk.cpp so the device-free
// host test shares the real table rather than a copy.
//
// What deliberately stays in the launcher: `pass_cache_on()`'s guard list and
// the apply half of a replay (assigning `batch_chunks_` and calling
// `end_graph()`). Those are submission policy, not table policy.
//
// h1357/h1391: a stored pass may now carry the claim's merged MME dispatches
// as an ordered vector of records (the KxN strip apparatus). Each record holds
// the carrier fields, the TPC-chunk anchor, the two QMAN CB images the build
// published, its fenced state and its monitor/reset requirement mask;
// `mme_replay_apply` below is the apply half that restores the full vector for
// a replay. An empty vector is every pre-change pass, byte for byte. A record
// that cannot be stored or replayed is refused by name (prepared_mme_refusal /
// prepared_mme_store_refusal), never silently dropped.

#pragma once

#include "gaudi-hlthunk-session.h"  // hlthunk_session::cb_at (the stored chunk)
#include "gaudi-launch.h"           // gaudi_raw_dispatch, pass_cache_refusal
#include "gaudi-pass-queue.h"       // byte_range, batch_word

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ggml::gaudi {

// h1357: the MME pair's second QMAN CB sits one seam_engine_stride (0x400) past
// the first. Kept as a literal so this header stays free of the vendored mme
// headers; gaudi-launch-hlthunk.cpp static_asserts it against
// mme::seam_engine_stride and the store/replay validation pins both sizes.
constexpr uint32_t prepared_mme_engine_stride = 0x400;
constexpr uint32_t prepared_mme_cb_bytes      = 768;
constexpr uint32_t prepared_mme_fenced_bytes  = 776;

class prepared_pass_table {
  public:
    // h1357/h1391: one merged MME dispatch of a pass. A pass may carry several
    // (the KxN strip apparatus): each record has its own anchor, its own CB
    // pair/recipe base/CB size/target/completion group, its own fenced state
    // and its own monitor/reset requirement mask (GAUDI_MME_REQ_* in
    // gaudi-launch.h). `raw.cb_dev_va` names engine 0's CB (engine 1 is one
    // stride later); the images are the exact bytes the build published, never
    // a descriptor rebuilt from raw.
    struct mme_record {
        bool                 present = false;
        gaudi_raw_dispatch   raw{};
        uint32_t             after_chunks = 0;  // TPC chunks queued before the dispatch (the anchor)
        std::vector<uint8_t> cb0;               // engine 0's image (768 or 776 B)
        std::vector<uint8_t> cb1;               // engine 1's image
        bool                 fenced = true;     // CBs carry the 8-B head fence (776 B)
        uint32_t             mme_req = 0;       // GAUDI_MME_REQ_* monitor/reset requirements
        // h1391 gap B: the cast monitor target -- the number of partition CBs
        // the producer launch armed for this record actually ran (each adds +1
        // into the cast SOB). 1 for every K=1 cast (the arm words stay
        // byte-identical); a 24-partition strip producer sets 24. Must be >= 1.
        uint32_t             cast_sod = 1;
        // h1403 (W8): the MME -> TPC fence fan-out destinations (linear TPC
        // indices, in the fenced epilogue launch's partition order) when
        // GAUDI_MME_REQ_TPC_FANOUT is set: one monitor payload write per TPC
        // fence register. Empty for every other record, byte for byte.
        std::vector<uint8_t> fence_tpc;
        // h1410: multi-program batching of one MUL_MAT_ID op. When prog_last >
        // prog_first the pass carries one 256-B scheduler program per record:
        // this record owns the TPC chunk slice [prog_first, prog_last) (global
        // chunk indices; prog_first of record 0 is 0 and each record's
        // prog_first chains from the previous record's prog_last). Both stay 0
        // for every pre-h1410 pass (single-program K=1 / K=2 strip paths).
        uint32_t             prog_first = 0;
        uint32_t             prog_last  = 0;
        // h1410: the CB images were stashed but not yet published (a batched
        // MoE pass publishes every record CB pair in one h2d copy at flush).
        bool                 cb_deferred = false;
        // h1455: resident command-block page token (0 = legacy record whose
        // cb0/cb1 images are re-published on replay). Set only for dense claims
        // whose two 776-B images live in an immutable per-claim page
        // (GGML_GAUDI_MME_CB_RESIDENT): such a record carries no host image copy
        // (cb0/cb1 stay empty) and its digest is checked against the live entry
        // before any pass of an L10 hit is submitted. A cb_deferred (batched
        // MoE) record never carries a token.
        uint64_t             resident_token = 0;
        uint64_t             resident_digest = 0;
    };

    // One finished pass of a graph: the chunk list exactly as batch_flush()
    // submitted it (arena VAs, sizes, queues), its op count, and the operand
    // ranges S20 needs a host copy to drain against. The pass SEQUENCE is not
    // stored -- it lives in the host-mapped args page, and the flush that
    // submits a prepared pass advances it (see the launcher's replay).
    struct pass {
        uint32_t                            ops = 0;  // ops the pass held
        std::vector<hlthunk_session::cb_at> chunks;   // the finished chunk list
        // h1331: indices into `chunks` of the chunks that begin a round. Stored
        // with the pass so a replay carries the same merge flags.
        std::vector<uint32_t>               wait_at;
        // h1326 Item 1: indices into `chunks` of the chunks whose CB was built
        // with the vendor icache prefix (vendor_init form only). Stored with the
        // pass for the same reason as wait_at: a replay recomputes the submit
        // chunks and their list-cache key from this record, and without the flag
        // it could be served a list built for another prefix layout.
        std::vector<uint32_t>               prefixed_at;
        std::vector<byte_range>             ranges;  // S20 operand ranges
        std::vector<batch_word>             words;   // h1294: the completion words it publishes
        // h1357/h1391: the pass's merged MME dispatches, in queue order. Empty
        // for every pre-change pass, byte for byte.
        std::vector<mme_record>             mmes;
    };

    // One finished graph: the whole graph's word record (the compare that makes
    // the key a candidate rather than a verdict, the cb_key_rec rule), the
    // arena/repack stamps every pass must share, and the ORDERED pass list a
    // replay submits in order. A single-pass graph is a one-element list; a
    // graph that flushed mid-build (a pass-cap split, a mid-graph drain) is N.
    //
    // h1188: a FILL is a host buffer write, not a launcher descriptor, so it
    // cannot live in a pass's chunk list. Record it here instead, ordered by the
    // pass it precedes: `pass_ordinal` is the number of passes the build had
    // FLUSHED when the fill executed (== the index of the pass it must run
    // before). The destination is the absolute device VA the fill wrote; the
    // word record already folds the fill node's `data` (and op_params), so a
    // moved/re-keyed destination changes the words and the entry never replays.
    struct fill {
        uint32_t pass_ordinal = 0;  // replay before passes[pass_ordinal]
        uint64_t va           = 0;  // destination device VA
        uint64_t nbytes       = 0;  // byte length of the write
        uint32_t value_bits   = 0;  // the constant's float bits (0 == +0.0f)
        uint8_t  dtype        = 0;  // GGML_TYPE_F32 / GGML_TYPE_F16
    };

    // h1493: one staged host-buffer activation copy (GGML_GAUDI_HOST_ACT_STAGE).
    // Like a fill it is host work outside the pass's chunk list, so a prepared
    // pass cannot carry it in its chunks: `src_host` is the CPU pointer the
    // build copied from, `dst_va` the device scratch slot the cast's descriptor
    // read, ordered before passes[pass_ordinal]. The destination is the exact
    // stage slot the stored chunks bake into their CBs, so the copy record and
    // the pass are one matched pair; a replay re-issues this copy before that
    // pass so the staged bytes are refreshed from the live host source on every
    // token. The host source pointer is already folded into the L10 word
    // record (gaudi_pass_words: PC_SRC_VA = src->data of the ggml node), so a
    // different host buffer is a different key and word record -- two host
    // sources with the same shape and stage slot never share an entry.
    struct h2d_copy {
        uint32_t pass_ordinal = 0;  // replay before passes[pass_ordinal]
        uint64_t dst_va       = 0;  // device scratch destination VA
        uint64_t src_host     = 0;  // host source pointer
        uint64_t nbytes       = 0;  // byte length of the copy
    };

    struct entry {
        uint64_t              gen        = 0;  // arena_resets_ at build
        uint64_t              base       = 0;  // arena_sram_va_ at build
        uint64_t              gen_repack = 0;  // repack planes at build
        std::vector<uint64_t> words;           // exact node-list record (whole graph)
        std::vector<pass>     passes;          // the graph, in submission order
        std::vector<fill>     fills;           // the graph's host fills, by pass
        std::vector<h2d_copy> h2ds;            // h1493: staged host activations, by pass
        // h1464 A9: verdicts computed once at insert (the arena is append-only
        // between resets and a reset clears the table; mail_pos/publish_witness
        // are fixed under pass_cache_on). Unchecked entries (host tests that
        // build one by hand) keep the live per-hit checks.
        bool                  arena_checked = false;
        bool                  arena_live    = false;
        bool                  words_checked = false;
        bool                  words_pure    = false;
    };

    // h1464 A9: the liveness verdict a launcher stores on an entry at insert.
    static bool entry_live_in_arena(const entry & e, uint64_t sram_va, size_t arena_used) {
        return live_in_arena(e, sram_va, arena_used);
    }

    // The replay question, in the order that makes the key a candidate and the
    // record the verdict: arena window -> repack generation -> words -> every
    // chunk still inside the live arena. Returns the entry to replay, or null.
    const entry * find(uint64_t                      key,
                       const std::vector<uint64_t> & words,
                       uint64_t                      gen,
                       uint64_t                      base,
                       uint64_t                      gen_repack,
                       uint64_t                      sram_va,
                       size_t                        arena_used) const {
        const auto it = map_.find(key);
        if (it == map_.end()) {
            return nullptr;
        }
        for (const entry & e : it->second) {
            // The chunk VAs are arena offsets. A reset moves every one of them
            // and is also what bumps `gen`; the window check rejects a block
            // that a later append could have overwritten (it cannot in an
            // append-only arena, but the check costs nothing).
            if (e.gen != gen || e.base != base) {
                continue;
            }
            if (e.gen_repack != gen_repack) {
                continue;  // a plane was created/freed since this pass was built
            }
            if (e.words != words) {
                continue;  // the key is a candidate; the record is the verdict
            }
            if (e.arena_checked ? !e.arena_live : !live_in_arena(e, sram_va, arena_used)) {
                continue;
            }
            return &e;
        }
        return nullptr;
    }

    // The store question: the caps first (an oversized word list is simply not
    // cached, and the running total is what the key/per-key caps cannot bound),
    // then the caller's repack re-check, then the eviction, then the push.
    //
    // Returns -1 when the entry was stored, otherwise the refusal that blocked
    // it, so the caller keeps both census counters in one place. `repack_moved`
    // is the caller's: a held flush between arming and this flush can create a
    // plane, and the store must not outlive a repack-table move. `multi_on` is
    // the caller's MULTI knob (read once by the launcher), passed in so the
    // table stays free of any environment read.
    int insert(uint64_t key, entry e, bool repack_moved, bool multi_on) {
        // an empty graph or one with too many passes is not cached; the word
        // record (ONE per graph, not per pass) carries the existing word caps.
        if (e.passes.empty() || e.passes.size() > max_passes || e.words.size() > max_words ||
            words_total_ + e.words.size() > max_total_words) {
            return pass_cache_refused_caps;
        }
        // h1191: MULTI=0 refuses multi-pass entries outright (the bisect knob);
        // single-pass entries still cache. Counted with the caps refusal so the
        // existing census keeps one bucket for "not stored".
        if (!multi_on && e.passes.size() > 1) {
            return pass_cache_refused_caps;
        }
        if (repack_moved) {
            return pass_cache_refused_repack;
        }
        if (map_.size() >= max_keys) {
            map_.clear();
            words_total_ = 0;
        }
        std::vector<entry> & bucket = map_[key];
        if (bucket.size() >= max_per_key) {
            words_total_ -= bucket.front().words.size();
            bucket.erase(bucket.begin());
        }
        words_total_ += e.words.size();
        bucket.push_back(std::move(e));
        return -1;
    }

    void clear() {
        map_.clear();
        words_total_ = 0;
    }

    size_t keys() const { return map_.size(); }

    size_t words_held() const { return words_total_; }

  private:
    // a bound on the stored per-graph word list (an oversized graph is simply
    // not cached) and on the entry count (a mis-keyed client cannot grow it)
    static constexpr size_t max_words       = 1u << 16;  // 64 Ki words = 512 KiB
    static constexpr size_t max_per_key     = 4;         // one entry per arena gen
    static constexpr size_t max_keys        = 2048;
    // L10 multi-pass: the most passes ONE graph may store. A graph flushes only
    // at a pass cap or a drain, so N is small (census ~1.45); this bounds the
    // per-entry chunk footprint a single graph can pin.
    static constexpr size_t max_passes      = 16;
    // and on the records the whole table keeps (a running sum, so the key and
    // per-key caps alone cannot add up to an unbounded footprint)
    static constexpr size_t max_total_words = 8u << 20;  // 64 MiB

    static bool live_in_arena(const entry & e, uint64_t sram_va, size_t arena_used) {
        for (const auto & p : e.passes) {
            for (const auto & c : p.chunks) {
                if (c.cb_size == 0 || c.cb_va < sram_va || c.cb_va - sram_va + c.cb_size > arena_used) {
                    return false;
                }
            }
        }
        return true;
    }

    std::unordered_map<uint64_t, std::vector<entry>> map_;
    size_t                                           words_total_ = 0;  // records the table holds
};

// h1493: the L10 replay's staged-host-activation interleave, in one place so a
// host test can pin the ordering the launcher's pass_cache_replay uses. The
// copies are stored in build order (pass ordinals never decrease), so one
// forward cursor interleaves them with the pass submissions exactly as the
// fill cursor does: prepared_replay_h2ds re-issues every copy recorded for
// `pass_ordinal` (and advances the cursor past them); prepared_replay_h2ds_after
// runs any copy recorded at or past the last pass (defensive, mirroring the
// fill tail). `copy` returns whether the copy landed; the first failure stops
// the replay with false, leaving the cursor on the failed record.
template <typename Copy>
inline bool prepared_replay_h2ds(const prepared_pass_table::entry & e, size_t & cursor, uint32_t pass_ordinal,
                                 Copy && copy) {
    while (cursor < e.h2ds.size() && e.h2ds[cursor].pass_ordinal == pass_ordinal) {
        if (!copy(e.h2ds[cursor])) {
            return false;
        }
        cursor++;
    }
    return true;
}

// h1493 stage fix: the replay loop has just submitted the previous pass (its
// batch_flush leaves that pass pending on the device), and that pass -- or an
// earlier one -- can be the producer of the host activation a staged copy
// reads (a Gaudi-claimed MUL writing a host-mapped buffer). If `pass_ordinal`
// has at least one copy, retire every pending pass FIRST through `drain()`
// (the launcher's batch_wait_all) and only then re-issue the copies. The
// drain runs at most once per ordinal, before the first copy; a false return
// stops the replay without firing the copy (a stale host read would corrupt
// the graph). Host test: GaudiPassTable.StagedH2DCopiesReplayBeforeTheirPass.
template <typename Drain, typename Copy>
inline bool prepared_replay_h2ds_retiring(const prepared_pass_table::entry & e, size_t & cursor, uint32_t pass_ordinal,
                                          Drain && drain, Copy && copy) {
    if (cursor < e.h2ds.size() && e.h2ds[cursor].pass_ordinal == pass_ordinal) {
        if (!drain()) {
            return false;
        }
    }
    return prepared_replay_h2ds(e, cursor, pass_ordinal, copy);
}

template <typename Copy>
inline bool prepared_replay_h2ds_after(const prepared_pass_table::entry & e, size_t & cursor, Copy && copy) {
    while (cursor < e.h2ds.size()) {
        if (!copy(e.h2ds[cursor])) {
            return false;
        }
        cursor++;
    }
    return true;
}

// h1391: append one queued MME record to the pending list. The launcher's
// queue_mme_in_pass() calls this with the images mme_prepare_* stashed, the
// requirement bitmask derived from its process-constant diagnostics and the
// producer launch's captured partition count as cast_sod (default 1 for the
// K=1 casts). `raw.present == 0` is refused (nothing is appended); a record
// whose images are missing is still appended here and refused later by name at
// store, exactly as h1357 did, so nothing is silently dropped. Pure and
// device-free.
inline bool prepared_mme_queue(std::vector<prepared_pass_table::mme_record> & pending,
                               const gaudi_raw_dispatch & raw, uint32_t after_chunks,
                               const std::vector<uint8_t> & cb0, const std::vector<uint8_t> & cb1,
                               uint32_t mme_req, uint32_t cast_sod = 1, uint64_t resident_token = 0,
                               uint64_t resident_digest = 0) {
    if (raw.present == 0) {
        return false;
    }
    prepared_pass_table::mme_record rec;
    rec.present      = true;
    rec.raw          = raw;
    rec.after_chunks = after_chunks;
    rec.cb0          = cb0;
    rec.cb1          = cb1;
    rec.fenced       = raw.cb_bytes == prepared_mme_fenced_bytes;
    rec.mme_req      = mme_req;
    rec.cast_sod     = cast_sod;
    rec.resident_token  = resident_token;
    rec.resident_digest = resident_digest;
    pending.push_back(std::move(rec));
    return true;
}

// h1391: WHY a pass's MME records cannot be stored or replayed, by name.
// Returns nullptr when every record is valid (or the pass carries none). The
// rule is stricter than h1357's single record on purpose: a vector entry that
// is not a complete, consistent record is refused rather than skipped -- a
// dropped strip MME is a silent wrong answer. Checks, in order:
//   present, raw.present, cb_dev_va, cb_bytes in {768, 776}, fenced agrees
//   with cb_bytes, anchor inside the chunk list, both image sizes equal
//   cb_bytes, recipe base does not underflow cb_dev_va, cast_sod in 1..0x7FFF
//   (the monitor arm target is a 15-bit field), requirement bits are known,
//   anchors are non-decreasing across the list (the order the builder emits
//   the dispatches in), and the cumulative-chain flag is all-or-none with
//   exactly two records and a cast_sod sum inside the 15-bit arm field.
inline const char * prepared_mme_refusal(const prepared_pass_table::pass & p) {
    uint32_t prev_anchor = 0;
    for (size_t i = 0; i < p.mmes.size(); i++) {
        const prepared_pass_table::mme_record & m = p.mmes[i];
        if (!m.present) {
            return "mme record is marked not present";
        }
        if (m.raw.present == 0) {
            return "mme record has no raw dispatch";
        }
        if (m.raw.cb_dev_va == 0) {
            return "mme record has no CB device VA";
        }
        if (m.raw.cb_bytes != prepared_mme_cb_bytes && m.raw.cb_bytes != prepared_mme_fenced_bytes) {
            return "mme record CB size is neither 768 nor 776";
        }
        if (m.fenced != (m.raw.cb_bytes == prepared_mme_fenced_bytes)) {
            return "mme record fenced flag disagrees with the CB size";
        }
        if (m.after_chunks > p.chunks.size()) {
            return "mme record anchor is past the chunk list";
        }
        if (m.resident_token != 0) {
            // h1455: a resident record may omit its host image copy, but it
            // must carry a digest and can never be a deferred (batched MoE)
            // record: the deferred one-copy publish path owns those images.
            if (m.cb_deferred) {
                return "mme resident record is deferred";
            }
            if (m.resident_digest == 0) {
                return "mme resident record has no digest";
            }
            if (!m.cb0.empty() || !m.cb1.empty()) {
                if (m.cb0.size() != m.raw.cb_bytes || m.cb1.size() != m.raw.cb_bytes) {
                    return "mme record CB image size does not match cb_bytes";
                }
            }
        } else if (m.cb0.size() != m.raw.cb_bytes || m.cb1.size() != m.raw.cb_bytes) {
            return "mme record CB image size does not match cb_bytes";
        }
        if (m.raw.cb_dev_va < m.raw.recipe_base_offset) {
            return "mme record recipe base offset underflows the CB VA";
        }
        if (m.cast_sod == 0u) {
            return "mme record cast_sod is zero";
        }
        if (m.cast_sod > 0x7FFFu) {
            return "mme record cast_sod exceeds the 15-bit monitor target";
        }
        if ((m.mme_req & ~GAUDI_MME_REQ_KNOWN_MASK) != 0) {
            return "mme record has unknown requirement bits";
        }
        // h1410: a grouped multi-program pass (one program per record) is a
        // runtime-only form: the program grouping is not replayed, so a pass
        // that carries it is refused by prepared_mme_store_refusal below.
        if ((m.prog_last != 0 || m.prog_first != 0)) {
            if (m.prog_last <= m.prog_first || m.prog_last > p.chunks.size()) {
                return "mme record has an invalid program chunk range";
            }
            if (m.after_chunks < m.prog_first || m.after_chunks >= m.prog_last) {
                return "mme record anchor is outside its program chunk range";
            }
        }
        // h1403 (W8): the fan-out record carries its TPC fence destinations;
        // they are a bounded distinct set (0..23), only with the fan-out bit,
        // never with the cumulative chain, and the record is the pass's only
        // MME record (the fan-out monitor ids are a fixed range).
        if ((m.mme_req & GAUDI_MME_REQ_TPC_FANOUT) != 0u) {
            if (m.fence_tpc.empty()) {
                return "mme fan-out record carries no TPC destinations";
            }
            if (m.fence_tpc.size() > gaudi_mme_fanout_max_tpc) {
                return "mme fan-out record has too many TPC destinations";
            }
            for (size_t d = 0; d < m.fence_tpc.size(); d++) {
                if (m.fence_tpc[d] >= gaudi_mme_fanout_max_tpc) {
                    return "mme fan-out record names a TPC outside 0..23";
                }
                for (size_t e = 0; e < d; e++) {
                    if (m.fence_tpc[e] == m.fence_tpc[d]) {
                        return "mme fan-out record repeats a TPC destination";
                    }
                }
            }
            if ((m.mme_req & GAUDI_MME_REQ_TPC_FANOUT) != 0u) {
                // h1410: a grouped pass carries one fan-out record per program
                // (distinct SOBs and per-record monitor id banks); the legacy
                // single-program form keeps the only-record rule.
                if (p.mmes.size() != 1 && !(p.mmes.size() > 1 && m.prog_last > m.prog_first)) {
                    return "mme fan-out record must be the pass's only MME record";
                }
            }
            if ((m.mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0u) {
                return "mme fan-out and cumulative chains are mutually exclusive";
            }
        } else if (!m.fence_tpc.empty()) {
            return "mme record carries fan-out destinations without the fan-out bit";
        }
        if (i > 0 && m.after_chunks < prev_anchor) {
            return "mme records are not in non-decreasing anchor order";
        }
        prev_anchor = m.after_chunks;
    }
    // h1394: the cumulative-SOB chain is a pass-level property: every record
    // carries the bit or none does, it exists only for K=2, and the last
    // record's cumulative cast monitor target (the sum of every record's
    // cast_sod, each partition adding +1 into the one shared cast SOB) must
    // fit the 15-bit monitor target field.
    bool any_cum = false;
    bool all_cum = !p.mmes.empty();
    uint32_t cast_sum = 0;
    for (const prepared_pass_table::mme_record & m : p.mmes) {
        if ((m.mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0u) {
            any_cum = true;
        } else {
            all_cum = false;
        }
        cast_sum += m.cast_sod;
    }
    if (any_cum && !all_cum) {
        return "mme records mix cumulative and disjoint chains";
    }
    if (any_cum) {
        if (p.mmes.size() != 2) {
            return "mme cumulative chain needs exactly 2 records";
        }
        if (cast_sum > 0x7FFFu) {
            return "mme cumulative cast_sod sum exceeds the 15-bit monitor target";
        }
    }
    // h1417 (FP8 #1): the shared-cast chain replaces the h1412 cast chain in
    // the hoisted F8 MoE pass: every record of a grouped multi-program pass
    // watches cast SOB 0x401 at the one shared cast's cast_sod, so the flag is
    // all-or-none, needs at least two records, and every record's cast_sod
    // must agree (one producer launch). It is mutually exclusive with both the
    // cast chain and the cumulative chain.
    bool     any_shared  = false;
    bool     all_shared  = !p.mmes.empty();
    uint32_t shared_sod  = 0;
    for (const prepared_pass_table::mme_record & m : p.mmes) {
        const bool shared = (m.mme_req & GAUDI_MME_REQ_CAST_SHARED) != 0u;
        if (shared) {
            any_shared = true;
            if ((m.mme_req & GAUDI_MME_REQ_CAST_CHAIN) != 0u) {
                return "mme record mixes shared-cast and cast-chain";
            }
            if ((m.mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0u) {
                return "mme shared-cast and cumulative chains are mutually exclusive";
            }
            if (shared_sod == 0u) {
                shared_sod = m.cast_sod;
            } else if (m.cast_sod != shared_sod) {
                return "mme shared-cast records disagree on cast_sod";
            }
        } else {
            all_shared = false;
        }
    }
    if (any_shared) {
        if (!all_shared) {
            return "mme records mix shared-cast and per-record casts";
        }
        if (p.mmes.size() < 2) {
            return "mme shared-cast needs at least 2 records";
        }
        for (const prepared_pass_table::mme_record & m : p.mmes) {
            if (m.prog_last <= m.prog_first) {
                return "mme shared-cast record has no program chunk range";
            }
        }
    }
    // h1410: a grouped multi-program pass must tile the chunk list.
    if (!p.mmes.empty() && p.mmes[0].prog_last != 0) {
        if (p.mmes[0].prog_first != 0) {
            return "grouped mme pass does not start at chunk 0";
        }
        for (size_t i = 1; i < p.mmes.size(); i++) {
            if (p.mmes[i].prog_first != p.mmes[i - 1].prog_last) {
                return "grouped mme pass program chunk ranges are not contiguous";
            }
        }
        if (p.mmes.back().prog_last != p.chunks.size()) {
            return "grouped mme pass programs do not cover the chunk list";
        }
    }
    return nullptr;
}

inline bool prepared_mme_valid(const prepared_pass_table::pass & p) {
    return prepared_mme_refusal(p) == nullptr;
}

// h1455: why a pass's resident MME records cannot be replayed, by name.
// Beyond the structural rules (prepared_mme_refusal) every record carrying a
// resident token must still name a live immutable page: `validate` receives
// (token, raw.cb_dev_va, raw.recipe_base_offset, resident_digest) and returns
// whether the entry exists, base + recipe_base_offset == raw.cb_dev_va (and its
// own offset agrees), and the digest matches. Token 0 records are untouched.
// Pure and device-free: the launcher supplies the table's validator and the
// host tests supply a fake.
// h1464 A9: the token half of prepared_mme_resident_refusal, without the
// structural re-check. On an L10 hit the entry was validated at store, so only
// the resident tokens (which can be evicted/stale) need re-validation.
template <typename Validate>
inline const char * prepared_mme_resident_tokens_refusal(const prepared_pass_table::pass & p,
                                                         Validate && validate) {
    for (const prepared_pass_table::mme_record & m : p.mmes) {
        if (m.resident_token == 0) {
            continue;
        }
        if (!validate(m.resident_token, m.raw.cb_dev_va, m.raw.recipe_base_offset, m.resident_digest)) {
            return "mme resident token is stale or invalid";
        }
    }
    return nullptr;
}

template <typename Validate>
inline const char * prepared_mme_resident_refusal(const prepared_pass_table::pass & p, Validate && validate) {
    if (const char * why = prepared_mme_refusal(p)) {
        return why;
    }
    return prepared_mme_resident_tokens_refusal(p, validate);
}

// h1391: the L10 store rule for an MME-bearing pass. Beyond each record's own
// validity, a replay reproduces the dispatch only at launch-queue depth 1 and
// under the vendor_init launch form (h1357: the cast/widen one-shot signals are
// then baked into the stored TPC chunk bytes). Returns the refusal's name, or
// nullptr when the pass is storable.
inline const char * prepared_mme_store_refusal(const prepared_pass_table::pass & p, bool queue_depth_one,
                                               bool vendor_init_form) {
    if (const char * why = prepared_mme_refusal(p)) {
        return why;
    }
    if (p.mmes.empty()) {
        return nullptr;
    }
    if (!queue_depth_one) {
        return "mme pass cannot be replayed at launch-queue depth > 1";
    }
    if (!vendor_init_form) {
        return "mme pass cannot be replayed outside the vendor_init launch form";
    }
    // h1410: the grouped multi-program MME pass is runtime-only.
    //
    // For a single record this check does NOT look at prog_first/prog_last, so
    // a single non-grouped cb_deferred record (prog_first == prog_last) is
    // ADMITTED for L10 storage today (prepared_mme_refusal refuses cb_deferred
    // only when it also carries a resident token). It is correct in effect
    // because the replay's mme_replay_apply republishes the stored cb0/cb1
    // images to the persisted scratch VA and the flush's deferred publish
    // (gaudi-launch-hlthunk.cpp scal_pass_submit_chunks) rewrites the same pair
    // at the same VA before the submit; the pass builder treats K=1 as
    // non-grouped and ignores the range. That admission breaks if a future
    // change makes a single-record slice honour prog_first/prog_last, removes
    // either of the two redundant publishes, or stops persisting the images at
    // the scratch VA. The test
    // GaudiPassTable.SingleNonGroupedDeferredRecordAdmittedForStoreToday pins
    // this reasoning.
    if (p.mmes.size() > 1) {
        for (const prepared_pass_table::mme_record & m : p.mmes) {
            if (m.prog_last > m.prog_first) {
                return "grouped multi-program MME pass cannot be replayed";
            }
        }
    }
    return nullptr;
}

// h1357/h1391: the apply half of a replay's merged MME records, factored out of
// the launcher so a host test can drive it with a fake sink. `copy(va, image)`
// publishes one image at `va` and returns whether it landed. A pass without an
// MME leaves the pending list and both one-shot flags untouched; a pass WITH
// records clears the cast/fence flags (the claim's signals are baked into the
// stored TPC chunk bytes under vendor_init, so a replay must not re-arm them),
// installs the full record list (cast_sod included, so the replay's monitor
// arm words match the build's), and re-publishes every record's two images to
// its `raw.cb_dev_va` and one stride later. Any invalid record or copy failure
// clears the pending list so an abandoned dispatch set is never folded into a
// later pass; `err` names the refusal.
//
// h1455: a record carrying a resident_token skips both copies when `validate`
// accepts it (token, cb_dev_va, recipe_base_offset, digest); a stale/invalid
// token refuses the whole pass without copying anything (all tokens are
// validated before the first copy, so a pass is all-or-nothing). Token 0 keeps
// the legacy two-copy path byte for byte. Without a validator a nonzero token
// is refused (an unvalidated resident record is never replayed on trust).
struct mme_no_token_validator {};
template <typename Copy, typename Validate = mme_no_token_validator>
inline bool mme_replay_apply(const prepared_pass_table::pass & p,
                             std::vector<prepared_pass_table::mme_record> & pending,
                             bool & cast_armed, bool & fence_armed, Copy && copy,
                             std::string * err = nullptr, Validate && validate = Validate{}) {
    if (p.mmes.empty()) {
        return true;
    }
    const char * why = nullptr;
    if constexpr (std::is_same_v<std::decay_t<Validate>, mme_no_token_validator>) {
        (void) validate;
        why = prepared_mme_refusal(p);
        if (why == nullptr) {
            for (const prepared_pass_table::mme_record & m : p.mmes) {
                if (m.resident_token != 0) {
                    why = "mme resident record needs a token validator";
                    break;
                }
            }
        }
    } else {
        why = prepared_mme_resident_refusal(p, validate);
    }
    if (why != nullptr) {
        pending.clear();
        if (err != nullptr) {
            *err = why;
        }
        return false;
    }
    cast_armed  = false;
    fence_armed = false;
    pending     = p.mmes;
    for (const prepared_pass_table::mme_record & m : p.mmes) {
        if (m.resident_token != 0) {
            continue;  // validated above: its page already holds the exact images
        }
        if (!copy(m.raw.cb_dev_va, m.cb0) || !copy(m.raw.cb_dev_va + prepared_mme_engine_stride, m.cb1)) {
            pending.clear();
            if (err != nullptr) {
                *err = "mme replay image publish failed";
            }
            return false;
        }
    }
    return true;
}

}  // namespace ggml::gaudi
