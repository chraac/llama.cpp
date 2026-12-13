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
// h1357: a stored pass may now carry the claim's merged MME dispatch. The pass
// record holds the carrier fields, the TPC-chunk anchor and the two QMAN CB
// images the build published; `mme_replay_apply` below is the apply half that
// restores them for a replay. A record with `present == false` is every
// pre-change pass, byte for byte.

#pragma once

#include "gaudi-hlthunk-session.h"  // hlthunk_session::cb_at (the stored chunk)
#include "gaudi-launch.h"           // gaudi_raw_dispatch, pass_cache_refusal
#include "gaudi-pass-queue.h"       // byte_range, batch_word

#include <cstddef>
#include <cstdint>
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
    // h1357: the pass's merged MME dispatch, when it carried one. A replay
    // skips the node loop, so the claim never runs; the queued dispatch and its
    // command-buffer images must be stored with the pass. `raw.cb_dev_va` names
    // engine 0's CB (engine 1 is one stride later); the images are the exact
    // bytes the build published, never a descriptor rebuilt from raw.
    struct mme_record {
        bool                 present = false;
        gaudi_raw_dispatch   raw{};
        uint32_t             after_chunks = 0;  // TPC chunks queued before the dispatch (the anchor)
        std::vector<uint8_t> cb0;               // engine 0's image (768 or 776 B)
        std::vector<uint8_t> cb1;               // engine 1's image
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
        // h1357: the claim's merged MME dispatch, when present (see mme_record).
        mme_record                          mme;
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

    struct entry {
        uint64_t              gen        = 0;  // arena_resets_ at build
        uint64_t              base       = 0;  // arena_sram_va_ at build
        uint64_t              gen_repack = 0;  // repack planes at build
        std::vector<uint64_t> words;           // exact node-list record (whole graph)
        std::vector<pass>     passes;          // the graph, in submission order
        std::vector<fill>     fills;           // the graph's host fills, by pass
    };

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
            if (!live_in_arena(e, sram_va, arena_used)) {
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

// h1357: a stored MME record is replayable only when its anchor is inside the
// pass's chunk list and each image is one of the two legal QMAN CB sizes (the
// plain 768-B form or the 776-B fenced form), matching the carrier's own
// cb_bytes. A record that fails any check is refused at store and at replay.
inline bool prepared_mme_valid(const prepared_pass_table::pass & p) {
    const prepared_pass_table::mme_record & m = p.mme;
    if (!m.present) {
        return true;
    }
    if (m.raw.present == 0 || m.raw.cb_dev_va == 0) {
        return false;
    }
    if (m.after_chunks > p.chunks.size()) {
        return false;
    }
    if (m.raw.cb_bytes != prepared_mme_cb_bytes && m.raw.cb_bytes != prepared_mme_fenced_bytes) {
        return false;
    }
    if (m.cb0.size() != m.raw.cb_bytes || m.cb1.size() != m.raw.cb_bytes) {
        return false;
    }
    return true;
}

// h1357: the apply half of a replay's merged MME, factored out of the launcher
// so a host test can drive it with a fake sink. `copy(va, image)` publishes one
// image at `va` and returns whether it landed. A pass without an MME leaves the
// pending slot and both one-shot flags untouched; a pass WITH one clears the
// cast/fence flags (the claim's signals are baked into the stored TPC chunk
// bytes under vendor_init, so a replay must not re-arm them), installs the
// stored dispatch, and re-publishes the two images to `raw.cb_dev_va` and one
// stride later. Any failure clears the pending slot so an abandoned dispatch is
// never folded into a later pass.
template <typename Copy>
inline bool mme_replay_apply(const prepared_pass_table::pass & p,
                             bool & pending, gaudi_raw_dispatch & raw, uint32_t & after_chunks,
                             std::vector<uint8_t> & cb0, std::vector<uint8_t> & cb1,
                             bool & cast_armed, bool & fence_armed, Copy && copy) {
    if (!p.mme.present) {
        return true;
    }
    if (!prepared_mme_valid(p)) {
        return false;
    }
    cast_armed  = false;
    fence_armed = false;
    raw          = p.mme.raw;
    after_chunks = p.mme.after_chunks;
    cb0          = p.mme.cb0;
    cb1          = p.mme.cb1;
    pending      = true;
    if (!copy(raw.cb_dev_va, cb0) || !copy(raw.cb_dev_va + prepared_mme_engine_stride, cb1)) {
        pending = false;
        return false;
    }
    return true;
}

}  // namespace ggml::gaudi
