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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

// gaudi-closer-plan.h — h1372 candidate C1: the pass closer's chunk plan, as
// one header so the device-free host test exercises the same predicates the
// launcher uses.
//
// The split closer (GGML_GAUDI_BATCH_CLOSER_FUSED=0) appends TWO chunks on the
// closer queue: a wait_idx chunk spinning on every queue's last published word,
// then a signal chunk writing the pass sequence into the host completion page.
// C1 fuses them into ONE chunk (kernels/closer_fused_gaudi2.c) that emits the
// same host-page store only after the same wait completes; it is the DEFAULT
// (unset/empty = ON, the literal "0" = OFF).
//
// Everything here is constructor-read / per-pass-pure: no environment reads and
// no device calls. The knob itself (GGML_GAUDI_BATCH_CLOSER_FUSED, default ON)
// is read once in ensure_batch() with the other batch knobs; this header only
// decides eligibility from the resolved flags and builds the wait index list.

#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "gaudi-qids.h"

namespace ggml::gaudi {

// What the closer appends to a pass's chunk list.
enum class closer_kind : uint8_t {
    none = 0,   // no closer (MAILBOX_HOST off, no words, or closer resources absent)
    split = 1,  // shipped: wait_idx chunk + witness chunks + signal chunk
    fused = 2,  // candidate C1: one closer_fused chunk (wait then host-page store)
};

// The resolved launcher state the fused closer's eligibility depends on. Every
// field is a knob-resolved member; the diagnostics are mutually exclusive with
// the fused mode so their chunk lists stay byte-identical when armed.
struct closer_conflict_flags {
    bool mailbox_host         = true;  // MAILBOX_HOST engaged (needs BATCH_WAIT=words + arena)
    bool order_nospin         = false;
    bool closer_nop           = false;
    bool wait_flush           = false;
    bool wait_rstpref         = false;
    bool publish_const        = false;
    bool closer_device        = false;
    bool witness              = false;
    bool witness_pre          = false;
    bool tail_witness         = false;
    bool closer_witness       = false;
    bool signal_dual          = false;
    bool signal_retry         = false;
    bool signal_sentinel      = false;
    bool signal_selfwitness   = false;
    bool signal_fence         = false;
    bool depth2               = false;  // launch queue depth > 1
};

// Returns nullptr when the fused closer may engage, or a short reason naming
// the first blocker. Order is fixed so the engagement log is deterministic.
inline const char * closer_fused_refusal(const closer_conflict_flags & f) {
    if (!f.mailbox_host) {
        return "GGML_GAUDI_MAILBOX_HOST off";
    }
    if (f.depth2) {
        return "launch queue depth 2";
    }
    if (f.order_nospin) {
        return "GGML_GAUDI_ORDER_NOSPIN";
    }
    if (f.closer_nop) {
        return "GGML_GAUDI_BATCH_CLOSER_NOP";
    }
    if (f.wait_flush) {
        return "GGML_GAUDI_BATCH_WAIT_FLUSH";
    }
    if (f.wait_rstpref) {
        return "GGML_GAUDI_BATCH_WAIT_RSTPREF";
    }
    if (f.publish_const) {
        return "GGML_GAUDI_BATCH_PUBLISH_CONST";
    }
    if (f.closer_device) {
        return "GGML_GAUDI_BATCH_CLOSER_DEVICE";
    }
    if (f.witness) {
        return "GGML_GAUDI_BATCH_WITNESS";
    }
    if (f.witness_pre) {
        return "GGML_GAUDI_BATCH_WITNESS_PRE";
    }
    if (f.tail_witness) {
        return "GGML_GAUDI_BATCH_TAIL_WITNESS";
    }
    if (f.closer_witness) {
        return "GGML_GAUDI_BATCH_CLOSER_WITNESS";
    }
    if (f.signal_dual) {
        return "GGML_GAUDI_BATCH_SIGNAL_DUAL";
    }
    if (f.signal_retry) {
        return "GGML_GAUDI_BATCH_SIGNAL_RETRY";
    }
    if (f.signal_sentinel) {
        return "GGML_GAUDI_BATCH_SIGNAL_SENTINEL";
    }
    if (f.signal_selfwitness) {
        return "GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS";
    }
    if (f.signal_fence) {
        return "GGML_GAUDI_BATCH_SIGNAL_FENCE";
    }
    return nullptr;
}

inline bool closer_fused_allowed(const closer_conflict_flags & f) {
    return closer_fused_refusal(f) == nullptr;
}

// Select the closer plan for a pass. `wait_ready` is the closer wait kernel
// present (wait_idx for split, closer_fused for fused). A pass with no words or
// no mapped host page gets no closer, exactly as the shipped guard.
inline closer_kind closer_plan_select(bool mailbox_host,
                                      bool has_words,
                                      bool mirror_ready,
                                      bool wait_ready,
                                      bool fused_on) {
    if (!mailbox_host || !has_words) {
        return closer_kind::none;
    }
    if (!mirror_ready || !wait_ready) {
        return closer_kind::none;
    }
    return fused_on ? closer_kind::fused : closer_kind::split;
}

// Chunks the closer appends: split = wait + signal (+ the optional witness
// chunks placed around them), fused = one chunk (diagnostics are refused under
// fused, so no witness terms apply).
inline uint32_t closer_chunk_count(closer_kind k, bool witness = false, bool closer_witness = false) {
    if (k == closer_kind::none) {
        return 0;
    }
    if (k == closer_kind::fused) {
        return 1;
    }
    return 2u + (witness ? 1u : 0u) + (closer_witness ? 1u : 0u);
}

// Wait index list for the closer: each queue's LAST published word (the
// per-queue tail word, or the carry-published word recorded by pub_take), or
// the full pass word list when that bookkeeping is empty. Templated over the
// launcher's containers so the hot path passes them without a converted copy;
// the last-word entries are (qid, word VA) pairs and the build words expose
// `.va`. Both lists empty -> empty index list (the fused kernel waits on
// nothing and still writes the host page; the split path skips its wait chunk).
//
// h1382 (C-C): `drop_qid` removes the closer queue's own last word from the
// last-word list when its tail is folded into the fused closer's prologue
// (the tailfold kernel publishes the word itself before the spin).
// UINT32_MAX (the default, and every qid in practice) drops nothing, so
// callers that do not use C-C get the pre-h1382 list byte for byte. The full-list fallback is
// keyed on `last_word` being empty BEFORE the drop: a pass whose only queue
// is the closer's legitimately yields an empty wait list (the closer is FIFO
// behind that queue's last op), and must not widen to the full word list.
template <class LastMap, class WordVec>
inline void closer_wait_indices_into(std::vector<uint32_t> & widx, uint64_t mail_va, const LastMap & last_word,
                                     const WordVec & build_words, uint32_t drop_qid = UINT32_MAX) {
    widx.clear();
    widx.reserve(last_word.empty() ? build_words.size() : last_word.size());
    if (last_word.empty()) {
        for (const auto & w : build_words) {
            widx.push_back((uint32_t) ((w.va - mail_va) / sizeof(int32_t)));
        }
    } else {
        for (const auto & kv : last_word) {
            if (kv.first == drop_qid) {
                continue;  // h1382 (C-C): published by the closer's prologue
            }
            widx.push_back((uint32_t) ((kv.second - mail_va) / sizeof(int32_t)));
        }
    }
}
template <class LastMap, class WordVec>
inline std::vector<uint32_t> closer_wait_indices(uint64_t mail_va, const LastMap & last_word,
                                                 const WordVec & build_words,
                                                 uint32_t drop_qid = UINT32_MAX) {
    std::vector<uint32_t> widx;
    closer_wait_indices_into(widx, mail_va, last_word, build_words, drop_qid);
    return widx;
}

// ---------------------------------------------------------------------------
// h1381 (C-A), h1382 (C-C): the two batch-closer knobs' pure predicates. C-A
// (early idle-queue placement) is default ON since h1386 ("0" opts out); C-C
// (tailfold) stays strict opt-in. Everything below is constructor-read /
// per-pass-pure: no environment reads and no device calls; the launcher
// resolves the flags once in ensure_batch() and the hot path consults only the
// resolved members.
// ---------------------------------------------------------------------------

// h1381/h1382: C-A (early idle-queue placement) and C-C (tailfold into the
// tailfold closer's prologue, its own ELF) are mutually exclusive in v1; when
// both are requested C-A wins and C-C is dropped (the launcher logs the
// dropped knob once). C-A is default ON since h1386, so C-C needs C-A="0".
struct closer_knob_selection {
    bool early            = false;
    bool tailfold         = false;
    bool tailfold_dropped = false;
};

inline closer_knob_selection closer_knobs_resolve(bool early_req, bool tailfold_req) {
    closer_knob_selection s;
    s.early            = early_req;
    s.tailfold         = tailfold_req && !early_req;
    s.tailfold_dropped = early_req && tailfold_req;
    return s;
}

// h1381 (C-A): where the fused closer's chunk is queued. Default ON since
// h1386 ("0" opts out). The shipped placement is the last op's first queue
// (`fallback_qid`), where the closer arrives FIFO
// behind that queue's last op and its tail signal. With C-A the closer is
// placed on a stream-0 TPC launch queue no chunk of this pass already uses, so
// its program is resident and spinning while the ops run. The closer kernel is
// safe there: it waits only on the completion words in `idx` (DRAM loads with
// cache_invalidate) and on nothing about program order on its own queue, and
// its host-page store sits after the whole spin. Eligible only for the depth-1
// fused closer; when every candidate queue is used (e.g. a 24-part pass) or
// any blocker holds, the pick falls back to `fallback_qid`.
enum class closer_early_fallback : uint8_t {
    none = 0,          // early placement engaged
    knob_off = 1,      // C-A not selected
    not_fused = 2,     // split closer (or no closer)
    depth_not_1 = 3,   // launch queue depth > 1
    no_candidates = 4, // no TPC launch queue known
    all_used = 5,      // every candidate queue already carries a chunk this pass
};

inline const char * closer_early_fallback_name(closer_early_fallback r) {
    switch (r) {
        case closer_early_fallback::none:
            return "engaged";
        case closer_early_fallback::knob_off:
            return "knob off";
        case closer_early_fallback::not_fused:
            return "split closer";
        case closer_early_fallback::depth_not_1:
            return "launch queue depth != 1";
        case closer_early_fallback::no_candidates:
            return "no TPC queues";
        case closer_early_fallback::all_used:
            return "every TPC queue used";
    }
    return "unknown";
}

struct closer_early_pick {
    bool                  early    = false;
    closer_early_fallback fallback = closer_early_fallback::knob_off;
    uint32_t              qid      = 0;
};

// h1464 A4: bitmask form of the early-placement pick. `used_tpc_mask` has bit
// t set when a chunk of this pass is on TPC index t's stream-0 launch queue
// (the 24 TPC engines); candidate_qids are the same stream-0 launch queues in
// tpc_ids_ order, so membership is identical to the used_qids vector scan and
// the pick order is unchanged. A chunk qid that is not a stream-0 TPC queue
// has no bit and can never equal a candidate.
inline closer_early_pick closer_early_select_mask(bool knob_on, closer_kind plan, uint32_t depth,
                                                  uint32_t used_tpc_mask,
                                                  const std::vector<uint32_t> & candidate_qids,
                                                  uint32_t fallback_qid) {
    closer_early_pick p;
    p.qid = fallback_qid;
    if (!knob_on) {
        p.fallback = closer_early_fallback::knob_off;
        return p;
    }
    if (plan != closer_kind::fused) {
        p.fallback = closer_early_fallback::not_fused;
        return p;
    }
    if (depth != 1) {
        p.fallback = closer_early_fallback::depth_not_1;
        return p;
    }
    if (candidate_qids.empty()) {
        p.fallback = closer_early_fallback::no_candidates;
        return p;
    }
    for (uint32_t q : candidate_qids) {
        const uint32_t t = gaudi2_tpc_index_for_qid(q);
        if (t != GAUDI2_TPC_INDEX_INVALID && (used_tpc_mask & (1u << t)) != 0u) {
            continue;
        }
        p.early    = true;
        p.fallback = closer_early_fallback::none;
        p.qid      = q;
        return p;
    }
    p.fallback = closer_early_fallback::all_used;
    return p;
}

// `used_qids`: the qids of the chunks already in this pass (ops, folded waits,
// tail signals), in any order. `candidate_qids`: the stream-0 TPC launch
// queues in tpc_ids_ order. `fallback_qid`: today's placement.
inline closer_early_pick closer_early_select(bool knob_on, closer_kind plan, uint32_t depth,
                                             const std::vector<uint32_t> & used_qids,
                                             const std::vector<uint32_t> & candidate_qids,
                                             uint32_t fallback_qid) {
    uint32_t used_tpc_mask = 0;
    for (uint32_t q : used_qids) {
        const uint32_t t = gaudi2_tpc_index_for_qid(q);
        if (t != GAUDI2_TPC_INDEX_INVALID) {
            used_tpc_mask |= 1u << t;
        }
    }
    return closer_early_select_mask(knob_on, plan, depth, used_tpc_mask, candidate_qids, fallback_qid);
}

// h1382 (C-C): fold the closer queue's own tail signal into the tailfold
// closer's prologue (kernels/closer_fused_tailfold_gaudi2.c). The prologue
// publishes the queue's pending completion word after cache_flush/
// cache_invalidate (the same on-behalf store wait_idx_gaudi2.c uses), which is
// the guarantee the skipped tail chunk bought: the closer chunk is FIFO behind
// that queue's last op, so the store lands only after the op retired, and it
// happens BEFORE the spin. Sound only for the depth-1 fused closer on a built
// (non-replay) pass whose closer queue still owns a pending completion word.
struct closer_tailfold_pick {
    bool     fold   = false;
    uint64_t pub_va = 0;  // the closer queue's pending word to publish on behalf
};

inline closer_tailfold_pick closer_tailfold_select(
    bool knob_on, closer_kind plan, uint32_t depth, bool replay, uint32_t closer_qid,
    const std::unordered_map<uint32_t, uint64_t> & pending) {
    closer_tailfold_pick p;
    if (!knob_on || replay || plan != closer_kind::fused || depth != 1) {
        return p;
    }
    const auto it = pending.find(closer_qid);
    if (it == pending.end() || it->second == 0) {
        return p;
    }
    p.fold   = true;
    p.pub_va = it->second;
    return p;
}

}  // namespace ggml::gaudi
