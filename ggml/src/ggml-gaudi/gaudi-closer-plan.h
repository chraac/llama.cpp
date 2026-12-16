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
#include <vector>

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
template <class LastMap, class WordVec>
inline std::vector<uint32_t> closer_wait_indices(uint64_t mail_va, const LastMap & last_word,
                                                 const WordVec & build_words) {
    std::vector<uint32_t> widx;
    widx.reserve(last_word.empty() ? build_words.size() : last_word.size());
    if (last_word.empty()) {
        for (const auto & w : build_words) {
            widx.push_back((uint32_t) ((w.va - mail_va) / sizeof(int32_t)));
        }
    } else {
        for (const auto & kv : last_word) {
            widx.push_back((uint32_t) ((kv.second - mail_va) / sizeof(int32_t)));
        }
    }
    return widx;
}

}  // namespace ggml::gaudi
