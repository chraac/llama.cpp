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

// gaudi-pass-queue.h — the pending-pass bookkeeping for the launcher's
// deferred ("pipelined") pass wait, lifted into a device-free class so the
// depth-bound, the range test and the sequence-completion rule can be exercised
// on the host.
//
// Today the launcher keeps exactly ONE pass submitted-but-not-retired. The
// scal pass's launch queue (GGML_GAUDI_SCAL_PASS_QUEUE=2) allows two: pass N is
// submitted and only THEN is pass N-1 retired, so the scheduler picks N up
// while N-1 still runs. Every piece of per-pass completion state that used to
// be a single launcher member (the CS list, the published words, the host-page
// target, the mailbox target, the pass number, the closer flag and the operand
// ranges) becomes one entry here; the launcher retires the oldest entry when
// the depth is exceeded.
//
// Standard containers only (std::deque of entries, std::vector inside), no
// device access, no environment read. The launcher and the host tests share it.

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace ggml::gaudi {

// S20's operand range: a byte span a submitted pass still reads or writes. A
// host-mediated copy into/out of one of these must drain the pass first.
struct byte_range {
    uint64_t lo, hi;
};

// h1294: one completion word published by one op partition of a pass. Hoisted
// here so the pending-pass queue (and the launcher's prepared-pass table) can
// carry the word list without a second definition.
struct batch_word {
    uint64_t va;      // the mailbox word this op partition publishes
    uint32_t qid;     // the queue whose producer writes it
    uint32_t op;      // pass-local op index
    uint32_t part;    // which partition of the op
    uint32_t so_addr; // h861: the partition's own SO slot (0 unless PUBLISH_WITNESS)
};

// One submitted-but-not-retired pass. Every field is the per-pass form of a
// launcher member that used to be single-valued:
//   cs             -> batch_inflight_        (submitted compute CS sequentials)
//   words          -> batch_inflight_words_  (the published words the wait consumes)
//   host_want      -> batch_inflight_host_want_ (the host page's target sequence)
//   mail_expected  -> batch_inflight_expected_  (the mailbox words' target value)
//   pass_no/seq    -> batch_inflight_pass_ + the sequence the wait reports
//   mirror         -> batch_inflight_mirror_  (this pass carries a h1297 closer)
//   ranges         -> inflight_ranges_        (S20 operand ranges)
struct pending_pass {
    uint64_t                pass_no       = 0;
    int32_t                 seq           = 0;  // sequence published for this pass
    int32_t                 host_want     = 0;  // host-page completion target
    int32_t                 mail_expected = 0;  // mailbox-word completion target
    bool                    mirror        = false;
    bool                    scal          = false;
    uint64_t                mail_base     = 0;  // the flat mailbox base (witness reads)
    std::vector<uint64_t>   cs;                 // compute CS sequentials (legacy route)
    std::vector<batch_word> words;              // published words this pass consumes
    std::vector<byte_range> ranges;             // S20 operand ranges
};

// ---- the single sequence word, advanced by the DEVICE (launch queue depth 2)
//
// Depth 1 stores the host's per-pass sequence into the one args-page word before
// every pass. Depth 2 removes the per-pass reason for a slot: the pass's closing
// chunk loads that same word, adds one and stores it back, and a per-launch
// barrier bracket keeps pass N+1 from starting before pass N (and its advance)
// completes. The host keeps its own counter in lockstep and writes the word only
// when the device is idle. These three rules are the launcher's, lifted here so
// the host tests can pin them without a device.
//
// Why no per-parity slot: a shared word is safe because the two in-flight passes
// never execute concurrently (the bracket serialises them) and the host never
// writes it while a pass is in flight, so every chunk of a pass reads the same
// value -- exactly the depth-1 contract. The mailbox words are likewise flat, so
// a graph's chunk list is identical for every pass and L10 keeps ONE entry per
// graph (pass_cache_table_key is the identity).
inline bool seq_word_device_advanced(uint32_t queue_depth) {
    return queue_depth > 1;
}

// The sequence a pass reads, publishes and reports: one more than the last
// committed pass. Pass 1 reads 1 (the host writes `first` at initialisation).
inline int32_t seq_word_next(int32_t committed) {
    return (int32_t) ((uint32_t) committed + 1u);
}

// Must the host write the sequence word before submitting a pass?
//   depth 1: yes, every pass (the shipped per-pass host store);
//   depth 2: only when no pass is in flight. While one is in flight its closing
//            chunk advances the word to this pass's value; a host store here
//            would race the in-flight pass's reads and the device's add.
inline bool seq_word_host_store(uint32_t queue_depth, size_t pending_passes) {
    return queue_depth <= 1 || pending_passes == 0;
}

// L10 (prepared-pass cache) under the launch queue: the table key is the graph
// key, with NO slot salt. With the single flat mailbox and the device-advanced
// sequence word, a graph's chunk list (word addresses, sequence-word address,
// CB bytes) is identical for every pass, so a graph has exactly ONE entry -- the
// same as depth 1. Kept as a named function so the host test pins the identity.
inline uint64_t pass_cache_table_key(uint64_t graph_key) {
    return graph_key;
}

// The bounded FIFO of pending passes. `push` appends; the caller retires the
// oldest until `size() <= depth()`. Depth 1 is the shipped behaviour: push one,
// retire it before the next submission. Depth 2 is the scal launch queue.
class pending_pass_queue {
  public:
    explicit pending_pass_queue(size_t depth = 1) : depth_(depth == 0 ? 1 : depth) {}

    size_t depth() const { return depth_; }
    size_t size() const { return entries_.size(); }
    bool   empty() const { return entries_.empty(); }

    // Append one submitted pass (moved into the queue). Returns true when the
    // queue is now OVER its depth, i.e. the caller must retire the oldest.
    bool push(pending_pass && p) {
        entries_.push_back(std::move(p));
        return entries_.size() > depth_;
    }

    const pending_pass & oldest() const { return entries_.front(); }
    const pending_pass & newest() const { return entries_.back(); }

    // Remove and return the oldest entry. Undefined on an empty queue.
    pending_pass pop_oldest() {
        pending_pass p = std::move(entries_.front());
        entries_.pop_front();
        return p;
    }

    void clear() { entries_.clear(); }

    // Does any pending pass still read or write a byte of [addr, addr+bytes)?
    // Same half-open overlap rule the launcher's single-pull S20 check used:
    // r.lo < hi && addr < r.hi. bytes == 0 touches nothing.
    bool touches(uint64_t addr, uint64_t bytes) const {
        if (entries_.empty() || bytes == 0) {
            return false;
        }
        const uint64_t hi = addr + bytes;
        for (const pending_pass & p : entries_) {
            for (const byte_range & r : p.ranges) {
                if (r.lo < hi && addr < r.hi) {
                    return true;
                }
            }
        }
        return false;
    }

    // R5: has a sequence word showing `observed` reached (or passed) `target`?
    //
    // The sequence is a 32-bit counter advanced by exactly one per pass
    // (launcher: batch_seq_ ++, gaudi-launch-hlthunk.cpp). It wraps, so equality
    // is wrong twice over: a host wait for the OLDER pending pass must accept a
    // word the newer pass already wrote, and a wrapped counter would make
    // `observed == target` miss. The rule is the modular one: target is reached
    // when the signed difference `observed - target` (mod 2^32) is >= 0, i.e.
    // observed is target or up to 2^31-1 passes ahead. Because the counter
    // advances one at a time, that window can never be ambiguous.
    static bool completed(int32_t observed, int32_t target) {
        // Unsigned subtraction avoids signed-overflow UB while preserving the
        // two's-complement wrap the device and the host both use.
        return (int32_t) ((uint32_t) observed - (uint32_t) target) >= 0;
    }

  private:
    size_t                   depth_ = 1;
    std::deque<pending_pass> entries_;
};

}  // namespace ggml::gaudi
