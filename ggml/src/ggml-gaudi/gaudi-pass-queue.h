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
    uint64_t                mail_base     = 0;  // this pass's mailbox slot base (R4)
    std::vector<uint64_t>   cs;                 // compute CS sequentials (legacy route)
    std::vector<batch_word> words;              // published words this pass consumes
    std::vector<byte_range> ranges;             // S20 operand ranges
};

// h1331 fix: the mailbox/sequence-word slot a pass owns while it may be in
// flight. Depth 1 keeps the shipped flat mailbox (the launcher still honours
// batch_ring_pos_ when the word ring is explicitly on). Depth 2 has at most TWO
// passes in flight (the launch queue's depth), so the pass parity separates
// them: pass N and N+1 never share a slot, and pass N+2 reuses N's slot only
// after N has been retired.
//
// This must stay the parity, not the larger word-ring rotation: the op CBs
// embed their publish words (the h29 carry, which is slot_base + part*4), so a
// 16-slot rotation changed the CB BYTES, hence the CBs' arena addresses, on
// every pass; the list cache keys a pass's lists on the chunks' CB VAs, so it
// saw up to 16 list materials per op instead of 1 (h1327 measured 10,280 list
// misses under the queue against 1,360 with it off).
inline uint32_t batch_mail_slot(uint32_t queue_depth, uint64_t pass_no) {
    return queue_depth > 1 ? (uint32_t) (pass_no & 1u) : 0u;
}

// L10 under the launch queue: fold the pass's mailbox slot into the prepared-pass
// table key. A stored chunk list bakes its pass's mailbox word addresses (and the
// sequence-word address), so it is only valid for the slot layout it was built
// in. The graph key the backend folds from the node list does not name a slot, so
// the launcher salts it with the slot of the graph's FIRST pass (batch_mail_slot
// at graph entry); pass i then runs in slot (first + i) & 1 under either layout.
// A graph therefore has at most two table entries, one per start parity, and a
// replay only ever selects the entry built at the parity it will run in.
//
// Slot 0 is the identity, so depth 1 (and an even start under depth 2) keeps the
// unsalted key bit for bit. Slot 1 XORs a fixed odd constant: for a fixed slot
// XOR is a bijection, so two slots never collide for the same graph key. Standard
// library only; the host tests exercise it without a device.
inline uint64_t pass_cache_slot_key(uint64_t graph_key, uint32_t slot) {
    return graph_key ^ ((uint64_t) slot * 0x9E3779B97F4A7C15ull);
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
