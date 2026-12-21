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
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// gaudi-quant-cache.h — the D6 quantized-activation cache state machine.
//
// D6 caches the quantizer's planes for one activation so a decoder layer's
// q/k/v (and gate/up) GEMVs quantize it once. The shipped form resets at every
// graph_compute; GGML_GAUDI_D6_ACROSS_SPLITS keeps records across the Gaudi
// splits of one token. A record is sound only while all of these hold:
//
//   * the activation tensor's value is unchanged: its object, root, buffer,
//     data/device range, type, extents, strides, view offset and the epoch
//     still match the snapshot taken at store time;
//   * the buffer has not been written since the store (set_tensor,
//     memset_tensor, clear, a producer op dispatch or a free all invalidate
//     by range/root, so views and base tensors alias);
//   * no other scratch handout has reused the cached plane's byte range since
//     the quantize (the launcher tracks per-range handout generations, so a
//     non-D6 scratch user cannot silently overwrite a cached plane);
//   * no record is anchored on a buffer/range that was freed (free clears
//     every record and bumps the epoch).
//
// h1421: the same state also carries a 16-bit cast plane (x16) for the dense
// BF16 decode GEMV. The inner key carries a plane kind so a 16-bit record never
// aliases a quantized one; the outer key is still the activation tensor.
//
// Everything here is state owned by one gaudi_dispatch_state (or the owning
// launcher for the scratch handout tracker). No environment is read and no
// file-scope mutable state exists. The header is host-only so
// tests/test-gaudi-quant-cache.cpp can exercise the state machine directly.

#pragma once

#include "gaudi-launch.h"
#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ggml::gaudi {

// Half-open byte range [begin, end). `begin == 0` or `end <= begin` is empty.
struct quant_byte_range {
    uint64_t begin = 0;
    uint64_t end   = 0;

    bool valid() const { return begin != 0 && end > begin; }
    bool overlaps(const quant_byte_range & o) const {
        return valid() && o.valid() && begin < o.end && o.begin < end;
    }
    bool overlaps(uint64_t o_begin, uint64_t o_end) const {
        return valid() && o_end > o_begin && begin < o_end && o_begin < end;
    }
};

// One cached plane: the VA range the quantizer wrote and, for launcher scratch
// planes, the launcher's handout generation at store time.
struct quant_plane {
    quant_byte_range range;
    uint64_t         generation       = 0;
    bool             scratch_tracked  = false;

    bool empty() const { return !range.valid(); }
    uint64_t va() const { return range.begin; }
};

// Everything that makes the cached value's identity. Taken at store time and
// re-derived on every lookup; any difference is a miss and erases the record.
struct quant_cache_snapshot {
    const struct ggml_tensor *         root       = nullptr;
    const struct ggml_backend_buffer * buffer     = nullptr;
    quant_byte_range                   raw;        // x->data .. + ggml_nbytes(x)
    quant_byte_range                   dev;        // device VA range (may be empty)
    ggml_type                          type       = GGML_TYPE_F32;
    int64_t                            ne[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    size_t                             nb[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
    size_t                             view_offs  = 0;
    uint32_t                           k          = 0;
    uint32_t                           n_tok      = 0;
    bool                               affine     = false;
    uint64_t                           epoch      = 0;
};

// h1421: which plane family an inner record belongs to. A 16-bit cast record
// never shares an ikey with a quantized one, even on the same activation.
enum class quant_plane_kind : uint8_t { quant = 0, cast16 = 1 };

struct quant_cache_entry {
    quant_plane          x_q;
    quant_plane          x_d;
    quant_plane          x_s;      // block sums (affine types only)
    quant_plane          x_q_blk;  // packed blk128 activation plane (0 = none)
    quant_plane          x16;      // h1421: 16-bit cast activation plane
    quant_cache_snapshot snap;
};

// h1353: the fused route's own activation record (trace only).
struct fuse_seen_t {
    const struct ggml_tensor * x      = nullptr;
    uint32_t                   k      = 0;
    uint32_t                   n_tok  = 0;
    bool                       affine = false;
};

struct quant_cache_probe {
    bool     same_tensor = false;
    bool     have_record = false;
    uint32_t k           = 0;
    uint32_t n_tok       = 0;
    bool     affine      = false;
};

// A write event reported by a Gaudi buffer hook or a producer op dispatch.
struct quant_write_event {
    const struct ggml_tensor *  tensor = nullptr;
    struct ggml_backend_buffer * buffer = nullptr;
    quant_byte_range            raw;  // written range in pointer space
    quant_byte_range            dev;  // written device range (empty if host)
};

inline const ggml_tensor * quant_root_tensor(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

inline quant_cache_snapshot quant_make_snapshot(const ggml_tensor * x, uint64_t dev_addr, uint64_t dev_bytes,
                                                uint32_t k, uint32_t n_tok, bool affine, uint64_t epoch) {
    quant_cache_snapshot s;
    if (x == nullptr) {
        return s;
    }
    s.root   = quant_root_tensor(x);
    s.buffer = s.root != nullptr ? s.root->buffer : nullptr;
    const uint64_t raw    = (uint64_t) (uintptr_t) x->data;
    const size_t   nbytes = ggml_nbytes(x);
    if (raw != 0 && nbytes != 0) {
        s.raw = quant_byte_range{ raw, raw + (uint64_t) nbytes };
    }
    if (dev_addr != 0 && dev_bytes != 0) {
        s.dev = quant_byte_range{ dev_addr, dev_addr + dev_bytes };
    }
    s.type = x->type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        s.ne[i] = x->ne[i];
        s.nb[i] = x->nb[i];
    }
    s.view_offs = x->view_offs;
    s.k         = k;
    s.n_tok     = n_tok;
    s.affine    = affine;
    s.epoch     = epoch;
    return s;
}

inline bool quant_snapshot_matches(const quant_cache_snapshot & a, const quant_cache_snapshot & b) {
    if (a.root != b.root || a.buffer != b.buffer) {
        return false;
    }
    if (a.raw.begin != b.raw.begin || a.raw.end != b.raw.end) {
        return false;
    }
    if (a.dev.begin != b.dev.begin || a.dev.end != b.dev.end) {
        return false;
    }
    if (a.type != b.type || a.view_offs != b.view_offs) {
        return false;
    }
    if (a.k != b.k || a.n_tok != b.n_tok || a.affine != b.affine || a.epoch != b.epoch) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (a.ne[i] != b.ne[i] || a.nb[i] != b.nb[i]) {
            return false;
        }
    }
    return true;
}

// Build a plane record for a launcher scratch buffer. `l` may be null in a
// bare host test; the plane is then untracked.
inline quant_plane quant_make_plane(uint64_t va, size_t bytes, const launcher * l) {
    quant_plane p;
    if (va != 0 && bytes != 0) {
        const uint64_t end = va + (uint64_t) bytes;
        if (end > va) {
            p.range           = quant_byte_range{ va, end };
            p.scratch_tracked = l != nullptr;
            if (l != nullptr) {
                p.generation = l->scratch_range_generation(va, bytes);
            }
        }
    }
    return p;
}

// Build a plane record for an arena sub-allocation (x_q_blk). Arena bumps are
// never reused, so no scratch-handout generation applies; the range is still
// tracked for alias checks and write/free invalidation.
inline quant_plane quant_make_arena_plane(uint64_t va, size_t bytes) {
    quant_plane p;
    if (va != 0 && bytes != 0) {
        const uint64_t end = va + (uint64_t) bytes;
        if (end > va) {
            p.range = quant_byte_range{ va, end };
        }
    }
    return p;
}

// True when any of the five cached planes overlaps (as a byte range, not just
// an equal start VA) any plane of the other entry.
inline bool quant_planes_alias(const quant_cache_entry & a, const quant_cache_entry & b) {
    const quant_byte_range * av[5] = { &a.x_q.range, &a.x_d.range, &a.x_s.range, &a.x_q_blk.range,
                                       &a.x16.range };
    const quant_byte_range * bv[5] = { &b.x_q.range, &b.x_d.range, &b.x_s.range, &b.x_q_blk.range,
                                       &b.x16.range };
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 5; ++j) {
            if (av[i]->overlaps(*bv[j])) {
                return true;
            }
        }
    }
    return false;
}

// std::hash has no std::tuple specialization: mix (k, n_tok, affine, kind).
struct quant_cache_ikey_hash {
    size_t operator()(const std::tuple<uint32_t, uint32_t, bool, quant_plane_kind> & k) const noexcept {
        uint64_t h = ((uint64_t) std::get<0>(k) << 32) | (uint64_t) std::get<1>(k);
        h ^= (uint64_t) std::get<2>(k) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (uint64_t) std::get<3>(k) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return (size_t) h;
    }
};

class quant_cache_state {
  public:
    using ikey      = std::tuple<uint32_t, uint32_t, bool, quant_plane_kind>;  // (k, n_tok, affine, kind)
    using inner_map = std::unordered_map<ikey, quant_cache_entry, quant_cache_ikey_hash>;
    using outer_map = std::unordered_map<const struct ggml_tensor *, inner_map>;

    uint64_t epoch() const {
        std::lock_guard<std::mutex> lock(mu_);
        return epoch_;
    }

    size_t entry_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        size_t n = 0;
        for (const auto & outer : cache_) {
            n += outer.second.size();
        }
        return n;
    }

    // Drop every record and bump the epoch (token boundary, pass-cache replay
    // hit, context teardown).
    void clear_and_bump() {
        std::lock_guard<std::mutex> lock(mu_);
        cache_.clear();
        fuse_seen_ = fuse_seen_t{};
        ++epoch_;
    }

    // graph_compute entry. Knob off: the shipped per-graph reset. Knob on:
    // keep same-epoch records across splits and only prune stale epochs. The
    // fused-route trace record is per-graph in both modes.
    void graph_entry(bool across_splits) {
        std::lock_guard<std::mutex> lock(mu_);
        fuse_seen_ = fuse_seen_t{};
        if (!across_splits) {
            cache_.clear();
            ++epoch_;
            return;
        }
        prune_stale_epoch_locked();
    }

    bool lookup(const ggml_tensor * x, uint32_t k, uint32_t n_tok, bool affine, uint64_t dev_addr,
                uint64_t dev_bytes, const launcher * l, quant_cache_entry * out,
                quant_plane_kind kind = quant_plane_kind::quant) {
        std::lock_guard<std::mutex> lock(mu_);
        auto ox = cache_.find(x);
        if (ox == cache_.end()) {
            return false;
        }
        const ikey key{ k, n_tok, affine, kind };
        auto       oe = ox->second.find(key);
        if (oe == ox->second.end()) {
            return false;
        }
        quant_cache_entry & e  = oe->second;
        const bool          planes_ok =
            kind == quant_plane_kind::cast16
                ? e.x16.range.valid()
                : e.x_q.range.valid() && e.x_d.range.valid() && (!e.snap.affine || e.x_s.range.valid());
        bool ok = planes_ok && e.snap.epoch == epoch_;
        if (ok) {
            const quant_cache_snapshot cur =
                quant_make_snapshot(x, dev_addr, dev_bytes, k, n_tok, affine, epoch_);
            ok = quant_snapshot_matches(e.snap, cur);
        }
        if (ok) {
            const quant_plane * planes[5] = { &e.x_q, &e.x_d, &e.x_s, &e.x_q_blk, &e.x16 };
            for (int i = 0; i < 5 && ok; ++i) {
                const quant_plane & p = *planes[i];
                if (p.empty() || !p.scratch_tracked || l == nullptr) {
                    continue;
                }
                const size_t bytes = (size_t) (p.range.end - p.range.begin);
                if (l->scratch_range_generation(p.range.begin, bytes) != p.generation) {
                    ok = false;
                }
            }
        }
        if (!ok) {
            ox->second.erase(oe);
            if (ox->second.empty()) {
                cache_.erase(ox);
            }
            if (fuse_seen_.x == x) {
                fuse_seen_ = fuse_seen_t{};
            }
            return false;
        }
        if (out != nullptr) {
            *out = e;
        }
        return true;
    }

    void store(const ggml_tensor * x, uint32_t k, uint32_t n_tok, bool affine, const quant_cache_entry & fresh,
               uint64_t dev_addr, uint64_t dev_bytes, bool across_splits,
               quant_plane_kind kind = quant_plane_kind::quant) {
        std::lock_guard<std::mutex> lock(mu_);
        quant_cache_entry e = fresh;
        e.snap              = quant_make_snapshot(x, dev_addr, dev_bytes, k, n_tok, affine, epoch_);
        const ikey key{ k, n_tok, affine, kind };

        if (!across_splits) {
            // Shipped single-entry form: a new activation replaces the record.
            cache_.clear();
            cache_[x][key] = e;
            return;
        }

        prune_stale_epoch_locked();

        // A natural quantizer (x_q_blk empty) must not drop a packed plane the
        // same activation already carries: a producer rewrite erases the
        // record, a natural quantizer does not touch the plane.
        auto ox = cache_.find(x);
        if (ox != cache_.end()) {
            auto oe = ox->second.find(key);
            if (oe != ox->second.end() && e.x_q_blk.empty() && !oe->second.x_q_blk.empty()) {
                e.x_q_blk = oe->second.x_q_blk;
            }
        }

        // Evict any other record whose plane byte range overlaps this one's
        // (all five planes, including the packed blk128 plane and the x16 cast
        // plane).
        for (auto ox2 = cache_.begin(); ox2 != cache_.end();) {
            auto & inner = ox2->second;
            for (auto oe = inner.begin(); oe != inner.end();) {
                const bool self = ox2->first == x && oe->first == key;
                if (!self && quant_planes_alias(oe->second, e)) {
                    oe = inner.erase(oe);
                } else {
                    ++oe;
                }
            }
            if (inner.empty()) {
                ox2 = cache_.erase(ox2);
            } else {
                ++ox2;
            }
        }
        cache_[x][key] = e;
    }

    quant_cache_probe probe(const ggml_tensor * x) const {
        std::lock_guard<std::mutex> lock(mu_);
        quant_cache_probe          p;
        auto                       ox = cache_.find(x);
        if (ox == cache_.end() || ox->second.empty()) {
            return p;
        }
        // h1421: only quantized records carry a quantizer key for the miss
        // classifier; a cast16 record on the same activation is not one.
        auto it = ox->second.begin();
        for (; it != ox->second.end(); ++it) {
            if (std::get<3>(it->first) == quant_plane_kind::quant) {
                break;
            }
        }
        if (it == ox->second.end()) {
            return p;
        }
        const auto & oe = *it;
        p.same_tensor   = true;
        p.have_record   = oe.second.x_q.range.valid();
        p.k             = std::get<0>(oe.first);
        p.n_tok         = std::get<1>(oe.first);
        p.affine        = std::get<2>(oe.first);
        return p;
    }

    // Producer op dispatch / buffer set_tensor / memset_tensor: erase every
    // record based on the written tensor's root or whose activation/plane byte
    // ranges intersect the written range(s).
    void invalidate_write(const quant_write_event & ev) {
        std::lock_guard<std::mutex> lock(mu_);
        const ggml_tensor *         root = ev.tensor != nullptr ? quant_root_tensor(ev.tensor) : nullptr;
        bool                        any  = false;
        for (auto ox = cache_.begin(); ox != cache_.end();) {
            auto & inner = ox->second;
            for (auto oe = inner.begin(); oe != inner.end();) {
                const quant_cache_entry & e   = oe->second;
                bool                      hit = false;
                if (root != nullptr && e.snap.root == root) {
                    hit = true;
                }
                if (!hit && (ev.raw.overlaps(e.snap.raw) || ev.raw.overlaps(e.snap.dev) ||
                             ev.dev.overlaps(e.snap.raw) || ev.dev.overlaps(e.snap.dev))) {
                    hit = true;
                }
                if (!hit) {
                    const quant_byte_range * planes[5] = { &e.x_q.range, &e.x_d.range, &e.x_s.range,
                                                           &e.x_q_blk.range, &e.x16.range };
                    for (int i = 0; i < 5; ++i) {
                        if (ev.raw.overlaps(*planes[i]) || ev.dev.overlaps(*planes[i])) {
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) {
                    oe  = inner.erase(oe);
                    any = true;
                } else {
                    ++oe;
                }
            }
            if (inner.empty()) {
                ox = cache_.erase(ox);
            } else {
                ++ox;
            }
        }
        if (any || (ev.tensor != nullptr && fuse_seen_.x == ev.tensor) ||
            (root != nullptr && fuse_seen_.x == root)) {
            fuse_seen_ = fuse_seen_t{};
        }
    }

    // A whole-buffer clear or free. `free_epoch` is true for free_buffer: it
    // clears every record and bumps the epoch (the freed range may be handed
    // to a new allocation). clear is a write of the whole buffer range.
    void invalidate_buffer(const struct ggml_backend_buffer * buffer, const quant_byte_range & raw,
                           const quant_byte_range & dev, bool free_epoch) {
        std::lock_guard<std::mutex> lock(mu_);
        if (free_epoch) {
            cache_.clear();
            fuse_seen_ = fuse_seen_t{};
            ++epoch_;
            return;
        }
        bool any = false;
        for (auto ox = cache_.begin(); ox != cache_.end();) {
            auto & inner = ox->second;
            for (auto oe = inner.begin(); oe != inner.end();) {
                const quant_cache_entry & e   = oe->second;
                bool                      hit = buffer != nullptr && e.snap.buffer == buffer;
                if (!hit && (raw.overlaps(e.snap.raw) || raw.overlaps(e.snap.dev) || dev.overlaps(e.snap.raw) ||
                             dev.overlaps(e.snap.dev))) {
                    hit = true;
                }
                if (!hit) {
                    const quant_byte_range * planes[5] = { &e.x_q.range, &e.x_d.range, &e.x_s.range,
                                                           &e.x_q_blk.range, &e.x16.range };
                    for (int i = 0; i < 5; ++i) {
                        if (raw.overlaps(*planes[i]) || dev.overlaps(*planes[i])) {
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) {
                    oe  = inner.erase(oe);
                    any = true;
                } else {
                    ++oe;
                }
            }
            if (inner.empty()) {
                ox = cache_.erase(ox);
            } else {
                ++ox;
            }
        }
        if (any) {
            fuse_seen_ = fuse_seen_t{};
        }
    }

    // Does [begin, end) overlap any plane of the live record for this
    // (activation, quantizer variant)? Used to keep a split-K partials scratch
    // request from aliasing the activation planes it is about to read.
    bool range_overlaps_planes(const ggml_tensor * x, uint32_t k, uint32_t n_tok, bool affine, uint64_t begin,
                               uint64_t end, quant_plane_kind kind = quant_plane_kind::quant) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto                        ox = cache_.find(x);
        if (ox == cache_.end()) {
            return false;
        }
        const auto oe = ox->second.find(ikey{ k, n_tok, affine, kind });
        if (oe == ox->second.end()) {
            return false;
        }
        const quant_cache_entry & e        = oe->second;
        const quant_byte_range *  planes[5] = { &e.x_q.range, &e.x_d.range, &e.x_s.range, &e.x_q_blk.range,
                                                &e.x16.range };
        for (int i = 0; i < 5; ++i) {
            if (planes[i]->overlaps(begin, end)) {
                return true;
            }
        }
        return false;
    }

    bool fuse_would_hit(const ggml_tensor * x, uint32_t k, uint32_t n_tok, bool affine) const {
        std::lock_guard<std::mutex> lock(mu_);
        return fuse_seen_.x == x && fuse_seen_.k == k && fuse_seen_.n_tok == n_tok && fuse_seen_.affine == affine;
    }

    void fuse_note(const ggml_tensor * x, uint32_t k, uint32_t n_tok, bool affine) {
        std::lock_guard<std::mutex> lock(mu_);
        fuse_seen_.x      = x;
        fuse_seen_.k      = k;
        fuse_seen_.n_tok  = n_tok;
        fuse_seen_.affine = affine;
    }

    void fuse_reset() {
        std::lock_guard<std::mutex> lock(mu_);
        fuse_seen_ = fuse_seen_t{};
    }

  private:
    void prune_stale_epoch_locked() {
        for (auto ox = cache_.begin(); ox != cache_.end();) {
            auto & inner = ox->second;
            for (auto oe = inner.begin(); oe != inner.end();) {
                if (oe->second.snap.epoch != epoch_) {
                    oe = inner.erase(oe);
                } else {
                    ++oe;
                }
            }
            if (inner.empty()) {
                ox = cache_.erase(ox);
            } else {
                ++ox;
            }
        }
    }

    mutable std::mutex mu_;
    outer_map          cache_;
    uint64_t           epoch_ = 0;
    fuse_seen_t        fuse_seen_;
};

}  // namespace ggml::gaudi
