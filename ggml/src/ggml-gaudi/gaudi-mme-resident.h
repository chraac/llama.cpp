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

// gaudi-mme-resident.h — h1455: the dense MME claim's command-block residency
// core, device-free and header-only.
//
// Today every dense claim publishes its two 776-B QMAN command blocks into the
// one shared slot-3 page, so every claim overwrites the previous one and both
// the build path and an L10 replay must re-upload them (gaudi-mme-desc.h:602,
// gaudi-pass-table.h:552-560). This table gives each distinct claim its own
// immutable 4 KiB device page: the two images sit at
// base_va + recipe_base_offset and base_va + recipe_base_offset + 0x400, are
// uploaded once, and are never moved or repurposed while the launcher lives.
//
// The pass program bakes the command-block base into UPDATE_RECIPE_BASE_V2, so
// a stored pass can never be re-pointed at another page; a fixed cap with no
// eviction keeps every token ever handed out valid for the table's lifetime.
// The key must therefore name everything that can change either the two images
// or the pass program that names them (shape, dtype, sense, fence/cb size, the
// bound operand VAs, the SOB, the recipe offset and the static-carrier /
// program fields, plus a pinned base when a caller supplies one).
//
// The core reaches no device and reads no environment: allocation and the two
// image uploads go through the injectable mme_cb_resident_sink, and the images
// are produced by an mme_cb_resident_builder, so the host tests drive the real
// table with a fake sink and assert the exact upload count and bytes.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace ggml::gaudi::mme {

// One immutable page per resident entry; both layouts fit comfortably
// (0x820 + 0x400 + 0x308 = 0xF28, 0x100 + 0x400 + 0x308 = 0x808).
constexpr uint32_t mme_cb_resident_page_bytes    = 0x1000;
constexpr uint32_t mme_cb_resident_engine_stride = 0x400;
// 776 = the fenced 768-B QMAN command buffer + its 8-B packet_fence head.
constexpr uint32_t mme_cb_resident_max_cb_bytes  = 776;
// Fixed compile-time cap (2048 x 4 KiB = 8 MiB device): several hundred
// distinct 27B-class claims plus prefill shapes and reloads fit, with 4x
// headroom. Table full falls back to the shared slot-3 path; never evict.
constexpr size_t mme_cb_resident_default_cap = 2048;

constexpr bool mme_cb_resident_layout_fits(uint32_t recipe_base_offset, uint32_t cb_bytes) {
    return (uint64_t) recipe_base_offset + mme_cb_resident_engine_stride + cb_bytes <=
           mme_cb_resident_page_bytes;
}

// Everything that can change the two CB images or the pass program naming
// them. Exact equality only (no prefix/subset match): a hash hit is a
// candidate, the full compare is the verdict.
struct mme_cb_resident_key {
    // descriptor inputs
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t dtype          = 0;  // (uint32_t) desc_dtype
    bool     w_transposed   = true;
    bool     bind_sob       = true;
    bool     fenced         = true;
    uint32_t cb_bytes       = 0;  // 768 unfenced, 776 fenced
    // bound descriptor values (C_out1 is derived from c, dtype and n)
    uint64_t a_va           = 0;
    uint64_t b_va           = 0;
    uint64_t c_va           = 0;
    uint32_t sob32          = 0;
    // placement / program fields
    uint32_t recipe_base_offset = 0;
    uint32_t recipe_base_index  = 0;
    uint32_t static_chunks      = 0;
    uint32_t static_ecb_list_eng_offset_chunks = 0;
    uint32_t single_static_chunk = 0;
    uint32_t engine_group       = 0;
    uint32_t qid                = 0;
    uint32_t target_value       = 0;
    uint32_t cmpt_group_index   = 0;
    uint32_t cpu_index          = 0;
    // base pinned by a caller (0 = the launcher allocates a page). Eligible
    // dense callers pass 0; a pinned base is keyed so it is never reallocated.
    uint64_t pinned_base = 0;

    bool operator==(const mme_cb_resident_key & o) const noexcept {
        return std::tie(m, n, k, dtype, w_transposed, bind_sob, fenced, cb_bytes, a_va, b_va, c_va, sob32,
                        recipe_base_offset, recipe_base_index, static_chunks,
                        static_ecb_list_eng_offset_chunks, single_static_chunk, engine_group, qid,
                        target_value, cmpt_group_index, cpu_index, pinned_base) ==
               std::tie(o.m, o.n, o.k, o.dtype, o.w_transposed, o.bind_sob, o.fenced, o.cb_bytes, o.a_va,
                        o.b_va, o.c_va, o.sob32, o.recipe_base_offset, o.recipe_base_index, o.static_chunks,
                        o.static_ecb_list_eng_offset_chunks, o.single_static_chunk, o.engine_group, o.qid,
                        o.target_value, o.cmpt_group_index, o.cpu_index, o.pinned_base);
    }
    bool operator!=(const mme_cb_resident_key & o) const noexcept { return !(*this == o); }
};

inline uint64_t mme_cb_resident_hash_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

struct mme_cb_resident_key_hash {
    size_t operator()(const mme_cb_resident_key & k) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        h = mme_cb_resident_hash_mix(h, k.m);
        h = mme_cb_resident_hash_mix(h, k.n);
        h = mme_cb_resident_hash_mix(h, k.k);
        h = mme_cb_resident_hash_mix(h, k.dtype);
        h = mme_cb_resident_hash_mix(h, (k.w_transposed ? 1u : 0u) | (k.bind_sob ? 2u : 0u) |
                                           (k.fenced ? 4u : 0u));
        h = mme_cb_resident_hash_mix(h, k.cb_bytes);
        h = mme_cb_resident_hash_mix(h, k.a_va);
        h = mme_cb_resident_hash_mix(h, k.b_va);
        h = mme_cb_resident_hash_mix(h, k.c_va);
        h = mme_cb_resident_hash_mix(h, k.sob32);
        h = mme_cb_resident_hash_mix(h, k.recipe_base_offset);
        h = mme_cb_resident_hash_mix(h, k.recipe_base_index);
        h = mme_cb_resident_hash_mix(h, k.static_chunks);
        h = mme_cb_resident_hash_mix(h, k.static_ecb_list_eng_offset_chunks);
        h = mme_cb_resident_hash_mix(h, k.single_static_chunk);
        h = mme_cb_resident_hash_mix(h, k.engine_group);
        h = mme_cb_resident_hash_mix(h, k.qid);
        h = mme_cb_resident_hash_mix(h, k.target_value);
        h = mme_cb_resident_hash_mix(h, k.cmpt_group_index);
        h = mme_cb_resident_hash_mix(h, k.cpu_index);
        h = mme_cb_resident_hash_mix(h, k.pinned_base);
        return (size_t) h;
    }
};

// One combined digest over both images (sizes bound first, so a shorter image
// can never hash to the same stream as a longer one). 0 is reserved for "no
// digest", so the hash is forced nonzero.
inline uint64_t mme_cb_resident_digest(const uint8_t * cb0, uint32_t cb0_bytes, const uint8_t * cb1,
                                       uint32_t cb1_bytes) noexcept {
    uint64_t h = 1469598103934665603ull;
    auto     mix_byte = [&h](uint8_t b) {
        h ^= b;
        h *= 1099511628211ull;
    };
    auto mix_u32 = [&mix_byte](uint32_t v) {
        for (int i = 0; i < 4; i++) {
            mix_byte((uint8_t) (v >> (8 * i)));
        }
    };
    mix_u32(cb0_bytes);
    mix_u32(cb1_bytes);
    if (cb0 != nullptr) {
        for (uint32_t i = 0; i < cb0_bytes; i++) {
            mix_byte(cb0[i]);
        }
    }
    if (cb1 != nullptr) {
        for (uint32_t i = 0; i < cb1_bytes; i++) {
            mix_byte(cb1[i]);
        }
    }
    return h == 0 ? 1 : h;
}

struct mme_cb_resident_entry {
    mme_cb_resident_key                                key{};
    uint64_t                                           base_va = 0;  // 4 KiB-aligned page
    uint64_t                                           token   = 0;  // nonzero, monotonic
    uint64_t                                           digest  = 0;
    uint32_t                                           cb_bytes = 0;
    bool                                               fenced   = true;
    std::array<uint8_t, mme_cb_resident_max_cb_bytes> cb0{};
    std::array<uint8_t, mme_cb_resident_max_cb_bytes> cb1{};
};

// The injectable device sink. allocate_page() hands out the next 4 KiB-aligned
// page (0 = failure); upload() publishes one image and returns whether it
// landed; discard_page() is told that a page handed out must never be used
// (build or upload failed) so it is never handed out again.
class mme_cb_resident_sink {
  public:
    virtual ~mme_cb_resident_sink() = default;
    virtual uint64_t allocate_page() = 0;
    virtual bool     upload(uint64_t va, const uint8_t * data, size_t n) = 0;
    virtual void     discard_page(uint64_t va) { (void) va; }
};

// Builds the two images for a key at a page base (the CB bytes do not contain
// the base, but a trace line does, so the builder receives it). Called only on
// a table miss.
struct mme_cb_resident_builder {
    virtual ~mme_cb_resident_builder() = default;
    virtual bool build(const mme_cb_resident_key & key, uint64_t base_va, uint8_t * cb0, uint8_t * cb1,
                       std::string * error) = 0;
};

enum class mme_cb_resident_status : uint8_t {
    hit,              // existing entry returned; no build, allocate or upload
    inserted,         // built, uploaded twice, inserted; token is live
    table_full,       // cap reached (or the key is unusable): callers fall back
    allocate_failed,  // no page (or unaligned page) from the sink
    build_failed,     // the builder rejected the key
    upload_failed,    // copy_h2d failed; the page was discarded, never reused
};

struct mme_cb_resident_result {
    mme_cb_resident_status status = mme_cb_resident_status::table_full;
    uint64_t               base_va = 0;
    uint64_t               token   = 0;
    uint64_t               digest  = 0;
    std::string            error;  // builder diagnostic on build_failed

    bool ok() const { return token != 0; }
};

class mme_cb_resident_table {
  public:
    mme_cb_resident_table(mme_cb_resident_sink & sink, size_t cap = mme_cb_resident_default_cap)
        : sink_(sink), cap_(cap) {}
    mme_cb_resident_table(const mme_cb_resident_table &)            = delete;
    mme_cb_resident_table & operator=(const mme_cb_resident_table &) = delete;

    size_t size() const { return entries_.size(); }
    size_t capacity() const { return cap_; }

    // Exact key lookup; nullptr on a miss.
    const mme_cb_resident_entry * find(const mme_cb_resident_key & key) const {
        const auto it = entries_.find(key);
        return it == entries_.end() ? nullptr : &it->second;
    }

    const mme_cb_resident_entry * find_by_token(uint64_t token) const {
        const auto it = by_token_.find(token);
        return it == by_token_.end() ? nullptr : it->second;
    }

    // Lookup, or on a miss: allocate the next 4 KiB page, build the images,
    // upload both once (base + offset, then + 0x400), insert, return the base
    // and token. A page becomes resident only after BOTH uploads returned
    // true; any failure discards the page (never reused) and returns token 0.
    // Never evicts.
    mme_cb_resident_result acquire(const mme_cb_resident_key & key, mme_cb_resident_builder & builder) {
        mme_cb_resident_result r;
        if (const mme_cb_resident_entry * e = find(key)) {
            r.status  = mme_cb_resident_status::hit;
            r.base_va = e->base_va;
            r.token   = e->token;
            r.digest  = e->digest;
            return r;
        }
        if (key.cb_bytes == 0 || key.cb_bytes > mme_cb_resident_max_cb_bytes ||
            !mme_cb_resident_layout_fits(key.recipe_base_offset, key.cb_bytes)) {
            r.status = mme_cb_resident_status::table_full;
            return r;
        }
        if (entries_.size() >= cap_) {
            r.status = mme_cb_resident_status::table_full;
            return r;
        }
        const bool     pinned = key.pinned_base != 0;
        const uint64_t base   = pinned ? key.pinned_base : sink_.allocate_page();
        if (base == 0 || (base & (uint64_t) (mme_cb_resident_page_bytes - 1u)) != 0) {
            if (!pinned && base != 0) {
                sink_.discard_page(base);
            }
            r.status = mme_cb_resident_status::allocate_failed;
            return r;
        }
        std::array<uint8_t, mme_cb_resident_max_cb_bytes> img0{};
        std::array<uint8_t, mme_cb_resident_max_cb_bytes> img1{};
        if (!builder.build(key, base, img0.data(), img1.data(), &r.error)) {
            if (!pinned) {
                sink_.discard_page(base);
            }
            r.status = mme_cb_resident_status::build_failed;
            return r;
        }
        const uint64_t cb0_va = base + (uint64_t) key.recipe_base_offset;
        const uint64_t cb1_va = cb0_va + mme_cb_resident_engine_stride;
        if (!sink_.upload(cb0_va, img0.data(), key.cb_bytes) ||
            !sink_.upload(cb1_va, img1.data(), key.cb_bytes)) {
            if (!pinned) {
                sink_.discard_page(base);
            }
            r.status = mme_cb_resident_status::upload_failed;
            return r;
        }
        mme_cb_resident_entry e;
        e.key      = key;
        e.base_va  = base;
        e.digest   = mme_cb_resident_digest(img0.data(), key.cb_bytes, img1.data(), key.cb_bytes);
        e.cb_bytes = key.cb_bytes;
        e.fenced   = key.fenced;
        e.cb0      = img0;
        e.cb1      = img1;
        if (next_token_ == 0) {
            next_token_ = 1;
        }
        e.token = next_token_++;
        auto ins = entries_.emplace(e.key, std::move(e));
        if (!ins.second) {
            // Same key arrived between the lookup and the insert (a reentrant
            // caller). Never hand out the freshly built page or a second
            // token: return the existing immutable entry and discard this page.
            if (!pinned) {
                sink_.discard_page(base);
            }
            const mme_cb_resident_entry & existing = ins.first->second;
            r.status  = mme_cb_resident_status::hit;
            r.base_va = existing.base_va;
            r.token   = existing.token;
            r.digest  = existing.digest;
            return r;
        }
        by_token_.emplace(ins.first->second.token, &ins.first->second);
        r.status  = mme_cb_resident_status::inserted;
        r.base_va = base;
        r.token   = ins.first->second.token;
        r.digest  = ins.first->second.digest;
        return r;
    }

    // Does `token` still name a live immutable page whose base, recipe offset
    // and image digest match this record? A token is bound to its entry: a
    // relocated claim gets a new key, page and token, so an old token never
    // validates against the new record.
    bool validate(uint64_t token, uint64_t cb_dev_va, uint32_t recipe_base_offset, uint64_t digest) const {
        if (token == 0 || digest == 0) {
            return false;
        }
        const auto it = by_token_.find(token);
        if (it == by_token_.end() || it->second == nullptr) {
            return false;
        }
        const mme_cb_resident_entry & e = *it->second;
        if (e.token != token || e.digest != digest) {
            return false;
        }
        if (e.key.recipe_base_offset != recipe_base_offset) {
            return false;
        }
        if (e.base_va + (uint64_t) recipe_base_offset != cb_dev_va) {
            return false;
        }
        return true;
    }

  private:
    mme_cb_resident_sink &                                                     sink_;
    size_t                                                                     cap_;
    uint64_t                                                                   next_token_ = 1;
    std::unordered_map<mme_cb_resident_key, mme_cb_resident_entry,
                       mme_cb_resident_key_hash>                               entries_;
    std::unordered_map<uint64_t, const mme_cb_resident_entry *>                by_token_;
};

}  // namespace ggml::gaudi::mme
