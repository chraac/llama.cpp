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

// gaudi-ops.cpp — translate a ggml op node into a gaudi_launch_desc (design-
// notes §1/§4) and hand it to the launcher. The launcher decides what
// "executing" means: the mock records and (optionally) CPU-computes; the H3
// hlthunk loader turns the same descriptor into TCL writes + a CP_DMA launch.

#include "gaudi-ops.h"

#include "gaudi-host-map.h"
#include "gaudi-q8-kernel-name.h"
#include "gaudi-timing.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <tuple>

// Debug knobs arrive through docker compose, which forwards unset variables as
// EMPTY STRINGS — a presence check is not an "is enabled" check. Every
// GGML_GAUDI_* flag read in this file must go through this.
static bool env_on(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && v[0] != '\0';
}

// Weight repack cache.
//
// K5 lanes=rows (f32, opt-in): the tensor unit will not walk a non-unit dim0
// stride, so the weights must be copied N-fastest.
// Q8_0 (the int8 dot kernel): the `mac.i8` deinterleaves its operands, so rows
// must additionally be permuted inside each 256-row block, and the per-block
// scales split into their own fp16 plane.
//
// Both forms are one-time materialisations keyed by (tensor, source VA) and
// dropped when the tensor is rewritten or its buffer goes away. One entry can
// own several device allocations (Q8_0 needs w_q and w_d).
#if defined(__GNUC__) || defined(__clang__)
#include "gaudi-hlthunk-session.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-prof.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <vector>

namespace {

// D17: the plane/arena types are public (gaudi-ops.h) — the buffer impl owns
// the per-tensor extras and the device object owns the arena.
using ggml::gaudi::gaudi_arena;
using ggml::gaudi::gaudi_tensor_extra;
using ggml::gaudi::repack_alloc;
using ggml::gaudi::repack_arena;
using ggml::gaudi::repack_entry;

// Gaudi2 rounds EVERY hlthunk_device_memory_alloc up to the DRAM page size
// (768 MiB: `supports_user_set_page_size` is Gaudi3-only, so passing a page
// size is ignored). One device buffer per repacked weight therefore costs
// 768 MiB each — the first e2e run exhausted the 96 GiB card after 58 weights
// (h4-notes §15). Repacks sub-allocate from a bump arena instead (repack_arena,
// gaudi-ops.h): one 768 MiB chunk at a time, entries never individually
// unmapped. D17: the arena lives on the per-device object, not in a file-scope
// map.

// D17: the repack planes live on the tensor itself (gaudi_tensor_extra on
// tensor->extra), created by the buffer's init_tensor and owned by the buffer
// impl. No file-scope map keys on the tensor pointer any more — the pointer is
// the identity, so the entry rides with it. h266: the Q4_0 block-128 plane is a
// SECOND plane for the SAME weight tensor (the natural plane serves the >= 4
// column prefill tile and the D4 gate/up pair; decode reads blk128), so one
// extra carries both, and every stale check / forget touches both.
// h271: the packed activation-plane cache is NOT here — it is context-scoped on
// gaudi_dispatch_state (below), because its key is (fd, bytes, activation).
// h271: persistent device buffers for the packed activation plane, keyed by
// (fd, byte size, activation tensor). The plane is 32x the int8 codes (one
// 256-B vector per 8 k, each byte replicated 32x), so a decode shape asks for
// 32*k bytes. They ride the repack arena; the arena owns the lifetime (until
// the fd closes).
//
// The key MUST identify the activation, not just its size. h270 keyed on
// (fd, bytes) so every same-k activation shared one plane and overwrote it per
// dispatch. That is harmless when the dispatches are serialized, but the
// launcher's address-range dependencies operate on the union of all operand
// ranges: a GEMV reading the shared plane was ordered behind every quantizer
// that had written it, and every quantizer behind every GEMV that had read it,
// chaining unrelated activations (quant -> gemv -> quant -> gemv).
//
// h271 measured that chain on the card: per-activation keys removed 36 of
// ~3.5k edges, left the submission census at 759/990, and did not move the
// llama-cli rate. The chain was already carried by the D6 x_q/x_d scratch
// (shared by size by design), and the extra submissions turned out to be a
// one-time cost, not per-token ordering. The key is kept because two live
// activations must never alias one plane.
//
// The activation tensor pointer is the D6 identity and is stable: h272's card
// census shows the map settling at 48 entries and staying there from 2 to 64
// generated tokens (0 shape / cap / alloc failures, 0 call-site fallbacks).
// The cap is a safety net against a pathological allocator: at the cap this
// returns 0, the existing "natural plane + shipped body" fallback.
//
// h272/D17: the map itself lives on gaudi_dispatch_state (gaudi-ops.h), so its
// keys and the arena VAs die with the owning context instead of accumulating
// process-wide to the cap. The alias and cap stay here.
using blk128_act_key = std::tuple<int, size_t, const ggml_tensor *>;
constexpr size_t kBlk128ActPlaneMax = 4096;

// the driver's device-allocation granularity, or 0 when it does not round
// (the CI stub and older drivers report no default page size)
uint64_t device_alloc_granule(int fd) {
    struct hlthunk_hw_ip_info hw_ip;
    if (hlthunk_get_hw_ip_info(fd, &hw_ip) == 0 && hw_ip.device_mem_alloc_default_page_size != 0) {
        return hw_ip.device_mem_alloc_default_page_size;
    }
    return 0;
}

void repack_release_allocs(int fd, std::vector<repack_alloc> allocs) {
    for (auto & a : allocs) {
        if (a.arena) {
            continue;  // part of an arena chunk; freed when the fd closes
        }
        if (a.va != 0) {
            hlthunk_memory_unmap(fd, a.va);
        }
        if (a.handle != 0) {
            hlthunk_device_memory_free(fd, a.handle);
        }
    }
}

void repack_release(int fd, repack_entry & e) {
    repack_release_allocs(fd, e.allocs);
    e = repack_entry{};
}

// device allocation + mapping for a repack copy, sub-allocated from the
// device's bump arena; empty on failure. Caller holds ar.mu.
repack_alloc repack_alloc_device(gaudi_arena & ar, int fd, size_t bytes) {
    // 256 B alignment keeps the tensor-unit address math and the bulk-store
    // offsets happy for every plane the kernels read
    bytes = (bytes + 255) & ~(size_t) 255;
    if (bytes == 0) {
        bytes = 256;
    }

    const uint64_t granule = device_alloc_granule(fd);
    repack_arena & arena   = ar.arena;

    // a chunk is one driver allocation: a whole page when the device rounds,
    // otherwise just enough to amortize the ioctl
    const uint64_t chunk =
        granule != 0 ? (bytes + granule - 1) / granule * granule
                     : std::max<uint64_t>(bytes, 1u << 20);

    if (arena.chunks.empty() || arena.used + bytes > arena.chunks.back().size) {
        repack_alloc c;
        c.size   = chunk;
        c.handle = hlthunk_device_memory_alloc(fd, chunk, 0, /*contiguous*/ true, false);
        if (c.handle != 0) {
            c.va = hlthunk_device_memory_map(fd, c.handle, 0);
        }
        if (c.va == 0) {
            if (c.handle != 0) {
                hlthunk_device_memory_free(fd, c.handle);
            }
            return repack_alloc{};
        }
        arena.chunks.push_back(c);
        arena.used = 0;
    }

    repack_alloc out;
    out.va    = arena.chunks.back().va + arena.used;
    out.arena = true;
    arena.used += bytes;
    return out;
}

// D17: the per-tensor repack planes. `extra` is a raw ggml slot the buffer's
// init_tensor fills for every tensor it owns (device buffers only); a null here
// means the tensor is not in a device buffer this backend manages (a host
// weight, a CPU-buffer test tensor), and the caller takes its fallback path.
gaudi_tensor_extra * tensor_extra(const ggml_tensor * t) {
    return static_cast<gaudi_tensor_extra *>(t->extra);
}

// A hit needs the entry AND the same source VA: a rewritten tensor is stale.
bool natural_hit(const gaudi_tensor_extra * ex, const ggml_tensor * w) {
    return ex != nullptr && ex->has_natural && ex->natural.src == (uint64_t) w->data;
}

bool blk128_hit(const gaudi_tensor_extra * ex, const ggml_tensor * w) {
    return ex != nullptr && ex->has_blk128 && ex->blk128.src == (uint64_t) w->data;
}

// release and clear one plane (caller holds ar.mu). A null extra / absent plane
// is a no-op. The arena's live_entries is the release guard: every weight
// plane that points into the arena is counted while it exists.
void entry_clear(gaudi_arena & ar, repack_entry & e, bool & has, int fallback_fd) {
    if (!has) {
        return;
    }
    repack_release(e.fd >= 0 ? e.fd : fallback_fd, e);
    e   = repack_entry{};
    has = false;
    if (ar.arena.live_entries > 0) {
        --ar.arena.live_entries;
    }
}

// install a freshly built plane (caller holds ar.mu and has cleared the old one)
void entry_set(gaudi_arena & ar, repack_entry & e, bool & has, repack_entry ne) {
    e   = std::move(ne);
    has = true;
    ++ar.arena.live_entries;
}

// one warning per process when a weight arrives without a repack slot: the
// caller falls back, so this is informational, not fatal.
void no_repack_slot(const ggml_tensor * w) {
    static bool warned = false;
    if (!warned) {
        warned = true;
        GGML_LOG_WARN("ggml-gaudi: weight %s has no repack slot (not in a device buffer) — "
                      "using the fallback path\n",
                      w != nullptr ? w->name : "(null)");
    }
}

// drop (and free) the natural plane for w — a stale entry if the tensor was
// rewritten, or the entry being replaced (caller holds ar.mu)
void repack_drop(gaudi_arena & ar, int fd, const ggml_tensor * w) {
    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        return;
    }
    entry_clear(ar, ex->natural, ex->has_natural, fd);
}

// returns the N-fastest device VA for w, materialising it on first use (0 on
// any failure — the caller falls back to the row-per-item kernel)
uint64_t repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return 0;
    }
    if (natural_hit(ex, w)) {
        return ex->natural.allocs[0].va;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k     = (uint32_t) w->ne[0];
    const uint32_t n     = (uint32_t) w->ne[1];
    const size_t   count = (size_t) k * n;
    const size_t   bytes = count * sizeof(float);

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<float> src(count);
    if (!s.copy_d2h(src.data(), (uint64_t) w->data, bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: K5 repack: reading the weight back failed\n");
        return 0;
    }
    std::vector<float> dst(count);
    for (uint32_t row = 0; row < n; row++) {
        for (uint32_t kk = 0; kk < k; kk++) {
            dst[(size_t) kk * n + row] = src[(size_t) row * k + kk];
        }
    }
    std::vector<float>().swap(src);

    repack_alloc a = repack_alloc_device(ar, fd, bytes);
    if (a.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: K5 repack: %.1f MiB allocation failed — using the row kernel\n",
                      bytes / 1024.0 / 1024.0);
        return 0;
    }
    if (!s.copy_h2d(a.va, dst.data(), bytes)) {
        GGML_LOG_WARN("ggml-gaudi: K5 repack: upload failed — using the row kernel\n");
        repack_release_allocs(fd, { a });
        return 0;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { a } });
    if (env_on("GGML_GAUDI_REPACK_DEBUG")) {
        float want[4] = { 0, 0, 0, 0 };  // w[0,0], w[0,1], w[0,2], w[0,3]
        float got[4]  = { 0, 0, 0, 0 };
        s.copy_d2h(want, (uint64_t) w->data, 4 * sizeof(float));
        s.copy_d2h(got, a.va, 4 * sizeof(float));
        GGML_LOG_INFO("ggml-gaudi: repack dbg row0 of w = %.4f %.4f %.4f %.4f | repacked[0..3] = %.4f %.4f %.4f %.4f\n",
                      want[0], want[1], want[2], want[3], got[0], got[1], got[2], got[3]);
    }
    GGML_LOG_INFO("ggml-gaudi: weight %u x %u repacked N-fastest (%.1f MiB)\n", k, n,
                  bytes / 1024.0 / 1024.0);
    return a.va;
}

// h133: f16 N-fastest repack for the token-tile prefill GEMM. The kernel's
// 128-lane weight load walks dim0, so the ggml {K, N} f16 tensor is transposed
// to {N, K} exactly as the f32 K5 repack does (same one-time cache entry, same
// bump arena). Two bytes per element, so a 1B model's largest plane is ~1 GiB
// of host traffic once per process.
//
// The 16-bit tensor load is the LD_TNSR "unpack" form (gemv_f16's comment):
// the two 64-lane halves of a half128 are the element's EVEN and ODD dim0
// offsets, not its two contiguous halves -- low lane j = element 2j, high lane
// j = element 2j+1 (measured by the sim's LaneMap case: 0 2 4 ... / 1 3 5 ...).
// The GEMM wants low lane j = row j and high lane j = row 64+j of each 128-row
// block so its two 64-lane stores land on contiguous output rows, so the
// repack writes row j at element 2j and row 64+j at element 2j+1.
uint64_t f16_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return 0;
    }
    if (natural_hit(ex, w)) {
        return ex->natural.allocs[0].va;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k     = (uint32_t) w->ne[0];
    const uint32_t n     = (uint32_t) w->ne[1];
    const size_t   count = (size_t) k * n;
    const size_t   bytes = count * sizeof(uint16_t);
    if (ggml_nbytes(w) != bytes || (n % 128) != 0) {
        GGML_LOG_ERROR("ggml-gaudi: f16 repack: unexpected tensor size (%zu vs %zu) or N % 128 != 0 (%u)\n",
                       ggml_nbytes(w), bytes, n);
        return 0;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint16_t> src(count);
    if (!s.copy_d2h(src.data(), (uint64_t) w->data, bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: f16 repack: reading the weight back failed\n");
        return 0;
    }
    std::vector<uint16_t> dst(count);
    for (uint32_t rb = 0; rb < n; rb += 128) {
        for (uint32_t j = 0; j < 64; j++) {
            const uint32_t lo_row = rb + j;        // low lane j  -> output row rb+j
            const uint32_t hi_row = rb + 64 + j;   // high lane j -> output row rb+64+j
            const uint32_t lo_dst = rb + 2 * j;    // element the low lane reads
            const uint32_t hi_dst = rb + 2 * j + 1;  // element the high lane reads
            for (uint32_t kk = 0; kk < k; kk++) {
                dst[(size_t) lo_dst + (size_t) kk * n] = src[(size_t) lo_row * k + kk];
                dst[(size_t) hi_dst + (size_t) kk * n] = src[(size_t) hi_row * k + kk];
            }
        }
    }
    std::vector<uint16_t>().swap(src);

    repack_alloc a = repack_alloc_device(ar, fd, bytes);
    if (a.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: f16 repack: %.1f MiB allocation failed — using the CPU path\n",
                      bytes / 1024.0 / 1024.0);
        return 0;
    }
    if (!s.copy_h2d(a.va, dst.data(), bytes)) {
        GGML_LOG_WARN("ggml-gaudi: f16 repack: upload failed — using the CPU path\n");
        repack_release_allocs(fd, { a });
        return 0;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { a } });
    GGML_LOG_INFO("ggml-gaudi: f16 weight %u x %u repacked N-fastest (%.1f MiB)\n", k, n,
                  bytes / 1024.0 / 1024.0);
    return a.va;
}

// Q8_0: read the row-contiguous ggml blocks back, permute on the host, upload
// the two device planes the int8 GEMV reads (q8_0-plan.md §3).
bool q8_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0) {
        return false;
    }
    // rows pad to the 256-row block the int8 kernel processes; the padded rows
    // carry zero weights and zero scales, and the kernel predicates the tail
    // store on the real N (q8_0-plan.md Q5)
    const uint32_t n_pad = (n + 255) / 256 * 256;
    // block_q8_0 = fp16 d + 32 int8 = 34 bytes, row-contiguous
    const size_t src_bytes = (size_t) n * nb * 34;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q8_0 repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q8_0 repack: reading the weight back failed\n");
        return false;
    }

    // w_q: N_pad*K int8, row-permuted within 256-row blocks; w_d: N_pad*(K/32)
    // fp16 scales in natural row order. ~1.06x the original tensor (the padding
    // costs at most 255 rows).
    const size_t wq_bytes = (size_t) n_pad * k;
    const size_t wd_bytes = (size_t) n_pad * nb * 2;
    std::vector<int8_t>   dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q8_0_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q8_0 repack: %.1f MiB allocation failed — Q8_0 weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q8_0 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q8_0 weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// Q4_0: the same cache and row interleave, half the weight bytes.
// block_q4_0 = { fp16 d; uint8_t qs[16] } = 18 B per 32 values, and the
// packed plane is one byte per (row, 2 weights) — (K/2) x N_pad. The byte is
// copied verbatim; the kernel knows that its low nibble is element j and its
// high nibble element j+16 (ggml's q4_0 block order).
bool q4_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nb * 18;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 repack: reading the weight back failed\n");
        return false;
    }

    const size_t         wq_bytes = (size_t) n_pad * (k / 2);
    const size_t         wd_bytes = (size_t) n_pad * nb * 2;
    std::vector<uint8_t> dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q4_0_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q4_0 repack: %.1f MiB allocation failed — Q4_0 weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q4_0 weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// h266: the Q4_0 block-128 weight plane for the 51-cw decode body
// (gemv_q4_0_blk128shuf): 512-row items, 4 CONSECUTIVE k per chunk. Same byte
// volume as q4_repack_ensure (wq = n_pad*(k/2), wd = n_pad*nb*2), a different
// permutation; n_pad must be a 512-row multiple and is returned so the caller
// puts it in the descriptors and the index space. It lives in its OWN map so
// the natural plane (the reader the prefill tile and the D4 pair share) keeps
// its lifetime and drop sites untouched.
bool q4_0_blk128_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q,
                               uint64_t & w_d, uint32_t & n_pad) {
    std::lock_guard<std::mutex> lock(ar.mu);

    const uint32_t n = (uint32_t) w->ne[1];
    n_pad            = (n + 511) / 512 * 512;
    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (blk128_hit(ex, w)) {
        w_q = ex->blk128.allocs[0].va;
        w_d = ex->blk128.allocs[1].va;
        return true;
    }
    // stale copy of a rewritten tensor, if any (the natural plane's twin)
    entry_clear(ar, ex->blk128, ex->has_blk128, fd);

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0 || (k % 32) != 0) {
        return false;
    }
    const size_t src_bytes = (size_t) n * nb * 18;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 blk128 repack: unexpected tensor size (%zu vs %zu)\n",
                       ggml_nbytes(w), src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 blk128 repack: reading the weight back failed\n");
        return false;
    }

    const size_t          wq_bytes = (size_t) n_pad * (k / 2);
    const size_t          wd_bytes = (size_t) n_pad * nb * 2;
    std::vector<uint8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
    ggml::gaudi::q4_0_blk128_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q4_0 blk128 repack: %.1f MiB allocation failed — blk128 "
                      "weights unavailable\n", (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_0 blk128 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->blk128, ex->has_blk128, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q4_0 blk128 weight %u x %u repacked (%.1f + %.1f MiB, pad %u)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0, n_pad);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// h270: the packed activation plane the blk128 body reads is now the
// quantizer's third output (the PACK=1 body), so the activation carrier is ONE
// launch instead of two. The plane is a per-32-k-block permutation plus a 32x
// replication (byte l of vector j holds code[8j + (l & 7)]); the quantizer
// writes it where it already holds those codes.
//
// This function only hands out the plane's persistent per-activation arena.
// The consuming GEMV is ordered behind the quantize by the launcher's
// address-range dependencies (the plane is an output), and only this same
// activation's other GEMVs (the q/k/v trio) read it. No synchronize here: the
// old host path's drain was the cost this removes.
// Returns the plane's device VA, or 0 (the caller then keeps the shipped
// quantizer, the natural plane and the shipped body).
uint64_t q4_0_blk128_plane_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd, uint32_t k,
                                  uint32_t n_tok, const ggml_tensor * act) {
    if (k == 0 || (k % 32) != 0 || n_tok != 1 || act == nullptr) {
        return 0;
    }
    const uint32_t nb    = k / 32;
    const size_t   bytes = (size_t) nb * 1024;

    if (state.arena == nullptr) {
        return 0;  // bare dispatch state (no device); fall back
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;
    const blk128_act_key        key = std::make_tuple(fd, bytes, act);
    auto                        it  = state.blk128_act.find(key);
    if (it == state.blk128_act.end()) {
        if (state.blk128_act.size() >= kBlk128ActPlaneMax) {
            // pathological activation-identity churn: keep the arena bounded
            // and take the shipped fallback rather than growing it forever
            static bool warned = false;
            if (!warned) {
                warned = true;
                GGML_LOG_WARN("ggml-gaudi: Q4_0 blk128 activation planes hit the %zu-entry "
                              "cap — falling back to the natural plane from here\n",
                              kBlk128ActPlaneMax);
            }
            return 0;
        }
        repack_alloc a = repack_alloc_device(ar, fd, bytes);
        if (a.va == 0) {
            GGML_LOG_WARN("ggml-gaudi: Q4_0 blk128 activation plane: %zu B allocation failed\n",
                          bytes);
            return 0;
        }
        it = state.blk128_act.emplace(key, a.va).first;
    }
    return it->second;
}

// Q6_K (D1): the packed plane is Q8_0's (one byte per element, same row
// interleave) after the host decodes the 6-bit super-block; the scale plane's
// block is 16 elements instead of 32, because that is ggml's Q6_K sub-scale
// granularity. Both planes are made once per weight, like the other three.
bool q6_k_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 256;  // QK_K super-blocks
    if (k == 0 || n == 0 || nb == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nb * 210;  // sizeof(block_q6_K)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q6_K repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q6_K repack: reading the weight back failed\n");
        return false;
    }

    // w_q: N_pad*K int8 (raw 6-bit codes), row-permuted inside 256-row blocks;
    // w_d: N_pad*(K/16) fp16 sub-block scales in natural row order. 1.125x the
    // original tensor's bytes (0.82 -> 1.0 + 0.125 per element).
    const size_t         wq_bytes = (size_t) n_pad * k;
    const size_t         wd_bytes = (size_t) n_pad * (k / 16) * 2;
    std::vector<int8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * (k / 16), 0);
    ggml::gaudi::q6_k_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q6_K repack: %.1f MiB allocation failed — Q6_K weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q6_K repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: Q6_K weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// Q4_K (D1): the first affine type. Same cache and row interleave as the other
// four; the host decode produces three planes — packed nibbles (Q4_0's byte
// order, re-paired so both nibbles of a byte are one 32-element sub-block),
// fp16 `d * sc6` and fp16 `dmin * m6`, both per (row, sub-block). The kernel
// multiplies the int8 dot by the first and subtracts the second times the
// activation's block sum, which is why Q4_K has its own quantizer variant.
// 0.625 B/elt in device memory against the GGUF's 0.5 (1.25x, the Q4_0 ratio).
bool q4_k_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q,
                        uint64_t & w_d, uint64_t & w_m) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        w_m = ex->natural.allocs[2].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k      = (uint32_t) w->ne[0];
    const uint32_t n      = (uint32_t) w->ne[1];
    const uint32_t nsuper = k / 256;  // QK_K super-blocks
    const uint32_t nsb    = k / 32;   // sub-blocks = activation quantizer blocks
    if (k == 0 || n == 0 || nsuper == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nsuper * 144;  // sizeof(block_q4_K)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_K repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_K repack: reading the weight back failed\n");
        return false;
    }

    const size_t          wq_bytes = (size_t) n_pad * (k / 2);
    const size_t          wd_bytes = (size_t) n_pad * nsb * 2;
    std::vector<uint8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nsb, 0);
    std::vector<uint16_t> dst_m((size_t) n_pad * nsb, 0);
    ggml::gaudi::q4_k_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data(),
                                  dst_m.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    repack_alloc am = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0 || am.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q4_K repack: %.1f MiB allocation failed — Q4_K weights unavailable\n",
                      (wq_bytes + 2 * wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes) ||
        !s.copy_h2d(am.va, dst_m.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q4_K repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad, am } });
    GGML_LOG_INFO("ggml-gaudi: Q4_K weight %u x %u repacked (%.1f + %.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    w_m = am.va;
    return true;
}

// Q5_K (K37): Q4_K's affine arithmetic and three planes, with the 5-bit code
// folded into a one-byte-per-element plane — the kernel loads one code per lane
// and does no unpack at all. 1.45x the GGUF's bytes in device memory (the Q6_K
// precedent); a packed nibble + bit-plane form would be 0.625 B/elt if the
// arena ever becomes the constraint, at the cost of the unpack the byte plane
// removes. Cache, row interleave and the two fp16 scale/min planes are Q4_K's.
bool q5_k_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q,
                        uint64_t & w_d, uint64_t & w_m) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        w_m = ex->natural.allocs[2].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k      = (uint32_t) w->ne[0];
    const uint32_t n      = (uint32_t) w->ne[1];
    const uint32_t nsuper = k / 256;  // QK_K super-blocks
    const uint32_t nsb    = k / 32;   // sub-blocks = activation quantizer blocks
    if (k == 0 || n == 0 || nsuper == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nsuper * 176;  // sizeof(block_q5_K)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: Q5_K repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q5_K repack: reading the weight back failed\n");
        return false;
    }

    const size_t          wq_bytes = (size_t) n_pad * k;  // one byte per element
    const size_t          wd_bytes = (size_t) n_pad * nsb * 2;
    std::vector<uint8_t>  dst_q(wq_bytes, 0);
    std::vector<uint16_t> dst_d((size_t) n_pad * nsb, 0);
    std::vector<uint16_t> dst_m((size_t) n_pad * nsb, 0);
    ggml::gaudi::q5_k_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data(),
                                  dst_m.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    repack_alloc am = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0 || am.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: Q5_K repack: %.1f MiB allocation failed — Q5_K weights unavailable\n",
                      (wq_bytes + 2 * wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes) ||
        !s.copy_h2d(am.va, dst_m.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: Q5_K repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad, am });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad, am } });
    GGML_LOG_INFO("ggml-gaudi: Q5_K weight %u x %u repacked (%.1f + %.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    w_m = am.va;
    return true;
}

// IQ4_XS (K38): the MXFP4 pair — Q4_0's packed nibble plane verbatim plus a
// f32 scale plane — with the signed f32 scale `d * (ls - 32)` already folded in
// by the host. The values come from kvalues_iq4nl, which is uploaded once per
// fd like the E2M1 table, so no per-weight decode plane is needed.
bool iq4_xs_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k      = (uint32_t) w->ne[0];
    const uint32_t n      = (uint32_t) w->ne[1];
    const uint32_t nsuper = k / 256;
    const uint32_t nb     = k / 32;
    if (k == 0 || n == 0 || nsuper == 0 || k % 256 != 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nsuper * 136;  // sizeof(block_iq4_xs)
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS repack: unexpected tensor size (%zu vs %zu)\n",
                       ggml_nbytes(w), src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS repack: reading the weight back failed\n");
        return false;
    }

    const size_t         wq_bytes = (size_t) n_pad * (k / 2);
    const size_t         wd_bytes = (size_t) n_pad * nb * sizeof(float);
    std::vector<uint8_t> dst_q(wq_bytes, 0);
    std::vector<float>   dst_d((size_t) n_pad * nb, 0.0f);
    ggml::gaudi::iq4_xs_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: IQ4_XS repack: %.1f MiB allocation failed — IQ4_XS weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: IQ4_XS weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// MXFP4 (K19): same cache, row interleave and packed plane as Q4_0. The block
// scale is E8M0 (2^(e-128), ggml's "half" form because kvalues_fp4 is E2M1
// doubled), which can leave fp16's range at the top end — and the kernel wants
// f32 anyway, so w_d is a f32 plane here. 17 B per block: {e; qs[16]}.
bool mxfp4_repack_ensure(gaudi_arena & ar, int fd, const ggml_tensor * w, uint64_t & w_q, uint64_t & w_d) {
    std::lock_guard<std::mutex> lock(ar.mu);

    gaudi_tensor_extra * ex = tensor_extra(w);
    if (ex == nullptr) {
        no_repack_slot(w);
        return false;
    }
    if (natural_hit(ex, w)) {
        w_q = ex->natural.allocs[0].va;
        w_d = ex->natural.allocs[1].va;
        return true;
    }
    repack_drop(ar, fd, w);  // stale copy of a rewritten tensor, if any

    const uint32_t k  = (uint32_t) w->ne[0];
    const uint32_t n  = (uint32_t) w->ne[1];
    const uint32_t nb = k / 32;
    if (k == 0 || n == 0 || nb == 0) {
        return false;
    }
    const uint32_t n_pad     = (n + 255) / 256 * 256;
    const size_t   src_bytes = (size_t) n * nb * 17;
    if (ggml_nbytes(w) != src_bytes) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 repack: unexpected tensor size (%zu vs %zu)\n", ggml_nbytes(w),
                       src_bytes);
        return false;
    }

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<uint8_t> host(src_bytes);
    if (!s.copy_d2h(host.data(), (uint64_t) w->data, src_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 repack: reading the weight back failed\n");
        return false;
    }

    const size_t         wq_bytes = (size_t) n_pad * (k / 2);
    const size_t         wd_bytes = (size_t) n_pad * nb * sizeof(float);
    std::vector<uint8_t> dst_q(wq_bytes, 0);
    std::vector<float>   dst_d((size_t) n_pad * nb, 0.0f);
    ggml::gaudi::mxfp4_repack_host(host.data(), k, n, n_pad, dst_q.data(), dst_d.data());
    std::vector<uint8_t>().swap(host);

    repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes);
    repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
    if (aq.va == 0 || ad.va == 0) {
        GGML_LOG_WARN("ggml-gaudi: MXFP4 repack: %.1f MiB allocation failed — MXFP4 weights unavailable\n",
                      (wq_bytes + wd_bytes) / 1024.0 / 1024.0);
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    if (!s.copy_h2d(aq.va, dst_q.data(), wq_bytes) || !s.copy_h2d(ad.va, dst_d.data(), wd_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 repack: upload failed\n");
        repack_release_allocs(fd, { aq, ad });
        return false;
    }
    entry_set(ar, ex->natural, ex->has_natural, repack_entry{ fd, (uint64_t) w->data, { aq, ad } });
    GGML_LOG_INFO("ggml-gaudi: MXFP4 weight %u x %u repacked (%.1f + %.1f MiB)\n", k, n,
                  wq_bytes / 1024.0 / 1024.0, wd_bytes / 1024.0 / 1024.0);
    w_q = aq.va;
    w_d = ad.va;
    return true;
}

// E2M1 doubled (ggml kvalues_fp4), 16 entries; replicated 16x over 256 bytes so
// v_i8_shuffle_b's byte direction (masked to 0..15) hits the right entry from
// any lane. Uploaded once per fd (shared by every MXFP4 weight).
uint64_t mxfp4_lut_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    static const int8_t k_e2m1[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    if (auto it = state.mxfp4_lut.find(fd); it != state.mxfp4_lut.end()) {
        return it->second;
    }
    uint8_t lut[256];
    for (int i = 0; i < 256; i++) {
        lut[i] = (uint8_t) k_e2m1[i & 15];
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(lut));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, lut, sizeof(lut))) {
        GGML_LOG_ERROR("ggml-gaudi: MXFP4 LUT upload failed\n");
        return 0;
    }
    state.mxfp4_lut[fd] = a.va;
    return a.va;
}

// kvalues_iq4nl (ggml-common.h), 16 signed entries; replicated 16x over 256
// bytes for the same reason as E2M1: the i8 SHUFFLE is group-relative, so the
// table has to repeat inside every 64-lane group window (h18). Uploaded once per
// fd and shared by every IQ4_XS weight.
uint64_t iq4_xs_lut_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    static const int8_t k_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                        1,    13,   25,   38,  53,  69,  89,  113 };

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    if (auto it = state.iq4_xs_lut.find(fd); it != state.iq4_xs_lut.end()) {
        return it->second;
    }
    uint8_t lut[256];
    for (int i = 0; i < 256; i++) {
        lut[i] = (uint8_t) k_iq4nl[i & 15];
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(lut));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, lut, sizeof(lut))) {
        GGML_LOG_ERROR("ggml-gaudi: IQ4_XS LUT upload failed\n");
        return 0;
    }
    state.iq4_xs_lut[fd] = a.va;
    return a.va;
}

// 4-byte immutable scalars keyed by value (eps is the only user today, with
// one or two distinct values per model). Uploaded into the same arena as the
// repacks so it costs one 256-byte slot, not a driver allocation.
//
// D10: the cache itself lives in the owning backend's gaudi_dispatch_state
// (gaudi-ops.h) and dies with it; the lock stays file-scope because the
// upload sub-allocates from the device arena, which the repack cache still guards.
uint64_t scalar_f32_ensure(int fd, float v, ggml::gaudi::gaudi_dispatch_state & state) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    auto & per_fd = state.scalar_f32[fd];
    if (auto it = per_fd.find(bits); it != per_fd.end()) {
        return it->second;
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(float));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, &v, sizeof(v))) {
        GGML_LOG_ERROR("ggml-gaudi: scalar upload failed\n");
        return 0;
    }
    per_fd[bits] = a.va;
    return a.va;
}

// P1b: the rope frequency factors live in a (usually device-resident) model
// tensor, but the table that folds them into inv_freq is built on the host.
// Read them back on every dispatch rather than caching by tensor pointer: the
// tests reuse addresses for tensors with different contents, and a stale hit
// there is silent (the upload itself is still deduped by content hash, so the
// only cost is one small D2H read per rope op — and none at all for a model
// without rope_freqs, like Llama-3.2).
bool rope_factors_read(int fd, const ggml_tensor * f, int n_dims, std::vector<float> & out) {
    if (f == nullptr) {
        return true;
    }
    out.assign((size_t) n_dims / 2, 1.0f);
    const size_t bytes = std::min<size_t>(out.size() * sizeof(float), ggml_nbytes(f));
    if (f->buffer != nullptr && ggml_backend_buffer_is_host(f->buffer)) {
        memcpy(out.data(), f->data, bytes);
        return true;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_d2h(out.data(), (uint64_t) f->data, bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: rope factors read-back failed\n");
        return false;
    }
    return true;
}

// P1b: the pair-exchange shuffle direction table. The direction operand is
// indexed by each element's BYTE offset (f32 lane l reads byte 4l) and the
// hardware resolves source = (l & ~15) | (bit5 ? 8 : 0) | (dir & 7) inside the
// destination lane's own 16-lane group (measured with sim-shuf_probe). Bits 3,
// 4 and 6 are ignored; 0x80 enables the shuffle. Constant for every rope op, so
// it is uploaded once per fd like the MXFP4 LUT.
uint64_t rope_dir_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    if (auto it = state.rope_dirs.find(fd); it != state.rope_dirs.end()) {
        return it->second;
    }
    uint8_t dir[256];
    for (int i = 0; i < 256; i++) {
        const int lane = i >> 2;  // 4 bytes per f32 element
        dir[i] = (uint8_t) (((lane & 8) ? 0x20 : 0x00) | ((lane & 7) ^ 1) | 0x80);
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(dir));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, dir, sizeof(dir))) {
        GGML_LOG_ERROR("ggml-gaudi: rope direction upload failed\n");
        return 0;
    }
    state.rope_dirs[fd] = a.va;
    return a.va;
}

// P1b: the RoPE tables the device kernel consumes, built once per distinct
// (freq params, factors) and cached by content hash — they are immutable.
//
//   tab[0 .. n_dims)   inv_freq, PAIR-DUPLICATED (entry 2p == entry 2p+1), so
//                      theta = pos * tab[l] is already the per-lane angle
//   tab[n_dims .. 2n)  lane sign: -1 on even lanes, +1 on odd
//                      (y = x*cos + partner*sin*sign)
//
// inv_freq[p] folds freq_base, freq_scale and the per-layer rope_freqs factors:
// ggml's theta for pair p is pos * freq_scale * freq_base^(-2p/n_rot) /
// factors[p], so nothing transcendental has to run on the device. Built in
// double here; the CPU oracle's own float iterative multiply differs by ~1e-5
// rad at ctx-length angles, far below the 5e-4 NMSE gate.
uint64_t rope_table_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd, int n_dims, float freq_base,
                           float freq_scale, const float * factors) {
    std::vector<float> tab((size_t) 2 * n_dims, 0.0f);
    for (int p = 0; p < n_dims / 2; p++) {
        const double ff  = factors != nullptr ? (double) factors[p] : 1.0;
        const double inv = std::pow((double) freq_base, -2.0 * (double) p / (double) n_dims) *
                           (double) freq_scale / ff;
        tab[2 * p]              = (float) inv;
        tab[2 * p + 1]          = (float) inv;
        tab[n_dims + 2 * p]     = -1.0f;  // even lane: x*cos - partner*sin
        tab[n_dims + 2 * p + 1] = 1.0f;   // odd lane:  x*cos + partner*sin
    }

    // FNV-1a over the table: the key IS the content, so a changed freq_base,
    // freq_scale or factor set can never hit a stale upload
    uint64_t h = 1469598103934665603ull;
    for (float v : tab) {
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        h = (h ^ bits) * 1099511628211ull;
    }

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    const auto key = std::make_pair(fd, h);
    if (auto it = state.rope_tabs.find(key); it != state.rope_tabs.end()) {
        return it->second;
    }
    repack_alloc a = repack_alloc_device(ar, fd, tab.size() * sizeof(float));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, tab.data(), tab.size() * sizeof(float))) {
        GGML_LOG_ERROR("ggml-gaudi: rope table upload failed\n");
        return 0;
    }
    state.rope_tabs[key] = a.va;
    return a.va;
}

}  // namespace

namespace ggml::gaudi {
uint64_t gaudi_gemv_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w) {
    return repack_ensure(ar, fd, w);
}

bool gaudi_q8_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    w_q = w_d = 0;
    return q8_repack_ensure(ar, fd, w, w_q, w_d);
}

bool gaudi_q4_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    w_q = w_d = 0;
    return q4_repack_ensure(ar, fd, w, w_q, w_d);
}

// h266: the decode MUL_MAT's block-128 weight plane (a second plane for the
// same tensor; the natural one above is kept for the prefill tile and the D4
// pair). n_pad is a 512-row multiple.
bool gaudi_q4_0_blk128_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                              uint64_t & w_d, uint32_t & n_pad) {
    w_q = w_d = 0;
    n_pad      = 0;
    return q4_0_blk128_repack_ensure(ar, fd, w, w_q, w_d, n_pad);
}

// h275: build the block-128 weight planes at graph entry instead of lazily on
// the first n_tok == 1 decode MUL_MAT. The lazy build charges its one-time
// d2h+h2d repack to llama-cli's Generation window (~171 ms at the 1B, ~2.8 s
// at the 27B). This walker is called on EVERY graph_compute, never once per
// process: llama-cli's first split carries only 3 of the 112 Q4_0 weights and
// the rest arrive in the later splits. The repack itself is cached by tensor,
// so repeated walks (and the later lazy dispatch) cost a map lookup.
//
// It mirrors the dispatch's own guards and builds no dispatch state: the lazy
// path still decides whether the blk128 body launches. `dst` is the MUL_MAT
// node because the D4-half gate reads the output tensor's name.
void gaudi_q4_0_blk128_prewarm(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::launcher & l,
                               const struct ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr ||
            node->src[1] == nullptr || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        // the plane is decode-only; >= 2 columns is the prompt-eval/warmup ball
        if (w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 || x->ne[1] <= 1) {
            continue;
        }
        if (!q4_blk128_eligible(node, l.real_device())) {
            continue;
        }
        // the dispatch's numeric guards (the MUL_MAT branch below)
        const uint32_t k     = (uint32_t) w->ne[0];
        const uint32_t n     = (uint32_t) w->ne[1];
        const uint32_t n_pad = (n + 255) / 256 * 256;
        if (k == 0 || (k % 32) != 0 || (uint64_t) n_pad * k > 0x7FFFFFFFu || l.device_fd() < 0) {
            continue;
        }
        uint64_t w_q   = 0;
        uint64_t w_d   = 0;
        uint32_t w_pad = 0;
        // the lazy path still decides dispatch: a failed prewarm just leaves it
        // to repack (and log) there
        (void) gaudi_q4_0_blk128_repack(ar, l.device_fd(), w, w_q, w_d, w_pad);
    }
}

// h266/h269/h270/h271: the packed activation plane the blk128 body reads. The
// PACK=1 quantizer writes it; this only hands out the per-activation arena.
// 0 = fall back to the natural plane and the shipped body.
uint64_t gaudi_q4_0_blk128_plane(ggml::gaudi::gaudi_dispatch_state & state, int fd, uint32_t k,
                                 uint32_t n_tok, const struct ggml_tensor * act) {
    return q4_0_blk128_plane_ensure(state, fd, k, n_tok, act);
}

bool gaudi_mxfp4_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                        uint64_t & w_d) {
    w_q = w_d = 0;
    return mxfp4_repack_ensure(ar, fd, w, w_q, w_d);
}

bool gaudi_q6_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    w_q = w_d = 0;
    return q6_k_repack_ensure(ar, fd, w, w_q, w_d);
}

bool gaudi_q4_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d, uint64_t & w_m) {
    w_q = w_d = w_m = 0;
    return q4_k_repack_ensure(ar, fd, w, w_q, w_d, w_m);
}

bool gaudi_q5_k_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d, uint64_t & w_m) {
    w_q = w_d = w_m = 0;
    return q5_k_repack_ensure(ar, fd, w, w_q, w_d, w_m);
}

bool gaudi_iq4_xs_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                         uint64_t & w_d) {
    w_q = w_d = 0;
    return iq4_xs_repack_ensure(ar, fd, w, w_q, w_d);
}

uint64_t gaudi_iq4_xs_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    return iq4_xs_lut_ensure(state, fd);
}

uint64_t gaudi_mxfp4_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    return mxfp4_lut_ensure(state, fd);
}

uint64_t gaudi_scalar_f32(ggml::gaudi::gaudi_dispatch_state & state, int fd, float v) {
    return scalar_f32_ensure(fd, v, state);
}

// h272/D17: test-only arena touch for the recreate driver. Allocates one
// 256-byte table in the device's arena through a throwaway dispatch state, so
// the driver can exercise release_fd_arena without loading a model. No op path
// calls this.
uint64_t gaudi_arena_touch(gaudi_arena & ar, int fd) {
    gaudi_dispatch_state tmp;
    tmp.arena = &ar;
    return mxfp4_lut_ensure(tmp, fd);
}
}  // namespace ggml::gaudi

void gaudi_gemv_repack_forget(ggml::gaudi::gaudi_arena & ar, const struct ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(ar.mu);
    gaudi_tensor_extra * ex = tensor_extra(t);
    if (ex == nullptr) {
        return;
    }
    entry_clear(ar, ex->natural, ex->has_natural, -1);
    // h266: the block-128 plane is a second plane for the same tensor; both
    // must go (a rewritten tensor invalidates both).
    entry_clear(ar, ex->blk128, ex->has_blk128, -1);
}

// D17: free_buffer releases everything its tensors' extras own (the buffer's
// free point), then release_fd_arena decides whether the arena can go.
void gaudi_repack_extra_clear(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::gaudi_tensor_extra & ex) {
    std::lock_guard<std::mutex> lock(ar.mu);
    entry_clear(ar, ex.natural, ex.has_natural, -1);
    entry_clear(ar, ex.blk128, ex.has_blk128, -1);
}

// h272: bind/unbind a backend context to the device arena. The arena is shared
// by every context on the device, so it cannot be freed while any other context
// still holds VAs into it.
void gaudi_context_acquire(ggml::gaudi::gaudi_arena & ar) {
    std::lock_guard<std::mutex> lock(ar.mu);
    ar.arena.live_contexts++;
}

void gaudi_context_release(ggml::gaudi::gaudi_arena & ar) {
    std::lock_guard<std::mutex> lock(ar.mu);
    if (ar.arena.live_contexts > 0) {
        --ar.arena.live_contexts;
    }
}

// h272/D17: release the device's repack arena once it is no longer referenced.
// Two preconditions, both counted, not documented promises: (1) no context is
// still bound to the device — its dispatch-state VAs are live but invisible to
// the arena — and (2) no live weight repack entry survives (live_entries), since
// a weight's planes are arena sub-allocations. Both a live context and a live
// entry are normal and silent: the model's buffers are usually freed after the
// backend context, and free_buffer re-runs this check when the last entry goes.
// The per-context caches that also hold arena VAs (scalar_f32, blk128_act and the
// four table caches) live on gaudi_dispatch_state and die with the context, so
// they need no clearing here.
//
// The gaudi_session_for_fd map is deliberately process-lifetime: the device impl
// opens the fd once and never closes it (ggml-gaudi.cpp), so the number is not
// recycled within a process, and the session caches only the copy CB / scheduler
// state — never an arena VA. Erasing it here would race another context on the
// same device for no benefit.
bool release_fd_arena(ggml::gaudi::gaudi_arena & ar, int fd) {
    std::lock_guard<std::mutex> lock(ar.mu);

    if (ar.arena.chunks.empty()) {
        return true;  // nothing is allocated for this device
    }
    if (ar.arena.live_contexts != 0) {
        return false;  // another context on this device still owns the arena
    }
    if (ar.arena.live_entries != 0) {
        return false;  // a weight's planes still point into the arena
    }

    for (const repack_alloc & c : ar.arena.chunks) {
        if (c.va != 0) {
            hlthunk_memory_unmap(fd, c.va);
        }
        if (c.handle != 0) {
            hlthunk_device_memory_free(fd, c.handle);
        }
    }
    ar.arena.chunks.clear();
    ar.arena.used = 0;
    return true;
}

#else
// non-GNU toolchains never reach the hlthunk launcher, so nothing to drop
void gaudi_gemv_repack_forget(ggml::gaudi::gaudi_arena & ar, const struct ggml_tensor * t) {
    GGML_UNUSED(ar);
    GGML_UNUSED(t);
}
void gaudi_repack_extra_clear(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::gaudi_tensor_extra & ex) {
    GGML_UNUSED(ar);
    GGML_UNUSED(ex);
}

bool release_fd_arena(ggml::gaudi::gaudi_arena & ar, int fd) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    return false;  // nothing was ever allocated without the launcher stack
}

void gaudi_context_acquire(ggml::gaudi::gaudi_arena & ar) {
    GGML_UNUSED(ar);
}

void gaudi_context_release(ggml::gaudi::gaudi_arena & ar) {
    GGML_UNUSED(ar);
}

namespace ggml::gaudi {
uint64_t gaudi_gemv_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    return 0;
}

bool gaudi_q8_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    w_q = w_d = 0;
    return false;
}

bool gaudi_q4_0_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                       uint64_t & w_d) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    w_q = w_d = 0;
    return false;
}

bool gaudi_q4_0_blk128_repack(gaudi_arena & ar, int fd, const struct ggml_tensor * w, uint64_t & w_q,
                              uint64_t & w_d, uint32_t & n_pad) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    w_q = w_d = 0;
    n_pad      = 0;
    return false;
}

// h275: the graph-entry walk is a no-op without the launcher stack (the stub
// q4_blk128 repack above cannot allocate a plane anyway).
void gaudi_q4_0_blk128_prewarm(ggml::gaudi::gaudi_arena & ar, ggml::gaudi::launcher & l,
                               const struct ggml_cgraph * cgraph) {
    GGML_UNUSED(ar);
    GGML_UNUSED(l);
    GGML_UNUSED(cgraph);
}

uint64_t gaudi_q4_0_blk128_plane(ggml::gaudi::gaudi_dispatch_state & state, int fd, uint32_t k,
                                 uint32_t n_tok, const struct ggml_tensor * act) {
    GGML_UNUSED(state);
    GGML_UNUSED(fd);
    GGML_UNUSED(k);
    GGML_UNUSED(n_tok);
    GGML_UNUSED(act);
    return 0;
}

uint64_t gaudi_iq4_xs_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    GGML_UNUSED(state);
    GGML_UNUSED(fd);
    return 0;
}

uint64_t gaudi_mxfp4_lut(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    GGML_UNUSED(state);
    GGML_UNUSED(fd);
    return 0;
}

uint64_t gaudi_arena_touch(ggml::gaudi::gaudi_arena & ar, int fd) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    return 0;
}
}  // namespace ggml::gaudi
#endif

// host-side permutation, straight from the row-contiguous ggml blocks:
//   src:   row r, block b -> { fp16 d; int8 qs[32] } at (r*nb + b)*34
//   dst_q: byte k*n + blk*256 + p  holds row blk*256 + (p>>1) + 128*(p&1)
//   dst_d: element b*n + r        holds row r's block-b scale (fp16, verbatim)
// The row interleave is the inverse of the measured `mac.i8` lane map
// (lane = 128*(p&1) + (p>>1), h4-oracle-notes §11); w_d is NOT interleaved.
// Defined in gaudi-q8-repack.cpp (device-free, so its unit test links it
// without the whole launcher stack).

// P1a: the address a descriptor must carry. Device-buffer tensors are already
// VAs; host tensors (our host buft or, with -nkvo 1, the CPU buft that holds
// the KV cache) are pinned into the device MMU once and translated by offset.
// `tensor->data` itself must stay the host pointer. Returns 0 when a host
// tensor cannot be mapped — the caller must not launch.
static uint64_t gaudi_tensor_addr(const ggml_tensor * t, int fd) {
    const uint64_t raw = (uint64_t) t->data;
    if (t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer) || fd < 0) {
        return raw;
    }
    // The buffer is the mapping's identity and the tensor's extent is what
    // the descriptor reads: a host address that was reused by a new, larger
    // buffer must not inherit the old (shorter) mapping.
    const void * owner = t->buffer;
    if (const uint64_t va = ggml::gaudi::gaudi_host_va(t->data, (size_t) ggml_nbytes(t), owner); va != 0) {
        return va;
    }
    const void * base = ggml_backend_buffer_get_base(t->buffer);
    const size_t size = ggml_backend_buffer_get_size(t->buffer);
    const uint64_t va = ggml::gaudi::gaudi_host_map(fd, base, size, owner);
    if (va == 0) {
        return 0;
    }
    return va + (raw - (uint64_t) base);
}

// The tensor's data pointer IS its buffer's device VA (under the CI stub that
// VA is a host mmap pointer, which is what makes the whole path testable).
static ggml::gaudi::gaudi_tensor_view gaudi_tensor_view(const ggml_tensor * t, int fd) {
    ggml::gaudi::gaudi_tensor_view v = {};

    v.device_addr  = gaudi_tensor_addr(t, fd);
    v.element_size = (uint32_t) ggml_type_size(t->type);
    for (int i = 0; i < GGML_MAX_DIMS && i < GAUDI_MAX_DIMS; i++) {
        v.dims[i] = (uint32_t) t->ne[i];  // ggml ne[] is already FCD-first
    }

    // Trim trailing degenerate dims: the descriptor's valid-dim mask / last_dim
    // must describe the tensor's *logical rank*, like the test core's TensorDesc2
    // and the simulator (a {K,N} weight goes out 2-D — mask 0b11). The rank is
    // the highest dim with extent > 1; dim0 always stays declared (a {1} tensor
    // is 1-D size-1, not 0-D); dims of 1 *inside* the rank are real (broadcast).
    // Card evidence (§27.1): the old "trailing == 1" walk broke at ggml's unset
    // dims[4] (0), so {K,N,1,1} went out as a 4-D descriptor (cfg 0x00030f02)
    // and GEMV computed garbage — ADD survived only because its flat view sets
    // dims[0] and zeroes the rest.
    {
        int rank = 1;
        for (int i = 1; i < GAUDI_MAX_DIMS; i++) {
            if (v.dims[i] > 1) {
                rank = i + 1;
            }
        }
        for (int i = rank; i < GAUDI_MAX_DIMS; i++) {
            v.dims[i] = 0;
        }
    }

    return v;
}

// Elementwise kernels index their operands as flat 1-D arrays: the glue's
// index space is dim0 = ceil(N/64) work items of 64 lanes, and the tensor
// descriptors the device gets must use the same flattened extent.
static ggml::gaudi::gaudi_tensor_view gaudi_tensor_view_flat(const ggml_tensor * t, int fd) {
    ggml::gaudi::gaudi_tensor_view v = gaudi_tensor_view(t, fd);
    const uint64_t                 n = (uint64_t) ggml_nelements(t);
    memset(v.dims, 0, sizeof(v.dims));
    v.dims[0] = (uint32_t) n;
    return v;
}

// h224: the three resolver hooks gaudi-launch.h declares (Section B). The
// header is ggml-header-free, so the descriptor semantics that depend on a
// ggml_tensor stay here, in exactly one place: these are thin forwarders, not
// a second implementation. The `::` qualification is load-bearing — inside
// namespace ggml::gaudi the unqualified name `gaudi_tensor_view` resolves to
// the view *struct*, which would hide the file-static factory above.
namespace ggml::gaudi {
gaudi_tensor_view gaudi_desc_view(const ggml_tensor * t, int fd) {
    return ::gaudi_tensor_view(t, fd);
}
gaudi_tensor_view gaudi_desc_view_flat(const ggml_tensor * t, int fd) {
    return ::gaudi_tensor_view_flat(t, fd);
}
uint64_t gaudi_desc_addr(const ggml_tensor * t, int fd) {
    return ::gaudi_tensor_addr(t, fd);
}
}  // namespace ggml::gaudi

// ---------------------------------------------------------------------------
// D6 — one quantize per distinct activation
//
// A decoder layer runs 7 GEMVs on 4 distinct activations: llama-graph.cpp
// builds q/k/v with build_lora_mm(layer.wq/wk/wv, cur) on one `cur`, and
// build_ffn hands gate/up the same input. Each GEMV re-quantizes the
// activation to int8 first, so a layer emits 7 quantizer launches where 4
// would do — 112 instead of 64 per token on a 16-layer model.
//
// Soundness: a ggml graph_compute evaluates every tensor node once, so inside
// one graph_compute the value of a tensor is a function of the node, not of
// its device address (the graph allocator does reuse addresses between dead
// tensors — keying on the address would alias two activations; keying on the
// tensor *object* cannot). The backend therefore resets this entry at
// graph_compute entry (gaudi_quant_cache_reset) and keys on nothing else.
//
// The planes ride scratch()'s low half (see quant_cache_slot's note below).
namespace {

struct quant_cache_entry {
    const ggml_tensor * x      = nullptr;  // the activation's SSA identity
    uint32_t            k      = 0;
    uint32_t            n_tok  = 0;
    bool                affine = false;  // which quantizer variant wrote it
    uint64_t            x_q    = 0;
    uint64_t            x_d    = 0;
    uint64_t            x_s    = 0;  // block sums (affine types only)
    // h266: the packed blk128 activation plane for this same activation, so
    // q/k/v (one `cur`, one quantize) also share one 32x-expanded copy instead
    // of re-reading and re-uploading it. 0 = not produced (natural readers).
    uint64_t            x_q_blk = 0;
};

quant_cache_entry quant_cache_state;

bool quant_cache_on() {
    // default ON; "0" is the same-binary A/B (env_on() would treat "0" as on).
    // Read once: getenv walks the environment (~1 us here) and this is on the
    // per-MUL_MAT path -- h31 measured the same cache on D4 at ~1 % of decode.
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_D6");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

bool quant_cache_matches(const ggml_tensor * x, uint32_t k, uint32_t n_tok, bool affine) {
    const quant_cache_entry & c = quant_cache_state;
    return c.x == x && c.k == k && c.n_tok == n_tok && c.affine == affine && c.x_q != 0;
}

// h31 item 0: h30's hanging form, as a probe. GGML_GAUDI_D6_SLOT=1 gives the
// cached planes their own launcher allocation (the exact code that hung under
// -nkvo 1) instead of scratch()'s low half; =2 keys that allocation by the
// exact plane size, so the hidden and ffn activation shapes get distinct
// buffers (h31: the shared 1 MiB slot aliases them and the dependency tracker
// then serializes the two shapes' quantizers against each other's GEMVs).
bool quant_cache_slot_on() {
    const char * v = getenv("GGML_GAUDI_D6_SLOT");
    return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
}

bool quant_cache_slot_per_shape() {
    const char * v = getenv("GGML_GAUDI_D6_SLOT");
    return v != nullptr && strcmp(v, "2") == 0;
}

// The slot: [x_q | x_d | x_s] with 64 B aligned planes, rounded up to 1 MiB so
// a model's two activation shapes share one driver allocation instead of
// minting a 768 MiB page each (the repack arena's lesson, M3).
uint64_t quant_cache_slot(ggml::gaudi::launcher & l, size_t xq_bytes, size_t xd_bytes, bool affine) {
    const size_t xd_off = (xq_bytes + 63) & ~(size_t) 63;
    const size_t exact  = xd_off + xd_bytes + (affine ? xd_bytes : 0);
    const size_t need   = (exact + 0xFFFFF) & ~(size_t) 0xFFFFF;
    // per-shape: the slot tag carries the exact size, so each shape gets its
    // own driver allocation
    const uint32_t tag =
        quant_cache_slot_per_shape() ? (uint32_t) (0xD60000u + ((exact >> 6) & 0xFFFu)) : 0xD6u;
    const uint64_t slot = l.scratch_slot(tag, need);
    if (slot == 0) {
        return 0;
    }
    return slot;
}

void quant_cache_store(const ggml_tensor * x, uint32_t k, uint32_t n_tok, bool affine, uint64_t x_q,
                       uint64_t x_d, uint64_t x_s) {
    quant_cache_state.x      = x;
    quant_cache_state.k      = k;
    quant_cache_state.n_tok  = n_tok;
    quant_cache_state.affine = affine;
    quant_cache_state.x_q    = x_q;
    quant_cache_state.x_d    = x_d;
    quant_cache_state.x_s    = x_s;
    quant_cache_state.x_q_blk = 0;  // a new activation invalidates the packed copy
}

// The planes ride the quantizer's existing size-keyed scratch() buffer, low
// half.
//
// They must not ride the rotation (use_hi): the cache outlives the op, and the
// other half is where the next same-size quantizer writes. batch_war_ already
// orders a later same-size writer behind the GEMV reading this half in batch
// mode, and the non-batch path is synchronous.
//
// Why not a dedicated allocation (h30 measured, do not retry blind): a separate
// `scratch_slot` buffer for the planes -- 1 MiB, 64 KiB, or split per plane --
// hangs the device on a CS timeout under `-nkvo 1` (1B Q8_0 tg16 and 27B Q4_0
// both, first decode graph), while the identical code on the size-keyed
// scratch buffers runs. The extra 768 MiB allocation is the only difference.
// h31 should find out why before reintroducing one.

}  // namespace

void gaudi_quant_cache_reset() {
    // the key is per-graph; the buffers are the launcher's and survive
    quant_cache_state.x      = nullptr;
    quant_cache_state.x_q    = 0;
    quant_cache_state.x_d    = 0;
    quant_cache_state.x_s    = 0;
    quant_cache_state.x_q_blk = 0;
}

// ---------------------------------------------------------------------------
// D4 — gate and up as one GEMV launch
//
// build_ffn hands ffn_up and ffn_gate the same activation, in that order
// (llama-graph.cpp: build_lora_mm(up, cur), then build_lora_mm(gate, cur)), so
// after D6 they already share one quantize — but they are still two launches
// on the same work-item axis: two descriptor builds, two cross-queue fan-outs
// and two dependency edges per layer. One launch over 2 * nrb work items
// (index-space dim0: [0, nrb) is up, [nrb, 2*nrb) is gate) removes one of
// each. The kernel is kernels/gemv_q8_0_lanes_gu_gaudi2.c, its own ELF.
//
// The pairing defers exactly one dispatch: the up GEMV is held, and the very
// next node either fuses (it is the gate) or flushes the held launch first, so
// no op can consume the up output in between. gaudi_d4_flush() covers the
// graph boundary; the graph never ends with a held op.
//
// Opt-in (GGML_GAUDI_D4=1) until it is measured: the mock launcher has no CPU
// implementation for the fused kernel, so the stub's text reference must not
// take this path.
namespace {

struct d4_pending {
    bool                           armed = false;
    int                            half  = 0;  // 1 = up, 2 = gate
    ggml::gaudi::gaudi_launch_desc d     = {};  // the held projection launch
    const ggml_tensor *            x     = nullptr;
    const ggml_tensor *            w     = nullptr;
    const ggml_tensor *            dst   = nullptr;  // the held output (h33 dump oracle)
    uint32_t                       n = 0, k = 0, n_tok = 0;
};

d4_pending d4_state;

bool d4_on() {
    // read once: this runs for every quantized GEMV dispatch, and a per-dispatch
    // getenv measured ~1 % on prefill (3584 dispatches per pp32 iteration).
    // Shipped ON (h31: 1B Q8_0 tg16 86.8 -> 89.1, prefill +0.5 %, bit-exact);
    // "0" is the same-binary A/B.
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_D4");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

// h33: the Q4_0 half of D4 (the 27B's ffn gate+up pair). Same pairing, same
// hold, kernel gemv_q4_0_lanes_gu (the K26 zero-point body).
//
// Shipped ON (h39). The h33 blocker was the arena's hash collision, not this
// pair: the batch carrier ran one layer's command buffer for another, which is
// why the same binary produced two different 16-token texts and no carrier
// knob changed it. With the arena fixed in h38 (every lane through a full
// avalanche finalizer + a byte comparison on every hit) the pair is exact in
// both carriers: d4chk 0/129, the 1B Q8_0 pair 49/49, an in-run byte-identical
// text gate, and 27B determinism 8/8 with it enabled. Measured worth on the
// 27B Q4_0: pp32 65.18 -> 66.65 (+2.5 %), tg16 9.09 -> 9.28 (+1.2 %).
// "GGML_GAUDI_D4_Q4=0" is the same-binary A/B.
bool d4_q4_on() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q4");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

// h104 item 2: the affine Q4_K gate/up pair (gemv_q4_k_lanes_gu). Q4_K is the
// first affine type with a decode GEMV pair; Q5_K's pair is h112's
// (gemv_q5_k_lanes_gu) and the >= 4-column prefill tile stays two-launch.
//
// Shipped ON (h104's card A/B, dev build 79a6b5eb2): 1B Q4_K_M tg16
// 83.10 -> 84.69 (+1.91 %), repeated +1.29 % and, in the reversed arm order,
// +1.64 % — the prefill cells are flat once the arm order is reversed
// (pp32 +2.75 % with shipped-first collapses to +0.63 % with pair-first, so
// prefill was an order artifact, and the mechanism excludes it anyway: only
// n_tok < 4 fuses). The pair is bit-identical to two launches: determinism 8/8
// with the same hash on both arms, sim 15/15 including five pair cases.
// "GGML_GAUDI_D4_Q4K=0" is the same-binary A/B. Read once — this sits on the
// per-dispatch path.
bool d4_q4k_on() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q4K");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

// h112: the affine Q5_K gate/up pair (gemv_q5_k_lanes_gu).
//
// Shipped ON (h112's card A/B, dev build b78104d81): 1B Q5_K_M -nkvo 0
// tg16 81.18 -> 83.11 t/s (+2.38 %) and, in the reversed arm order,
// 81.52 -> 83.11 (+1.95 %); pp32 +0.52 % / +0.43 % (flat within the known
// ~2 % prefill arm-order bias). Engagement: 290 ggml_gemv_q5_k_lanes_gu
// launches under GGML_GAUDI_Q8_TRACE. Text bit-identical to two launches,
// MUL_MAT 532/532, determinism 8/8 re-baselined in session.
// "GGML_GAUDI_D4_Q5K=0" is the same-binary A/B. Read once — this sits on the
// per-dispatch path.
bool d4_q5k_on() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q5K");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

// h35 item 0: which ELF the Q4_0 pair launches. The shipped kernel is the
// precomputed-offset body; the walk variant (gemv_q4_0_lanes_guw) is the A/B
// for the local-memory spill that makes the pair wrong on a layer set which
// moves with the allocation layout. Read once: this is on the per-dispatch
// path, and an env read here measured ~1 % of prefill.
const char * d4_q4_kernel_name() {
    static const char * name = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q4_KERNEL");
        return v != nullptr && v[0] != 0 ? v : "ggml_gemv_q4_0_lanes_gu";
    }();
    return name;
}

// h161: which ELF the Q8_0 pair (V+K and up+gate) launches. The shipped kernel
// rebuilds the activation coordinate every j step; the hoist variant
// (gemv_q8_0_lanes_gu_hoist) walks it, 38 -> 30 cycle-words on the same binder.
// Read once, for the same reason as the q4 knob above.
const char * d4_q8_kernel_name() {
    static const char * name = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q8_KERNEL");
        return v != nullptr && v[0] != 0 ? v : "ggml_gemv_q8_0_lanes_gu";
    }();
    return name;
}

bool d4_named(const ggml_tensor * t, const char * name) {
    return t != nullptr && t->name[0] != '\0' && strstr(t->name, name) != nullptr;
}

// Which half of the pair is this? 0 = neither. `ffn_out` must not match.
int d4_half(const ggml_tensor * t) {
    if (d4_named(t, "ffn_up")) {
        return 1;
    }
    if (d4_named(t, "ffn_gate")) {
        return 2;
    }
    return 0;
}

// Is dst the other half of the held projection, on the same activation? Cheap
// on purpose: it runs for every dispatch while an op is held. The cgraph order
// is gate-before-up (the DFS reaches silu(gate) before up through SWIGLU's
// src0/src1), but the pair is recognised in either order.
bool d4_pairs(const ggml_tensor * dst) {
    if (!d4_state.armed || dst->op != GGML_OP_MUL_MAT || dst->src[0] == nullptr || dst->src[1] == nullptr) {
        return false;
    }
    const int half = d4_half(dst);
    return half != 0 && half != d4_state.half && dst->src[1] == d4_state.x &&
           dst->src[0]->type == d4_state.w->type && (uint32_t) dst->src[0]->ne[0] == d4_state.k &&
           (uint32_t) dst->src[0]->ne[1] == d4_state.n && (uint32_t) dst->src[1]->ne[1] == d4_state.n_tok;
}

// h89: V and K are the same GEMV on the same activation and they are ADJACENT
// in the graph (Q, ROPE(Q), V, K, ROPE(K)). The three-output q/k/v form from
// the h89 plan is NOT expressible with a one-node hold: ROPE(Q) consumes Q's
// own output between Q and V, so a held Q would have to survive a consumer.
// V+K is the form that fits, and the shipped D4 pair kernel is already generic
// over "two projections of one activation" (proj = rb >= nrb, one row0, one
// b-loop), so the pair reuses ggml_gemv_q8_0_lanes_gu with NO new ELF: slot a
// = V, slot b = K. Its VLM is the shipped, bit-exact one (h34 49/49), so no
// new gate is needed.
//
// Shipped default ON since h149 (h145 measured 1B Q8_0 tg16 +3.19-3.70 % at
// BATCH=0, +1.20-2.42 % on the batch carrier). The h89 gate (1B Q8_0 tg16
// >= 92) is what the opt-in form was waiting on; h149's record is the current
// one. "=0" is the same-binary A/B.
d4_pending vk_state;

bool vk_on() {
    static const bool on = [] {
        // h149: default ON on the q8_0 carrier (h145: 1B Q8_0 tg16
        // +3.19-3.70 % with BATCH=0, +1.20-2.42 % on the shipped batch
        // carrier; pp32 flat, text identical, 112 fused trace lines vs 0).
        // The off arm is "=0". An EMPTY assignment is ON too: docker-compose
        // always sets the variable (${GGML_GAUDI_D4_VK:-}), so "unset" is
        // unreachable inside the container and an empty value is the default.
        // This matches the shipped default-on precedent (d4_q5k_on).
        const char * v = getenv("GGML_GAUDI_D4_VK");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

int vk_half(const ggml_tensor * t) {
    if (d4_named(t, "Vcur")) {
        return 1;
    }
    if (d4_named(t, "Kcur")) {
        return 2;
    }
    return 0;
}

bool vk_pairs(const ggml_tensor * dst) {
    if (!vk_state.armed || dst->op != GGML_OP_MUL_MAT || dst->src[0] == nullptr || dst->src[1] == nullptr) {
        return false;
    }
    const int half = vk_half(dst);
    return half != 0 && half != vk_state.half && dst->src[1] == vk_state.x &&
           dst->src[0]->type == vk_state.w->type && (uint32_t) dst->src[0]->ne[0] == vk_state.k &&
           (uint32_t) dst->src[0]->ne[1] == vk_state.n && (uint32_t) dst->src[1]->ne[1] == vk_state.n_tok;
}

// h266: is this Q4_0 MUL_MAT dispatch on the block-128 body/plane
// (gemv_q4_0_blk128shuf)? That body consumes a 512-row-item weight permutation
// and a 32x packed activation plane; the >= 4-column prefill tile and the D4
// gate/up pair consume the natural plane. Two readers of one tensor is the
// shared-w_q conflict the second plane map resolves.
//
// Decode-only: the body has no per-column packed-activation stride, so n_tok
// must be 1 (the prefill tile owns >= 4; 2..3 columns keep the natural body).
// The mock/stub CPU-compiles a fixed kernel set and has no blk128 arithmetic,
// so real_device() is required.
//
// OPT-IN until the card gate: the shipped default stays gemv_q4_0_zp and the
// blk128 body is selected only by naming it here. The flip to default is its
// own commit after the same-binary A/B and determinism pass.
//
// h275: the token-count term is split off so graph entry can ask the same
// question without a token count (`q4_blk128_eligible`, below); this wrapper
// keeps the lazy dispatch bit-identical.
bool q4_blk128_selected(uint32_t n_tok, const ggml_tensor * dst, bool real_device) {
    return n_tok == 1 && ggml::gaudi::q4_blk128_eligible(dst, real_device);
}

}  // namespace

namespace ggml::gaudi {

// h275: the seam half of q4_blk128_selected — everything except `n_tok == 1`.
// The body is decode-only, but the *weight plane* it reads is the same for
// every token count, so the graph-entry prewarm can build it for a prefill node
// without changing what that dispatch launches.
bool q4_blk128_eligible(const ggml_tensor * dst, bool real_device) {
    if (!real_device) {
        return false;
    }
    // the D4 pair launches its own natural-plane kernel over the held ffn
    // halves, so an ffn_up/ffn_gate dispatch that D4 will hold or fuse must
    // never build the blk128 plane (the fused descriptor takes both halves'
    // w_q from the dispatch that selected the plane)
    if (d4_on() && d4_q4_on() && d4_half(dst) != 0) {
        return false;
    }
    static const char * seam = getenv("GGML_GAUDI_Q4_KERNEL");
    return seam != nullptr && strcmp(seam, "ggml_gemv_q4_0_blk128shuf") == 0;
}

}  // namespace ggml::gaudi

bool gaudi_vk_flush(ggml::gaudi::launcher & l) {
    if (!vk_state.armed) {
        return true;
    }
    vk_state.armed = false;
    return l.launch(vk_state.d) == 0;
}

bool gaudi_d4_flush(ggml::gaudi::launcher & l) {
    if (!d4_state.armed) {
        return true;
    }
    d4_state.armed = false;
    return l.launch(d4_state.d) == 0;
}

namespace {

// h33 diagnostic: the same first words as DUMP_GEMV, as raw bits, so a
// fused-vs-two-launch A/B can see a 1-ulp difference (%.6f cannot).
void dump_gemv_hex(const ggml_tensor * out, const float * v, const float * xv) {
    uint32_t b[8] = {}, xb[4] = {};
    memcpy(b, v, sizeof(b));
    memcpy(xb, xv, sizeof(xb));
    GGML_LOG_INFO("ggml-gaudi: DUMP_GEMV_HEX %s x %08x %08x %08x %08x | "
                  "out %08x %08x %08x %08x %08x %08x %08x %08x\n",
                  out->name, xb[0], xb[1], xb[2], xb[3], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
}

// h33 diagnostic: a full-tensor FNV-1a hash of an op's output, so a
// fused-vs-two-launch A/B can locate the FIRST differing op bit-exactly.
const char * dump_gemv_hash(const ggml_tensor * out) {
    static thread_local std::vector<uint8_t> buf;
    const size_t n = ggml_nbytes(out);
    buf.resize(n);
    ggml_backend_tensor_get(out, buf.data(), 0, n);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ buf[i]) * 1099511628211ull;
    }
    static thread_local char line[96];
    snprintf(line, sizeof(line), "ggml-gaudi: DUMP_GEMV_HASH %s %016llx\n", out->name,
             (unsigned long long) h);
    return line;
}

// The fused descriptor: the gate dispatch's activation planes (identical bytes
// to the held up dispatch's — same tensor, same quantizer) + the held op's repack
// of the up weight + this op's repack of the gate weight + both output views.
// h33: `wq_n` is the weight plane's element count (n_pad*k for Q8_0,
// n_pad*k/2 for Q4_0) and `kernel_name` selects the matching gu ELF.
bool d4_launch_fused(ggml::gaudi::launcher & l, const d4_pending & held_state, const ggml_tensor * cur_dst,
                     int cur_half, uint64_t x_q, uint64_t x_d, uint64_t cur_q, uint64_t cur_d, uint32_t k,
                     uint32_t n_tok, uint32_t nb, uint32_t n_pad, uint32_t nrb, uint32_t wq_n,
                     const char * kernel_name, const char * tag) {
    // the held descriptor is the plain GEMV: { x_q, x_d, w_q, w_d, out }
    const ggml::gaudi::gaudi_launch_desc & held = held_state.d;
    if (held.n_inputs != 4 || held.n_outputs != 1) {
        return false;
    }
    // the kernel slots are a = up, b = gate; `held` and `cur` fill them in
    // whichever order the graph visited them
    const bool                           cur_is_up = cur_half == 1;
    const ggml::gaudi::gaudi_tensor_view cur_wq    = { cur_q, { wq_n, 0, 0, 0, 0 }, 1, {} };
    const ggml::gaudi::gaudi_tensor_view cur_wd    = { cur_d, { n_pad, nb, 0, 0, 0 }, 2, {} };
    const ggml::gaudi::gaudi_tensor_view cur_out   = gaudi_tensor_view(cur_dst, l.device_fd());
    ggml::gaudi::gaudi_launch_desc       f         = {};
    f.kernel_name    = kernel_name;
    f.index_space[0] = 2 * nrb;  // [0, nrb) = up, [nrb, 2*nrb) = gate
    f.index_space[1] = n_tok;
    f.tensors[0]     = { x_q, { k, n_tok, 0, 0, 0 }, 1, {} };
    f.tensors[1]     = { x_d, { nb, n_tok, 0, 0, 0 }, 4, {} };
    f.tensors[2]     = cur_is_up ? cur_wq : held.tensors[2];   // w_q, up
    f.tensors[3]     = cur_is_up ? cur_wd : held.tensors[3];   // w_d, up
    f.tensors[4]     = cur_is_up ? held.tensors[2] : cur_wq;   // w_q, gate
    f.tensors[5]     = cur_is_up ? held.tensors[3] : cur_wd;   // w_d, gate
    f.tensors[6]     = cur_is_up ? cur_out : held.tensors[4];  // out, up
    f.tensors[7]     = cur_is_up ? held.tensors[4] : cur_out;  // out, gate
    f.n_inputs       = 6;
    f.n_outputs      = 2;
    if (env_on("GGML_GAUDI_OP_TRACE")) {
        fprintf(stderr, "[gaudi-d4] fused %s K %u n_tok %u nrb %u x_q 0x%llx\n", tag, k, n_tok, nrb,
                (unsigned long long) x_q);
    }
    // h35 item 0: GGML_GAUDI_D4_Q4_CHECK=2 drains everything launched so far
    // BEFORE the fused launch. This check always runs the fused kernel first
    // and the two single references after it, so an ordering edge missing on
    // the fused launch's activation would make the fused op read stale bytes
    // while the references read the final ones -- indistinguishable, from
    // inside the check, from "the fused kernel is wrong". Drained first, both
    // read the same bytes by construction.
    static const bool d4_check_sync = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q4_CHECK");
        return v != nullptr && v[0] == '2' && v[1] == '\0';
    }();
    if (d4_check_sync) {
        l.synchronize();
    }
    const bool ok = l.launch(f) == 0;
    // h34 item 0: the only alignment-free way to ask "is the fused kernel the
    // same arithmetic as the two shipped kernels?" -- run all three on this
    // dispatch's operands, into separate buffers, and compare bitwise. The
    // log-order oracles cannot answer it: the two arms schedule different
    // graph splits, so dump occurrence k is not the same graph in both.
    //
    // h35 adds the two controls h34 lacked, in the same dispatch and inside
    // the same pass (one scratch allocation, five slices):
    //   ctl  the single kernel run TWICE into different buffers -- it must be
    //        bit-identical, else the comparator or the scratch slices are the
    //        variable;
    //   frun the FUSED kernel run again, later in the pass, into fresh
    //        buffers -- if this differs from the real fused output, the first
    //        fused launch read data not yet written (a carrier edge, not a
    //        kernel defect), because the second one is ordered after
    //        everything the first could have missed.
    static const bool d4_check_on = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q4_CHECK");
        return v != nullptr && v[0] != '\0';
    }();
    // h37 item 0 is its own arm: an 8-record descriptor for the single kernel
    // leaves its mail parameters unbound, so the kernel cannot publish and a
    // batch pass waiting on that op's word would time out. CHECK=3 runs it and
    // is expected to be paired with GGML_GAUDI_BATCH=0; the default check
    // (CHECK=1) does not issue it at all.
    static const bool d4_check_s8 = [] {
        const char * v = getenv("GGML_GAUDI_D4_Q4_CHECK");
        return v != nullptr && v[0] == '3' && v[1] == '\0';
    }();
    if (ok && d4_check_on && held_state.dst != nullptr) {
        const ggml_tensor * up_t   = cur_is_up ? cur_dst : held_state.dst;
        const ggml_tensor * gate_t = cur_is_up ? held_state.dst : cur_dst;
        const size_t        bytes  = (size_t) ggml_nbytes(up_t);
        if (bytes != 0 && ggml_nbytes(gate_t) == bytes) {
            const uint64_t pool = l.scratch((d4_check_s8 ? 12 : 11) * bytes + 0x10000);
            if (pool != 0) {
                // [0] single up ref   [1] single gate ref   [2] single up again
                // [3] fused re-run up [4] fused re-run gate  [5] proj-0 + up data
                // [6] proj-0 + gate data                     [7] proj-1 + up data
                // [8] proj-0 + up data written by the p1u probe (ignored)
                // [9] dup operands out_a  [10] dup operands out_b (h36 control)
                // [11] the single kernel under an 8-record descriptor (h37)
                const uint64_t va = pool;
                const uint64_t vb = pool + bytes;
                const uint64_t vc = pool + 2 * bytes;
                const uint64_t vd = pool + 3 * bytes;
                const uint64_t ve = pool + 4 * bytes;
                const uint64_t f0 = pool + 5 * bytes;
                const uint64_t f1 = pool + 6 * bytes;
                const uint64_t f2 = pool + 7 * bytes;
                const uint64_t f3 = pool + 8 * bytes;
                const uint64_t da = pool + 9 * bytes;
                const uint64_t db = pool + 10 * bytes;
                const uint64_t s8a = pool + 11 * bytes;
                const bool     q4 = strstr(kernel_name, "q4_0") != nullptr;
                auto out_view = [](const ggml_tensor * t, uint64_t addr) {
                    return ggml::gaudi::gaudi_tensor_view{
                        addr, { (uint32_t) t->ne[0], (uint32_t) t->ne[1], 0, 0, 0 }, 4, {}
                    };
                };
                auto single = [&](const ggml_tensor * t, uint32_t wq_i, uint32_t wd_i, uint64_t addr) {
                    ggml::gaudi::gaudi_launch_desc s = {};
                    s.kernel_name    = q4 ? "ggml_gemv_q4_0_zp" : "ggml_gemv_q8_0_lanes";
                    s.index_space[0] = nrb;
                    s.index_space[1] = n_tok;
                    s.tensors[0]     = f.tensors[0];
                    s.tensors[1]     = f.tensors[1];
                    s.tensors[2]     = f.tensors[wq_i];
                    s.tensors[3]     = f.tensors[wd_i];
                    s.tensors[4]     = out_view(t, addr);
                    s.n_inputs       = 4;
                    s.n_outputs      = 1;
                    return s;
                };
                const ggml::gaudi::gaudi_launch_desc a  = single(up_t, 2, 3, va);
                const ggml::gaudi::gaudi_launch_desc b  = single(gate_t, 4, 5, vb);
                const ggml::gaudi::gaudi_launch_desc a2 = single(up_t, 2, 3, vc);
                // the fused re-run: slot 6 is "up", slot 7 is "gate"
                ggml::gaudi::gaudi_launch_desc fr = f;
                fr.tensors[6] = out_view(up_t, vd);
                fr.tensors[7] = out_view(gate_t, ve);
                // projection 0 alone, up data (index space [0, nrb))
                ggml::gaudi::gaudi_launch_desc p0u = f;
                p0u.index_space[0] = nrb;
                p0u.tensors[6]     = out_view(up_t, f0);
                // projection 0 alone, GATE data in the proj-0 slots
                ggml::gaudi::gaudi_launch_desc p0g = p0u;
                p0g.tensors[2] = f.tensors[4];
                p0g.tensors[3] = f.tensors[5];
                p0g.tensors[6] = out_view(gate_t, f1);
                // projection 1 alone: UP data in the proj-1 slots. Projection
                // 0 still runs (it owns the low half of the index space) and
                // writes into an ignored slice.
                ggml::gaudi::gaudi_launch_desc p1u = f;
                p1u.tensors[4] = f.tensors[2];
                p1u.tensors[5] = f.tensors[3];
                p1u.tensors[6] = out_view(up_t, f3);
                p1u.tensors[7] = out_view(up_t, f2);
                // h36 item 0 step 0: the duplicate-operand control. Both
                // projections point at the SAME (up) weight plane and both
                // write scratch, so a correct launch returns two bit-identical
                // outputs. The single kernel never exercises the second-half
                // binding, so a nonzero `dup bad` names the launcher's pair
                // slot mapping rather than the kernel's arithmetic. Its first
                // half is also compared against the single up reference: with
                // both halves on the up plane the pair must reproduce it.
                ggml::gaudi::gaudi_launch_desc dup = f;
                dup.tensors[4] = f.tensors[2];
                dup.tensors[5] = f.tensors[3];
                dup.tensors[6] = out_view(up_t, da);
                dup.tensors[7] = out_view(up_t, db);
                // h37 item 0: the single kernel under an 8-record descriptor.
                // Its ELF has 8 tensor parameters -- the 5 data records plus
                // three mail/publish records at 5-7 -- while the launcher
                // normally binds only the 5 data records. Declaring 7 inputs +
                // 1 output makes the launch form carry eight records, the same
                // total the pair's 6+2 has, with the same operand records in
                // 0-4. The trailing records are empty: in per-op mode that is
                // exactly what the single's own mail parameters hold, so this
                // arm is run with GGML_GAUDI_BATCH=0 (a bound mailbox would
                // make the single kernel publish from the pair's layout).
                ggml::gaudi::gaudi_launch_desc s8 = a;
                s8.tensors[4] = out_view(up_t, s8a);
                s8.tensors[5] = {};
                s8.tensors[6] = {};
                s8.tensors[7] = {};
                s8.n_inputs   = 7;
                s8.n_outputs  = 1;
                const bool ok_s8 = !d4_check_s8 || l.launch(s8) == 0;
                if (l.launch(a) == 0 && l.launch(b) == 0 && l.launch(a2) == 0 && l.launch(fr) == 0 &&
                    l.launch(p0u) == 0 && l.launch(p0g) == 0 && l.launch(p1u) == 0 && l.launch(dup) == 0 &&
                    ok_s8 && l.synchronize() == 0) {
                    const size_t       nf = bytes / sizeof(float);
                    std::vector<float> vf(nf), vg(nf);
                    std::vector<float> ra(nf), rb(nf), rc(nf), rd(nf), re(nf), r0(nf), r1(nf), r2(nf);
                    std::vector<float> rda(nf), rdb(nf);
                    ggml_backend_tensor_get(up_t, vf.data(), 0, bytes);
                    ggml_backend_tensor_get(gate_t, vg.data(), 0, bytes);
                    l.read_bytes(va, ra.data(), bytes);
                    l.read_bytes(vb, rb.data(), bytes);
                    l.read_bytes(vc, rc.data(), bytes);
                    l.read_bytes(vd, rd.data(), bytes);
                    l.read_bytes(ve, re.data(), bytes);
                    l.read_bytes(f0, r0.data(), bytes);
                    l.read_bytes(f1, r1.data(), bytes);
                    l.read_bytes(f2, r2.data(), bytes);
                    l.read_bytes(da, rda.data(), bytes);
                    l.read_bytes(db, rdb.data(), bytes);
                    std::vector<float> r8(nf);
                    if (d4_check_s8) {
                        l.read_bytes(s8a, r8.data(), bytes);
                    }
                    auto cmp = [nf](const std::vector<float> & x, const std::vector<float> & y,
                                    size_t & bad, float & mx) {
                        bad = 0;
                        mx  = 0.0f;
                        for (size_t i = 0; i < nf; i++) {
                            if (memcmp(&x[i], &y[i], sizeof(float)) != 0) {
                                bad++;
                                const float d = fabsf(x[i] - y[i]);
                                if (d > mx) {
                                    mx = d;
                                }
                            }
                        }
                    };
                    size_t bu = 0, bg = 0, bc = 0, br = 0, bs = 0;
                    float  mu = 0.0f, mg = 0.0f, mc = 0.0f;
                    cmp(vf, ra, bu, mu);   // fused up   vs single up
                    cmp(vg, rb, bg, mg);   // fused gate vs single gate
                    cmp(ra, rc, bc, mc);   // single up  vs single up again (control)
                    size_t bu2 = 0, bg2 = 0, br2 = 0, bs2 = 0;
                    float  mu2 = 0.0f, mg2 = 0.0f;
                    cmp(vf, rd, bu2, mu2);  // fused re-run vs the real fused (up)
                    cmp(vg, re, bg2, mg2);  // ... gate
                    br = bu2 > bg2 ? bu2 : bg2;
                    cmp(vf, rb, bs2, mu2);  // fused up vs the GATE ref (slot swap?)
                    cmp(vg, ra, br2, mg2);  // fused gate vs the UP ref
                    bs = bs2 < br2 ? bs2 : br2;  // both halves swapped
                    size_t b0 = 0, b1 = 0, b2 = 0;
                    cmp(r0, ra, b0, mu2);   // proj-0 code, up data   vs single up
                    cmp(r1, rb, b1, mg2);   // proj-0 code, gate data vs single gate
                    cmp(r2, ra, b2, mu2);   // proj-1 code, up data   vs single up
                    size_t bdup = 0, bdupr = 0;
                    float  mdup = 0.0f;
                    cmp(rda, rdb, bdup, mdup);  // the two halves on the same plane
                    cmp(rda, ra, bdupr, mdup);  // dup half vs the single reference
                    size_t b8 = 0;
                    float  m8 = 0.0f;
                    if (d4_check_s8) {
                        cmp(r8, ra, b8, m8);  // h37: single under 8 records vs its 5-record ref
                    }
                    // h35: ONE host search, for the first failing pair of the
                    // process. It recomputes the kernel's exact arithmetic on
                    // every row of both weight planes from the ORIGINAL Q4_0
                    // tensors and the quantized activation, then reports which
                    // row of which plane produced the fused output's first
                    // element. The 4-row reference already proved the single
                    // kernel right and the fused one wrong; this says what the
                    // fused kernel actually read.
                    // h35: the descriptor the launcher was handed, slot by
                    // slot, beside the single reference's. Three structurally
                    // different pair ELFs compute the SAME wrong output, and
                    // the single kernel is bit-exact on the very operands the
                    // pair carries, so the question is now what the pair's
                    // 8-tensor descriptor encodes. Printed once, for the first
                    // failing pair.
                    static bool d4_desc_done = false;
                    if (bu != 0 && !d4_desc_done) {
                        d4_desc_done = true;
                        fprintf(stderr, "[gaudi-d4desc] fused %u+%u: "
                                        "0 %llx {%u,%u,%u} e%u | 1 %llx {%u,%u,%u} e%u | "
                                        "2 %llx {%u,%u,%u} e%u | 3 %llx {%u,%u,%u} e%u | "
                                        "4 %llx {%u,%u,%u} e%u | 5 %llx {%u,%u,%u} e%u | "
                                        "6 %llx {%u,%u,%u} e%u | 7 %llx {%u,%u,%u} e%u\n",
                                f.n_inputs, f.n_outputs,
                                (unsigned long long) f.tensors[0].device_addr, f.tensors[0].dims[0], f.tensors[0].dims[1], f.tensors[0].dims[2], f.tensors[0].element_size,
                                (unsigned long long) f.tensors[1].device_addr, f.tensors[1].dims[0], f.tensors[1].dims[1], f.tensors[1].dims[2], f.tensors[1].element_size,
                                (unsigned long long) f.tensors[2].device_addr, f.tensors[2].dims[0], f.tensors[2].dims[1], f.tensors[2].dims[2], f.tensors[2].element_size,
                                (unsigned long long) f.tensors[3].device_addr, f.tensors[3].dims[0], f.tensors[3].dims[1], f.tensors[3].dims[2], f.tensors[3].element_size,
                                (unsigned long long) f.tensors[4].device_addr, f.tensors[4].dims[0], f.tensors[4].dims[1], f.tensors[4].dims[2], f.tensors[4].element_size,
                                (unsigned long long) f.tensors[5].device_addr, f.tensors[5].dims[0], f.tensors[5].dims[1], f.tensors[5].dims[2], f.tensors[5].element_size,
                                (unsigned long long) f.tensors[6].device_addr, f.tensors[6].dims[0], f.tensors[6].dims[1], f.tensors[6].dims[2], f.tensors[6].element_size,
                                (unsigned long long) f.tensors[7].device_addr, f.tensors[7].dims[0], f.tensors[7].dims[1], f.tensors[7].dims[2], f.tensors[7].element_size);
                        fprintf(stderr, "[gaudi-d4desc] single 4+1: "
                                        "0 %llx {%u,%u,%u} e%u | 1 %llx {%u,%u,%u} e%u | "
                                        "2 %llx {%u,%u,%u} e%u | 3 %llx {%u,%u,%u} e%u | "
                                        "4 %llx {%u,%u,%u} e%u\n",
                                (unsigned long long) a.tensors[0].device_addr, a.tensors[0].dims[0], a.tensors[0].dims[1], a.tensors[0].dims[2], a.tensors[0].element_size,
                                (unsigned long long) a.tensors[1].device_addr, a.tensors[1].dims[0], a.tensors[1].dims[1], a.tensors[1].dims[2], a.tensors[1].element_size,
                                (unsigned long long) a.tensors[2].device_addr, a.tensors[2].dims[0], a.tensors[2].dims[1], a.tensors[2].dims[2], a.tensors[2].element_size,
                                (unsigned long long) a.tensors[3].device_addr, a.tensors[3].dims[0], a.tensors[3].dims[1], a.tensors[3].dims[2], a.tensors[3].element_size,
                                (unsigned long long) a.tensors[4].device_addr, a.tensors[4].dims[0], a.tensors[4].dims[1], a.tensors[4].dims[2], a.tensors[4].element_size);
                    }
                    static bool d4_ref_done = false;
                    if (bu != 0 && !d4_ref_done && up_t->src[0] != nullptr && gate_t->src[0] != nullptr &&
                        up_t->src[0]->type == GGML_TYPE_Q4_0 && gate_t->src[0]->type == GGML_TYPE_Q4_0) {
                        d4_ref_done = true;
                        const int kk  = (int) up_t->src[0]->ne[0];
                        const int nbb = kk / 32;
                        if (kk == (int) k && nbb > 0) {
                            std::vector<int8_t> xq((size_t) kk * n_tok);
                            std::vector<float>  xd((size_t) nbb * n_tok);
                            const bool okx = l.read_bytes(f.tensors[0].device_addr, xq.data(), xq.size()) &&
                                             l.read_bytes(f.tensors[1].device_addr, xd.data(),
                                                          xd.size() * sizeof(float));
                            if (okx) {
                                const ggml_tensor * wp[2] = { up_t->src[0], gate_t->src[0] };
                                const float        tgt[2] = { vf[0], vg[0] };
                                for (int pi = 0; pi < 2; pi++) {
                                    const int  nn = (int) wp[pi]->ne[1];
                                    std::vector<uint8_t> plane((size_t) ggml_nbytes(wp[pi]));
                                    ggml_backend_tensor_get(wp[pi], plane.data(), 0, plane.size());
                                    std::vector<float> acc((size_t) nn);
                                    for (int r = 0; r < nn; r++) {
                                        double a = 0;
                                        for (int b = 0; b < nbb; b++) {
                                            const uint8_t * blk = &plane[((size_t) r * nbb + b) * 18];
                                            const float     dw  = ggml_fp16_to_fp32(*(const ggml_fp16_t *) blk);
                                            int             bs  = 0;
                                            for (int j = 0; j < 16; j++) {
                                                const uint8_t q = blk[2 + j];
                                                bs += ((int) (q & 0x0F) - 8) * (int) xq[b * 32 + j];
                                                bs += ((int) (q >> 4) - 8) * (int) xq[b * 32 + j + 16];
                                            }
                                            a += ((double) bs * (double) dw) * (double) xd[b];
                                        }
                                        acc[r] = (float) a;
                                    }
                                    // which row is closest to each arm's first element?
                                    size_t best_u = 0, best_g = 0;
                                    float  du_min = 1e30f, dg_min = 1e30f;
                                    for (int r = 0; r < nn; r++) {
                                        const float du = fabsf(acc[r] - vf[0]);
                                        const float dg = fabsf(acc[r] - vg[0]);
                                        if (du < du_min) { du_min = du; best_u = (size_t) r; }
                                        if (dg < dg_min) { dg_min = dg; best_g = (size_t) r; }
                                    }
                                    // a row shift is only real if the NEXT elements follow it
                                    const size_t nu = best_u + 2 < (size_t) nn ? best_u : 0;
                                    const size_t ng = best_g + 2 < (size_t) nn ? best_g : 0;
                                    fprintf(stderr, "[gaudi-d4ref] %s plane%d: up %.6g -> row %zu "
                                                    "(d %.3g, next %.3g %.3g | wrong-row %.3g) | gate %.6g -> row %zu "
                                                    "(d %.3g, next %.3g %.3g | wrong-row %.3g)\n",
                                            up_t->name, pi, (double) vf[0], best_u, (double) du_min,
                                            (double) fabsf(acc[nu + 1] - vf[1]),
                                            (double) fabsf(acc[nu + 2] - vf[2]),
                                            (double) fabsf(acc[1] - vf[1]),
                                            (double) vg[0], best_g, (double) dg_min,
                                            (double) fabsf(acc[ng + 1] - vg[1]),
                                            (double) fabsf(acc[ng + 2] - vg[2]),
                                            (double) fabsf(acc[1] - vg[1]));
                                }
                            }
                        }
                    }
                    // the first mismatching element of each pair, as raw bits:
                    // a 1-ulp difference, a scale factor and a stale buffer all
                    // read differently here, and %.3g cannot tell them apart.
                    size_t iu = nf, ig = nf;
                    for (size_t i = 0; i < nf && (iu == nf || ig == nf); i++) {
                        if (iu == nf && memcmp(&vf[i], &ra[i], sizeof(float)) != 0) {
                            iu = i;
                        }
                        if (ig == nf && memcmp(&vg[i], &rb[i], sizeof(float)) != 0) {
                            ig = i;
                        }
                    }
                    uint32_t ub = 0, ur = 0, gb = 0, gr = 0;
                    if (iu < nf) {
                        memcpy(&ub, &vf[iu], sizeof(float));
                        memcpy(&ur, &ra[iu], sizeof(float));
                    }
                    if (ig < nf) {
                        memcpy(&gb, &vg[ig], sizeof(float));
                        memcpy(&gr, &rb[ig], sizeof(float));
                    }
                    fprintf(stderr, "[gaudi-d4chk] %s/%s n %u nt %u: up bad %zu/%zu max %.3g | "
                                    "gate bad %zu max %.3g | ctl bad %zu | frun bad %zu | "
                                    "swap %zu | p0u %zu | p0g %zu | p1u %zu | dup bad %zu ref %zu | "
                                    "s8 bad %zu | "
                                    "up0 %08x/%08x | gate0 %08x/%08x | xq %llx wq %llx/%llx out %llx\n",
                            up_t->name, gate_t->name, (uint32_t) up_t->ne[0], n_tok, bu, nf,
                            (double) mu, bg, (double) mg, bc, br, bs, b0, b1, b2, bdup, bdupr, b8, ub, ur,
                            gb, gr, (unsigned long long) f.tensors[0].device_addr,
                            (unsigned long long) f.tensors[2].device_addr,
                            (unsigned long long) f.tensors[4].device_addr,
                            (unsigned long long) f.tensors[6].device_addr);
                }
            }
        }
    }
    if (ok && env_on("GGML_GAUDI_DUMP_GEMV") && held_state.dst != nullptr) {
        // h33 diagnostic: read the same first-8-float oracle the single-op
        // path prints, for BOTH projections, so a fused-vs-two-launch diff
        // separates a kernel arithmetic change from a downstream one.
        l.synchronize();
        float va[8] = {}, vb[8] = {}, xv[4] = {};
        ggml_backend_tensor_get(cur_dst, va, 0, sizeof(va));
        ggml_backend_tensor_get(held_state.dst, vb, 0, sizeof(vb));
        ggml_backend_tensor_get(cur_dst->src[1], xv, 0, sizeof(xv));
        const ggml_tensor * up_t   = cur_is_up ? cur_dst : held_state.dst;
        const ggml_tensor * gate_t = cur_is_up ? held_state.dst : cur_dst;
        const float * up_v         = cur_is_up ? va : vb;
        const float * gate_v       = cur_is_up ? vb : va;
        GGML_LOG_INFO("ggml-gaudi: DUMP_GEMV %s [%u x %u, k %u] x: %.6f %.6f %.6f %.6f "
                      "| out: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                      up_t->name, n_pad, n_tok, k, xv[0], xv[1], xv[2], xv[3], up_v[0], up_v[1],
                      up_v[2], up_v[3], up_v[4], up_v[5], up_v[6], up_v[7]);
        GGML_LOG_INFO("ggml-gaudi: DUMP_GEMV %s [%u x %u, k %u] x: %.6f %.6f %.6f %.6f "
                      "| out: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                      gate_t->name, n_pad, n_tok, k, xv[0], xv[1], xv[2], xv[3], gate_v[0], gate_v[1],
                      gate_v[2], gate_v[3], gate_v[4], gate_v[5], gate_v[6], gate_v[7]);
        if (env_on("GGML_GAUDI_DUMP_GEMV_HEX")) {
            dump_gemv_hex(up_t, up_v, xv);
            dump_gemv_hex(gate_t, gate_v, xv);
        }
        if (env_on("GGML_GAUDI_DUMP_GEMV_HASH")) {
            GGML_LOG_INFO("%s", dump_gemv_hash(up_t));
            GGML_LOG_INFO("%s", dump_gemv_hash(gate_t));
        }
    }
    return ok;
}

// h104 item 2 / h112: the AFFINE gate/up pair. d4_launch_fused() hard-requires
// the non-affine held form (4 inputs / 1 output), so the affine pair needs its
// own launcher: the held affine descriptor carries SIX inputs (x_q, x_d, x_s,
// w_q, w_d, w_m) and the pair kernel takes three weight planes per half.
// `q5k` selects the type-specific ELF and the w_q plane extent: Q4_K packs two
// nibbles per byte (n_pad*k/2), Q5_K is one byte per element (n_pad*k).
//
// Operand order (positional, fixed by gemv_q4_k_lanes_gu_gaudi2.c and
// gemv_q5_k_lanes_gu_gaudi2.c):
//   [0] x_q  [1] x_d  [2] x_s
//   [3..5] up   w_q/w_d/w_m      [6..8] gate w_q/w_d/w_m
//   [9] out up                   [10] out gate
// 11 records total; GAUDI_MAX_TENSORS is 12 and gaudi-cb.cpp clamps SILENTLY,
// so the count is asserted here rather than trusted.
bool d4_launch_fused_q4k(ggml::gaudi::launcher & l, const d4_pending & held_state,
                         const ggml_tensor * cur_dst, int cur_half, uint64_t x_q, uint64_t x_d,
                         uint64_t x_s, uint64_t cur_q, uint64_t cur_d, uint64_t cur_m, uint32_t k,
                         uint32_t n_tok, uint32_t nb, uint32_t n_pad, uint32_t nrb, bool q5k,
                         const char * tag) {
    const ggml::gaudi::gaudi_launch_desc & held = held_state.d;
    if (held.n_inputs != 6 || held.n_outputs != 1) {
        return false;
    }
    // the kernel slots are a = up, b = gate; `held` and `cur` fill them in
    // whichever order the graph visited them
    const bool                           cur_is_up = cur_half == 1;
    const ggml::gaudi::gaudi_tensor_view cur_wq    = { cur_q, { n_pad * (q5k ? k : k / 2), 0, 0, 0, 0 }, 1, {} };
    const ggml::gaudi::gaudi_tensor_view cur_wd    = { cur_d, { n_pad, nb, 0, 0, 0 }, 2, {} };
    const ggml::gaudi::gaudi_tensor_view cur_wm    = { cur_m, { n_pad, nb, 0, 0, 0 }, 2, {} };
    const ggml::gaudi::gaudi_tensor_view cur_out   = gaudi_tensor_view(cur_dst, l.device_fd());
    ggml::gaudi::gaudi_launch_desc       f         = {};
    f.kernel_name    = q5k ? "ggml_gemv_q5_k_lanes_gu" : "ggml_gemv_q4_k_lanes_gu";
    f.index_space[0] = 2 * nrb;  // [0, nrb) = up, [nrb, 2*nrb) = gate
    f.index_space[1] = n_tok;
    f.tensors[0]     = { x_q, { k, n_tok, 0, 0, 0 }, 1, {} };
    f.tensors[1]     = { x_d, { nb, n_tok, 0, 0, 0 }, 4, {} };
    f.tensors[2]     = { x_s, { nb, n_tok, 0, 0, 0 }, 4, {} };
    f.tensors[3]     = cur_is_up ? cur_wq : held.tensors[3];   // w_q, up
    f.tensors[4]     = cur_is_up ? cur_wd : held.tensors[4];   // w_d, up
    f.tensors[5]     = cur_is_up ? cur_wm : held.tensors[5];   // w_m, up
    f.tensors[6]     = cur_is_up ? held.tensors[3] : cur_wq;   // w_q, gate
    f.tensors[7]     = cur_is_up ? held.tensors[4] : cur_wd;   // w_d, gate
    f.tensors[8]     = cur_is_up ? held.tensors[5] : cur_wm;   // w_m, gate
    f.tensors[9]     = cur_is_up ? cur_out : held.tensors[6];  // out, up
    f.tensors[10]    = cur_is_up ? held.tensors[6] : cur_out;  // out, gate
    f.n_inputs       = 9;
    f.n_outputs      = 2;
    GGML_ASSERT(f.n_inputs + f.n_outputs == 11);
    GGML_ASSERT(f.n_inputs + f.n_outputs <= GAUDI_MAX_TENSORS);
    if (env_on("GGML_GAUDI_OP_TRACE")) {
        fprintf(stderr, "[gaudi-d4] fused q4k %s K %u n_tok %u nrb %u x_q 0x%llx\n", tag, k, n_tok, nrb,
                (unsigned long long) x_q);
    }
    return l.launch(f) == 0;
}

}  // namespace

namespace {

// The two traces the dispatch path asks about on every node. Same rationale as
// quant_cache_on(): a process-lifetime knob read once, not ~440 times a token.
bool op_trace_on() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_OP_TRACE");
        return v != nullptr && v[0] != '\0';
    }();
    return on;
}

bool q8_trace_on() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_Q8_TRACE");
        return v != nullptr && v[0] != '\0';
    }();
    return on;
}

}  // namespace

// ---------------------------------------------------------------------------
// h36 item 1 — the qwen3.5 delta-net block: hold the tower, fire one launch
//
// The per-SSM-layer device chain is a run of small ops on the same
// {S_v, H, T} planes: the two gates, the two L2 norms, the recurrence and the
// state write-back. Each is a descriptor build, a cross-queue fan-out and a
// dependency edge (~10 launches per layer), and half of them are unclaimed by
// default, so they also split the graph into host segments.
//
// This is the D4 hold generalized. The backend claims the tower's ops narrowly
// (UNARY/SIGMOID/SOFTPLUS and SCALE join the claim set while the block is on),
// records their launch descriptors instead of launching them, and at the state
// CPY fires ONE kernel that owns the whole block from the raw projections:
// conv-output views + the beta/alpha projections + dt/a + the state. The held
// launches and the CPY are then skipped.
//
// Operand resolution is by tensor identity (SSA inside one graph), and
// fallback is unconditional: any unexpected node that consumes a held output
// replays the held launches in order and the graph continues on the shipped
// path. Correctness never depends on the pattern being found.
// ---------------------------------------------------------------------------
namespace {

bool gdn_block_on() {
    // opt-in until validated on the card (the h34 rule: no fused op ships on
    // a plausibility argument). "1" enables.
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_GDN_BLOCK");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

int gdn_block_check() {
    // 0 = fused launch only; 1 = also run the unfused chain and compare
    // in-run; 2 = like 1 but drain before the fused launch (the h35 staleness
    // control).
    static const int mode = [] {
        const char * v = getenv("GGML_GAUDI_GDN_BLOCK_CHECK");
        const int    m = v != nullptr && v[0] >= '0' && v[0] <= '2' ? v[0] - '0' : 0;
        return m;
    }();
    return mode;
}

struct gdn_blk_state {
    bool armed = false;
    // resolved raw operands. q_pre/k_pre are the RMS-normed tensors (the L2
    // SCALEs' srcs): the RMS_NORM itself stays on the CPU for a strided conv
    // view, so the block applies only the SCALE factor (the kernel's eps_n < 0
    // form) -- bit-identical to the unfused chain's single multiply.
    //
    // h39: beta/gate are the tower's OWN gate outputs (the GDN's src[4]/src[3]),
    // i.e. the already-launched SIGMOID and MUL(SOFTPLUS(ADD(alpha,dt)), a).
    // The block used to compute them in-kernel, which made it request one more
    // TPC LUT table than the cache holds (sigmoid+exp+log+rsqrt) and returned
    // garbage on the card without failing the sim. The gates stay on the device
    // as their own small launches; the block owns the two norms, the recurrence
    // and the state write.
    const ggml_tensor * q_pre = nullptr;
    const ggml_tensor * k_pre = nullptr;
    const ggml_tensor * v     = nullptr;
    const ggml_tensor * beta  = nullptr;
    const ggml_tensor * gate  = nullptr;
    const ggml_tensor * s_in  = nullptr;
    float               inv_n = 0.0f;
    bool                got_norm[2] = { false, false };
    // held launches in order (replayed on abort)
    ggml::gaudi::gaudi_launch_desc held[8];
    const ggml_tensor *            held_out[8];
    int                            n_held = 0;
};

gdn_blk_state gdn_blk;

const char * gdn_name(const ggml_tensor * t) {
    return t != nullptr ? t->name : "";
}

bool gdn_blk_trace_on() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_GDN_TRACE");
        return v != nullptr && v[0] != '\0';
    }();
    return on;
}

#define GDN_BLK_TRACE(...)                                     \
    do {                                                       \
        if (gdn_blk_trace_on()) {                              \
            fprintf(stderr, "[gaudi-gdnblk] " __VA_ARGS__);    \
        }                                                      \
    } while (0)

bool gdn_blk_view_of(const ggml_tensor * t, const ggml_tensor * base) {
    for (const ggml_tensor * b = t; b != nullptr; b = b->view_src) {
        if (b == base) {
            return true;
        }
    }
    return false;
}

// does this node read anything the block held?
bool gdn_blk_reads_held(const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    for (int i = 0; i < gdn_blk.n_held; i++) {
        if (gdn_blk_view_of(t, gdn_blk.held_out[i])) {
            return true;
        }
    }
    return false;
}

bool gdn_blk_hold(const ggml_tensor * out, const ggml::gaudi::gaudi_launch_desc & d) {
    if (gdn_blk.n_held >= (int) (sizeof(gdn_blk.held) / sizeof(gdn_blk.held[0]))) {
        return false;
    }
    GDN_BLK_TRACE("HOLD %s <%s>\n", d.kernel_name, gdn_name(out));
    gdn_blk.held[gdn_blk.n_held]     = d;
    gdn_blk.held_out[gdn_blk.n_held] = out;
    gdn_blk.n_held++;
    return true;
}

// launch everything the block deferred, in graph order, and forget the block
void gdn_blk_replay(ggml::gaudi::launcher & l) {
    GDN_BLK_TRACE("REPLAY %d held\n", gdn_blk.n_held);
    for (int i = 0; i < gdn_blk.n_held; i++) {
        l.launch(gdn_blk.held[i]);
    }
    gdn_blk = gdn_blk_state{};
}

// Could this node be held by the block (so a held input is expected)? The
// abort rule must not fire on the hold set itself; it is for everything else.
// h39: only the GDN and the two q/k SCALEs are held -- the gates are ordinary
// device launches now, so they are not candidates.
bool gdn_blk_candidate(const ggml_tensor * dst) {
    if (!gdn_blk.armed) {
        return false;
    }
    if (dst->op == GGML_OP_GATED_DELTA_NET) {
        return true;
    }
    if (dst->op == GGML_OP_SCALE) {
        return gdn_name(dst)[0] != '\0' &&
               (strstr(gdn_name(dst), "q_conv") != nullptr ||
                strstr(gdn_name(dst), "k_conv") != nullptr);
    }
    return false;
}

// the per-op hook: called from each tower op's case AFTER its descriptor is
// built. Returns true when the launch was held instead of issued.
bool gdn_blk_try_hold(ggml::gaudi::launcher & l, const ggml_tensor * dst,
                      const ggml::gaudi::gaudi_launch_desc & d) {
    (void) l;
    if (!gdn_block_on() || dst->op != GGML_OP_SCALE || dst->src[0] == nullptr) {
        return false;
    }
    // The q SCALE is the ARM: it is the first tower op in graph order, and
    // cb() names its dst q_conv_predelta, so the identity is the name, not the
    // src chain. The k SCALE joins the held set; both are the norm's final
    // multiply and the block applies the same factor itself.
    for (int i = 0; i < 2; i++) {
        const char *        tag = i == 0 ? "q_conv" : "k_conv";
        const ggml_tensor * pre = dst->src[0];
        if (pre == nullptr || strstr(gdn_name(dst), tag) == nullptr) {
            continue;
        }
        if (!gdn_blk.armed) {
            if (i != 0) {
                return false;  // a k scale without a q arm: not a tower
            }
            gdn_blk       = gdn_blk_state{};
            gdn_blk.armed = true;
            GDN_BLK_TRACE("ARM %s\n", gdn_name(dst));
        } else if (gdn_blk.got_norm[i]) {
            return false;
        }
        float s = 0.0f;
        memcpy(&s, dst->op_params, sizeof(s));
        (i == 0 ? gdn_blk.q_pre : gdn_blk.k_pre) = pre;
        gdn_blk.inv_n                            = s;
        gdn_blk.got_norm[i]                      = true;
        return gdn_blk_hold(dst, d);
    }
    return false;
}

// ---------------------------------------------------------------------------
// h224 / D12: the per-op wrappers (Section C1). Every uniform dispatch site
// below calls exactly one of these; the operand order is the ABI and the
// compiler cannot see a swap, which is why the op body never calls the core
// itself. `raw()`/`raw_va()` reproduce the hand-built { addr, dims, 4, {} }
// records byte for byte; `in()`/`out()` on a bare tensor keep
// gaudi_tensor_view()'s rank trim; `flat()` is gaudi_tensor_view_flat().
//
// Sites that run code between building and launching do it here: the five
// gdn_blk_try_hold() seams (only SCALE can hold today; the others keep the
// call so a future hold predicate needs no call-site change) and the q8
// split-K trace, which reads index_space[0] before the launch.
// ---------------------------------------------------------------------------

// h36 item 1: the rank-1 broadcast alpha gate (delta tower). Hold-eligible.
bool desc_add_bcast(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * b,
                    const ggml_tensor * dst, uint32_t k, uint32_t rows) {
    const auto d = ggml::gaudi::gaudi_build(
        l, "ggml_add_bcast_f32", { rows },
        ggml::gaudi::raw(a, { k, rows, 0, 0, 0 }),
        ggml::gaudi::raw(b, { k, 0, 0, 0, 0 }),
        ggml::gaudi::out(dst, { k, rows, 0, 0, 0 }));
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// h115/D16: the flat elementwise ADD (tail body selected by the caller).
bool desc_add_flat(ggml::gaudi::launcher & l, const char * kernel, const ggml_tensor * a,
                   const ggml_tensor * b, const ggml_tensor * dst, uint64_t n) {
    return ggml::gaudi::gaudi_launch(
        l, kernel, { (uint32_t) ((n + 63) / 64) },
        ggml::gaudi::in(ggml::gaudi::flat(a)),
        ggml::gaudi::in(ggml::gaudi::flat(b)),
        ggml::gaudi::out(ggml::gaudi::flat(dst)));
}

// D7: a * b over rows, b optionally a rank-1 {K} broadcast. Hold-eligible.
bool desc_mul(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * b,
              const ggml_tensor * dst, uint32_t k, uint32_t rows, bool bc) {
    const auto d = ggml::gaudi::gaudi_build(
        l, "ggml_mul_f32", { rows },
        ggml::gaudi::raw(a, { k, rows, 0, 0, 0 }),
        ggml::gaudi::raw(b, { k, bc ? 0u : rows, 0, 0, 0 }),
        ggml::gaudi::out(dst, { k, rows, 0, 0, 0 }));
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// D7: silu(gate) * up in one launch.
bool desc_swiglu(ggml::gaudi::launcher & l, const ggml_tensor * gate, const ggml_tensor * up,
                 const ggml_tensor * dst, uint32_t k, uint32_t rows) {
    return ggml::gaudi::gaudi_launch(
        l, "ggml_swiglu_f32", { rows },
        ggml::gaudi::raw(gate, { k, rows, 0, 0, 0 }),
        ggml::gaudi::raw(up,   { k, rows, 0, 0, 0 }),
        ggml::gaudi::out(dst,  { k, rows, 0, 0, 0 }));
}

// D7: the contiguous one-axis RMS_NORM. Returns the descriptor because the
// strided twin in the same case shares the hold/launch tail.
ggml::gaudi::gaudi_launch_desc desc_rms_norm(ggml::gaudi::launcher & l, const ggml_tensor * a,
                                             const ggml_tensor * dst, uint64_t eps_va,
                                             uint32_t k, uint32_t rows) {
    return ggml::gaudi::gaudi_build(
        l, "ggml_rms_norm_f32", { rows },
        ggml::gaudi::raw(a, { k, rows, 0, 0, 0 }),
        ggml::gaudi::in(ggml::gaudi::raw_va(eps_va, { 1, 0, 0, 0, 0 }, 4)),
        ggml::gaudi::out(dst, { k, rows, 0, 0, 0 }));
}

// qwen3.5 hybrid ladder: dst = src * s over a flattened {N}. Hold-eligible.
bool desc_scale(ggml::gaudi::launcher & l, const ggml_tensor * dst, const ggml_tensor * a,
                uint64_t s_va, uint64_t n) {
    const auto d = ggml::gaudi::gaudi_build(
        l, "ggml_scale_f32", { (uint32_t) ((n + 63) / 64) },
        ggml::gaudi::in(ggml::gaudi::flat(a)),
        ggml::gaudi::in(ggml::gaudi::raw_va(s_va, { 1, 0, 0, 0, 0 }, 4)),
        ggml::gaudi::out(ggml::gaudi::flat(dst)));
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// qwen3.5 hybrid ladder: SILU / SIGMOID / SOFTPLUS (one ELF per op). Hold-eligible.
bool desc_unary(ggml::gaudi::launcher & l, const char * kernel, const ggml_tensor * a,
                const ggml_tensor * dst, uint64_t n) {
    const auto d = ggml::gaudi::gaudi_build(
        l, kernel, { (uint32_t) ((n + 63) / 64) },
        ggml::gaudi::in(ggml::gaudi::flat(a)),
        ggml::gaudi::out(ggml::gaudi::flat(dst)));
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// P1b: NORMAL-mode f32 rope with the device-side cos/sin table.
bool desc_rope(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * b,
               const ggml_tensor * dst, uint64_t tab_va, uint64_t af_va, uint64_t dir_va,
               int n_dims) {
    return ggml::gaudi::gaudi_launch(
        l, "ggml_rope_f32",
        { (uint32_t) a->ne[1], (uint32_t) a->ne[2], (uint32_t) (n_dims / 64) },
        ggml::gaudi::in(a),
        ggml::gaudi::raw(b, { (uint32_t) b->ne[0], 0, 0, 0, 0 }),
        ggml::gaudi::in(ggml::gaudi::raw_va(tab_va, { (uint32_t) (2 * n_dims), 0, 0, 0, 0 }, 4)),
        ggml::gaudi::in(ggml::gaudi::raw_va(af_va,  { 1, 0, 0, 0, 0 }, 4)),
        ggml::gaudi::in(ggml::gaudi::raw_va(dir_va, { 256, 0, 0, 0, 0 }, 1)),
        ggml::gaudi::out(dst));
}

// h21/h42: the dense flat f32 copy (the 3-D strided form stays explicit).
bool desc_copy_flat(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * dst,
                    uint64_t n) {
    return ggml::gaudi::gaudi_launch(
        l, "ggml_copy_f32", { (uint32_t) ((n + 63) / 64), 1, 1 },
        ggml::gaudi::in(ggml::gaudi::flat(a)),
        ggml::gaudi::out(ggml::gaudi::flat(dst)));
}

// h299: the packed conv-state copy (decode form only; opt-in).
//   src: the conv_snap/conv_state_last VIEW, base = concat + one element,
//        declared flat {4C-1, 1, S} (sequence stride 4C)
//   dst: the dense cache row, declared flat {3C, 1, S} (sequence stride 3C)
// One work item = a contiguous 64-lane load (16 channels x 4 taps) plus one
// squeeze store of the 48 kept lanes ((lane & 3) != 3). The host gate below
// proves the view/stride pair, so this helper assumes it.
bool desc_copy_packed(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * dst,
                      uint32_t k1, uint32_t c, uint32_t s, uint32_t es) {
    const uint32_t src_flat = (c - 1) * (uint32_t) (a->nb[1] / es) + k1;  // 4C-1
    const uint32_t dst_flat = k1 * c;                                     // 3C
    const uint32_t items    = (src_flat + 63) / 64;                       // C/16
    if (items == 0 || (uint64_t) items * 48 != dst_flat) {
        return false;
    }

    ggml::gaudi::gaudi_launch_desc d = {};
    d.kernel_name    = "ggml_copy_packed_f32";
    d.index_space[0] = items;   // 640 at C = 10240
    d.index_space[1] = 1;
    d.index_space[2] = s;

    d.tensors[0] = gaudi_tensor_view(a, l.device_fd());
    d.tensors[0].dims[0]    = src_flat;
    d.tensors[0].dims[1]    = 1;
    d.tensors[0].dims[2]    = s > 1 ? s : 0;
    d.tensors[0].strides[0] = 1;
    d.tensors[0].strides[1] = 1;   // size-1 dim: inert, never advances
    d.tensors[0].strides[2] = s > 1 ? (uint32_t) (a->nb[2] / es) : 0;   // == 4C

    d.tensors[1] = gaudi_tensor_view(dst, l.device_fd());
    d.tensors[1].dims[0]    = dst_flat;
    d.tensors[1].dims[1]    = 1;
    d.tensors[1].dims[2]    = s > 1 ? s : 0;
    d.tensors[1].strides[0] = 1;
    d.tensors[1].strides[1] = 1;
    // the admitted destination is the 2-D {3C, S} view (delta-net-base
    // build_conv_state), so its sequence axis is dim1 and nb[1] == 3C * es.
    d.tensors[1].strides[2] = s > 1 ? (uint32_t) (dst->nb[1] / es) : 0;  // == 3C

    d.n_inputs  = 1;
    d.n_outputs = 1;
    return l.launch(d) == 0;
}

// P1b: the KV-cache write. dst's descriptor is the cache plane itself.
bool desc_set_rows(ggml::gaudi::launcher & l, const ggml_tensor * dst, const ggml_tensor * rows,
                   const ggml_tensor * idx, uint32_t nc, uint32_t nr) {
    return ggml::gaudi::gaudi_launch(
        l, dst->type == GGML_TYPE_F16 ? "ggml_set_rows_f16" : "ggml_set_rows_f32",
        { dst->type == GGML_TYPE_F16 ? (nc + 127) / 128 : (nc + 63) / 64, nr },
        ggml::gaudi::in(rows),
        ggml::gaudi::raw(idx, { 2 * nr, 0, 0, 0, 0 }),  // i64 indices as i32 pairs
        ggml::gaudi::out(dst));
}

// K22: the split-K partial sum. Returns the descriptor: the caller logs
// index_space[0] before it launches.
ggml::gaudi::gaudi_launch_desc desc_reduce_splitk(ggml::gaudi::launcher & l, uint64_t partials_va,
                                                  uint32_t n, uint32_t split_s, uint32_t n_tok,
                                                  const ggml_tensor * dst) {
    return ggml::gaudi::gaudi_build(
        l, "ggml_reduce_splitk", { (uint32_t) ((n + 63) / 64), n_tok },
        ggml::gaudi::in(ggml::gaudi::raw_va(partials_va, { n, split_s, n_tok, 0, 0 }, 4)),
        ggml::gaudi::out(dst),
        ggml::gaudi::hint(24));
}

// h133: the f16 prefill GEMM's activation cast.
bool desc_cast_f32_f16(ggml::gaudi::launcher & l, const ggml_tensor * x, uint64_t x16_va,
                       uint32_t k, uint32_t n_tok) {
    return ggml::gaudi::gaudi_launch(
        l, "ggml_cast_f32_to_f16", { (k + 127) / 128, n_tok },
        ggml::gaudi::in(x),
        ggml::gaudi::out(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)));
}

// h133: the f16 prefill GEMM proper (repacked N-fastest weight).
bool desc_gemm_f16_wide_tok(ggml::gaudi::launcher & l, uint64_t x16_va, uint64_t w16_va,
                            const ggml_tensor * dst, uint32_t k, uint32_t n_tok, uint32_t n) {
    return ggml::gaudi::gaudi_launch(
        l, "ggml_gemm_f16_wide_tok", { n / 128, n_tok / 8 },
        ggml::gaudi::in(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)),
        ggml::gaudi::in(ggml::gaudi::raw_va(w16_va, { n, k, 0, 0, 0 }, 2)),
        ggml::gaudi::out(dst));
}

// K3/K15: cast the f32 activation once into scratch (f16 or bf16 body).
bool desc_cast_wide_act(ggml::gaudi::launcher & l, const char * kernel, const ggml_tensor * x,
                        uint64_t x16_va, uint32_t k, uint32_t n_tok) {
    return ggml::gaudi::gaudi_launch(
        l, kernel, { (k + 127) / 128, n_tok },
        ggml::gaudi::in(x),
        ggml::gaudi::out(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)));
}

// K3/K15: the 16-bit-activation GEMV (2 loads per MAC group).
bool desc_gemv_wide_act(ggml::gaudi::launcher & l, const char * kernel, uint64_t x16_va,
                        const ggml_tensor * w, const ggml_tensor * dst, uint32_t k,
                        uint32_t n_tok, uint32_t n) {
    return ggml::gaudi::gaudi_launch(
        l, kernel, { n },
        ggml::gaudi::in(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)),
        ggml::gaudi::in(w),
        ggml::gaudi::out(dst));
}

// H4 Phase 4 / D1: the 16-bit-weight upconvert GEMV.
bool desc_gemv_upconvert(ggml::gaudi::launcher & l, const char * kernel, const ggml_tensor * x,
                         const ggml_tensor * w, const ggml_tensor * dst, uint32_t n) {
    return ggml::gaudi::gaudi_launch(
        l, kernel, { n },
        ggml::gaudi::in(x),
        ggml::gaudi::in(w),
        ggml::gaudi::out(dst));
}

// h73 item 0: the f32 token-tile GEMV (kernel chosen by the caller's env seam).
bool desc_gemv_f32_tok(ggml::gaudi::launcher & l, const char * kernel, const ggml_tensor * x,
                       const ggml_tensor * w, const ggml_tensor * dst, uint32_t n,
                       uint32_t n_tok) {
    return ggml::gaudi::gaudi_launch(
        l, kernel, { n, n_tok },
        ggml::gaudi::in(x),
        ggml::gaudi::in(w),
        ggml::gaudi::out(dst));
}

// the strided operand view the GDN dispatch already uses (padded q/k/v rows)
ggml::gaudi::gaudi_tensor_view gdn_blk_strided(const ggml_tensor * t, uint32_t d0, uint32_t d1,
                                               uint32_t d2, int fd) {
    ggml::gaudi::gaudi_tensor_view view = {};
    view.device_addr                   = gaudi_tensor_addr(t, fd);
    view.element_size                  = 4;
    view.dims[0]                       = d0;
    view.dims[1]                       = d1;
    view.dims[2]                       = d2 > 1 ? d2 : 0;
    view.strides[0]                    = 1;
    view.strides[1]                    = (uint32_t) (t->nb[1] / 4);
    view.strides[2]                    = (uint32_t) (t->nb[2] / 4);
    return view;
}

// Build the block descriptor. attn_va/state_va decide where the two outputs
// land (the GDN's own dst areas, or scratch for the check).
ggml::gaudi::gaudi_launch_desc gdn_blk_desc(ggml::gaudi::launcher & l, uint64_t attn_va,
                                            uint64_t state_va, uint32_t sv, uint32_t hv,
                                            uint32_t nt, ggml::gaudi::gaudi_dispatch_state & state) {
    const int fd = l.device_fd();
    ggml::gaudi::gaudi_launch_desc d = {};
    d.kernel_name    = "ggml_gdn_block_f32";
    d.index_space[0] = hv * 8;  // GDN_ROW_BLOCKS
    d.tensors[0]     = gdn_blk_strided(gdn_blk.q_pre, sv, (uint32_t) gdn_blk.q_pre->ne[1], nt, fd);
    d.tensors[1]     = gdn_blk_strided(gdn_blk.k_pre, sv, (uint32_t) gdn_blk.k_pre->ne[1], nt, fd);
    d.tensors[2]     = gdn_blk_strided(gdn_blk.v, sv, hv, nt, fd);
    // h39: the gates are already computed by the tower's own launches; the
    // block reads them exactly as gated_delta_net_f32 does ({1, H, T}).
    d.tensors[3]     = gdn_blk_strided(gdn_blk.beta, 1, hv, nt, fd);
    d.tensors[4]     = gdn_blk_strided(gdn_blk.gate, 1, hv, nt, fd);
    d.tensors[5]     = gaudi_tensor_view(gdn_blk.s_in, fd);
    // the SCALE factor the block applies itself; the outputs come last because
    // the launcher's dependency tracker reads [n_inputs, n_inputs+n_outputs) as
    // the writes.
    d.tensors[6]     = { ggml::gaudi::gaudi_scalar_f32(state, fd, gdn_blk.inv_n), { 1, 0, 0, 0, 0 }, 4, {} };
    // flat attn, same reason as the GDN case (partial store honours dim0 only)
    d.tensors[7]     = { attn_va, { sv * hv * nt, 0, 0, 0, 0 }, 4, {} };
    d.tensors[8]     = { state_va, { sv, sv, hv, 0, 0 }, 4, {} };
    d.n_inputs       = 7;
    d.n_outputs      = 2;
    return d;
}

// Fire the block in place of the GDN launch: it writes the GDN's attn and state
// areas exactly where the recurrence kernel would, so the state CPY runs
// unchanged. Returns true when the block replaced the launch; on false the
// caller replays the held chain and dispatches the GDN normally.
bool gdn_blk_fire(ggml::gaudi::launcher & l, const ggml_tensor * gdn_dst,
                  const ggml::gaudi::gaudi_launch_desc & gdn_d,
                  ggml::gaudi::gaudi_dispatch_state & state) {
    GDN_BLK_TRACE("FIRE attempt nq%d nk%d beta%d gate%d\n", (int) gdn_blk.got_norm[0],
                  (int) gdn_blk.got_norm[1], (int) (gdn_dst->src[4] != nullptr),
                  (int) (gdn_dst->src[3] != nullptr));
    if (!gdn_blk.armed || !gdn_blk.got_norm[0] || !gdn_blk.got_norm[1] ||
        gdn_blk.q_pre == nullptr || gdn_blk.k_pre == nullptr ||
        gdn_dst->src[3] == nullptr || gdn_dst->src[4] == nullptr) {
        return false;
    }
    // h41: the delta-net builder is the only thing that lists the pre-SCALE
    // norms as the GDN's src[6]/src[7], which is what keeps their buffers
    // alive past the held SCALE launches (ggml frees a tensor at its last
    // consumer). That gaudi-specific hook was reverted to keep framework
    // source clean, so the block must refuse unless the liveness contract is
    // actually present -- otherwise it reads buffers ggml already freed.
    if (gdn_dst->src[6] != gdn_blk.q_pre || gdn_dst->src[7] != gdn_blk.k_pre) {
        return false;
    }
    // h39: the block reads the tower's own gate outputs, so their layout is
    // the GDN's contract: {1, H_v, T}. A per-dimension gate (KDA) is not a
    // scalar and is not this kernel. Both must be plain contiguous planes --
    // the descriptor strides are the tensor's own nb[].
    const ggml_tensor * g    = gdn_dst->src[3];
    const ggml_tensor * b    = gdn_dst->src[4];
    const uint32_t      sv   = (uint32_t) gdn_blk.s_in->ne[0];
    const uint32_t      hv   = (uint32_t) gdn_blk.v->ne[1];
    const uint32_t      nt   = (uint32_t) gdn_blk.v->ne[2];
    if (g->ne[0] != 1 || b->ne[0] != 1 || g->ne[1] != hv || b->ne[1] != hv ||
        g->ne[2] != nt || b->ne[2] != nt || g->ne[3] != 1 || b->ne[3] != 1 ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(b)) {
        return false;
    }
    gdn_blk.beta = b;
    gdn_blk.gate = g;
    if ((sv != 64 && sv != 128) || hv == 0 || nt == 0 || gdn_blk.v->ne[3] != 1 ||
        gdn_dst->ne[3] != 1) {
        return false;  // the kernel's shape contract (single sequence)
    }
    const int fd = l.device_fd();
    if (fd < 0 || (!l.real_device() && gdn_block_check() == 0)) {
        return false;  // the mock has no block body
    }

    if (gdn_block_check() != 0) {
        static bool once = false;
        if (!once) {
            once = true;
            float rq[4] = {}, rk[4] = {}, rv[4] = {}, rb[4] = {}, rg[4] = {};
            l.read_bytes(gaudi_tensor_addr(gdn_blk.q_pre, fd), rq, sizeof(rq));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.k_pre, fd), rk, sizeof(rk));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.v, fd), rv, sizeof(rv));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.beta, fd), rb, sizeof(rb));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.gate, fd), rg, sizeof(rg));
            fprintf(stderr,
                    "[gaudi-gdnblk] ops q %.4g %.4g | k %.4g %.4g | v %.4g %.4g | beta %.4g | gate %.4g\n",
                    (double) rq[0], (double) rq[1], (double) rk[0], (double) rk[1], (double) rv[0],
                    (double) rv[1], (double) rb[0], (double) rg[0]);
            // h37: is the graph carrying the tower's raw projections as the
            // GDN's own srcs (the liveness fix), and are they the very tensors
            // the held ops resolved? h39 keeps only src6/7 (the pre-SCALE
            // norms); the gates are the GDN's own src3/4.
            fprintf(stderr,
                    "[gaudi-gdnblk] liveness: gdn src6..7 %p %p | q_pre %p k_pre %p | match %d%d | "
                    "gates gdn src3/4 beta %d gate %d\n",
                    (void *) gdn_dst->src[6], (void *) gdn_dst->src[7], (void *) gdn_blk.q_pre,
                    (void *) gdn_blk.k_pre, (int) (gdn_dst->src[6] == gdn_blk.q_pre),
                    (int) (gdn_dst->src[7] == gdn_blk.k_pre),
                    (int) (gdn_dst->src[4] == gdn_blk.beta), (int) (gdn_dst->src[3] == gdn_blk.gate));
        }
    }
    const uint64_t attn_va  = gaudi_tensor_addr(gdn_dst, fd);
    const size_t   attn_b   = (size_t) sv * hv * nt * 4;
    const uint64_t state_va = attn_va + attn_b;  // where the GDN's state sits
    const size_t   state_b  = (size_t) sv * sv * hv * 4;

    const int check = gdn_block_check();
    if (check == 0) {
        if (l.launch(gdn_blk_desc(l, attn_va, state_va, sv, hv, nt, state)) != 0) {
            return false;
        }
        GDN_BLK_TRACE("FIRED %s\n", gdn_name(gdn_dst));
        gdn_blk = gdn_blk_state{};  // the held launches are dead: the block is the GDN
        return true;
    }

    // ---- the in-run comparison (the d4chk pattern) -------------------------
    // Both arms run on the same bytes in the same pass: the block into one
    // scratch pool, the unfused chain (the held launches + the GDN) into its
    // real tensors. Then compare bitwise and let the shipped path produce the
    // graph's result.
    const uint64_t pool = l.scratch(attn_b + state_b + 0x10000);
    if (pool == 0) {
        return false;
    }
    const uint64_t sa = pool;
    const uint64_t ss = pool + ((attn_b + 63) & ~(size_t) 63);
    const ggml::gaudi::gaudi_launch_desc blk = gdn_blk_desc(l, sa, ss, sv, hv, nt, state);
    {
        static bool once = false;
        if (!once) {
            once = true;
            for (int i = 0; i < 10; i++) {
                const ggml::gaudi::gaudi_tensor_view & v = blk.tensors[i];
                fprintf(stderr,
                        "[gaudi-gdnblk] desc %d: addr 0x%llx dims {%u,%u,%u,%u} es %u "
                        "strides {%u,%u,%u} %s\n",
                        i, (unsigned long long) v.device_addr, v.dims[0], v.dims[1], v.dims[2],
                        v.dims[3], v.element_size, v.strides[0], v.strides[1], v.strides[2],
                        i < (int) blk.n_inputs ? "in" : "out");
            }
            fprintf(stderr, "[gaudi-gdnblk] desc index_space %u  sv %u hv %u nt %u\n",
                    blk.index_space[0], sv, hv, nt);
        }
    }
    if (check == 2) {
        l.synchronize();
    }
    const bool ok_blk = l.launch(blk) == 0;
    for (int i = 0; i < gdn_blk.n_held; i++) {
        l.launch(gdn_blk.held[i]);
    }
    const bool ok_ref = l.launch(gdn_d) == 0;
    if (!ok_blk || !ok_ref || l.synchronize() != 0) {
        gdn_blk = gdn_blk_state{};
        return false;
    }

    std::vector<float> ra(attn_b / 4), rb(attn_b / 4), sblk(state_b / 4), sref(state_b / 4);
    l.read_bytes(sa, ra.data(), attn_b);
    ggml_backend_tensor_get(gdn_dst, rb.data(), 0, attn_b);
    l.read_bytes(ss, sblk.data(), state_b);
    ggml_backend_tensor_get(gdn_dst, sref.data(), attn_b, state_b);  // state sits after attn

    auto cmp = [](const std::vector<float> & x, const std::vector<float> & y) {
        size_t bad = 0;
        float  mx  = 0.0f;
        for (size_t i = 0; i < x.size(); i++) {
            if (memcmp(&x[i], &y[i], sizeof(float)) != 0) {
                bad++;
                const float dd = fabsf(x[i] - y[i]);
                if (dd > mx) {
                    mx = dd;
                }
            }
        }
        return std::make_pair(bad, mx);
    };
    const auto ca = cmp(ra, rb);
    const auto cs = cmp(sblk, sref);
    fprintf(stderr,
            "[gaudi-gdnblk] %s nt %u: attn bad %zu/%zu max %.3g | state bad %zu/%zu max %.3g\n",
            gdn_name(gdn_dst), nt, ca.first, ra.size(), (double) ca.second, cs.first, sblk.size(),
            (double) cs.second);
    // h40: one compact line per block. The two VAs rule out the only way an
    // "exact" block can be an artifact (the scratch aliasing the reference's
    // own state area, which would make the comparison compare a buffer with
    // itself); the exact flag makes the per-nt statistics greppable.
    fprintf(stderr,
            "[gaudi-gdnblk] blk nt %u scratch 0x%llx refstate 0x%llx s_in 0x%llx attn_b %zu "
            "exact %d %d\n",
            nt, (unsigned long long) ss, (unsigned long long) state_va,
            (unsigned long long) gaudi_tensor_addr(gdn_blk.s_in, fd), attn_b,
            (int) (ca.first == 0), (int) (cs.first == 0));
    fprintf(stderr, "[gaudi-gdnblk]   inv_n %.6g attn %.6g %.6g %.6g %.6g | ref %.6g %.6g %.6g %.6g\n",
            (double) gdn_blk.inv_n, (double) ra[0], (double) ra[1], (double) ra[2], (double) ra[3],
            (double) rb[0], (double) rb[1], (double) rb[2], (double) rb[3]);
    {
        size_t fi = ra.size();
        for (size_t i = 0; i < ra.size(); i++) {
            if (memcmp(&ra[i], &rb[i], sizeof(float)) != 0) { fi = i; break; }
        }
        if (fi < ra.size()) {
            const size_t j = fi % sv, h2 = (fi / sv) % hv, t2 = fi / ((size_t) sv * hv);
            fprintf(stderr, "[gaudi-gdnblk]   first attn mismatch i %zu (j %zu h %zu t %zu): blk %.6g ref %.6g\n",
                    fi, j, h2, t2, (double) ra[fi], (double) rb[fi]);
        }
        size_t fs = sblk.size();
        for (size_t i = 0; i < sblk.size(); i++) {
            if (memcmp(&sblk[i], &sref[i], sizeof(float)) != 0) { fs = i; break; }
        }
        if (fs < sblk.size()) {
            const size_t i0 = fs % sv, j0 = (fs / sv) % sv, h0 = fs / ((size_t) sv * sv);
            fprintf(stderr, "[gaudi-gdnblk]   first state mismatch i %zu (dim0 %zu row %zu h %zu): blk %.6g ref %.6g\n",
                    fs, i0, j0, h0, (double) sblk[fs], (double) sref[fs]);
        }
        // h39: which HEADS and which ROW BLOCKS are damaged. A count alone
        // (e.g. always 24 of 48 heads) says nothing about the shape; these
        // masks do, and they are what turned "the block is wrong" into "the
        // block reads back what it wrote".
        if (ca.first != 0 || cs.first != 0) {
            static int masks_shown = 0;
            if (masks_shown < 3) {
                masks_shown++;
                std::vector<uint32_t> mh(hv > 64 ? 64 : ((size_t) hv) + 1, 0), mrow((sv + 31) / 32, 0);
                size_t nb_head = 0, nb_row = 0;
                for (size_t i = 0; i < ra.size(); i++) {
                    if (memcmp(&ra[i], &rb[i], sizeof(float)) == 0) {
                        continue;
                    }
                    const size_t hh = (i / sv) % hv;
                    if (hh < mh.size() * 32) {
                        if ((mh[hh >> 5] & (1u << (hh & 31))) == 0) {
                            nb_head++;
                        }
                        mh[hh >> 5] |= 1u << (hh & 31);
                    }
                }
                for (size_t i = 0; i < sblk.size(); i++) {
                    if (memcmp(&sblk[i], &sref[i], sizeof(float)) != 0) {
                        const size_t row = (i / sv) % sv;
                        mrow[row >> 5] |= 1u << (row & 31);
                    }
                }
                for (uint32_t w : mrow) {
                    nb_row += (size_t) __builtin_popcount(w);
                }
                fprintf(stderr, "[gaudi-gdnblk]   damage nt %u: %zu/%u heads, %zu/%u state rows\n",
                        (unsigned) nt, nb_head, (unsigned) hv, nb_row, (unsigned) sv);
                fprintf(stderr, "[gaudi-gdnblk]   state row mask:");
                for (size_t w = 0; w < mrow.size(); w++) {
                    fprintf(stderr, "%s%08x", w ? " " : " ", mrow[w]);
                }
                fprintf(stderr, "\n[gaudi-gdnblk]   head mask:");
                for (size_t w = 0; w < mh.size() && w < 4; w++) {
                    fprintf(stderr, "%s%08x", w ? " " : " ", mh[w]);
                }
                fprintf(stderr, "\n");
                // Is a mismatched state element the INPUT state (a store that
                // never landed) or a value the kernel actually computed? That
                // separates "the write is lost" from "the arithmetic is wrong".
                std::vector<float> sin0(sblk.size());
                l.read_bytes(gaudi_tensor_addr(gdn_blk.s_in, fd), sin0.data(), state_b);
                size_t n_in = 0, n_other = 0;
                for (size_t i = 0; i < sblk.size(); i++) {
                    if (memcmp(&sblk[i], &sref[i], sizeof(float)) == 0) {
                        continue;
                    }
                    if (memcmp(&sblk[i], &sin0[i], sizeof(float)) == 0) {
                        n_in++;
                    } else {
                        n_other++;
                    }
                }
                fprintf(stderr, "[gaudi-gdnblk]   mismatched state: %zu still equal the INPUT state, %zu computed\n",
                        n_in, n_other);
                // h40: an address-shaped mask (every odd 16-row block, invariant
                // to the row split) has exactly one mechanical reading -- the
                // damaged row's bytes came from, or went to, a DIFFERENT row.
                // Search the reference plane for the row that best matches a
                // damaged row of the first damaged head. A full match to row
                // j+-16 / j+-32 names the aliasing stride; no match at all
                // means the row was computed from wrong inputs instead.
                if (fs < sblk.size()) {
                    const size_t hb  = fs / ((size_t) sv * sv);
                    const float * br = &sblk[hb * sv * sv];
                    const float * rr = &sref[hb * sv * sv];
                    size_t n_alias = 0, n_bad_row = 0, first_row = 0, first_k = 0, first_eq = 0;
                    for (size_t j = 0; j < sv; j++) {
                        if (memcmp(&br[j * sv], &rr[j * sv], (size_t) sv * sizeof(float)) == 0) {
                            continue;
                        }
                        n_bad_row++;
                        size_t best_k = sv, best_eq = 0;
                        for (size_t k = 0; k < sv; k++) {
                            const float * rk = &rr[k * sv];
                            size_t        eq = 0;
                            for (size_t i = 0; i < sv; i++) {
                                if (memcmp(&br[j * sv + i], &rk[i], sizeof(float)) == 0) {
                                    eq++;
                                }
                            }
                            if (eq > best_eq) {
                                best_eq = eq;
                                best_k  = k;
                            }
                        }
                        if (best_eq == (size_t) sv) {
                            n_alias++;
                            if (first_eq == 0) {
                                first_row = j;
                                first_k   = best_k;
                                first_eq  = best_eq;
                            }
                        }
                    }
                    fprintf(stderr,
                            "[gaudi-gdnblk]   h %zu: %zu damaged rows, %zu are bit-identical to another ref row",
                            hb, n_bad_row, n_alias);
                    if (first_eq != 0) {
                        fprintf(stderr, " (row %zu == ref row %zu)", first_row, first_k);
                    }
                    fprintf(stderr, "\n");
                }
            }
        }
    }
    fprintf(stderr, "[gaudi-gdnblk]   state %.6g %.6g %.6g %.6g | ref %.6g %.6g %.6g %.6g\n",
            (double) sblk[0], (double) sblk[1], (double) sblk[2], (double) sblk[3],
            (double) sref[0], (double) sref[1], (double) sref[2], (double) sref[3]);
    gdn_blk = gdn_blk_state{};
    return false;  // the unfused chain wrote the real outputs
}

}  // namespace

// h36 item 1: DELIBERATELY a no-op. The backend's graph_compute runs once per
// scheduler SEGMENT, not per llama.cpp graph, and the delta tower spans
// several segments (the CPU conv/concat between them). Flushing here replayed
// the tower at the first segment boundary -- measured: the arm never survived
// to the GDN. Holding across segments of one llama.cpp graph is safe (the
// graph allocator keeps every tensor live for the whole graph), and the two
// real boundaries are covered elsewhere: a node that consumes a held output
// replays (the fallback rule), and the next layer's q SCALE replays an
// unfinished tower before arming. A llama.cpp graph therefore cannot end with
// a held tower in this model -- the state CPY is the trigger and the ffn
// follows it -- but if one ever did, the held launches are dropped rather than
// launched into a reused buffer: the next arm replays them inside the graph
// that owns them.
bool gaudi_gdn_block_flush(ggml::gaudi::launcher & l) {
    (void) l;
    return true;
}

bool gaudi_gdn_block_enabled() {
    return gdn_block_on();
}

// h115/D16: the tail-predicated ADD body. SHIPPED ON (h115's card A/B, dev
// build 74b781699): 27B Q4_0 -nkvo 0 tg16 8.28 -> 8.54 t/s (+3.14 %) and, in
// the reversed arm order, 8.35 -> 8.63 (+3.35 %); pp32 47.95 -> 47.86 /
// 47.89 -> 47.77 (flat, -0.19 % / -0.25 %). Engagement: 144
// ggml_add_f32_tail launches in the ON descriptor dump; greedy text
// bit-identical (f32 add is exact); MUL_MAT 533/533; determinism 8/8.
// "GGML_GAUDI_ADD_TAIL=0" is the same-binary A/B (the dense body + the % 64
// predicate). Read once: this sits on the per-dispatch path.
bool gaudi_add_tail_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_ADD_TAIL");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

// h201: DEFAULT-ON knob for the prefill strict-broadcast ADD claim
// (alpha {48,T} + ssm_dt.bias {48}). The claim measured +1.39 % forward /
// +2.20 % reverse pp32 at dev 68c82ca60 with bit-identical text (an f32
// elementwise ADD is exact). Empty is ON because compose always sets a listed
// knob; the literal "0" is the same-binary CPU A/B arm. The body
// (ggml_add_bcast_f32) is the existing block fallback.
bool add_bcast_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_GAUDI_ADD_BCAST");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    return on;
}

// GEMV dispatch names: gemv_f32 is one output row per work item; the block
// variants (H4 Phase 2 / K1) give each work item R rows so R accumulator
// chains cover the latency-bound single-stream load path. String literals on
// purpose — the mock keeps the pointer in its records.
static const char * gemv_kernel_name(uint32_t rows) {
    switch (rows) {
        case 2:  return "ggml_gemv_f32_r2";
        case 4:  return "ggml_gemv_f32_r4";
        case 8:  return "ggml_gemv_f32_r8";
        case 16: return "ggml_gemv_f32_r16";
        default: return "ggml_gemv_f32";
    }
}

bool ggml_gaudi_compute_forward(ggml::gaudi::launcher & l, ggml_tensor * dst,
                                ggml::gaudi::gaudi_dispatch_state & state) {
    // D17: the arena lives on the owning device object; a state without one is
    // not attached to a backend and cannot allocate from it. The context sets
    // this in its constructor (ggml-gaudi.cpp).
    if (state.arena == nullptr) {
        return false;
    }
    // h31 item 0: the extra-allocation probe (GGML_GAUDI_ALLOC_PROBE), fired by
    // op name so the same build can price construct / first / matmul / norm.
    l.probe_alloc(ggml_op_name(dst->op));
    // D4: a held up-projection is released here unless this dispatch is the
    // gate it pairs with. That keeps the hold window to exactly one node.
    if (d4_state.armed && !d4_pairs(dst) && !gaudi_d4_flush(l)) {
        return false;
    }
    // h89: the same one-node rule for the V+K pair.
    if (vk_state.armed && !vk_pairs(dst) && !gaudi_vk_flush(l)) {
        return false;
    }
    // h36 item 1: while the delta block is armed, a node that consumes a held
    // output (and is not the state CPY that fires the block) forces the held
    // launches out first. Same rule as D4: the fallback is unconditional.
    // The GDN itself reads the held chain's outputs by design (the block takes
    // its raw projections instead), and the state CPY is the trigger; every
    // other consumer of a held output forces the held launches out first.
    if (gdn_blk.armed && !gdn_blk_candidate(dst)) {
        bool reads_held = false;
        for (int i = 0; i < GGML_MAX_SRC && !reads_held; i++) {
            reads_held = gdn_blk_reads_held(dst->src[i]);
        }
        if (reads_held) {
            GDN_BLK_TRACE("ABORT at %s %s\n", ggml_op_name(dst->op), gdn_name(dst));
            gdn_blk_replay(l);
        }
        GDN_BLK_TRACE("SEEN %s %s\n", ggml_op_name(dst->op), gdn_name(dst));
    }
    if (op_trace_on()) {
        const int fdt = l.device_fd();
        fprintf(stderr, "[gaudi-op] %s %s dst %p va 0x%llx ne %lld %lld src0 0x%llx src1 0x%llx\n",
                ggml_op_name(dst->op), dst->name, (void *) dst,
                (unsigned long long) gaudi_tensor_addr(dst, fdt),
                (long long) dst->ne[0], (long long) dst->ne[1],
                dst->src[0] != nullptr ? (unsigned long long) gaudi_tensor_addr(dst->src[0], fdt) : 0ull,
                dst->src[1] != nullptr ? (unsigned long long) gaudi_tensor_addr(dst->src[1], fdt) : 0ull);
    }
    // profile: one row per op, so the summariser can rank ops by host enqueue
    // cost and compare the total against the device time of the passes.
    GGML_GAUDI_PROF_SPAN(prof_op, "op", ggml_op_name(dst->op), -1, -1, -1);
    // per-op table row (GGML_GAUDI_PERF_LOGGER): signature + FLOPs, and the
    // pass accumulator's delta gives this op's device time on the per-op carrier
    char        op_sig[96];
    double      op_flops = 0.0;
    if (dst->op == GGML_OP_MUL_MAT) {
        // ggml: src0 = weights [k, m], dst = [m, n]
        const long long m = (long long) dst->ne[0];
        const long long n = (long long) dst->ne[1];
        const long long k = dst->src[0] != nullptr ? (long long) dst->src[0]->ne[0] : 0;
        snprintf(op_sig, sizeof(op_sig), "MUL_MAT(m=%lld,n=%lld,k=%lld)", m, n, k);
        op_flops = 2.0 * (double) m * (double) n * (double) k;
    } else {
        snprintf(op_sig, sizeof(op_sig), "%s(%lldx%lldx%lld)", ggml_op_name(dst->op),
                 (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2]);
    }
    GGML_GAUDI_PROF_OP_STAT(op_stat, op_sig, op_flops);
    // P1a: every host-resident operand must be mapped before any descriptor
    // is built. A failed map yields address 0 and would fault the TPC, so
    // refuse the launch instead of submitting it.
    {
        const int fd = l.device_fd();
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (dst->src[i] != nullptr && gaudi_tensor_addr(dst->src[i], fd) == 0) {
                GGML_LOG_ERROR("ggml-gaudi: %s: host map failed for src[%d]\n", ggml_op_name(dst->op), i);
                return false;
            }
        }
        if (gaudi_tensor_addr(dst, fd) == 0) {
            GGML_LOG_ERROR("ggml-gaudi: %s: host map failed for dst\n", ggml_op_name(dst->op));
            return false;
        }
    }

    switch (dst->op) {
        case GGML_OP_ADD:
            {
                // elementwise: 1-D index space, one work item per 64-lane
                // vector (matches the kernel + the glue's index-space geometry)
                // h36 item 1: the delta tower's alpha gate is a rank-1
                // broadcast ADD (alpha {H,T} + dt {H}). Claimed only for the
                // block (it is one op inside a fused tower otherwise); the
                // bcast kernel is the unconditional fallback.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if ((gdn_block_on() || add_bcast_enabled()) && a != nullptr && b != nullptr && a->type == GGML_TYPE_F32 &&
                    b->type == GGML_TYPE_F32 && b->ne[0] == a->ne[0] && b->ne[1] == 1 &&
                    b->ne[2] == 1 && b->ne[3] == 1 && ggml_nelements(dst) == ggml_nelements(a) &&
                    ggml_nelements(a) != ggml_nelements(b)) {
                    const uint32_t k    = (uint32_t) a->ne[0];
                    const uint32_t rows = (uint32_t) ggml_nrows(a);
                    return desc_add_bcast(l, a, b, dst, k, rows);
                }

                // h115/D16: a non-multiple-of-64 same-shape ADD reaches here
                // only when the tail body is selected (supports_op keeps the
                // `% 64` predicate otherwise). The geometry is unchanged --
                // ceil(N/64) whole groups; the tail body predicates its last
                // group's store instead of writing past the output.
                const bool tail = (ggml_nelements(dst) % 64) != 0 && gaudi_add_tail_enabled();
                return desc_add_flat(l, tail ? "ggml_add_f32_tail" : "ggml_add_f32",
                                     dst->src[0], dst->src[1], dst, (uint64_t) ggml_nelements(dst));
            }
        case GGML_OP_MUL:
            {
                // D7: a * b, same shape (SWIGLU's silu(gate) * up) or b a
                // rank-1 {K} weight broadcast over rows (the model-norm
                // weight). Rows flatten to one work item each; K is the
                // kernel's 64-lane loop. Descriptors stay {K, rows} so the
                // kernel's {k, row} coordinates are plain k + row*K.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if (a == nullptr || b == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t k    = (uint32_t) a->ne[0];
                const uint32_t rows = (uint32_t) ggml_nrows(a);
                const bool     bc   = b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1;

                return desc_mul(l, a, b, dst, k, rows, bc);
            }
        case GGML_OP_GLU:
            {
                // D7: ggml_swiglu_split -> silu(gate) * up in one launch. The
                // FFN is [gate/up MUL_MATs] -> SWIGLU -> [down MUL_MAT], so
                // claiming it merges two device segments and removes the
                // gate/up panel copy per layer.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if (a == nullptr || b == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t k    = (uint32_t) dst->ne[0];
                const uint32_t rows = (uint32_t) ggml_nrows(dst);

                return desc_swiglu(l, a, b, dst, k, rows);
            }
        case GGML_OP_RMS_NORM:
            {
                // D7: one work point per row. eps lives in op_params and TPC
                // kernels only see tensors, so it is uploaded once per value
                // into the fd's repack arena (ggml-gaudi scalar cache).
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                float eps = 0.0f;
                memcpy(&eps, dst->op_params, sizeof(eps));
                const uint64_t eps_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), eps);
                if (eps_va == 0) {
                    return false;
                }

                ggml::gaudi::gaudi_launch_desc d = {};

                if (ggml_is_contiguous(a)) {
                    // shipped one-axis body: descriptor bytes unchanged
                    const uint32_t k    = (uint32_t) a->ne[0];
                    const uint32_t rows = (uint32_t) ggml_nrows(a);

                    d = desc_rms_norm(l, a, dst, eps_va, k, rows);
                } else {
                    d.tensors[1] = { eps_va, { 1, 0, 0, 0, 0 }, 4, {} };
                    d.n_inputs   = 2;
                    d.n_outputs  = 1;
                    // h192: the strided prefill views (delta q/k conv, attn Q).
                    // The op gate admits only dim0-unit f32 with dims 1-2 the
                    // only strided axes; the body carries index space
                    // {ne1, ne2} and walks the tensor unit through ELEMENT
                    // strides {1, nb1/4, nb2/4}. The output is dense (the gate
                    // requires ggml_is_contiguous(dst)), so its strides stay 0
                    // and the launcher takes the FCD-derived make_tensor.
                    const uint32_t k   = (uint32_t) a->ne[0];
                    const uint32_t ne1 = (uint32_t) a->ne[1];
                    const uint32_t ne2 = (uint32_t) a->ne[2];

                    ggml::gaudi::gaudi_tensor_view in = gaudi_tensor_view(a, l.device_fd());
                    in.strides[0] = 1;
                    in.strides[1] = (uint32_t) (a->nb[1] / 4);
                    in.strides[2] = (uint32_t) (a->nb[2] / 4);

                    d.kernel_name    = "ggml_rms_norm_f32_strided";
                    d.index_space[0] = ne1;
                    d.index_space[1] = ne2;
                    d.index_space[2] = 1;
                    d.tensors[0]     = in;
                    d.tensors[2]     = { gaudi_tensor_addr(dst, l.device_fd()), { k, ne1, ne2, 0, 0 }, 4, {} };
                }
                if (gdn_blk_try_hold(l, dst, d)) {
                    return true;
                }
                return l.launch(d) == 0;
            }
        case GGML_OP_SCALE:
            {
                // qwen3.5 hybrid ladder: dst = src * s over a flattened {N}.
                // The factor rides op_params and goes through the same
                // session-cached 4-byte device word as RMS_NORM's eps. One
                // work item per 64 f32 lanes (add_f32's geometry).
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                float s = 0.0f;
                memcpy(&s, dst->op_params, sizeof(s));
                float bias = 0.0f;
                memcpy(&bias, dst->op_params + 1, sizeof(bias));  // int32 array: index, not bytes
                if (bias != 0.0f) {
                    return false;  // ggml_scale_bias: the kernel has no add
                }
                const uint64_t s_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), s);
                if (s_va == 0) {
                    return false;
                }
                const uint64_t n = (uint64_t) ggml_nelements(dst);

                return desc_scale(l, dst, a, s_va, n);
            }
        case GGML_OP_UNARY:
            {
                // qwen3.5 hybrid ladder: SILU / SIGMOID / SOFTPLUS, one ELF
                // per op (compile-time variant, no mode word in the kernel).
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const char * kernel = nullptr;
                switch (ggml_get_unary_op(dst)) {
                    case GGML_UNARY_OP_SILU:     kernel = "ggml_unary_silu";     break;
                    case GGML_UNARY_OP_SIGMOID:  kernel = "ggml_unary_sigmoid";  break;
                    case GGML_UNARY_OP_SOFTPLUS: kernel = "ggml_unary_softplus"; break;
                    default: return false;
                }
                const uint64_t n = (uint64_t) ggml_nelements(dst);

                return desc_unary(l, kernel, a, dst, n);
            }
        case GGML_OP_ROPE:
            {
                // P1b: NORMAL-mode f32 rope with the device-side cos/sin. The
                // per-pair inverse frequency (freq_base, freq_scale and the
                // rope_freqs factors folded together) is a host-built table
                // cached by content, so nothing transcendental runs per token.
                const ggml_tensor * a = dst->src[0];  // {n_rot, n_head, n_tok}
                const ggml_tensor * b = dst->src[1];  // pos, I32
                const ggml_tensor * f = dst->src[2];  // optional freq factors
                const int           fd = l.device_fd();
                if (a == nullptr || b == nullptr || fd < 0) {
                    return false;
                }

                const int32_t * op = (const int32_t *) dst->op_params;
                const int       n_dims = op[1];
                float           freq_base, freq_scale, attn_factor;
                memcpy(&freq_base,   op + 5, sizeof(float));
                memcpy(&freq_scale,  op + 6, sizeof(float));
                memcpy(&attn_factor, op + 8, sizeof(float));

                std::vector<float> factors;
                if (!rope_factors_read(fd, f, n_dims, factors)) {
                    return false;
                }
                const uint64_t tab_va = rope_table_ensure(state, fd, n_dims, freq_base, freq_scale,
                                                          f != nullptr ? factors.data() : nullptr);
                const uint64_t af_va  = ggml::gaudi::gaudi_scalar_f32(state, fd, attn_factor);
                const uint64_t dir_va = rope_dir_ensure(state, fd);
                if (tab_va == 0 || af_va == 0 || dir_va == 0) {
                    return false;
                }

                return desc_rope(l, a, b, dst, tab_va, af_va, dir_va, n_dims);
            }
        case GGML_OP_GET_ROWS:
            {
                // h20: the delta-net tower's gather — dst[r, t] = table[r, idx[t]].
                // src[0] is the table (device-resident), src[1] the i32 row
                // indices, which llama keeps on the host: P1a pins that buffer
                // and the descriptor carries the driver VA, so the kernel reads
                // it in place. The row is data-dependent, so the table
                // descriptor's row axis is the whole plane.
                const ggml_tensor * table = dst->src[0];
                const ggml_tensor * idx   = dst->src[1];
                if (table == nullptr || idx == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t nc = (uint32_t) dst->ne[0];
                const uint32_t nr = (uint32_t) idx->ne[0];

                ggml::gaudi::gaudi_launch_desc d = {};
                d.kernel_name    = "ggml_get_rows_f32";
                d.index_space[0] = (nc + 63) / 64;
                d.index_space[1] = nr;              // output rows
                d.tensors[0]     = gaudi_tensor_view(table, l.device_fd());
                // the table may be a view with a padded row stride (the op-gate
                // `vs0` cases): the descriptor's dim1 stride must then carry
                // it, or the gather reads the wrong rows
                const uint32_t es = (uint32_t) ggml_element_size(table);
                if (table->nb[1] != (size_t) nc * es) {
                    d.tensors[0].strides[1] = (uint32_t) (table->nb[1] / es);
                }
                d.tensors[1]     = { gaudi_tensor_addr(idx, l.device_fd()), { nr, 0, 0, 0, 0 }, 4, {} };
                d.tensors[2]     = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs       = 2;
                d.n_outputs      = 1;
                return l.launch(d) == 0;
            }
        case GGML_OP_CPY:
            {
                // h21: flat f32 copy. The claim admits only operands that are
                // dense over the same element count (the delta-net's 3 MB state
                // write-back), so the copy is one 64-lane stream whatever the
                // tensors' ranks.
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const int      fd = l.device_fd();
                const uint64_t n  = (uint64_t) ggml_nelements(dst);

                // h42: the claim now admits the zero-element state CPY that a
                // single-sequence decode emits. graph_compute skips empty
                // nodes, but keep the dispatcher a no-op as well: dim0 would
                // be ceil(0/64) = 0, and a zero index space has bitten this
                // project before.
                if (n == 0) {
                    return true;
                }

                const uint32_t es = (uint32_t) ggml_element_size(a);

                // h42: the conv-state update. Source {K1, C, S} with a padded
                // row stride, destination the dense {K1*C, S} cache view; the
                // kernel walks both as 3-D tensors with explicit strides, one
                // 64-lane block along dim0 per work item (dim0 = K1 is short,
                // so the descriptor clips the load and the store is partial).
                if (!(ggml_is_contiguous(a) && ggml_is_contiguous(dst) &&
                      a->nb[0] == es && dst->nb[0] == es)) {
                    const uint32_t k1 = (uint32_t) a->ne[0];
                    const uint32_t c  = (uint32_t) a->ne[1];
                    const uint32_t s  = (uint32_t) a->ne[2];

                    // h299: the packed decode-form conv copy (opt-in seam,
                    // DEFAULT OFF). a->nb[1] == 4*es means the concat's dim0
                    // is exactly K1+1 (one new token), and the view must start
                    // one element in (s_idx = 1) on the dense 3C-row cache.
                    // Prefill (T > 1), the offset-0 rollback copies and
                    // bailingmoe3's 3-D {3,C,S} cache view (per-seq stride
                    // 9C) all fail the gate and take the current-strided arm
                    // unchanged. env_on's off arm is the EMPTY assignment.
                    static const bool cpy_packed = env_on("GGML_GAUDI_CPY_PACKED");
                    if (cpy_packed && k1 == 3 && (c % 16) == 0 &&
                        a->nb[1] == (size_t) 4 * es && a->view_src != nullptr &&
                        (const char *) a->data == (const char *) a->view_src->data + es &&
                        dst->ne[0] == (int64_t) k1 * c && dst->ne[1] == (int64_t) s &&
                        dst->ne[2] == 1 && dst->nb[1] == (size_t) k1 * c * es) {
                        return desc_copy_packed(l, a, dst, k1, c, s, es);
                    }

                    ggml::gaudi::gaudi_launch_desc d = {};
                    d.kernel_name    = "ggml_copy_f32";
                    d.index_space[0] = (k1 + 63) / 64;
                    d.index_space[1] = c;
                    d.index_space[2] = s;

                    d.tensors[0] = gaudi_tensor_view(a, fd);
                    d.tensors[1] = gaudi_tensor_view(dst, fd);
                    for (int i = 0; i < 2; i++) {
                        d.tensors[i].dims[0]    = k1;
                        d.tensors[i].dims[1]    = c;
                        d.tensors[i].dims[2]    = s > 1 ? s : 0;
                        d.tensors[i].strides[0] = 1;
                    }
                    d.tensors[0].strides[1] = (uint32_t) (a->nb[1] / es);
                    d.tensors[1].strides[1] = k1;
                    if (s > 1) {
                        d.tensors[0].strides[2] = (uint32_t) (a->nb[2] / es);
                        d.tensors[1].strides[2] = k1 * c;
                    }
                    d.n_inputs  = 1;
                    d.n_outputs = 1;
                    return l.launch(d) == 0;
                }

                return desc_copy_flat(l, a, dst, n);
            }
        case GGML_OP_GATED_DELTA_NET:
            {
                // h21: the delta-net recurrence. src[0..5] are q, k, v, g,
                // beta, state; the op's output packs the per-token attn scores
                // first and the K state snapshots after them, so the two output
                // descriptors point into dst at the two offsets. q/k/v are
                // views of the conv output with padded rows: their head/token
                // strides are passed through, dim0 is dense.
                const ggml_tensor * q    = dst->src[0];
                const ggml_tensor * kk   = dst->src[1];
                const ggml_tensor * v    = dst->src[2];
                const ggml_tensor * g    = dst->src[3];
                const ggml_tensor * beta = dst->src[4];
                const ggml_tensor * st   = dst->src[5];
                const int           fd   = l.device_fd();
                if (q == nullptr || kk == nullptr || v == nullptr || g == nullptr || beta == nullptr ||
                    st == nullptr || fd < 0) {
                    return false;
                }
                int32_t snapshots = 1;
                memcpy(&snapshots, dst->op_params, sizeof(snapshots));
                if (snapshots != 1) {
                    return false;  // the kernel writes the final snapshot only
                }

                const uint32_t sv = (uint32_t) st->ne[0];
                const uint32_t hv = (uint32_t) v->ne[1];
                const uint32_t nt = (uint32_t) v->ne[2];
                const uint32_t es = 4;

                auto strided = [fd, es](const ggml_tensor * t, uint32_t d0, uint32_t d1, uint32_t d2) {
                    ggml::gaudi::gaudi_tensor_view view = {};
                    view.device_addr   = gaudi_tensor_addr(t, fd);
                    view.element_size  = es;
                    view.dims[0]       = d0;
                    view.dims[1]       = d1;
                    view.dims[2]       = d2 > 1 ? d2 : 0;
                    view.strides[0]    = 1;
                    view.strides[1]    = (uint32_t) (t->nb[1] / es);
                    view.strides[2]    = (uint32_t) (t->nb[2] / es);
                    return view;
                };

                ggml::gaudi::gaudi_launch_desc d = {};
                // h139: A/B seam -- empty/unset selects the shipped 2-row body;
                // "ggml_gated_delta_net_f32_uj8" selects the unroll-8 ELF (the
                // loader strips the ggml_ prefix and appends _gaudi2.o, so this
                // resolves to kernels/gated_delta_net_f32_uj8_gaudi2.o). Magic
                // static: one getenv for the process; this sits on the
                // per-dispatch path.
                static const char * const gdn_env = getenv("GGML_GAUDI_GDN_KERNEL");
                d.kernel_name = (gdn_env != nullptr && gdn_env[0] != '\0')
                                    ? gdn_env : "ggml_gated_delta_net_f32";
                // one item per (head, row block): the item-count curve is the
                // measured lever on this part (K27). Keep in sync with
                // GDN_ROW_BLOCKS in the kernel and GGML_GAUDI_GDN_ROW_BLOCKS
                // in the glue.
                //
                // h173: the SHIPPED body is GDN_ROW_BLOCKS 2 (the 4-row
                // x2-reduce body at two row blocks), so the unset/empty default
                // and the shipped name take hv * 2. The h171 4-block body is
                // still loadable by name as the A/B control (rb4 / x2q_rb4).
                // The probe bodies that are still compiled at 8 (the h139 uj8
                // body, the h164 daddr body, the h167 ablations, the x2q body at
                // the old block count) fall through to 8; rb16 is the one
                // 16-block probe. A new block count must be named here. Magic
                // static: one lookup for the process, no per-dispatch
                // allocation (this is the per-dispatch path).
                static const uint32_t gdn_row_blocks = []() -> uint32_t {
                    if (gdn_env == nullptr || gdn_env[0] == '\0' ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32") == 0 ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_rb2") == 0 ||
                        strcmp(gdn_env, "ggml_gdn_red_x2q_rb2") == 0 ||
                        // h180: 2-block timing ablations (skeleton / flushless).
                        // h183: the four 2-block single-class ablations.
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_skel2") == 0 ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_noflush2") == 0 ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_abl2_load") == 0 ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_abl2_state") == 0 ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_abl2_attn") == 0 ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_abl2_reduce") == 0 ||
                        // h186: the two token-level classes (q/k loads, kq reduce).
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_abl2_qk") == 0 ||
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_abl2_kq") == 0 ||
                        // h195: the scalar-prologue class-price body (2 blocks, timing-only).
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_abl2_pro") == 0 ||
                        // h190: the cross-token q/k load-pipeline body (2 blocks).
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_pipe") == 0 ||
                        // h202: the cephes-exp prologue body (2 blocks, opt-in).
                        strcmp(gdn_env, "ggml_gated_delta_net_f32_cephes") == 0) {
                        return 2;
                    }
                    // h173: the block-count curve below 4. rb1/x2q_rb1 are the
                    // 1-block bodies; rb4/x2q_rb4 are the h171 4-block control
                    // (the previous shipped body). Each body is the same
                    // row-decomposition form with only its GDN_ROW_BLOCKS
                    // changed, so the item count is hv*N. The 8-row x2 form
                    // (x2q8r) is NOT mapped: it spilled 3328 B of VLM and is
                    // not built (kept in tests/ as the record).
                    if (strcmp(gdn_env, "ggml_gated_delta_net_f32_rb4") == 0 ||
                        strcmp(gdn_env, "ggml_gdn_red_x2q_rb4") == 0) {
                        return 4;
                    }
                    if (strcmp(gdn_env, "ggml_gated_delta_net_f32_rb1") == 0 ||
                        strcmp(gdn_env, "ggml_gdn_red_x2q_rb1") == 0) {
                        return 1;
                    }
                    if (strcmp(gdn_env, "ggml_gated_delta_net_f32_rb16") == 0) {
                        return 16;
                    }
                    return 8;
                }();
                d.index_space[0] = hv * gdn_row_blocks;
                d.tensors[0]     = strided(q, sv, (uint32_t) q->ne[1], nt);
                d.tensors[1]     = strided(kk, sv, (uint32_t) kk->ne[1], nt);
                d.tensors[2]     = strided(v, sv, hv, nt);
                d.tensors[3]     = strided(g, 1, hv, nt);
                d.tensors[4]     = strided(beta, 1, hv, nt);
                d.tensors[5]     = gaudi_tensor_view(st, fd);
                // attn is declared FLAT {sv*hv*nt}: the kernel's scalar store
                // (v_f32_st_tnsr_partial) honours only dim0 of its address --
                // measured h41, every (h,t) collapsed onto h=0,t=0 with a 3-D
                // descriptor. Flat indexing is the same memory element.
                const uint64_t dst_va  = gaudi_tensor_addr(dst, fd);
                const uint64_t attn_sz = (uint64_t) sv * hv * nt * es;
                d.tensors[6]           = { dst_va, { sv * hv * nt, 0, 0, 0, 0 }, es, {} };
                d.tensors[7]           = { dst_va + attn_sz, { sv, sv, hv, 0, 0 }, es, {} };
                for (int i = 0; i < 5; i++) {
                    d.tensors[i].device_addr = gaudi_tensor_addr(dst->src[i], fd);
                }
                d.n_inputs  = 6;
                d.n_outputs = 2;
                // h36 item 1: the block replaces this launch when every tower
                // operand resolved. It writes the same two dst areas, so the
                // state CPY downstream is unchanged; on refusal the held chain
                // is replayed and the shipped kernel runs.
                if (gdn_block_on() && gdn_blk.armed) {
                    gdn_blk.s_in = st;
                    gdn_blk.v    = v;
                    if (gdn_blk_fire(l, dst, d, state)) {
                        return true;
                    }
                    gdn_blk_replay(l);
                }
                return l.launch(d) == 0;
            }
        case GGML_OP_SET_ROWS:
            {
                // P1b: the KV-cache write. src[0] = the rows to store (f32),
                // src[1] = the i64 destination rows, and the op's *result* is
                // a view of the cache (src[2] == the cache tensor), so dst's
                // descriptor is the cache plane and the store is in place.
                // Under `-nkvo 1` that plane is host memory: P1a pins it and
                // the descriptor carries the driver VA, which is what lets the
                // write happen on the device without moving the cache.
                const ggml_tensor * rows = dst->src[0];
                const ggml_tensor * idx  = dst->src[1];
                if (rows == nullptr || idx == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t nc = (uint32_t) dst->ne[0];
                const uint32_t nr = (uint32_t) rows->ne[1];

                // f16 stores are 128 elements wide (one converted f32 pair),
                // f32 stores are one 64-lane vector
                return desc_set_rows(l, dst, rows, idx, nc, nr);
            }
        case GGML_OP_FLASH_ATTN_EXT:
            {
                // P1c: the fused decode attention. q/k/v arrive as *views*: llama
                // permutes the cache to {DK, heads, n_kv} and keeps q as
                // {DK, 1, n_head}, while test-backend-ops can hand over the
                // transposed twins. The descriptors therefore carry element
                // strides from nb[] and the dims are normalized here to
                // {DK, n_head, 1} / {DK, n_head_kv, n_kv} / {DV, n_head, 1}, so
                // the kernel has exactly one layout to reason about.
                const ggml_tensor * q = dst->src[0];
                const ggml_tensor * k = dst->src[1];
                const ggml_tensor * v = dst->src[2];
                const ggml_tensor * m = dst->src[3];
                const int           fd = l.device_fd();
                if (q == nullptr || k == nullptr || v == nullptr || m == nullptr || fd < 0) {
                    return false;
                }
                float scale = 0.0f;
                memcpy(&scale, dst->op_params, sizeof(float));
                const uint64_t scale_va = ggml::gaudi::gaudi_scalar_f32(state, fd, scale);
                if (scale_va == 0) {
                    return false;
                }

                // element strides; when `swap` the 1/2 axes are exchanged.
                auto view = [fd](const ggml_tensor * t, bool swap) {
                    ggml::gaudi::gaudi_tensor_view out = gaudi_tensor_view(t, fd);
                    const uint32_t es = (uint32_t) ggml_element_size(t);
                    // ggml tensors carry GGML_MAX_DIMS (4) strides; GAUDI_MAX_DIMS
                    // is 5, so reading t->nb[4] was one element past the array
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        out.strides[i] = (uint32_t) (t->nb[i] / es);
                    }
                    if (swap) {
                        std::swap(out.dims[1], out.dims[2]);
                        std::swap(out.strides[1], out.strides[2]);
                        // `gaudi_tensor_view` zeroes trailing extent-1 dims, and
                        // the swap can move such a zero onto an axis the kernel
                        // reads: a single KV head (nh == 1) presents k as
                        // {DK, n_kv, 1}, which trims to {DK, n_kv, 0} and swaps
                        // to {DK, 0, n_kv} — the kernel's NHK came out 0 and it
                        // divided by it (inf output). A zeroed dim is always an
                        // extent of 1, so restoring it is exact. (The caller
                        // then pins the axes it knows explicitly.)
                        if (out.dims[1] == 0) {
                            out.dims[1] = 1;
                        }
                        if (out.dims[2] == 0) {
                            out.dims[2] = 1;
                        }
                    }
                    return out;
                };

                // D8: which of q's dims 1/2 is the token axis. Mirrors the
                // claim in ggml-gaudi.cpp: the mask's row count when it is > 1,
                // else q's degenerate axis, else llama's {DK, n_tok, n_head}.
                const bool    q_tok1 = m->ne[1] > 1 ? (q->ne[1] == m->ne[1])
                                     : q->ne[1] == 1 ? true
                                                     : q->ne[2] != 1;
                const int64_t n_tok  = q_tok1 ? q->ne[1] : q->ne[2];
                const int64_t n_head = q_tok1 ? q->ne[2] : q->ne[1];
                const int64_t n_kv   = m->ne[0];

                // k/v: the rows axis is the one whose extent is the mask's
                // (llama permutes to {DK, heads, n_kv}, the test's kv_view twin
                // presents {DK, n_kv, heads}); we always hand the kernel
                // {DK, heads, n_kv}, so swap when rows sit in dim1
                const bool kv_swap = k->ne[1] == n_kv;
                const bool v_swap  = v->ne[1] == n_kv;

                ggml::gaudi::gaudi_launch_desc d = {};
                // h109/h113: the FA body seam. The default is the stage-(b)
                // 2-chain ELF (h113's card A/B at dev d75670174: 1B Q8_0
                // -nkvo 0 tg16 87.69 -> 105.94 (+20.8 %) and reversed
                // 87.72 -> 105.69 (+20.5 %); 1B Q5_K_M +18.7 %; pp32 flat to
                // -2.4 % (arm-order bias); kv4096 dk64 107.8 -> 77.9 ns/row/head
                // and dk128/256 faster, FLASH_ATTN_EXT 26/26, determinism 8/8).
                // "ggml_flash_attn_ext_f32" selects the shipped LUT-exp body
                // and "..._cephes" the stage-(a) body, both kept as A/B
                // controls. Read once — this sits on the per-dispatch path.
                static const char * fa_kernel_name = [] {
                    const char * v = getenv("GGML_GAUDI_FA_KERNEL");
                    return (v != nullptr && v[0] != '\0') ? v : "ggml_flash_attn_ext_f32_chains2";
                }();
                d.kernel_name    = fa_kernel_name;
                // one work item per (q head, q token), flat (D8). The second
                // dim carries the token count: it is the launcher's prefill
                // hint (columns > 1 -> every TPC) even though the kernel walks
                // the flat item range.
                d.index_space[0] = (uint32_t) (n_head * n_tok);
                d.index_space[1] = (uint32_t) n_tok;
                // q / out normalized to {D, n_tok, n_head}; out is ggml's
                // {DV, q->ne[2], q->ne[1]}, so its axes are swapped exactly
                // when q's are not.
                d.tensors[0]     = view(q, !q_tok1);
                d.tensors[0].dims[0] = (uint32_t) q->ne[0];
                d.tensors[0].dims[1] = (uint32_t) n_tok;
                d.tensors[0].dims[2] = (uint32_t) n_head;
                d.tensors[1]     = view(k, kv_swap);
                d.tensors[1].dims[1] = (uint32_t) (k->ne[1] * k->ne[2] / n_kv);
                d.tensors[1].dims[2] = (uint32_t) n_kv;
                d.tensors[2]     = view(v, v_swap);
                d.tensors[2].dims[1] = (uint32_t) (v->ne[1] * v->ne[2] / n_kv);
                d.tensors[2].dims[2] = (uint32_t) n_kv;
                d.tensors[3]     = view(m, false);
                // the mask is {n_kv, n_tok}: one row per q token (the claim
                // rejects a broadcast mask on a token batch), so the token
                // stride is the tensor's own
                d.tensors[3].dims[0]    = (uint32_t) n_kv;
                d.tensors[3].dims[1]    = (uint32_t) n_tok;
                d.tensors[3].strides[1] = n_tok > 1 ? d.tensors[3].strides[1] : 0u;
                d.tensors[3].dims[2]    = 0;
                d.tensors[3].strides[2] = 0;
                d.tensors[4]     = { scale_va, { 1, 0, 0, 0, 0 }, 4, {} };
                d.tensors[5]     = view(dst, q_tok1);
                d.tensors[5].dims[0] = (uint32_t) dst->ne[0];
                d.tensors[5].dims[1] = (uint32_t) n_tok;
                d.tensors[5].dims[2] = (uint32_t) n_head;
                d.n_inputs       = 5;
                d.n_outputs      = 1;

                if (env_on("GGML_GAUDI_CLAIM_TRACE")) {
                    // Dispatch-time half of the 2026-10-30 fault trace (h11
                    // item 0). supports_op runs before allocation, so the
                    // claim cannot bounds-check; here the buffer exists and
                    // the VA is resolved, which is the pair of facts that
                    // separates "the descriptor walks outside a faithful
                    // tensor" from "the mapping under it is short".
                    auto where = [](const ggml_tensor * t) {
                        const bool host = t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
                        return t->buffer == nullptr ? "none" : host ? "host" : "dev";
                    };
                    auto dump = [&](const char * tag, const ggml_tensor * t, const ggml::gaudi::gaudi_tensor_view & tv) {
                        const size_t bsize = t->buffer != nullptr ? ggml_backend_buffer_get_size(t->buffer) : 0;
                        const size_t off   = t->buffer != nullptr
                            ? (size_t) ((const char *) t->data - (const char *) ggml_backend_buffer_get_base(t->buffer))
                            : 0;
                        const size_t extent = (size_t) (t->ne[1] - 1) * t->nb[1] +
                                              (size_t) (t->ne[2] - 1) * t->nb[2] + (size_t) t->ne[0] * t->nb[0];
                        GGML_LOG_INFO("ggml-gaudi: fattn dispatch %s: %s buf %zu off %zu nbytes %zu extent %zu "
                                      "data %p va 0x%llx view=%d | desc dims %u %u %u strides %u %u %u es %u\n",
                                      tag, where(t), bsize, off, ggml_nbytes(t), extent, t->data,
                                      (unsigned long long) tv.device_addr, (int) (t->view_src != nullptr),
                                      tv.dims[0], tv.dims[1], tv.dims[2],
                                      tv.strides[0], tv.strides[1], tv.strides[2], tv.element_size);
                    };
                    dump("q", q, d.tensors[0]);
                    dump("k", k, d.tensors[1]);
                    dump("v", v, d.tensors[2]);
                    dump("m", m, d.tensors[3]);
                    dump("out", dst, d.tensors[5]);
                    GGML_LOG_INFO("ggml-gaudi: fattn dispatch: index_space %u %u ntok %lld tok_dim1 %d "
                                  "kv_swap %d v_swap %d scale 0x%llx\n",
                                  d.index_space[0], d.index_space[1], (long long) n_tok, (int) q_tok1,
                                  (int) kv_swap, (int) v_swap, (unsigned long long) scale_va);
                }

                return l.launch(d) == 0;
            }
        case GGML_OP_MUL_MAT:
            {
                // GEMV: one work item per output row (gemv_f32), or R rows
                // per work item in the block form (H4 Phase 2 / K1) —
                // GGML_GAUDI_TPC_ROWS picks R (default 1). The launcher's
                // tid slicing is opaque work-item counts, so partitioning
                // needs no change. Tensor order matches the kernel
                // signature: (activation, weight, output).
                const ggml_tensor * w = dst->src[0];  // {K, N}, FCD-first
                const ggml_tensor * x = dst->src[1];  // {K, 1}

                const uint32_t n = (uint32_t) w->ne[1];
                const uint32_t k = (uint32_t) w->ne[0];
                // K16: batch axis. n_tok == 1 is the decode GEMV; n_tok > 1 is
                // prefill (and the loader's 512-token weight probe). The
                // kernels carry it as index-space dim1 — one launch per op.
                const uint32_t n_tok = (uint32_t) x->ne[1];

                ggml::gaudi::gaudi_launch_desc d = {};

                // Quantized weights (catalogue K8a / D1): the int8 MAC kernel.
                // Rows live in the 256 MAC lanes and K is the software loop,
                // so the weight needs the interleaved repack and the
                // activation needs quantizing first (x_q + x_d in launcher
                // scratch). Rows pad up to a 256 multiple; the kernel
                // predicates its tail store on the real output extent.
                //
                // Q4_0 rides the same machinery: the weight plane is one
                // packed byte per (row, 2 weights) — half the Q8_0 bytes — and
                // the kernel unpacks the nibbles, pairing the low with element
                // j and the high with j+16 (ggml's block order).
                if (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0 ||
                    w->type == GGML_TYPE_MXFP4 || w->type == GGML_TYPE_Q6_K ||
                    w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K ||
                    w->type == GGML_TYPE_IQ4_XS) {
                    const bool     q4    = w->type == GGML_TYPE_Q4_0;
                    const bool     mx    = w->type == GGML_TYPE_MXFP4;
                    const bool     q6k   = w->type == GGML_TYPE_Q6_K;
                    const bool     q4k   = w->type == GGML_TYPE_Q4_K;
                    const bool     q5k   = w->type == GGML_TYPE_Q5_K;
                    const bool     iqx   = w->type == GGML_TYPE_IQ4_XS;
                    // the affine types share the scale+min planes and the
                    // quantizer variant that also emits the block sums
                    const bool     affine = q4k || q5k;
                    const bool     super  = q6k || q4k || q5k || iqx;  // QK_K types
                    const uint32_t nb    = k / 32;
                    const uint32_t n_pad = (n + 255) / 256 * 256;
                    // GGML_GAUDI_Q8_TRACE: step-by-step progress, for card bring-up
                    const bool trace = q8_trace_on();
                    if (nb == 0 || x->type != GGML_TYPE_F32 ||
                        (super && (k % 256) != 0) ||
                        (uint64_t) n_pad * k > 0x7FFFFFFFu || l.device_fd() < 0) {
                        return false;
                    }
                    // Q4_K/Q5_K are affine (d*sc*q - dmin*m), so they carry a
                    // third plane for the min and need the activation's block
                    // sums. IQ4_XS has no min term: it is MXFP4's pair with the
                    // kvalues_iq4nl table instead of E2M1.
                    uint64_t   w_q = 0, w_d = 0, w_m = 0;
                    // h266: a decode Q4_0 MUL_MAT reads the block-128 plane
                    // (the 51-cw body); every other Q4_0 reader -- the >= 4-col
                    // prefill tile and the D4 gate/up pair -- keeps the natural
                    // plane. Two maps, one selection, no key rewrite. w_pad is
                    // the 512-row-padded row count on the blk128 plane.
                    bool     q4_blk128 = q4 && q4_blk128_selected(n_tok, dst, l.real_device());
                    uint32_t w_pad     = n_pad;
                    const bool repacked =
                        q5k ? ggml::gaudi::gaudi_q5_k_repack(*state.arena, l.device_fd(), w, w_q, w_d, w_m)
                        : q4k ? ggml::gaudi::gaudi_q4_k_repack(*state.arena, l.device_fd(), w, w_q, w_d, w_m)
                        : iqx ? ggml::gaudi::gaudi_iq4_xs_repack(*state.arena, l.device_fd(), w, w_q, w_d)
                        : mx ? ggml::gaudi::gaudi_mxfp4_repack(*state.arena, l.device_fd(), w, w_q, w_d)
                             : (q4 ? (q4_blk128
                                          ? ggml::gaudi::gaudi_q4_0_blk128_repack(*state.arena, l.device_fd(), w, w_q,
                                                                                  w_d, w_pad)
                                          : ggml::gaudi::gaudi_q4_0_repack(*state.arena, l.device_fd(), w, w_q, w_d))
                                   : (q6k ? ggml::gaudi::gaudi_q6_k_repack(*state.arena, l.device_fd(), w, w_q, w_d)
                                          : ggml::gaudi::gaudi_q8_0_repack(*state.arena, l.device_fd(), w, w_q, w_d)));
                    if (!repacked) {
                        return false;
                    }
                    // K19/K38: the 16-entry decode table, replicated over 256 B
                    // and uploaded once per fd
                    const uint64_t lut = mx   ? ggml::gaudi::gaudi_mxfp4_lut(state, l.device_fd())
                                         : iqx ? ggml::gaudi::gaudi_iq4_xs_lut(state, l.device_fd())
                                               : 0;
                    if ((mx || iqx) && lut == 0) {
                        return false;
                    }
                    // K16: the quantizer writes x_q/x_d and the GEMV reads
                    // them, but they are two launches and a command submission
                    // is only FIFO *per queue*. The two use different
                    // partition counts (dim0 = K/32 blocks vs N_pad/256 row
                    // blocks), so a GEMV partition can start on a TPC while
                    // another TPC is still writing the activation it reads.
                    // Card evidence (h4-notes §16): with S8 pipelining on,
                    // every mid-size n > 1 case failed its NMSE gate
                    // (1e-3..6e-3 vs 5e-4) and GGML_GAUDI_PIPELINE=0 made the
                    // whole suite green. Drain after the quantizer.
                    //
                    // The scratch is double-buffered for the same reason: with
                    // pipelining the *next* op's quantizer is submitted while
                    // this op's GEMV is still in flight, and a single buffer
                    // would be overwritten underneath it. A buffer is only
                    // reused two ops later, and every op drains at this point,
                    // so two slots are enough.
                    static std::atomic<uint32_t> quant_rot{0};
                    const bool     use_hi   = (quant_rot.fetch_add(1, std::memory_order_relaxed) & 1u) != 0;
                    const size_t   xq_bytes = (size_t) k * n_tok;
                    const size_t   xd_bytes = (size_t) nb * n_tok * sizeof(float);

                    // D6: one quantize per distinct activation. `build_lora_mm`
                    // hands the same `cur` to wq/wk/wv and gate/up, so a layer
                    // emits 7 quantizer launches for 4 activations. Reuse the
                    // cached planes when the activation object repeats; see the
                    // cache's comment at the top of the file for why pointer
                    // identity is the sound key.
                    const bool d6_hit = quant_cache_on() && quant_cache_matches(x, k, n_tok, affine);
                    uint64_t   x_q = 0, x_d = 0, x_s = 0;
                    if (d6_hit) {
                        x_q = quant_cache_state.x_q;
                        x_d = quant_cache_state.x_d;
                        x_s = quant_cache_state.x_s;
                        ggml::gaudi::timing::get().quant_hits++;
                    } else {
                        // h31 item 0 probe: h30's own-allocation form behind a
                        // knob (it hangs under -nkvo 1; the shipped path below
                        // uses scratch()'s low half instead).
                        const uint64_t slot = (quant_cache_on() && quant_cache_slot_on())
                                                  ? quant_cache_slot(l, xq_bytes, xd_bytes, affine)
                                                  : 0;
                        const uint64_t xq_base = slot != 0 ? slot : l.scratch(2 * xq_bytes);
                        // Q4_K/Q5_K also need the per-block activation sums, one
                        // f32 per (block, column) — the same size as x_d, and
                        // double-buffered for the same reason. One allocation
                        // split in four keeps a single distinct scratch size per
                        // shape.
                        const uint64_t xd_base =
                            slot != 0 ? slot + ((xq_bytes + 63) & ~(size_t) 63)
                                      : l.scratch(affine ? 4 * xd_bytes : 2 * xd_bytes);
                        if (xq_base == 0 || xd_base == 0) {
                            return false;
                        }
                        // D6 pins the cached planes to the low half: the cache
                        // outlives the op, so it must not ride the rotation.
                        // batch_war_ orders a later same-size quantizer behind
                        // the GEMV that reads this half. The slot form has no
                        // rotation either: it is a dedicated buffer.
                        const bool lo = quant_cache_on() || slot != 0;
                        x_q = (use_hi && !lo) ? xq_base + xq_bytes : xq_base;
                        x_d = (use_hi && !lo) ? xd_base + xd_bytes : xd_base;
                        // scratch(): lo x_d | hi x_d | lo x_s | hi x_s
                        // slot:     x_d | x_s
                        x_s = !affine ? 0
                              : slot != 0 ? xd_base + xd_bytes
                                          : ((use_hi && !lo) ? xd_base + 3 * xd_bytes : xd_base + 2 * xd_bytes);
                    }
                    if (x_q == 0 || x_d == 0) {
                        return false;
                    }
                    if (trace) {
                        GGML_LOG_INFO("ggml-gaudi: %s trace: K %u N %u N_pad %u, w_q 0x%llx w_d 0x%llx "
                                      "scratch 0x%llx/0x%llx d6 %s\n", q4 ? "q4" : "q8", k, n, n_pad,
                                      (unsigned long long) w_q, (unsigned long long) w_d,
                                      (unsigned long long) x_q, (unsigned long long) x_d,
                                      d6_hit ? "hit" : "miss");
                    }
                    if (env_on("GGML_GAUDI_OP_TRACE")) {
                        fprintf(stderr, "[gaudi-d6] %s K %u n_tok %u x %p d6 %s "
                                        "x_q 0x%llx x_d 0x%llx x_s 0x%llx\n",
                                q4 ? "q4" : "q8", k, n_tok, (const void *) x, d6_hit ? "hit" : "miss",
                                (unsigned long long) x_q, (unsigned long long) x_d,
                                (unsigned long long) x_s);
                    }

                    // 1) quantize the activation: {K, n_tok} f32 -> i8 + f32
                    //    block scales, one launch over all columns. Skipped when
                    //    D6 hit: the cached planes already hold exactly these
                    //    bytes, and the launcher's address-range dependencies
                    //    still order this GEMV behind the quantizer that wrote
                    //    them.
                    // h270: with the blk128 GEMV selected, the activation
                    // quantizer also writes the packed plane (the PACK=1
                    // body): ONE launch carries x_q, x_d and the plane. A D6
                    // hit reuses the plane the cached quantize wrote. If the
                    // arena cannot be had, x_q_blk stays 0 and this op keeps
                    // the shipped quantizer, the natural plane and the body.
                    // h271: the plane is keyed by this activation, so only
                    // this activation's GEMVs read it.
                    uint64_t x_q_blk = 0;
                    if (q4_blk128) {
                        x_q_blk = d6_hit ? quant_cache_state.x_q_blk
                                         : ggml::gaudi::gaudi_q4_0_blk128_plane(state,
                                                                                l.device_fd(), k,
                                                                                n_tok, x);
                    }
                    if (!d6_hit) {
                    ggml::gaudi::gaudi_launch_desc q = {};
                    const bool quant_pack = q4_blk128 && x_q_blk != 0;
                    q.kernel_name    = quant_pack ? "ggml_quantize_q8_1_pack"
                                       : affine    ? "ggml_quantize_q8_1s"
                                                   : "ggml_quantize_q8_1";
                    // K35: both vector quantizers own 8 blocks (256 elements)
                    // per work item (keep in sync with K35_BLOCKS_PER_ITEM in
                    // the kernels).
                    q.index_space[0] = (nb + 7) / 8;
                    q.index_space[1] = n_tok;
                    q.tensors[0]     = gaudi_tensor_view(x, l.device_fd());
                    q.tensors[1]     = { x_q, { k, n_tok, 0, 0, 0 }, 1, {} };
                    q.tensors[2]     = { x_d, { nb, n_tok, 0, 0, 0 }, 4, {} };
                    q.n_inputs       = 1;
                    q.n_outputs      = 2;
                    if (quant_pack) {
                        // the blk128 packed activation plane: 4 x 256 B per
                        // 32-k block, the map the GEMV body reads
                        q.tensors[3] = { x_q_blk, { nb * 1024, n_tok, 0, 0, 0 }, 1, {} };
                        q.n_outputs  = 3;
                    } else if (affine) {
                        // the block sums the affine min term reads
                        q.tensors[3] = { x_s, { nb, n_tok, 0, 0, 0 }, 4, {} };
                        q.n_outputs  = 3;
                    }
                    if (trace) {
                        GGML_LOG_INFO("ggml-gaudi: %s trace: launching quantize\n", q4 ? "q4" : "q8");
                    }
                    ggml::gaudi::timing::get().quant_launches++;
                    if (l.launch(q) != 0) {
                        GGML_LOG_ERROR("ggml-gaudi: %s: quantize launch failed\n", q4 ? "q4" : "q8");
                        return false;
                    }
                    // ordering barrier (see the scratch comment above): the
                    // GEMV must not read x_q/x_d until every quantizer
                    // partition has retired. A batching launcher orders it
                    // itself — the pass's address-range dependencies see the
                    // quantizer's x_q/x_d outputs — and a drain here would
                    // split every MUL_MAT into two passes, which at 7 GEMVs per
                    // layer is most of a decode graph's passes.
                    if ((!l.batches() || env_on("GGML_GAUDI_BATCH_DRAIN")) && l.synchronize() != 0) {
                        GGML_LOG_ERROR("ggml-gaudi: %s: quantize drain failed\n", q4 ? "q4" : "q8");
                        return false;
                    }
                    if (trace) {
                        GGML_LOG_INFO("ggml-gaudi: %s trace: quantize done\n", q4 ? "q4" : "q8");
                    }
                    if (quant_cache_on()) {
                        quant_cache_store(x, k, n_tok, affine, x_q, x_d, x_s);
                        // h270: the D6 entry must know the plane exists, so a
                        // q/k/v trio (one activation) re-reads this exact
                        // buffer instead of launching a producer
                        quant_cache_state.x_q_blk = quant_pack ? x_q_blk : 0;
                    }
                    }

                    // h266/h270: the packed activation plane the blk128 body
                    // reads is the quantizer's third output (above), so there
                    // is no producer launch here: the GEMV reads the plane the
                    // quantize wrote -- or, on a D6 hit, the one its cached
                    // quantize wrote. If it could not be produced, drop back
                    // to the natural plane and the shipped body.
                    if (q4_blk128 && x_q_blk == 0) {
                        q4_blk128 = false;
                        w_pad     = n_pad;
                        if (!ggml::gaudi::gaudi_q4_0_repack(*state.arena, l.device_fd(), w, w_q, w_d)) {
                            return false;
                        }
                    }

                    // 2) int8 GEMV: w_q is flat bytes (one per weight for Q8_0,
                    //    one per 2 weights for Q4_0), w_d is {N_pad, blocks}
                    //    fp16 in natural row order. The output descriptor keeps
                    //    the real N, which is what bounds the tail store.
                    //
                    // K22: rows live in the 256 MAC lanes, so a launch has only
                    // N_pad/256 work items -- 16 at N=4096, against 24 TPCs.
                    // Below that the kernel is item-starved (311 GB/s at 16
                    // items vs 576 at 256, h4-notes §23.1), so Q8_0 splits K
                    // four ways and reduces: 200.2 -> 132.1 us at
                    // K=14336/N=4096 (§23.2). Q4_0/MXFP4 keep the split-1 path
                    // until they are measured the same way.
                    const uint32_t nrb         = n_pad / 256;
                    // OPT-IN: the split-K path is correct in the sim and in the
                    // mock (which agree with the reference on every shape) but
                    // wrong on the card, and the difference is not yet explained
                    // -- see h4-notes §23.3. Off by default so the shipped path
                    // stays the numeric one; GGML_GAUDI_SPLITK=1 enables it.
                    // ON by default for PREFILL only: with split-K the decode
                    // bench drops 39.1 -> 33.1 t/s (a second launch per GEMV, and
                    // decode is chunk-bound) while prefill goes 223.9 -> 253.4.
                    // GGML_GAUDI_SPLITK=0 disables, =1 forces it on for decode too.
                    // h32 item 0: the kernel-name and split-K seams are
                    // process-lifetime constants, but getenv walks the
                    // environment (~1 us on the card host) and this block runs
                    // for every quantized GEMV (3584 dispatches per pp32
                    // iteration). h31 cached D6/D4/OP_TRACE for the same reason
                    // and gained ~1 %; one read here covers all eight seams.
                    struct gemv_seams_t {
                        const char * splitk;
                        const char * q4;
                        const char * q4_tok;
                        const char * mx;
                        const char * q8;
                        const char * q4k;
                        const char * q5k;
                        const char * q6k;
                        const char * iqx;
                    };
                    static const gemv_seams_t seams = [] {
                        gemv_seams_t e{};
                        e.splitk = getenv("GGML_GAUDI_SPLITK");
                        e.q4     = getenv("GGML_GAUDI_Q4_KERNEL");
                        e.q4_tok = getenv("GGML_GAUDI_Q4_TOK_KERNEL");
                        e.mx     = getenv("GGML_GAUDI_MX_KERNEL");
                        e.q8     = getenv("GGML_GAUDI_Q8_KERNEL");
                        e.q4k    = getenv("GGML_GAUDI_Q4K_KERNEL");
                        e.q5k    = getenv("GGML_GAUDI_Q5K_KERNEL");
                        e.q6k    = getenv("GGML_GAUDI_Q6K_KERNEL");
                        e.iqx    = getenv("GGML_GAUDI_IQX_KERNEL");
                        return e;
                    }();
                    const char * sk_env = seams.splitk;
                    const bool   sk_off = sk_env != nullptr && sk_env[0] != '\0' && strcmp(sk_env, "0") == 0;
                    const bool   sk_all = sk_env != nullptr && sk_env[0] != '\0' && strcmp(sk_env, "1") == 0;
                    // "1" forces split-K for decode as well (the old meaning of
                    // any non-"0" value); any other non-empty value is a kernel
                    // name for the prefill path -- the same-binary A/B seam (K42:
                    // "ggml_gemv_q8_0_lanes_splitk4_k2").
                    const bool   sk_named = sk_env != nullptr && sk_env[0] != '\0' && !sk_off && !sk_all;
                    const bool   split_k = !sk_off && !q4 && !mx && !q6k && !affine && !iqx &&
                                           nrb < 32u && (n_tok > 1 || sk_all);
                    const uint32_t split_s     = split_k ? 4u : 1u;
                    // scratch() is keyed by size and every distinct size costs a full 768 MiB
                    // page (the driver rounds allocations), so an exact per-shape
                    // request starves the repack arena across many shapes. Round to
                    // 1 MiB buckets: a handful of sizes instead of one per shape.
                    const size_t partials_bytes =
                        split_k ? (((size_t) n * n_tok * split_s * sizeof(float)) + 0xFFFFF) & ~(size_t) 0xFFFFF
                                : 0;
                    const uint64_t partials_va = partials_bytes != 0 ? l.scratch(partials_bytes) : 0;
                    const bool     use_splitk  = split_k && partials_va != 0;
                    if (split_k && !use_splitk) {
                        GGML_LOG_WARN("ggml-gaudi: q8: split-K scratch unavailable, using the split-1 kernel\n");
                    }

                    // Probe seam: a Q4_0 kernel variant can be A/B'd through the
                    // real dispatch path (test-backend-ops / llama-bench) with
                    // GGML_GAUDI_Q4_KERNEL, without touching the shipped
                    // default. Same convention as the rung's GAUDI_Q8_KERNEL:
                    // the loader maps a dispatch name to kernels/<name>.o
                    // (e.g. ggml_gemv_q4_0_k2_pipe2). Empty/unset = shipped.
                    // (`q4kern`, not `q4k`: the latter is the Q4_K type flag.)
                    const char * q4kern = q4 ? seams.q4 : nullptr;
                    const bool   q4kern_on = q4kern != nullptr && q4kern[0] != '\0';
                    // h266: the blk128 body is shape-gated (n_tok == 1) and its
                    // plane is 512-row. A seam naming it must NOT force it at
                    // prefill: the natural plane and a 256-row index space would
                    // be launched with the blk body (OOB). It is a gate
                    // selector, not a kernel-name force.
                    const bool q4kern_blk =
                        q4kern_on && strcmp(q4kern, "ggml_gemv_q4_0_blk128shuf") == 0;
                    const bool q4kern_force = q4kern_on && !q4kern_blk;
                    // Prefill (>= 4 columns) uses the token-tiled Q4_0 kernel:
                    // one weight load/unpack feeds 4 columns, worth 1.30x at n=8
                    // and 1.20x at n=512 (h4-notes §25.2). Its last tile clamps
                    // dead columns onto the last real one, so it must not be used
                    // below 4 columns -- decode would do 4x the work for one.
                    const bool   q4_tok = q4 && n_tok >= 4;
                    // K21/Q4_0 zero-point diet: A/B the tiled prefill kernel
                    // without touching the shipped default. Only consulted on
                    // the tiled path (n_tok >= 4); decode uses Q4_KERNEL above.
                    const char * q4t = q4 ? seams.q4_tok : nullptr;
                    const bool   q4t_on = q4t != nullptr && q4t[0] != '\0';
                    // h142: ship the column-split body only on the shape the
                    // class measured a win for. `nrb == 1` is one 256-row
                    // weight tile -- m <= 256, the starved shape whose split
                    // pays 5.05x; every wider tile loses (h141: the broad
                    // `nrb < 24` gate is -0.64 % at n=8, -4.21 % at n=512).
                    // An explicit env name still wins, so the seam keeps its
                    // zw4/tok4/csplit controls. This is ONE predicate consumed
                    // by both the kernel name and the index space: splitting
                    // either one alone is h138's silent-mismatch trap.
                    // `!q4kern_force`: the decode seam's named body keeps its
                    // unsplit index space. (The blk128 seam name is a gate
                    // selector, not a force, so it does not disable the split.)
                    const bool q4t_split = q4 && q4_tok && !q4kern_force &&
                        (q4t_on ? strcmp(q4t, "ggml_gemv_q4_0_lanes_tok_zw4_csplit") == 0
                                : nrb == 1);
                    // MXFP4 has the same loop nest, same tiling, same guard
                    const bool   mx_tok = mx && n_tok >= 4;
                    // same seam for Q8_0; not applied to the split-K path, which
                    // has its own kernel and its own probe
                    const char * mxk = mx ? seams.mx : nullptr;
                    const bool   mxk_on = mxk != nullptr && mxk[0] != '\0';
                    const char * q8k = (!q4 && !mx && !q6k && !affine && !iqx && !use_splitk) ? seams.q8 : nullptr;
                    // K25: on the split-1 route (i.e. when split-K is off, or
                    // its scratch is unavailable) prefill tiles 4 columns per
                    // weight load, exactly like Q4_0/MXFP4. It is *only* the
                    // split-1 route: split-K stays the shipped prefill default
                    // because its f32 partial-sum order is what keeps the card
                    // bit-identical to the CPU (h4-notes §25.5), and tiling a
                    // path nothing dispatches would just be dead code. Below
                    // 4 columns the last tile clamps dead lanes onto the last
                    // real column -- 4x the work for one -- so decode keeps the
                    // untiled kernel.
                    const bool   q8_tok = !q4 && !mx && !q6k && !affine && !iqx && !use_splitk && n_tok >= 4;
                    // h157: the q8 kernel-name choice is a pure function
                    // (gaudi-q8-kernel-name.h) so its seam guard has a
                    // card-free test. The split-K route keeps its own kernel;
                    // decode (< 4 columns) may name any body; prefill may only
                    // be overridden by a name that is itself a tile variant
                    // (`_tok`), because any other named body silently replaced
                    // the tok4 tile and invalidated h155's pp rows.
                    const char * q8_splitk_name =
                        use_splitk ? (sk_named ? sk_env
                                               : (n_tok >= 2 ? "ggml_gemv_q8_0_lanes_splitk4_tok2_adiet"
                                                             : "ggml_gemv_q8_0_lanes_splitk4"))
                                   : nullptr;
                    // h158: shape-gated `_bc` selection at decode. The gate is
                    // a pure shape predicate (gaudi-q8-kernel-name.h) built from
                    // h157's five deployed-shape rows; it never overrides an
                    // explicit seam (the control/arms name their body), and it
                    // never runs on the split-K route or above 1 column.
                    // q8_seam_set: compose always assigns the knob, so "unset"
                    // arrives as "" -- the h158 trace caught a null-only check
                    // that silently selected nothing (0 `_bc` launches).
                    const char * q8_seam = q8k;
                    if (!ggml::gaudi::q8_seam_set(q8_seam) && !use_splitk &&
                        !q4 && !mx && !q6k && !affine && !iqx && !q8_tok &&
                        ggml::gaudi::q8_prefers_bc_body(n_tok, nrb, k)) {
                        q8_seam = ggml::gaudi::Q8_KERNEL_BC;
                    }
                    const ggml::gaudi::q8_kernel_choice q8_choice =
                        ggml::gaudi::q8_gemv_kernel_name(q8_splitk_name, q8_tok, q8_seam);
                    if (q8_choice.refused) {
                        // once per process: this block runs per quantized GEMV
                        static const bool logged = [] {
                            GGML_LOG_WARN("ggml-gaudi: q8: GGML_GAUDI_Q8_KERNEL names a non-tile "
                                          "body; prefill selects the tok4 tile, refusing the seam "
                                          "(a tile variant must contain \"_tok\")\n");
                            return true;
                        }();
                        (void) logged;
                    }

                    // K36/K37: the affine types get the same token tile at
                    // prefill (>= 4 columns; the tile clamps dead columns onto
                    // the last real one, so below that it would do 4x the work).
                    // They stay out of split-K. Each seam selects a grid variant
                    // by name (e.g. ggml_gemv_q4_k_tok2_uj4) for the card sweep.
                    const char * q4kk    = q4k ? seams.q4k : nullptr;
                    const bool   q4kk_on = q4kk != nullptr && q4kk[0] != '\0';
                    const bool   q4k_tok = q4k && n_tok >= 4;
                    const char * q5kk    = q5k ? seams.q5k : nullptr;
                    const bool   q5kk_on = q5kk != nullptr && q5kk[0] != '\0';
                    const bool   q5k_tok = q5k && n_tok >= 4;
                    // K43: q6_K body/tile A/B by name. Empty = the shipped
                    // tiled body; ggml_gemv_q6_k_lanes_pre_k21 is the pre-K21
                    // control and ggml_gemv_q6_k_lanes the untiled control.
                    // h76: the 4-column prefill point is the n_tok >= 4 body.
                    // h75/h76 card: 1.63x n=8 / 1.51x n=512, exact 532/532, and
                    // 1B Q4_K_M pp32 735.89 -> 774.64 t/s (+5.27 %); it spills
                    // 2816 B / 11 st_l_v (fewer than every other shipped
                    // 4-column default) and ships under the counted
                    // check_no_vlm exception in kernels/CMakeLists.txt. Decode
                    // and short tiles keep the 2-column/untiled bodies.
                    const char * q6kk    = q6k ? seams.q6k : nullptr;
                    const bool   q6kk_on = q6kk != nullptr && q6kk[0] != '\0';
                    const bool   q6k_tok = q6k && n_tok >= 2;
                    const bool   q6k_tok4 = q6k && n_tok >= 4;
                    // K38: IQ4_XS ships untiled and tiled like MXFP4
                    const char * iqxk    = iqx ? seams.iqx : nullptr;
                    const bool   iqxk_on = iqxk != nullptr && iqxk[0] != '\0';
                    const bool   iqx_tok = iqx && n_tok >= 4;

                    // 2026-10-30: both Q4_0 defaults are the zero-point + index-walk
                    // kernels (K26/K21). Decode 266.74 -> 254.83 us (-4.5 %), prefill
                    // n=512 37.78 -> 35.53 ms (-6.0 %), 296/296, arithmetic exact.
                    // The pre-diet kernels stay loadable by name for A/B:
                    // Q4_KERNEL=ggml_gemv_q4_0_lanes, Q4_TOK_KERNEL=ggml_gemv_q4_0_lanes_tok4.
                    d.kernel_name    = q5k ? (q5kk_on ? q5kk
                                                   : (q5k_tok ? "ggml_gemv_q5_k_lanes_tok4"
                                                              : "ggml_gemv_q5_k_lanes"))
                                         : q4k ? (q4kk_on ? q4kk
                                                   : (q4k_tok ? "ggml_gemv_q4_k_lanes_tok4"
                                                              : "ggml_gemv_q4_k_lanes"))
                                         : iqx ? (iqxk_on ? iqxk
                                                   : (iqx_tok ? "ggml_gemv_iq4_xs_lanes_tok4"
                                                              : "ggml_gemv_iq4_xs_lanes"))
                                         : q6k ? (q6kk_on ? q6kk
                                                          : (q6k_tok4 ? "ggml_gemv_q6_k_tok4_uj2"
                                                                      : (q6k_tok ? "ggml_gemv_q6_k_lanes_tok2"
                                                                                 : "ggml_gemv_q6_k_lanes")))
                                         : mx ? (mxk_on ? mxk
                                                   : (mx_tok ? "ggml_gemv_mxfp4_lanes_tok4"
                                                             : "ggml_gemv_mxfp4_lanes"))
                                         : (q4 ? (q4_blk128
                                                          ? "ggml_gemv_q4_0_blk128shuf"
                                                          : (q4kern_force
                                                                 ? q4kern
                                                                 : (q4_tok
                                                                        ? (q4t_on
                                                                               ? q4t
                                                                               : (q4t_split ? "ggml_gemv_q4_0_lanes_tok_zw4_csplit"
                                                                                            : "ggml_gemv_q4_0_lanes_tok_zw4"))
                                                                        : "ggml_gemv_q4_0_zp")))
                                               : q8_choice.name);
                    // h138/h142: the column-split Q4_0 prefill body folds the
                    // column tile into dim0 (one item per row block x column
                    // tile), so it needs a flat index space instead of
                    // dim1 = n_tok. The same `q4t_split` predicate selected
                    // the kernel name above -- they must move together.
                    // h266: the blk128 body's item is a 512-row block.
                    d.index_space[0] = q4t_split
                                           ? nrb * ((n_tok + 3) / 4)
                                           : (q4_blk128 ? w_pad / 512
                                                        : nrb * (use_splitk ? split_s : 1u));
                    d.index_space[1] = q4t_split ? 1u : n_tok;
                    if (affine) {
                        // six operands: activation (q, scale, block sum) then
                        // weight (codes, scale, min), output last. Q4_K packs
                        // two codes per byte, Q5_K one per byte.
                        d.tensors[0] = { x_q, { k, n_tok, 0, 0, 0 }, 1, {} };
                        d.tensors[1] = { x_d, { nb, n_tok, 0, 0, 0 }, 4, {} };
                        d.tensors[2] = { x_s, { nb, n_tok, 0, 0, 0 }, 4, {} };
                        d.tensors[3] = { w_q, { n_pad * (q5k ? k : k / 2), 0, 0, 0, 0 }, 1, {} };
                        d.tensors[4] = { w_d, { n_pad, nb, 0, 0, 0 }, 2, {} };
                        d.tensors[5] = { w_m, { n_pad, nb, 0, 0, 0 }, 2, {} };
                        d.tensors[6] = gaudi_tensor_view(dst, l.device_fd());
                        d.n_inputs   = 6;
                    } else {
                        // h155/W-B: the `_bc` seam body reads x_q through a
                        // 4-byte-element i32 view {K/4, n} (one packed load
                        // feeds four broadcasts); every other body takes one
                        // byte per element. Arithmetic is identical.
                        const size_t qkl   = strlen(d.kernel_name);
                        const bool   q8_bc = qkl > 3 && strcmp(d.kernel_name + qkl - 3, "_bc") == 0;
                        if (q4_blk128) {
                            // h266: flat packed activation plane (4 x 256 B per
                            // 32-k block) and a 512-row-padded weight item; the
                            // body walks both as flat byte addresses.
                            d.tensors[0] = { x_q_blk, { nb * 1024, n_tok, 0, 0, 0 }, 1, {} };
                            d.tensors[1] = { x_d, { nb, n_tok, 0, 0, 0 }, 4, {} };
                            d.tensors[2] = { w_q, { w_pad * (k / 2), 0, 0, 0, 0 }, 1, {} };
                            d.tensors[3] = { w_d, { w_pad, nb, 0, 0, 0 }, 2, {} };
                            d.tensors[4] = gaudi_tensor_view(dst, l.device_fd());
                            d.n_inputs   = 4;
                        } else if (q8_bc) {
                            d.tensors[0] = { x_q, { k / 4, n_tok, 0, 0, 0 }, 4, {} };
                        } else {
                            d.tensors[0] = { x_q, { k, n_tok, 0, 0, 0 }, 1, {} };
                        }
                        if (!q4_blk128) {
                            d.tensors[1] = { x_d, { nb, n_tok, 0, 0, 0 }, 4, {} };
                            d.tensors[2] = { w_q, { (q4 || mx || iqx) ? n_pad * (k / 2) : n_pad * k, 0, 0, 0, 0 }, 1, {} };
                            // MXFP4's block scale is E8M0 (2^(e-128)) and IQ4_XS's
                            // is the signed d*(ls-32); both live in f32 and the
                            // kernel loads them directly. Q6_K's scale block is 16
                            // elements (ggml's sub-scale granularity), not the
                            // activation quantizer's 32.
                            d.tensors[3] = { w_d, { n_pad, q6k ? k / 16 : nb, 0, 0, 0 }, (mx || iqx) ? 4u : 2u, {} };
                        }
                        if (mx || iqx) {
                            d.tensors[4] = { lut, { 256, 0, 0, 0, 0 }, 1, {} };
                            d.tensors[5] = gaudi_tensor_view(dst, l.device_fd());
                            d.n_inputs   = 5;
                        } else if (use_splitk) {
                            d.tensors[4] = { partials_va, { n, split_s, n_tok, 0, 0 }, 4, {} };
                            d.n_inputs   = 4;
                        } else {
                            d.tensors[4] = gaudi_tensor_view(dst, l.device_fd());
                            d.n_inputs   = 4;
                        }
                    }
                    d.n_outputs      = 1;
                    if (use_splitk) {
                        // the items exist now, so every TPC can be filled (the
                        // S7b decode cap was set from a 16-item shape)
                        d.parts_hint = 24;  // clamped to the launcher's TPC count
                    }
                    if (trace) {
                        GGML_LOG_INFO("ggml-gaudi: %s trace: launching gemv (items %u, kernel %s)\n",
                                      q4 ? "q4" : "q8", d.index_space[0], d.kernel_name);
                    }
                    // D4: gate and up as one launch. h33 extends it to Q4_0
                    // (the 27B's ffn pair) through GGML_GAUDI_D4_Q4, which is
                    // DEFAULT OFF on the measured batch-carrier divergence —
                    // see d4_q4_on(). Split-K and the >= 4-column token tile
                    // have their own kernels and stay two-launch.
                    const bool d4_q4_ok = q4 && !q4_tok && d4_q4_on();
                    // h104: the affine Q4_K pair. h112 adds the same pair for
                    // Q5_K (opt-in until its card gate): the >= 4-column
                    // prefill tile keeps its own two-launch kernel (`*_tok`).
                    const bool d4_q4k_ok = q4k && !q4k_tok && d4_q4k_on();
                    const bool d4_q5k_ok = q5k && !q5k_tok && d4_q5k_on();
                    const bool d4_ok = d4_on() && l.real_device() && !mx && !q6k && !iqx &&
                                       !use_splitk && !q8_tok && (!q5k || d4_q5k_ok) &&
                                       (!q4k || d4_q4k_ok) && (!q4 || d4_q4_ok);
                    if (op_trace_on() && strstr(dst->name, "ffn") != nullptr) {
                        fprintf(stderr, "[gaudi-d4] cand %s ok %d pairs %d held %d\n", dst->name, (int) d4_ok,
                                (int) d4_pairs(dst), (int) d4_state.armed);
                    }
                    const int d4_h = d4_ok ? d4_half(dst) : 0;
                    if (d4_h != 0 && d4_pairs(dst)) {
                        if (affine) {
                            // affine pair: 11 operands (see d4_launch_fused_q4k)
                            const bool fused = d4_launch_fused_q4k(l, d4_state, dst, d4_h, x_q, x_d, x_s,
                                                                   w_q, w_d, w_m, k, n_tok, nb, n_pad, nrb,
                                                                   q5k, "up+gate");
                            d4_state.armed = false;
                            return fused;
                        }
                        const uint32_t wq_n = q4 ? n_pad * (k / 2) : n_pad * k;
                        const bool fused = d4_launch_fused(l, d4_state, dst, d4_h, x_q, x_d, w_q, w_d, k, n_tok,
                                                           nb, n_pad, nrb, wq_n,
                                                           q4 ? d4_q4_kernel_name()
                                                              : d4_q8_kernel_name(),
                                                           "up+gate");
                        d4_state.armed = false;
                        return fused;
                    }
                    if (d4_h != 0) {
                        // hold this launch for one dispatch; the next node is
                        // either the other half (fuse) or something else (flush
                        // first, at the dispatch entry)
                        d4_state           = d4_pending{};
                        d4_state.armed     = true;
                        d4_state.half      = d4_h;
                        d4_state.d         = d;
                        d4_state.x         = x;
                        d4_state.w         = w;
                        d4_state.dst       = dst;
                        d4_state.n         = n;
                        d4_state.k         = k;
                        d4_state.n_tok     = n_tok;
                        return true;
                    }
                    // h89: V+K as one launch. Same one-node hold rule; the
                    // shipped pair kernel is valid here because V and K share
                    // the activation, K and the padded row count (the kernel
                    // derives nrb from wd_a and uses one row0 for both slots).
                    // Q8_0 plain lanes only: the Q4_0 half is the 27B's, whose
                    // own fused path has separate guards.
                    const bool vk_ok = vk_on() && l.real_device() && !q4 && !mx && !q6k && !affine &&
                                       !iqx && !use_splitk && !q8_tok;
                    const int vk_h = vk_ok ? vk_half(dst) : 0;
                    if (vk_h != 0 && vk_pairs(dst)) {
                        const bool fused = d4_launch_fused(l, vk_state, dst, vk_h, x_q, x_d, w_q, w_d, k, n_tok,
                                                           nb, n_pad, nrb, n_pad * k,
                                                           d4_q8_kernel_name(), "v+k");
                        vk_state.armed = false;
                        return fused;
                    }
                    if (vk_h != 0) {
                        vk_state           = d4_pending{};
                        vk_state.armed     = true;
                        vk_state.half      = vk_h;
                        vk_state.d         = d;
                        vk_state.x         = x;
                        vk_state.w         = w;
                        vk_state.dst       = dst;
                        vk_state.n         = n;
                        vk_state.k         = k;
                        vk_state.n_tok     = n_tok;
                        return true;
                    }
                    if (env_on("GGML_GAUDI_DUMP_GEMV")) {
                        // canary: if the output still holds this after the
                        // launch, the kernel's store loop never executed
                        const float canary[8] = { -777.0f, -777.0f, -777.0f, -777.0f,
                                                  -777.0f, -777.0f, -777.0f, -777.0f };
                        ggml_backend_tensor_set(dst, canary, 0, sizeof(canary));
                    }
                    const int rc = l.launch(d);
                    if (trace) {
                        GGML_LOG_INFO("ggml-gaudi: %s trace: gemv done rc=%d\n", q4 ? "q4" : "q8", rc);
                    }
                    if (rc == 0 && use_splitk) {
                        // K22: sum the S partials into dst. Both launches land in
                        // the same pass; the pass's address-range dependencies see
                        // partials as this launch's output and the reduce's input,
                        // so no drain is needed here.
                        const ggml::gaudi::gaudi_launch_desc r =
                            desc_reduce_splitk(l, partials_va, n, split_s, n_tok, dst);
                        if (trace) {
                            GGML_LOG_INFO("ggml-gaudi: q8 trace: reduce launch (items %u)\n", r.index_space[0]);
                        }
                        if (l.launch(r) != 0) {
                            GGML_LOG_ERROR("ggml-gaudi: q8: split-K reduce launch failed\n");
                            return false;
                        }
                    }
                    if (rc == 0 && env_on("GGML_GAUDI_DUMP_GEMV")) {
                        // diagnostic oracle: the same dispatch runs under the
                        // mock (stub) with the same real weights/activations, so
                        // comparing these lines between card and stub says
                        // whether the device kernel or the wiring is wrong
                        l.synchronize();
                        float v[8] = {};
                        float xv[4] = {};
                        ggml_backend_tensor_get(dst, v, 0, sizeof(v));
                        ggml_backend_tensor_get(dst->src[1], xv, 0, sizeof(xv));
                        GGML_LOG_INFO("ggml-gaudi: DUMP_GEMV %s [%u x %u, k %u] x: %.6f %.6f %.6f %.6f "
                                      "| out: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n", dst->name, n,
                                      n_tok, k, xv[0], xv[1], xv[2], xv[3], v[0], v[1], v[2], v[3], v[4],
                                      v[5], v[6], v[7]);
                        if (env_on("GGML_GAUDI_DUMP_GEMV_HEX")) {
                            dump_gemv_hex(dst, v, xv);
                        }
                        if (env_on("GGML_GAUDI_DUMP_GEMV_HASH")) {
                            GGML_LOG_INFO("%s", dump_gemv_hash(dst));
                        }
                    }
                    return rc == 0;
                }

                // K5 (default): 64 output rows in the 64 lanes. Needs a
                // N-fastest weight copy — the tensor unit will not walk a
                // non-unit dim0 stride (h4-oracle-notes §6), so the first GEMV
                // on a weight materialises one (2x device memory for f32).
                // Falls back to the row-per-item kernel whenever that is not
                // possible (mock launcher, N % 64 != 0, allocation failure).
                // GGML_GAUDI_GEMV_LANES=0 forces the old path.
                {
                    // OPT-IN while the kernel's per-k broadcast is unresolved:
                    // v_f32_mov_b does not broadcast (the .tpcasm reuses one
                    // vector for every MAC), which x==1 hides — see
                    // h4-oracle-notes §6. Enable with GGML_GAUDI_GEMV_LANES=1
                    // only for further probing. f32 only: the N-fastest
                    // repack is an f32 copy.
                    const char * v    = getenv("GGML_GAUDI_GEMV_LANES");
                    const bool   want = v != nullptr && strcmp(v, "1") == 0;
                    if (want && n_tok == 1 && w->type == GGML_TYPE_F32 && n >= 64 && (n % 64) == 0 &&
                        l.device_fd() >= 0) {
                        const uint64_t repacked = ggml::gaudi::gaudi_gemv_repack(*state.arena, l.device_fd(), w);
                        if (repacked != 0) {
                            d.kernel_name    = "ggml_gemv_lanes";
                            d.index_space[0] = n / 64;
                            d.tensors[0]     = gaudi_tensor_view(x, l.device_fd());
                            d.tensors[1]     = gaudi_tensor_view(w, l.device_fd());
                            d.tensors[1].device_addr = repacked;
                            // {N, K} over the N-fastest copy: dim0 (rows) is
                            // contiguous, so a 64-lane load walks rows
                            d.tensors[1].dims[0]    = n;
                            d.tensors[1].dims[1]    = k;
                            d.tensors[1].strides[0] = 1;
                            d.tensors[1].strides[1] = n;
                            d.tensors[2]     = gaudi_tensor_view(dst, l.device_fd());
                            d.n_inputs       = 2;
                            d.n_outputs      = 1;
                            return l.launch(d) == 0;
                        }
                    }
                }

                // bf16 / f16 weights (H4 Phase 4 / catalogue D1): the H2 bf16
                // kernel and its f16 twin upconvert the weight row exactly
                // (convert_{bfloat,half}128_to_float128) and run the same f32
                // MAC + reduce, so the launch form is unchanged — only the
                // weight descriptor's element size (2 B -> element-size type 1)
                // and the load intrinsic differ.
                if (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16) {
                    if (n_tok != 1) {
                        // h133: the f16 token-tile prefill GEMM. The f32
                        // activation is cast once into scratch (exactly like
                        // the K3/K15 wide-activation GEMV path), the weight is
                        // repacked N-fastest once per tensor, and one launch
                        // covers ceil(N/128) row blocks x ceil(n_tok/8) column
                        // tiles, 8 MACs per weight load. The shape gates match
                        // supports_op: N % 128 == 0 (full 128-lane stores),
                        // n_tok % 8 == 0 (full column tiles).
                        // GGML_GAUDI_F16_GEMM=1 enables it: the card A/B at
                        // ce59a1e00 measured the GEMM SLOWER than the CPU
                        // fallback (1B F16 pp512 363.53 vs 389.77 t/s, -6.75 %),
                        // so the shipped default is the CPU path. bf16 keeps
                        // the old decode-only path until its own twin lands.
                        // Mock/stub runs never take this (real_device()).
                        static const char * const f16g_env = getenv("GGML_GAUDI_F16_GEMM");
                        const bool f16g_on = f16g_env != nullptr && f16g_env[0] != '\0' &&
                                             !(f16g_env[0] == '0' && f16g_env[1] == '\0');
                        const bool f16_gemm = f16g_on && l.real_device() && w->type == GGML_TYPE_F16 &&
                                              n_tok >= 8 && (n_tok % 8) == 0 && (n % 128) == 0;
                        if (!f16_gemm) {
                            // the upconvert kernels carry no token axis
                            // (supports_op rejects this form; keep the
                            // dispatcher honest)
                            return false;
                        }
                        static std::atomic<uint32_t> wide_rot{0};
                        const size_t x16_bytes = (size_t) k * n_tok * 2;
                        const size_t x16_alloc = (x16_bytes + 0xFFFFF) & ~(size_t) 0xFFFFF;
                        const uint64_t x16_base = l.scratch(2 * x16_alloc);
                        const bool      use_hi =
                            (wide_rot.fetch_add(1, std::memory_order_relaxed) & 1u) != 0;
                        const uint64_t x16_va =
                            x16_base == 0 ? 0 : x16_base + (use_hi ? x16_alloc : 0);
                        if (x16_va == 0) {
                            return false;
                        }
                        if (!desc_cast_f32_f16(l, x, x16_va, k, n_tok)) {
                            GGML_LOG_ERROR("ggml-gaudi: f16 GEMM: cast launch failed\n");
                            return false;
                        }
                        const uint64_t w16_va = f16_repack_ensure(*state.arena, l.device_fd(), w);
                        if (w16_va == 0) {
                            return false;
                        }
                        // 128 output rows per item, K2_N = 8 columns per item
                        return desc_gemm_f16_wide_tok(l, x16_va, w16_va, dst, k, n_tok, n);
                    }
                    // K3/K15 (measured 2026-10-31): a 16-bit ACTIVATION turns
                    // the per-row upconvert + 2 f32 MACs into one
                    // v_bf16/f16_mac_acc32_b (128 MACs, f32 accumulate) and 3
                    // loads into 2 -- 699.4 -> 404.5 us at m=4096/k=14336/6
                    // parts, 416.7 -> 250.8 at 12 parts (1.66-1.73x). The
                    // activation is cast once into scratch (K/128 work items
                    // against the GEMV's N rows), so the GEMV never re-pays it.
                    // Numerics: bf16 activation NMSE 3.2e-6 / f16 3.0e-8 at
                    // k=14336 against the MUL_MAT gate's 5e-4.
                    // GGML_GAUDI_WIDE_ACT=0 restores the upconvert kernels (the
                    // A/B). Default on for a real TPC device only: the mock
                    // launcher CPU-computes a fixed kernel set and has neither
                    // the cast nor the wide bodies, and its device_fd() is the
                    // fake device's, so the discriminator is real_device().
                    const bool f16w     = w->type == GGML_TYPE_F16;
                    bool       wide_act = l.real_device();
                    if (const char * v = getenv("GGML_GAUDI_WIDE_ACT"); v != nullptr && v[0] != '\0') {
                        wide_act = strcmp(v, "0") != 0 && l.real_device();
                    }
                    if (wide_act) {
                        // double-buffered like the quantizer: with S18's pass
                        // overlap the next op's cast can be in flight while this
                        // GEMV still reads the previous slot.
                        static std::atomic<uint32_t> wide_rot{0};
                        const size_t x16_bytes = (size_t) k * n_tok * 2;
                        const size_t x16_alloc = (x16_bytes + 0xFFFFF) & ~(size_t) 0xFFFFF;
                        const uint64_t x16_base  = l.scratch(2 * x16_alloc);
                        const bool     use_hi =
                            (wide_rot.fetch_add(1, std::memory_order_relaxed) & 1u) != 0;
                        const uint64_t x16_va = x16_base == 0 ? 0 : x16_base + (use_hi ? x16_alloc : 0);
                        if (x16_va == 0) {
                            wide_act = false;  // no scratch: fall back to upconvert
                        } else {
                            if (!desc_cast_wide_act(l, f16w ? "ggml_cast_f32_to_f16" : "ggml_cast_f32_to_bf16",
                                                    x, x16_va, k, n_tok)) {
                                GGML_LOG_ERROR("ggml-gaudi: cast: launch failed\n");
                                return false;
                            }
                            return desc_gemv_wide_act(l, f16w ? "ggml_gemv_f16a" : "ggml_gemv_bf16a",
                                                      x16_va, w, dst, k, n_tok, n);
                        }
                    }
                    return desc_gemv_upconvert(l, w->type == GGML_TYPE_F16 ? "ggml_gemv_f16" : "ggml_gemv_bf16",
                                               x, w, dst, n);
                }

                // h73 item 0: f32 token tile. The shipped body runs its k loop
                // inside the column loop and the launcher partitions only dim0,
                // so every work item re-reads the whole weight plane per token
                // prefill. GGML_GAUDI_F32_KERNEL names a variant through this
                // same dispatch path (the loader maps the name to
                // kernels/<name>.o): ggml_gemv_f32_tok4 (the shipping shape, four
                // columns share each weight load) or ggml_gemv_f32_tok2 (the
                // low-pressure control). Empty/unset = the shipped untiled call,
                // byte-identical. Below 2 columns a tile would re-read the one
                // real column K2_TOK times, so decode never takes it. The mock
                // launcher CPU-computes a fixed kernel set and knows neither
                // body, so the discriminator is real_device().
                if (l.real_device() && w->type == GGML_TYPE_F32 && n_tok >= 2) {
                    // magic static: one getenv for the process (h31's seam cache)
                    static const char * const f32k_env = getenv("GGML_GAUDI_F32_KERNEL");
                    if (f32k_env != nullptr && f32k_env[0] != '\0' && strcmp(f32k_env, "0") != 0) {
                        // dim1 is COLUMNS, not tiles: dispatch and simulation use
                        // the same index space as the shipped f32 GEMV, and the
                        // kernel advances its own c0 loop by K2_TOK.
                        return desc_gemv_f32_tok(
                            l, strcmp(f32k_env, "1") == 0 ? "ggml_gemv_f32_tok4" : f32k_env,
                            x, w, dst, n, n_tok);
                    }
                }

                // R rows per work item is a decode-only form: the block kernel
                // has no token axis, so a batched launch stays at R = 1.
                uint32_t rows = 1;
                if (n_tok == 1) {
                    if (const char * v = getenv("GGML_GAUDI_TPC_ROWS"); v != nullptr && v[0] != '\0') {
                        const uint32_t r = (uint32_t) strtoul(v, nullptr, 0);
                        if (r == 2 || r == 4 || r == 8 || r == 16) {
                            rows = r;
                        }
                    }
                }

                d.kernel_name    = gemv_kernel_name(rows);
                d.index_space[0] = (n + rows - 1) / rows;
                d.index_space[1] = n_tok;
                d.tensors[0]     = gaudi_tensor_view(x, l.device_fd());
                d.tensors[1]     = gaudi_tensor_view(w, l.device_fd());
                if (rows > 1) {
                    // the block kernel reads N from the weight descriptor to
                    // bound its tail rows: keep dim1 declared even when N == 1
                    // (the backend otherwise trims a {K,1} weight to 1-D)
                    d.tensors[1].dims[1] = n;
                }
                d.tensors[2]     = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs       = 2;
                d.n_outputs      = 1;

                return l.launch(d) == 0;
            }
        case GGML_OP_CONCAT:
            {
                // h54: dim-0 row interleave, dense dim0 only. The claim admits
                // nb[0] == 4 on both sources: the tensor unit does not walk a
                // non-unit dim0 stride (gaudi-ops.cpp:50-52,
                // kernels/gemv_lanes_gaudi2.c:11-15), so the delta tower's
                // transposed qkv (dim0 stride = the whole 10 240-wide row at
                // prefill) is not claimable and stays on the CPU. Dims 1..4
                // keep explicit element strides so a padded row stride (the
                // conv-state view) still copies correctly.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if (a == nullptr || b == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const int      fd = l.device_fd();
                const uint32_t es = 4;

                auto strided = [fd, es](const ggml_tensor * t) {
                    ggml::gaudi::gaudi_tensor_view view = {};
                    view.device_addr  = gaudi_tensor_addr(t, fd);
                    view.element_size = es;
                    view.dims[0]      = (uint32_t) t->ne[0];
                    for (int i = 1; i < GAUDI_MAX_DIMS; i++) {
                        view.dims[i] = (i < GGML_MAX_DIMS && t->ne[i] > 1) ? (uint32_t) t->ne[i] : 0;
                    }
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        view.strides[i] = (uint32_t) (t->nb[i] / es);
                    }
                    return view;
                };

                ggml::gaudi::gaudi_launch_desc d = {};
                d.kernel_name    = "ggml_concat_f32";
                d.index_space[0] = (uint32_t) dst->ne[1];
                d.index_space[1] = (uint32_t) dst->ne[2];
                d.index_space[2] = (uint32_t) dst->ne[3];
                d.tensors[0]     = strided(a);
                d.tensors[1]     = strided(b);
                d.tensors[2]     = gaudi_tensor_view(dst, fd);
                d.n_inputs       = 2;
                d.n_outputs      = 1;
                return l.launch(d) == 0;
            }
        default:
            return false;
    }
}
