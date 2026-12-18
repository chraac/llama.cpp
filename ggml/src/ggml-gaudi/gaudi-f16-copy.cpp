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

// gaudi-f16-copy.cpp — build the MME `abt` B operand from a q4/f16 weight.
//
// The contract (the layout, the descriptor it must match, the transient) is in
// the header. This file is deliberately small and stateless: it reads a weight
// back, writes the [N][K] K-contiguous f16 image, and uploads it into the
// device's repack arena. The caller owns the cache and the lifetime.
//
// It does NOT touch f16_repack_ensure and does NOT reproduce its 128-row
// interleave — that permutation is the transpose of what the MME reads.

#include "gaudi-f16-copy.h"

#include "ggml-impl.h"
// block_q4_0, QK4_0: ggml-common.h declares nothing unless one of the
// GGML_COMMON_DECL_* macros is set first. This TU had never been compiled, so
// the missing macro was latent until the host test target pulled it in.
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <limits>
#include <thread>
#include <vector>
#if !defined(GAUDI_F16_COPY_HOST_ONLY) && (defined(__GNUC__) || defined(__clang__))
#include "gaudi-hlthunk-session.h"
#include "gaudi-launch.h"
#include "gaudi-repack.h"

#include <mutex>
#endif

namespace ggml::gaudi {

namespace {

// ggml keeps dim0 contiguous, so a 2D weight's byte image is exactly the
// [N][K] K-contiguous plane. Anything that is not dense and 2D has no single
// row stride and is rejected. Type-agnostic: for a block-quantized source the
// row stride is ggml_row_size(), not K*2, so the check must not hard-code the
// f16 stride (q4_0's is K/32*18).
bool is_dense_2d_weight(const ggml_tensor * w) {
    if (w == nullptr || w->ne[0] <= 0 || w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(w)) {
        return false;
    }
    if (w->ne[0] % ggml_blck_size(w->type) != 0) {
        return false;
    }
    return ggml_nbytes(w) == ggml_row_size(w->type, w->ne[0]) * static_cast<size_t>(w->ne[1]);
}

// ggml's q4_0 block order (ggml-common.h block_q4_0): 16 bytes of nibble
// pairs per 32 values; byte j carries element j (low nibble) and element j+16
// (high nibble), each minus the 8 zero point, scaled by the block delta `d`.
void dequant_row_q4_0(const uint8_t * src, uint16_t * dst, uint32_t k) {
    const uint32_t nb = k / QK4_0;
    for (uint32_t b = 0; b < nb; ++b) {
        const block_q4_0 * blk = reinterpret_cast<const block_q4_0 *>(src) + b;
        const float        d   = GGML_FP16_TO_FP32(blk->d);
        uint16_t *         out = dst + static_cast<size_t>(b) * QK4_0;
        for (uint32_t j = 0; j < QK4_0 / 2; ++j) {
            const int lo = (blk->qs[j] & 0x0F) - 8;
            const int hi = (blk->qs[j] >> 4) - 8;
            out[j]                = GGML_FP32_TO_FP16(d * static_cast<float>(lo));
            out[j + QK4_0 / 2]    = GGML_FP32_TO_FP16(d * static_cast<float>(hi));
        }
    }
}

// Dequantize the half-open row range [row_begin, row_end) into its destination
// rows. Rows are independent and each row's output offset is the same
// `f16_plane_element_index(row, 0, k)` the serial loop used, so any partition
// of [0, n) produces byte-identical planes.
void dequant_rows_q4_0(const uint8_t * src, uint32_t row_begin, uint32_t row_end, uint32_t k,
                       size_t row_bytes, uint16_t * dst) {
    for (uint32_t row = row_begin; row < row_end; ++row) {
        dequant_row_q4_0(src + static_cast<size_t>(row) * row_bytes,
                         dst + f16_plane_element_index(row, 0, k), k);
    }
}

// Contiguous, disjoint row range for worker `worker` of `workers`: the first
// `n % workers` workers take one extra row so the split covers [0, n) exactly.
void split_rows_q4_0(uint32_t n, unsigned worker, unsigned workers, uint32_t * row_begin,
                     uint32_t * row_end) {
    const uint32_t base  = n / workers;
    const uint32_t rem   = n % workers;
    const uint32_t extra = worker < rem ? 1u : 0u;
    const uint32_t begin = worker * base + std::min<unsigned>(worker, rem);
    *row_begin           = begin;
    *row_end             = begin + base + extra;
}

}  // namespace

bool f16_plane_spec_of(const ggml_tensor * w, f16_plane_spec * out) {
    if (out == nullptr || !is_dense_2d_weight(w)) {
        return false;
    }
    switch (w->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_Q4_0:
            break;
        default:
            return false;
    }
    f16_plane_spec s;
    s.n                = static_cast<uint32_t>(w->ne[1]);
    s.k                = static_cast<uint32_t>(w->ne[0]);
    s.bytes            = f16_plane_bytes(s.n, s.k);
    s.row_stride_bytes = f16_plane_row_stride_bytes(s.k);
    *out               = s;
    return true;
}

size_t f16_plane_build_host_q4_0(const uint8_t * src, uint32_t n, uint32_t k, uint16_t * dst) {
    if (src == nullptr || dst == nullptr || n == 0 || k == 0 || (k % QK4_0) != 0 ||
        static_cast<size_t>(n) > std::numeric_limits<size_t>::max() / k) {
        return 0;
    }
    const size_t count     = static_cast<size_t>(n) * k;
    const size_t row_bytes = static_cast<size_t>(k) / QK4_0 * sizeof(block_q4_0);

    // Small inputs (and single-row / single-core hosts) stay serial: thread
    // creation would cost more than the dequant. Large planes split independent
    // rows across up to kQ4F16PlaneMaxWorkers workers.
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        hw = 1;
    }
    const unsigned workers =
        std::min<unsigned>(std::min<unsigned>(kQ4F16PlaneMaxWorkers, hw), n);
    if (count < kQ4F16PlaneThreadMinElements || workers <= 1) {
        dequant_rows_q4_0(src, 0, n, k, row_bytes, dst);
        return count;
    }

    std::vector<std::thread> threads;
    try {
        threads.reserve(workers - 1);
        for (unsigned w = 1; w < workers; ++w) {
            uint32_t row_begin = 0;
            uint32_t row_end   = 0;
            split_rows_q4_0(n, w, workers, &row_begin, &row_end);
            threads.emplace_back(dequant_rows_q4_0, src, row_begin, row_end, k, row_bytes, dst);
        }
    } catch (const std::exception &) {
        // Thread creation failed after some workers started: join them before
        // falling back to the serial build (which rewrites the same bytes).
        for (std::thread & t : threads) {
            if (t.joinable()) {
                t.join();
            }
        }
        dequant_rows_q4_0(src, 0, n, k, row_bytes, dst);
        return count;
    }

    // Worker 0 runs on the calling thread; the rest are joined before return.
    uint32_t row_begin = 0;
    uint32_t row_end   = 0;
    split_rows_q4_0(n, 0, workers, &row_begin, &row_end);
    dequant_rows_q4_0(src, row_begin, row_end, k, row_bytes, dst);
    for (std::thread & t : threads) {
        t.join();
    }
    return count;
}

size_t f16_plane_build_host(const ggml_tensor * w, const f16_plane_spec & spec, uint16_t * dst) {
    if (dst == nullptr || !is_dense_2d_weight(w) || spec.n == 0 || spec.k == 0 ||
        spec.n != static_cast<uint32_t>(w->ne[1]) || spec.k != static_cast<uint32_t>(w->ne[0])) {
        return 0;
    }
    if (w->data == nullptr) {
        return 0;
    }
    const size_t count = static_cast<size_t>(spec.n) * spec.k;
    const auto * src   = static_cast<const uint8_t *>(w->data);

    switch (w->type) {
        case GGML_TYPE_F16:
            // the identity: the plane is the tensor's own contiguous image
            std::memcpy(dst, src, count * sizeof(uint16_t));
            return count;
        case GGML_TYPE_F32: {
            const float * f = reinterpret_cast<const float *>(src);
            for (size_t i = 0; i < count; ++i) {
                dst[i] = GGML_FP32_TO_FP16(f[i]);
            }
            return count;
        }
        case GGML_TYPE_Q4_0:
            // q4_0 rows are whole 32-value blocks; the raw builder refuses k%32
            return f16_plane_build_host_q4_0(src, spec.n, spec.k, dst);
        default:
            return 0;
    }
}

#if !defined(GAUDI_F16_COPY_HOST_ONLY)
#if defined(__GNUC__) || defined(__clang__)
uint64_t f16_plane_materialise(gaudi_arena & ar, int fd, const ggml_tensor * w, const void * src,
                               size_t src_size, launcher * dev) {
    if (fd < 0 || w == nullptr || src == nullptr || w->type != GGML_TYPE_Q4_0) {
        return 0;
    }
    f16_plane_spec spec;
    if (!f16_plane_spec_of(w, &spec) || spec.bytes == 0 || spec.n == 0 || spec.k == 0) {
        return 0;
    }
    // The hook hands us the original Q4_0 image; refuse a partial or mismatched
    // buffer before touching the device arena.
    const size_t q4_bytes = static_cast<size_t>(spec.k) / QK4_0 * sizeof(block_q4_0) * spec.n;
    if (src_size != q4_bytes || ggml_nbytes(w) != q4_bytes) {
        return 0;
    }
    gaudi_tensor_extra * ex = static_cast<gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr) {
        return 0;
    }

    // h1364b — the default: the TPC blk128 dequant kernel fills the resident
    // plane on the device in the MME `ab` sense ([K][N] N-fastest) from the
    // decode GEMV's own repacked planes. The host only builds that cheap
    // repack (same byte volume as the original Q4_0, vs 4x for the f16 plane),
    // which is installed as the tensor's blk128 entry so the decode body reads
    // the same device memory. Any failure leaves the copy absent and falls
    // through to the host `abt` builder below.
    if (q4_f16_tpc_knob::instance().enabled() && dev != nullptr && dev->real_device() &&
        f16_plane_tpc_eligible(spec.n, spec.k)) {
        // h1396 P2 (GGML_GAUDI_Q4_F16_LOAD_MODE=host_layout): keep this arm's
        // allocation order (aq, ad, ap) and its blk128 planes, but build the
        // resident copy on the host as `abt` (f16copy_ab = false) and skip the
        // load-time TPC launch.
        const bool            host_layout = q4_f16_load_mode_knob::instance().host_layout();
        const uint32_t        nb          = spec.k / 32u;
        const uint32_t        n_pad       = (spec.n + 511u) / 512u * 512u;
        const size_t          wq_bytes    = (size_t) n_pad * (spec.k / 2);
        const size_t          wd_bytes    = (size_t) n_pad * nb * 2;
        std::vector<uint8_t>  dst_q(wq_bytes, 0);
        std::vector<uint16_t> dst_d((size_t) n_pad * nb, 0);
        q4_0_blk128_repack_host(src, spec.k, spec.n, n_pad, dst_q.data(), dst_d.data());

        // P2 builds the [N][K] K-contiguous plane before the arena lock (the
        // host fallback's rule); the allocations below still run aq, ad, ap.
        std::vector<uint16_t> plane;
        if (host_layout) {
            try {
                plane.resize(spec.bytes / sizeof(uint16_t));
            } catch (const std::exception &) {
                return 0;
            }
            if (f16_plane_build_host_q4_0(static_cast<const uint8_t *>(src), spec.n, spec.k,
                                           plane.data()) != static_cast<size_t>(spec.n) * spec.k) {
                return 0;
            }
        }

        std::lock_guard<std::mutex> lock(ar.mu);
        if (ex->has_f16copy) {
            ex->f16copy     = repack_entry{};
            ex->has_f16copy = false;
            ex->f16copy_ab  = false;
            if (ar.arena.live_entries > 0) {
                --ar.arena.live_entries;
            }
        }
        if (ex->has_blk128) {
            ex->blk128     = repack_entry{};
            ex->has_blk128 = false;
            if (ar.arena.live_entries > 0) {
                --ar.arena.live_entries;
            }
        }
        repack_alloc aq = repack_alloc_device(ar, fd, wq_bytes, wd_bytes, true);
        repack_alloc ad = repack_alloc_device(ar, fd, wd_bytes);
        repack_alloc ap = repack_alloc_device(ar, fd, spec.bytes);
        bool         ok = aq.va != 0 && ad.va != 0 && ap.va != 0;
        if (ok) {
            ok = gaudi_session_copy_h2d(fd, aq.va, dst_q.data(), wq_bytes) &&
                 gaudi_session_copy_h2d(fd, ad.va, dst_d.data(), wd_bytes);
        }
        if (ok && host_layout) {
            ok = gaudi_session_copy_h2d(fd, ap.va, plane.data(), spec.bytes);
        }
        if (ok && !host_layout) {
            ggml::gaudi::gaudi_launch_desc d = {};
            d.kernel_name    = "dequant_q4_0_f16_blk128";
            d.index_space[0] = (spec.n / 128u) * nb;
            d.n_inputs       = 2;
            d.n_outputs      = 1;
            // The probe body fills every TPC: a bare cols<=1 launch takes the
            // launcher's decode branch and is capped at 8 TPCs.
            d.parts_hint     = 24;
            d.tensors[0]     = { aq.va, { (uint32_t) wq_bytes, 0, 0, 0, 0 }, 1, {} };
            d.tensors[1]     = { ad.va, { n_pad, nb, 0, 0, 0 }, 2, {} };
            d.tensors[2]     = { ap.va, { spec.n, spec.k, 0, 0, 0 }, 2, {} };
            dev->graph_begin(1);
            int rc = dev->launch(d);
            if (rc == 0) {
                rc = dev->end_graph();
            }
            if (rc == 0) {
                rc = dev->synchronize();
            }
            ok = rc == 0;
            if (!ok) {
                GGML_LOG_WARN("ggml-gaudi: f16 copy %s: TPC dequant launch failed (%d); host fallback\n",
                              w->name, rc);
            }
        }
        if (ok) {
            ex->f16copy     = repack_entry{ fd, (uint64_t) w->data, { ap } };
            ex->has_f16copy = true;
            ex->f16copy_ab  = !host_layout;
            ++ar.arena.live_entries;
            ex->blk128     = repack_entry{ fd, (uint64_t) w->data, { aq, ad } };
            ex->has_blk128 = true;
            ++ar.arena.live_entries;
            if (host_layout) {
                GGML_LOG_INFO("ggml-gaudi: f16 copy %u x %u (%.2f MiB, [N][K] K-contiguous, "
                              "host builder with TPC-arm layout, blk128 %.1f MiB) built for %s at 0x%llx\n",
                              spec.k, spec.n, spec.bytes / 1024.0 / 1024.0,
                              (wq_bytes + wd_bytes) / 1024.0 / 1024.0, w->name,
                              (unsigned long long) ap.va);
            } else {
                GGML_LOG_INFO("ggml-gaudi: f16 copy %u x %u (%.2f MiB, ab via TPC kernel, blk128 %.1f MiB) "
                              "built for %s at 0x%llx\n",
                              spec.k, spec.n, spec.bytes / 1024.0 / 1024.0,
                              (wq_bytes + wd_bytes) / 1024.0 / 1024.0, w->name,
                              (unsigned long long) ap.va);
            }
            return ap.va;
        }
    }

    // Host fallback (GGML_GAUDI_Q4_F16_TPC=0, an ineligible shape, no real
    // device, or a failed launch): the shipped [N][K] K-contiguous `abt` image.
    // Build on the host first so the only step after the allocation is the
    // upload (an arena sub-allocation is not individually releasable). This
    // vector is the only host copy: it is freed at the end of this function.
    std::vector<uint16_t> plane;
    try {
        plane.resize(spec.bytes / sizeof(uint16_t));
    } catch (const std::exception &) {
        return 0;
    }
    if (f16_plane_build_host_q4_0(static_cast<const uint8_t *>(src), spec.n, spec.k, plane.data()) !=
        static_cast<size_t>(spec.n) * spec.k) {
        return 0;
    }

    std::lock_guard<std::mutex> lock(ar.mu);
    if (ex->has_f16copy) {
        // Replacing a stale/rebuilt entry: arena sub-allocations are never
        // individually released, so only the cache reference and the entry
        // count change here.
        ex->f16copy     = repack_entry{};
        ex->has_f16copy = false;
        ex->f16copy_ab  = false;
        if (ar.arena.live_entries > 0) {
            --ar.arena.live_entries;
        }
    }
    repack_alloc a = repack_alloc_device(ar, fd, spec.bytes);
    if (a.va == 0) {
        return 0;
    }
    if (!gaudi_session_copy_h2d(fd, a.va, plane.data(), spec.bytes)) {
        // The bump-allocated range stays unusable inside the arena chunk; no
        // entry is installed, so the tensor simply has no copy.
        return 0;
    }
    ex->f16copy     = repack_entry{ fd, (uint64_t) w->data, { a } };
    ex->has_f16copy = true;
    ex->f16copy_ab  = false;
    ++ar.arena.live_entries;
    GGML_LOG_INFO("ggml-gaudi: f16 copy %u x %u (%.2f MiB, [N][K] K-contiguous) built for %s at 0x%llx\n",
                  spec.k, spec.n, spec.bytes / 1024.0 / 1024.0, w->name, (unsigned long long) a.va);
    return a.va;
}

uint64_t f16_plane_cached_va(const ggml_tensor * w) {
    if (w == nullptr) {
        return 0;
    }
    const gaudi_tensor_extra * ex = static_cast<const gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr || !ex->has_f16copy || ex->f16copy.src != (uint64_t) w->data ||
        ex->f16copy.allocs.empty()) {
        return 0;
    }
    return ex->f16copy.allocs[0].va;
}

bool f16_plane_is_ab(const ggml_tensor * w) {
    if (w == nullptr) {
        return false;
    }
    const gaudi_tensor_extra * ex = static_cast<const gaudi_tensor_extra *>(w->extra);
    return ex != nullptr && ex->has_f16copy && ex->f16copy_ab && ex->f16copy.src == (uint64_t) w->data &&
           !ex->f16copy.allocs.empty();
}
#else
// Non-GNU toolchains never reach the hlthunk launcher: no device path.
uint64_t f16_plane_materialise(gaudi_arena & ar, int fd, const ggml_tensor * w, const void * src,
                               size_t src_size, launcher * dev) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    GGML_UNUSED(src);
    GGML_UNUSED(src_size);
    GGML_UNUSED(dev);
    return 0;
}
uint64_t f16_plane_cached_va(const ggml_tensor * w) {
    GGML_UNUSED(w);
    return 0;
}
bool f16_plane_is_ab(const ggml_tensor * w) {
    GGML_UNUSED(w);
    return false;
}
#endif
#endif  // !GAUDI_F16_COPY_HOST_ONLY

bool f16_plane_layout_gate() {
    // A [N=2][K=3] f16 source with values v(n,k) = 10*n + k + 1, so every
    // element is distinct and the identity vs the interleave are different
    // permutations.
    constexpr uint32_t n = 2;
    constexpr uint32_t k = 3;
    uint16_t src[n * k];
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t c = 0; c < k; ++c) {
            src[f16_plane_element_index(r, c, k)] = static_cast<uint16_t>(10 * r + c + 1);
        }
    }
    // Build through the real code path by wrapping `src` in a tensor view.
    ggml_tensor w{};
    w.type  = GGML_TYPE_F16;
    w.ne[0] = k;
    w.ne[1] = n;
    w.ne[2] = 1;
    w.ne[3] = 1;
    w.nb[0] = sizeof(uint16_t);
    w.nb[1] = k * sizeof(uint16_t);
    w.data  = src;

    f16_plane_spec spec;
    if (!f16_plane_spec_of(&w, &spec)) {
        return false;
    }
    uint16_t dst[n * k];
    if (!f16_plane_build_host(&w, spec, dst)) {
        return false;
    }

    // (1) the plane must equal the source image element-for-element (identity)
    bool identity = true;
    for (uint32_t r = 0; r < n && identity; ++r) {
        for (uint32_t c = 0; c < k; ++c) {
            if (dst[f16_plane_element_index(r, c, k)] != src[f16_plane_element_index(r, c, k)]) {
                identity = false;
                break;
            }
        }
    }
    // (2) and it must differ from the N-fastest interleave f16_repack_ensure
    //     would write (dst[c*n + r]) — the transpose the MME would misread.
    bool differs_from_interleave = false;
    for (uint32_t r = 0; r < n; ++r) {
        for (uint32_t c = 0; c < k; ++c) {
            if (dst[f16_plane_element_index(r, c, k)] != src[static_cast<size_t>(c) * n + r]) {
                differs_from_interleave = true;
            }
        }
    }
    return identity && differs_from_interleave;
}

}  // namespace ggml::gaudi
