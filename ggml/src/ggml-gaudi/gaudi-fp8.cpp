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

// gaudi-fp8.cpp — h1403 Item 1: the OCP E4M3 -> Gaudi2 fp8_143 weight plane.
// h1409: the plane is ONE image of 1 B/weight (plus the f32 row_mult vector);
// the second (TPC GEMV N-fastest) image is built only with
// GGML_GAUDI_FP8_TPC_PLANE=1.
//
// Built at set_tensor from the host bytes that just arrived (the Q4 f16-copy
// load-hook pattern): per output row, rule A (gaudi-fp8.h) maps e = 15 codes
// and doubles the row scale; a row with no e = 15 code is identity. The plane
// is stored in the MME `abt` B sense, which is byte-identical to the ggml
// [K, N] K-contiguous weight image (no transpose), so the plane is the same
// byte size as the weight (1 B/element). The per-row scale factor (1.0 or 2.0)
// is uploaded beside it as an f32 [N] vector the epilogue multiplies in; the
// weight scale tensor itself is read directly by the epilogue (device VA or a
// mapped host buffer), so no scale copy or host readback is needed.
//
// Lifetime: the allocation sub-allocates from the device's repack arena and
// is recorded on the tensor's gaudi_tensor_extra::fp8plane entry with the same
// stale check (src == w->data) and release rules as the resident f16 copy.

#include "gaudi-fp8.h"

#if !defined(GAUDI_FP8_HOST_ONLY) && (defined(__GNUC__) || defined(__clang__))
#include "gaudi-hlthunk-session.h"
#include "gaudi-ops.h"
#include "gaudi-repack.h"

#include <mutex>
#include <vector>
#endif

namespace ggml::gaudi {
namespace fp8 {

bool plane_spec_of(const ggml_tensor * w, plane_spec * out, bool with_tpc) {
    if (w == nullptr || out == nullptr) {
        return false;
    }
    if (w->type != GGML_TYPE_F8_E4M3 || w->view_src != nullptr || w->ne[0] <= 0 || w->ne[1] <= 0 ||
        w->ne[2] <= 0 || w->ne[3] != 1 || !ggml_is_contiguous(w)) {
        return false;
    }
    if (w->nb[0] != 1 || w->nb[1] != static_cast<size_t>(w->ne[0])) {
        return false;
    }
    const uint32_t n    = static_cast<uint32_t>(w->ne[1]);
    const uint32_t k    = static_cast<uint32_t>(w->ne[0]);
    const uint32_t n_as = static_cast<uint32_t>(w->ne[2]);
    const size_t   bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * static_cast<size_t>(n_as);
    if (ggml_nbytes(w) != bytes) {
        return false;
    }
    out->n                 = n;
    out->k                 = k;
    out->n_as              = n_as;
    out->bytes             = bytes;
    out->row_mult_bytes    = static_cast<size_t>(n) * static_cast<size_t>(n_as) * sizeof(float);
    out->src_expert_stride = n_as > 1 ? w->nb[2] : static_cast<size_t>(n) * static_cast<size_t>(k);
    out->tpc_bytes         = with_tpc ? static_cast<size_t>(n_as) * tpc_plane_bytes(n, k) : 0u;
    return true;
}

}  // namespace fp8

#if !defined(GAUDI_FP8_HOST_ONLY) && (defined(__GNUC__) || defined(__clang__))

namespace {

void fp8_entry_clear(gaudi_arena & ar, gaudi_tensor_extra & ex) {
    if (!ex.has_fp8plane) {
        ex.fp8_remapped_rows = 0;
        ex.fp8_plane_n       = 0;
        ex.fp8_plane_k       = 0;
        ex.fp8_plane_n_as    = 0;
        return;
    }
    ex.fp8plane          = repack_entry{};
    ex.has_fp8plane      = false;
    ex.fp8_remapped_rows = 0;
    ex.fp8_plane_n       = 0;
    ex.fp8_plane_k       = 0;
    ex.fp8_plane_n_as    = 0;
    if (ar.arena.live_entries > 0) {
        --ar.arena.live_entries;
    }
}

}  // namespace

uint64_t fp8_plane_materialise_experts(gaudi_arena & ar, int fd, const ggml_tensor * w, uint32_t n,
                                       uint32_t k, uint32_t n_as, size_t src_expert_stride,
                                       const void * src, size_t src_size, bool with_tpc) {
    if (fd < 0 || w == nullptr || src == nullptr || n == 0 || k == 0 || n_as == 0) {
        return 0;
    }
    const size_t expert_bytes = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t need_src     = static_cast<size_t>(n_as - 1) * src_expert_stride + expert_bytes;
    if (src_size < need_src) {
        return 0;
    }
    gaudi_tensor_extra * ex = static_cast<gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr) {
        return 0;
    }
    const size_t mme_bytes = expert_bytes * static_cast<size_t>(n_as);
    const size_t tpc_bytes = with_tpc ? static_cast<size_t>(n_as) * fp8::tpc_plane_bytes(n, k) : 0u;
    const size_t rm_bytes  = static_cast<size_t>(n_as) * static_cast<size_t>(n) * sizeof(float);
    // Build the planes and the row_mult vector on the host before touching the
    // arena; the vectors are the only host copies and are freed on return.
    std::vector<uint8_t> plane;
    std::vector<uint8_t> tpc_plane;
    std::vector<float>   row_mult;
    uint32_t             remapped = 0;
    try {
        plane.resize(mme_bytes);
        if (with_tpc) {
            tpc_plane.resize(tpc_bytes);
        }
        row_mult.resize(static_cast<size_t>(n_as) * static_cast<size_t>(n), 1.0f);
    } catch (const std::exception &) {
        return 0;
    }
    remapped = fp8::map_expert_planes(static_cast<const uint8_t *>(src), n, k, n_as, src_expert_stride, plane.data(),
                                      row_mult.data(), with_tpc ? tpc_plane.data() : nullptr);

    std::lock_guard<std::mutex> lock(ar.mu);
    // Replace any existing (stale/rebuilt) plane: arena sub-allocations are
    // never individually released, so only the entry and the count change.
    if (ex->has_fp8plane) {
        fp8_entry_clear(ar, *ex);
    }
    repack_alloc ap  = repack_alloc_device(ar, fd, mme_bytes);
    repack_alloc am  = repack_alloc_device(ar, fd, rm_bytes);
    repack_alloc apt = with_tpc ? repack_alloc_device(ar, fd, tpc_bytes) : repack_alloc{};
    if (ap.va == 0 || am.va == 0 || (with_tpc && apt.va == 0)) {
        return 0;
    }
    if (!gaudi_session_copy_h2d(fd, ap.va, plane.data(), mme_bytes) ||
        !gaudi_session_copy_h2d(fd, am.va, row_mult.data(), rm_bytes) ||
        (with_tpc && !gaudi_session_copy_h2d(fd, apt.va, tpc_plane.data(), tpc_bytes))) {
        return 0;
    }
    ex->fp8plane     = repack_entry{ fd, (uint64_t) w->data, with_tpc ? std::vector<repack_alloc>{ ap, am, apt }
                                                                     : std::vector<repack_alloc>{ ap, am } };
    ex->has_fp8plane = true;
    ex->fp8_remapped_rows = remapped;
    ex->fp8_plane_n       = n;
    ex->fp8_plane_k       = k;
    ex->fp8_plane_n_as    = n_as;
    ++ar.arena.live_entries;
    if (n_as == 1) {
        GGML_LOG_INFO("ggml-gaudi: fp8 plane %u x %u (%.2f MiB, %u/%u rows rule-A remapped, tpc %.2f MiB) "
                      "built for %s at 0x%llx\n",
                      k, n, mme_bytes / 1024.0 / 1024.0, remapped, n,
                      tpc_bytes / 1024.0 / 1024.0, w->name != nullptr ? w->name : "(unnamed)",
                      (unsigned long long) ap.va);
    } else {
        GGML_LOG_INFO("ggml-gaudi: fp8 plane %u x %u x%u experts (%.2f MiB, %u/%u rows rule-A remapped, tpc %.2f "
                      "MiB) built for %s at 0x%llx\n",
                      k, n, n_as, mme_bytes / 1024.0 / 1024.0, remapped, n * n_as, tpc_bytes / 1024.0 / 1024.0,
                      w->name != nullptr ? w->name : "(unnamed)", (unsigned long long) ap.va);
    }
    return ap.va;
}

uint64_t fp8_plane_materialise(gaudi_arena & ar, int fd, const ggml_tensor * w, const void * src,
                               size_t src_size, bool with_tpc) {
    fp8::plane_spec spec;
    if (w == nullptr || src == nullptr || !fp8::plane_spec_of(w, &spec, with_tpc) || src_size != spec.bytes) {
        return 0;
    }
    return fp8_plane_materialise_experts(ar, fd, w, spec.n, spec.k, spec.n_as, spec.src_expert_stride, src,
                                         src_size, with_tpc);
}

bool fp8_plane_cached(const ggml_tensor * w, fp8::plane_view * out) {
    if (w == nullptr || out == nullptr) {
        return false;
    }
    const gaudi_tensor_extra * ex = static_cast<const gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr || !ex->has_fp8plane || ex->fp8plane.src != (uint64_t) w->data ||
        ex->fp8plane.allocs.size() < 2 || ex->fp8plane.allocs[0].va == 0 ||
        ex->fp8plane.allocs[1].va == 0) {
        return false;
    }
    uint32_t n = ex->fp8_plane_n, k = ex->fp8_plane_k, n_as = ex->fp8_plane_n_as;
    if (n == 0 || k == 0 || n_as == 0) {
        // h1403-era entry (or a host test fixture) without stored geometry:
        // derive it from the tensor metadata.
        fp8::plane_spec spec;
        if (!fp8::plane_spec_of(w, &spec)) {
            return false;
        }
        n    = spec.n;
        k    = spec.k;
        n_as = spec.n_as;
    }
    out->n             = n;
    out->k             = k;
    out->n_as          = n_as;
    out->plane_va      = ex->fp8plane.allocs[0].va;
    out->row_mult_va   = ex->fp8plane.allocs[1].va;
    out->remapped_rows = ex->fp8_remapped_rows;
    out->bytes         = static_cast<size_t>(n) * static_cast<size_t>(k) * static_cast<size_t>(n_as);
    // h1404: the TPC decode GEMV plane is optional — an entry built without
    // GGML_GAUDI_FP8_TPC_PLANE=1 (the h1409 default: two allocations) keeps the
    // MME path at every n_tok, including n_tok == 1.
    out->tpc_plane_va = 0;
    out->tpc_bytes    = 0;
    if (ex->fp8plane.allocs.size() >= 3 && ex->fp8plane.allocs[2].va != 0) {
        out->tpc_plane_va = ex->fp8plane.allocs[2].va;
        out->tpc_bytes    = static_cast<size_t>(n_as) * fp8::tpc_plane_bytes(n, k);
    }
    return true;
}

void fp8_plane_forget(gaudi_arena & ar, const ggml_tensor * w) {
    if (w == nullptr) {
        return;
    }
    gaudi_tensor_extra * ex = static_cast<gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr || !ex->has_fp8plane) {
        return;
    }
    std::lock_guard<std::mutex> lock(ar.mu);
    fp8_entry_clear(ar, *ex);
}

#else  // host-only or non-GNU toolchain

uint64_t fp8_plane_materialise(gaudi_arena & ar, int fd, const ggml_tensor * w, const void * src,
                               size_t src_size, bool with_tpc) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    GGML_UNUSED(src);
    GGML_UNUSED(src_size);
    GGML_UNUSED(with_tpc);
    return 0;
}

uint64_t fp8_plane_materialise_experts(gaudi_arena & ar, int fd, const ggml_tensor * w, uint32_t n,
                                       uint32_t k, uint32_t n_as, size_t src_expert_stride,
                                       const void * src, size_t src_size, bool with_tpc) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    GGML_UNUSED(n);
    GGML_UNUSED(k);
    GGML_UNUSED(n_as);
    GGML_UNUSED(src_expert_stride);
    GGML_UNUSED(src);
    GGML_UNUSED(src_size);
    GGML_UNUSED(with_tpc);
    return 0;
}

bool fp8_plane_cached(const ggml_tensor * w, fp8::plane_view * out) {
    GGML_UNUSED(w);
    GGML_UNUSED(out);
    return false;
}

void fp8_plane_forget(gaudi_arena & ar, const ggml_tensor * w) {
    GGML_UNUSED(ar);
    GGML_UNUSED(w);
}

#endif

}  // namespace ggml::gaudi
