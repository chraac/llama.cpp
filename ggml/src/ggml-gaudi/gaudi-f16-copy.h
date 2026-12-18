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

// gaudi-f16-copy.h — the fp16 weight plane the MME's B operand reads
// (h634, the pre-card half of the h627/h628 lane).
//
// TWO SENSES (h1364b):
//   `abt` — the shipped resident copy: [N][K] K-contiguous, built on the host
//           (f16_plane_build_host_q4_0) and read by the MME's `abt` B view.
//   `ab`  — the default since h1364b: [K][N] N-fastest, written ON THE DEVICE
//           by the dequant_q4_0_f16_blk128 TPC kernel from the decode GEMV's
//           own blk128 repacked planes, and read by the MME's `ab` B view.
//           The kernel's plane IS the natural layout of its 128-row vectors
//           (one contiguous 256-B store per k), so no transpose is needed;
//           the claim picks the descriptor sense from the copy's stored flag.
//           GGML_GAUDI_Q4_F16_TPC=0 (exact "0") or an ineligible shape
//           (n % 128 != 0) keeps the host `abt` builder as the fallback.
//
// THE LAYOUT OF THE `abt` PLANE (the whole point of this TU; prove it before
// any build):
//
//   A 2D MUL_MAT weight in ggml is `w->ne[0] = K` (the contraction dim, which
//   ggml keeps dim0-contiguous), `w->ne[1] = N`. Element (n, k) therefore lives
//   at byte offset
//
//       offset(n, k) = (n * K + k) * 2      (f16, row-major [N][K], K contiguous)
//
//   The plane this TU produces for F16/F32 is EXACTLY that image: for an f16
//   source it is a straight copy (dst[i] == src[i], the identity permutation).
//   No transpose, no lane interleave.
//
// WHY THAT IS THE MME'S ORDER, NOT A GUESS
//   The h628 consumer is `mme_mul_mat_claim` (gaudi-ops.cpp:2375, called from
//   the MUL_MAT dispatch at gaudi-ops.cpp:3235). It plans the pair through
//   `plan_fp16_abt_pair` -> `generate_fp16_abt` -> `emit_desc(..., e_mme_abt,
//   w_transposed=true)` -> `build_params`, which sets
//
//       w_dims = {K, N}          // gaudi-mme-desc.cpp build_params, `abt` sense
//       mk_view(w_dims, 2)       // sizes {K,N}, strides {1,K}
//
//   mk_view walks `strides[i] = acc; acc *= dims[i]`, so the MME's B operand is
//   element (k, n) at k*1 + n*K — the same `n*K + k` with the two indices
//   swapped, i.e. the SAME physical order as ggml's contiguous tensor.
//   `bind_seam_operands` then writes only the B *base* (gaudi-mme-desc.cpp:300,
//   `ops.b` -> baseAddrB); the per-element strides come from mk_view and already
//   match. So the plane must be the tensor's own contiguous f16 bytes.
//   For the `ab` sense (`plan_fp16_ab_pair`, w_transposed=false) w_dims is
//   {N, K} with strides {1, N}: element (n, k) at n + k*N — the N-fastest image
//   the TPC kernel writes (element (r, k) at k*rows + r, rows == N).
//
// THE TRAP THIS TU EXISTS TO AVOID
//   `f16_repack_ensure` (gaudi-repack.cpp:756) writes the N-fastest form
//   (`dst[kk*n + row]`), a 128-row interleave for the TPC GEMM's 16-bit tensor
//   load. That is the exact TRANSPOSE of the MME's `abt` B view: reusing it
//   would hand the engine rows it does not expect — a silent wrong-row read,
//   not a fault. This TU never calls it and never reproduces its permutation.
//
// TRANSIENT (the layer-by-layer constraint h603 established)
//   The plane is built one tensor at a time, so the peak extra residency is the
//   tensor being converted, not the model. Measured from the 27B GGUF header
//   (host-side tensor-info parse, no device, no llama.cpp load):
//
//     largest single 2D matrix   17408 x 5120 = 89.13 M el -> 170.00 MiB f16
//     one layer (all 2D weights) layer 0 = 383.26 M el -> 0.714 GiB
//                                layer 64 = 424.67 M el -> 0.791 GiB  (peak)
//
//   h603's "in-place per-layer adds 0.75 GiB" is that per-layer figure rounded;
//   the per-*tensor* build this TU implements lowers the bound to 170.00 MiB.
//
// REGISTRATION: h1363 compiles the host half of this TU into the
// test-gaudi-f16-copy target (GAUDI_F16_COPY_HOST_ONLY drops materialise and
// its device/repack includes) and the same TU into the ggml-gaudi backend
// library with the device path enabled. The load hook in ggml-gaudi.cpp
// (set_tensor) builds and installs the copy behind GGML_GAUDI_Q4_F16_COPY;
// the MME claim in gaudi-ops.cpp reads the cached plane.

#pragma once

#include "gaudi-ops.h"

#include "../ggml-impl.h"  // GGML_LOG_WARN (ggml.h declares the function, not the macro)

#include <climits>  // INT_MAX (cooldown parse range)
#include <cstddef>
#include <cstdint>
#include <cstring>  // std::strcmp

namespace ggml::gaudi {

// The knob (GGML_GAUDI_Q4_F16_COPY): ON by default; exactly "0" is the opt-out
// (the `not_zero` rule of the other default-on knobs). It is read ONCE, in this
// singleton's constructor, through knob_getenv so the ONE `[gaudi-knobs]` line lists it.
// Both the load hook (ggml-gaudi.cpp) and the claim (gaudi-ops.cpp) read this
// same object, so the two sides cannot disagree. Never deleted: teardown code
// may read it after static destruction has begun.
class q4_f16_copy_knob {
  public:
    static q4_f16_copy_knob & instance() {
        static q4_f16_copy_knob * const k = new q4_f16_copy_knob();
        return *k;
    }

    bool enabled() const { return enabled_; }

  private:
    q4_f16_copy_knob() {
        // ON unless exactly "0" (unset and empty are ON): the rule of
        // backend_knobs::not_zero.
        const char * v = knob_getenv("GGML_GAUDI_Q4_F16_COPY");
        enabled_ = v == nullptr || v[0] == '\0' || !(v[0] == '0' && v[1] == '\0');
    }

    bool enabled_ = false;
};

// h1364b — the TPC dequant builder knob (GGML_GAUDI_Q4_F16_TPC): ON by default;
// exactly "0" is the opt-out (the same not_zero rule). Read ONCE, in this
// singleton's constructor. ON + an eligible shape + a real device: the
// resident copy is built by the dequant_q4_0_f16_blk128 TPC kernel from the
// decode's blk128 planes (`ab` sense). OFF (or ineligible / failed) keeps the
// host `abt` builder.
class q4_f16_tpc_knob {
  public:
    static q4_f16_tpc_knob & instance() {
        static q4_f16_tpc_knob * const k = new q4_f16_tpc_knob();
        return *k;
    }

    bool enabled() const { return enabled_; }

  private:
    q4_f16_tpc_knob() {
        const char * v = knob_getenv("GGML_GAUDI_Q4_F16_TPC");
        enabled_ = v == nullptr || v[0] == '\0' || !(v[0] == '0' && v[1] == '\0');
    }

    bool enabled_ = false;
};

// h1396 P2 — the builder-mode selector (GGML_GAUDI_Q4_F16_LOAD_MODE):
//   unset / empty / "tpc" — the DEFAULT: the TPC dequant kernel builds the
//                            resident `ab` plane (plus the decode blk128
//                            planes) at load.
//   "host_layout"          — the P2 test arm: keep the TPC arm's allocation
//                            order (aq, ad, ap via repack_alloc_device) and
//                            its blk128 planes, but build the resident plane on
//                            the host as `abt` (f16copy_ab = false) with NO
//                            load-time TPC launch. Isolates layout (#3) from
//                            load-time launch/state (#1/#2).
//   anything else          — refused: one-time warning in the singleton ctor,
//                            treated as "tpc".
enum class q4_f16_load_mode : uint8_t { tpc, host_layout };

inline q4_f16_load_mode q4_f16_load_mode_parse(const char * v) {
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "tpc") == 0) {
        return q4_f16_load_mode::tpc;
    }
    if (std::strcmp(v, "host_layout") == 0) {
        return q4_f16_load_mode::host_layout;
    }
    return q4_f16_load_mode::tpc;
}

class q4_f16_load_mode_knob {
  public:
    static q4_f16_load_mode_knob & instance() {
        static q4_f16_load_mode_knob * const k = new q4_f16_load_mode_knob();
        return *k;
    }

    q4_f16_load_mode mode() const { return mode_; }
    bool              host_layout() const { return mode_ == q4_f16_load_mode::host_layout; }

  private:
    q4_f16_load_mode_knob() {
        const char * v = knob_getenv("GGML_GAUDI_Q4_F16_LOAD_MODE");
        mode_          = q4_f16_load_mode_parse(v);
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "tpc") != 0 &&
            std::strcmp(v, "host_layout") != 0) {
            GGML_LOG_WARN("ggml-gaudi: ignoring GGML_GAUDI_Q4_F16_LOAD_MODE='%s' "
                          "(want 'tpc' or 'host_layout'); using tpc\n", v);
        }
    }

    q4_f16_load_mode mode_ = q4_f16_load_mode::tpc;
};

// h1396 P1 — the load cooldown knob (GGML_GAUDI_Q4_F16_LOAD_COOLDOWN_MS): a
// decimal millisecond count; unset / empty / "0" / non-numeric / negative /
// out of int range = 0 (no sleep). Read ONCE in the backend context
// constructor; the context sleeps this long once per process before its first
// graph compute (the P1 thermal/clock isolation arm). Never read per pass or
// per launch.
inline int q4_f16_load_cooldown_ms_parse(const char * v) {
    if (v == nullptr || v[0] == '\0') {
        return 0;
    }
    long long ms = 0;
    for (const char * p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return 0;
        }
        const int d = *p - '0';
        if (ms > (INT_MAX - d) / 10) {
            return 0;  // out of int range: refused
        }
        ms = ms * 10 + d;
    }
    return static_cast<int>(ms);
}

// h1364b — the TPC kernel's shape contract (the blk128 dequant body): a
// 128-row vector store spans 128 rows per k, so n must be a 128-row multiple;
// k must be a 32-element block multiple. Everything else stays on the host
// builder. The extra device bytes the TPC path needs (blk128 q+d planes, same
// volume as the original Q4_0 weight) are sized here for the load hook's
// free-memory check.
constexpr bool f16_plane_tpc_eligible(uint32_t n, uint32_t k) {
    return n > 0 && k > 0 && (n % 128u) == 0 && (k % 32u) == 0;
}

constexpr size_t f16_plane_blk128_bytes(uint32_t n, uint32_t k) {
    if (!f16_plane_tpc_eligible(n, k)) {
        return 0;
    }
    const uint32_t n_pad = (n + 511u) / 512u * 512u;
    return static_cast<size_t>(n_pad) * (k / 2) + static_cast<size_t>(n_pad) * (k / 32u) * 2;
}

// Load-hook bounds (a constant is `inline constexpr` in a header):
//   - the plane must be at least 1 MiB (an f16 plane; 480 KiB for a 5120x48
//     Q4_0 weight is the smallest shape in the 27B and stays on the TPC),
//   - the build needs free device memory >= the plane plus a 16 GiB reserve.
inline constexpr size_t kQ4F16CopyMinPlaneBytes     = size_t(1) << 20;
inline constexpr size_t kQ4F16CopyMemoryMarginBytes = size_t(16) << 30;

// The plane's shape, derived from a ggml tensor. `n` = w->ne[1] (output rows),
// `k` = w->ne[0] (contraction / contiguous dim).
struct f16_plane_spec {
    uint32_t n = 0;
    uint32_t k = 0;
    size_t   bytes            = 0;  // n * k * 2
    size_t   row_stride_bytes = 0;  // k * 2  (the N-axis stride; the K axis is contiguous)
};

// The layout claim as a pure function: element (n, k) of an [N][K] f16 plane is
// at `this` *in f16 elements* from the plane base. Asserted by the self-check;
// the consumer's descriptor (see the header comment) must agree, or the seam
// reads transposed rows.
constexpr size_t f16_plane_element_index(uint32_t n, uint32_t k, uint32_t k_stride) {
    return static_cast<size_t>(n) * k_stride + k;
}

constexpr size_t f16_plane_bytes(uint32_t n, uint32_t k) {
    return static_cast<size_t>(n) * k * sizeof(uint16_t);
}

constexpr size_t f16_plane_row_stride_bytes(uint32_t k) {
    return static_cast<size_t>(k) * sizeof(uint16_t);
}

// Derive the spec from a weight. Returns false unless the tensor is a
// contiguous 2D weight with ne[0] = K, ne[1] = N and a supported source type —
// a plane of a non-contiguous or 3D+ tensor has no single row stride, so it is
// rejected rather than silently flattened.
bool f16_plane_spec_of(const struct ggml_tensor * w, f16_plane_spec * out);

// Build the [N][K], K-contiguous f16 image on the host. `dst` must hold
// `spec.bytes / 2` uint16_t; the element at f16_plane_element_index(n, k, K)
// receives the source element (n, k). Sources: F16 (straight copy), F32
// (widen/round), Q4_0 (dequant, the 27B's 13.65 GiB population). Any other type
// is refused — extend deliberately, never by falling back to a repack.
// Returns the number of f16 elements written (n*k), or 0 on refusal.
size_t f16_plane_build_host(const struct ggml_tensor * w, const f16_plane_spec & spec, uint16_t * dst);

// Threading thresholds for the raw Q4_0 builder below.
inline constexpr size_t   kQ4F16PlaneThreadMinElements = size_t(1) << 17;
inline constexpr unsigned kQ4F16PlaneMaxWorkers        = 8;

// The raw-bytes Q4_0 host builder: dequantize `n` rows of `k` values from a
// contiguous Q4_0 image (`src`, `n * k/32` blocks of 18 bytes) into the [n][k]
// K-contiguous f16 plane at `dst`. `k` must be a positive multiple of QK4_0
// (32). Returns the number of f16 elements written (n*k), or 0 on refusal
// (null pointer, zero shape, or k not a multiple of 32) without writing.
//
// Rows are independent, so a plane of at least kQ4F16PlaneThreadMinElements is
// split across up to kQ4F16PlaneMaxWorkers std::thread workers (contiguous row
// ranges, each row written at its own f16_plane_element_index offset). The
// output bytes are bit-identical to the serial build; smaller inputs and
// workers <= 1 stay serial.
size_t f16_plane_build_host_q4_0(const uint8_t * src, uint32_t n, uint32_t k, uint16_t * dst);

// Materialise the plane in the device's shared repack arena and return its
// device VA (0 on failure, nothing stored on the tensor). The source is the
// host buffer `src` of `src_size` bytes that just arrived in set_tensor (the
// original Q4_0 weight image, ggml_nbytes(w)); reading the tensor back from
// the device is deliberately avoided. `dev` is the device's launcher; when it
// is a real device and GGML_GAUDI_Q4_F16_TPC is on, an eligible shape is
// dequantized ON THE DEVICE by the dequant_q4_0_f16_blk128 TPC kernel from the
// blk128 repacked planes (built here from `src`, uploaded, and installed as
// the tensor's blk128 entry so the decode GEMV reuses the same memory); the
// plane is then in the `ab` sense. Otherwise (knob off, ineligible shape, no
// real device, or a failed launch) the host `abt` builder runs exactly as
// before. The plane is sub-allocated from `ar` (the arena that owns the
// natural/blk128 planes), uploaded, and recorded on the tensor's
// `gaudi_tensor_extra::f16copy` entry with the same lifetime as the other two
// planes. Call once per tensor, at load — never inside dispatch.
class launcher;
uint64_t f16_plane_materialise(gaudi_arena & ar, int fd, const struct ggml_tensor * w,
                               const void * src, size_t src_size, launcher * dev = nullptr);

// The device VA of w's installed f16 copy, or 0 when the tensor has none (or
// the entry is stale for a rewritten tensor). The claim uses this as B's
// address instead of gaudi_tensor_addr(w, fd).
uint64_t f16_plane_cached_va(const struct ggml_tensor * w);

// h1364b: true iff w's cached copy is in the MME `ab` B sense ([K][N],
// N-fastest — the TPC-kernel builder); false for the host `abt` image or when
// there is no copy. The claim selects plan/prepare/submit's sense from this.
bool f16_plane_is_ab(const struct ggml_tensor * w);

// The layout gate as executable code: builds a tiny [N=2][K=3] plane from an f16
// source with distinct values, checks the identity destination, and checks that
// the N-fastest interleave (what f16_repack_ensure would write) differs from it.
// Returns true iff the produced order is the identity and is not the interleave.
// Card-free, allocation-free; safe to call from a stub/mock test.
bool f16_plane_layout_gate();

}  // namespace ggml::gaudi
