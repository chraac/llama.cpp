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

// gaudi-moe-id.h — h1406: the host half of MoE MUL_MAT_ID / ADD_ID support
// (card-free gate). Header-only, no environment reads, std containers only.
//
// THE GGML CONTRACT (ggml.c ggml_mul_mat_id_ext + ggml-cpu.c, verified at dev
// 44dd90f1d4; pinned by tests/test-gaudi-moe-id.cpp):
//
//   as  -> [K, N, n_expert]      (3-D, dim0 K element-contiguous)
//   b   -> [K, b_rows, n_tok]    (b_rows divides n_used; b_rows == 1 broadcasts)
//   ids -> [n_used, n_tok] I32   (n_used == ids->ne[0], may be a strided view)
//   c   -> [N, n_used, n_tok]    (F32 dense)
//
//   c[:, e, t] = as[:, :, i] @ b[:, e % b_rows, t],  i = ids[e, t]
//   id == -1 skips the slot: c[:, e, t] is zero.
//
// The CPU reference enumerates tokens outer, slots inner (ggml-cpu.c
// ggml_compute_forward_mul_mat_id), groups slots by expert, and zeroes the
// skipped destination rows. This header's grouping helper reproduces that
// enumeration order exactly (per-expert buckets in (token asc, slot asc)).
//
// SCALES (ggml_mul_mat_id_ext side tensors, accessor ggml_get_src_scale):
//   src[3] = scale_as  (weight scale): F32 scalar, [n_as] or [N, n_as]
//   src[4] = scale_b   (input scale):  F32 scalar or [n_as]
// The CPU reference applies src[3] ONLY and ignores src[4] entirely
// (ggml_compute_forward_mul_mat_id_scale), indexing with scale->nb[0]/nb[1]:
//   per-channel x expert: s = sd + expert*nb[1] + channel*nb[0]
//   per-expert:           s = sd + expert*nb[0]
//   scalar:               s = sd[0]
// Non-contiguous strided views are legal (test-backend-ops' `scale_view`
// permutes a [2, ...] backing into a non-contiguous scale with nb[0] = 8).
//
// OUR FP8 RULE (h1403 dense rule extended to the expert axis): with an
// F8_E4M3 weight, scale_as is the per-output-row weight scale and scale_b is
// the activation quant scale (absent => dynamic amax / 240 per slice). The
// epilogue multiplier for output (channel n, expert e) is
//   w_scale = scale_as[e, n]  * x_scale = scale_b[e]   (1.0 when absent),
// with the rule-A row_mult (1 or 2) folded in by the weight plane exactly as
// in the dense h1403 path. This is an approximation of the CPU reference,
// which never quantizes the activation; the battery passes scale_b = nullptr.
//
// EXECUTION DESIGN DECISION (h1406 Item 2; candidate A is the default, B is
// sized but not built):
//
//   Candidate A — host-grouped per-expert dispatch through the existing dense
//   MUL_MAT routes.
//     1. Read ids to host: a host-resident ids tensor (a CPU router leaves it
//        in host memory) is read directly through ids->data honoring
//        nb[0]/nb[1] and the view offset; a device-resident ids tensor (the
//        test-backend-ops harness allocates ids on the backend) is read after
//        synchronize() + launcher read_bytes(copy_d2h) (precedents:
//        rope_factors_read in gaudi-ops.cpp, launcher::read_bytes).
//     2. Bucket with moe::group_rows (this header): per-expert (slot, token,
//        b_row) lists plus the skipped (-1) slot list.
//     3. For each active expert e (bucket non-empty) run one existing
//        per-expert MUL_MAT route on the dense slice `as + e*as->nb[2]`
//        (rows dense K x N; m_v padding between experts is the nb[2] stride;
//        F8 uses the per-expert slice of the 3-D plane) over the gathered
//        activation columns [K, m_e] (b row b_row of each bucket token; for
//        broadcast b_rows == 1 the row is always 0), and scatter the [N, m_e]
//        result into c[:, slot, token].
//     4. Zero the skipped rows (id == -1): write N zeros at c[:, slot, token].
//     5. F8 scale epilogue: multiply each non-skipped row by the rule above;
//        non-contiguous scale views are staged through nb[0]/nb[1] on the
//        host (or read through the same index rule on device).
//     ADD_ID: F32 only; host-grouped or a small device body (h1407 decides);
//     the contract is `dst[i0,i1,i2] = a[i0,i1,i2] + b[i0, ids[i1,i2]]`, an
//     id of -1 copies a.
//
//     RISKS the card will price (h1407 Item 3):
//     - a synchronize per MUL_MAT_ID op serializes the graph (every op waits
//       for earlier launches to retire before it can read ids);
//     - the claimed-op-own-pass rule (h1357): a claimed op needs its own pass;
//       per-expert dispatch multiplies pass count / host build cost;
//     - L10: the prepared-pass fold is content-blind, so a graph containing a
//       MUL_MAT_ID stores nothing (gaudi-pass-fold.h rule, class moe_ids);
//     - which MoE-path ops stay on the CPU: the router (ARGSORT, GET_ROWS with
//       a 3-D table, SOFT_MAX, SUM_ROWS, CLAMP), plus any op this predicate
//       refuses (quantized weights, BF16 src1, non-F8 scales, prec hints on
//       F16/FP8, ...). Whole-graph test-backend-ops cases stay NOT_SUPPORTED
//       because not every node is claimed;
//     - 3-D weights must never enter the 2-D-only hooks (f16-copy, strip/KxN,
//       per-tensor repack); the F8 plane builder is 2-D today.
//   Candidate B — device-side routing + gather (MIT mechanisms: wright paged
//   MoE routing, llama.cpp-hpu syn_moe gather/scatter; GaudiInfer is
//   UNLICENSED and contributes nothing). Removes the per-op sync but needs a
//   routing/gather kernel (new ELF, manifest, sim twin) and extra traffic.
//   Sized and built only if candidate A's ids-readback share exceeds 30 %.
//
// KNOB: GGML_GAUDI_MUL_MAT_ID is parsed ONCE per process in both knob tables
// (backend_knobs for supports_op, ops_knobs for the claim). Default ON since
// h1411: unset, empty and exactly "1" are ON; exactly "0" is the same-binary
// opt-out (OFF); anything else is invalid, stays ON and warns once per process
// at parse time. GGML_GAUDI_FP8 is its own default-ON knob since h1411 and
// must still be ON for F8_E4M3 weights (same as the dense path).

#ifndef GAUDI_MOE_ID_H_INCLUDED
#define GAUDI_MOE_ID_H_INCLUDED

#include "ggml.h"
#include "../ggml-impl.h"  // ggml_get_src_scale
#include "gaudi-launch.h"  // ggml::gaudi::mme::fits_one_activation

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::gaudi {
namespace moe {

// ---------------------------------------------------------------------------
// GGML_GAUDI_MUL_MAT_ID knob parse (default ON since h1411)
// ---------------------------------------------------------------------------
struct knob_parse_result {
    bool ok      = true;
    bool enabled = false;
};

// Default-ON tri-state parse: unset, empty and exactly "1" are ON; exactly
// "0" is the same-binary opt-out (OFF); anything else is invalid (!ok) and
// stays ON (the knob table warns once per process).
inline knob_parse_result knob_parse(const char * v) {
    knob_parse_result r;
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        r.ok      = true;
        r.enabled = false;
        return r;
    }
    if (v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) {
        r.ok      = true;
        r.enabled = true;
        return r;
    }
    r.ok      = false;
    r.enabled = true;
    return r;
}

// One invalid-value warning per process per knob: backend_knobs and ops_knobs
// both parse GGML_GAUDI_MUL_MAT_ID, and the default-ON parse keeps an invalid
// value ON, so the warning says so. The resetter is test-only.
inline std::atomic<bool> & knob_warned_state() {
    static std::atomic<bool> warned{false};
    return warned;
}

inline void knob_warn_invalid_once(const char * v) {
    if (!knob_warned_state().exchange(true)) {
        GGML_LOG_WARN("ggml-gaudi: ignoring GGML_GAUDI_MUL_MAT_ID=\"%s\" (want \"0\" or \"1\"); "
                      "MoE MUL_MAT_ID/ADD_ID stays on\n", v);
    }
}

inline void knob_warn_reset_for_test() { knob_warned_state().store(false); }

// ---------------------------------------------------------------------------
// Per-expert scale descriptors (src[3] / src[4])
// ---------------------------------------------------------------------------
enum class scale_form : uint8_t {
    none               = 0,
    scalar             = 1,
    per_expert         = 2,
    per_channel_expert = 3,
};

struct scale_desc {
    scale_form form = scale_form::none;
    size_t     nb0  = 0;  // bytes per dim0 element (channel for [N,n_as], expert for [n_as])
    size_t     nb1  = 0;  // bytes per expert for [N, n_as]
};

// Weight scale (ggml_mul_mat_id_ext src[3], ggml_get_src_scale(op, 0)).
// `required` is true for F8_E4M3 (ggml_needs_scale). Returns nullptr or a
// static refusal reason. Strides are accepted as long as every element offset
// is a whole float step (4-byte multiple), matching the CPU's byte-stride
// indexing; contiguity is NOT required (test-backend-ops' scale_view).
inline const char * scale_as_desc(const ggml_tensor * s, bool required, int64_t N, int64_t n_as,
                                  scale_desc * out) {
    if (out != nullptr) {
        *out = scale_desc{};
    }
    if (s == nullptr) {
        return required ? "missing weight scale" : nullptr;
    }
    if (s->type != GGML_TYPE_F32) {
        return "weight scale is not F32";
    }
    if (ggml_is_scalar(s)) {
        if (out != nullptr) {
            out->form = scale_form::scalar;
        }
        return nullptr;
    }
    // [N, n_as]: per-channel x per-expert (checked before per-expert, exactly
    // like the CPU reference's per_ch_exp-first branch).
    if (s->ne[0] == N && s->ne[1] == n_as && s->ne[2] == 1 && s->ne[3] == 1) {
        if ((s->nb[0] % 4) != 0 || (s->nb[1] % 4) != 0) {
            return "weight scale strides are not whole F32 steps";
        }
        if (out != nullptr) {
            out->form = scale_form::per_channel_expert;
            out->nb0  = s->nb[0];
            out->nb1  = s->nb[1];
        }
        return nullptr;
    }
    if (s->ne[0] == n_as && s->ne[1] == 1 && s->ne[2] == 1 && s->ne[3] == 1) {
        if ((s->nb[0] % 4) != 0) {
            return "weight scale strides are not whole F32 steps";
        }
        if (out != nullptr) {
            out->form = scale_form::per_expert;
            out->nb0  = s->nb[0];
        }
        return nullptr;
    }
    return "weight scale is not scalar, [n_as] or [N, n_as]";
}

// Input scale (ggml_mul_mat_id_ext src[4], ggml_get_src_scale(op, 1)):
// null, F32 scalar or F32 [n_as]. (The CPU reference ignores src[4]; our F8
// rule uses it as the activation quant scale, see the file header.)
inline const char * scale_b_desc(const ggml_tensor * s, int64_t n_as, scale_desc * out) {
    if (out != nullptr) {
        *out = scale_desc{};
    }
    if (s == nullptr) {
        return nullptr;
    }
    if (s->type != GGML_TYPE_F32) {
        return "input scale is not F32";
    }
    if (ggml_is_scalar(s)) {
        if (out != nullptr) {
            out->form = scale_form::scalar;
        }
        return nullptr;
    }
    if (s->ne[0] == n_as && s->ne[1] == 1 && s->ne[2] == 1 && s->ne[3] == 1) {
        if ((s->nb[0] % 4) != 0) {
            return "input scale strides are not whole F32 steps";
        }
        if (out != nullptr) {
            out->form = scale_form::per_expert;
            out->nb0  = s->nb[0];
        }
        return nullptr;
    }
    return "input scale is not scalar or [n_as]";
}

// Byte offset of the scale element for (expert, channel) from the scale's
// data pointer. Mirrors ggml-cpu.c ggml_compute_forward_mul_mat_id_scale.
inline size_t scale_as_offset(const scale_desc & d, int64_t expert, int64_t channel) {
    switch (d.form) {
        case scale_form::per_channel_expert:
            return static_cast<size_t>(expert) * d.nb1 + static_cast<size_t>(channel) * d.nb0;
        case scale_form::per_expert:
            return static_cast<size_t>(expert) * d.nb0;
        case scale_form::scalar:
        case scale_form::none:
        default:
            return 0;
    }
}

inline size_t scale_b_offset(const scale_desc & d, int64_t expert) {
    return d.form == scale_form::per_expert ? static_cast<size_t>(expert) * d.nb0 : 0;
}

// ---------------------------------------------------------------------------
// Host grouping helper (Item 0)
// ---------------------------------------------------------------------------
struct row_ref {
    int32_t slot  = 0;  // ids dim0 / dst dim1
    int32_t token = 0;  // ids dim1 / b dim2 / dst dim2
    int32_t b_row = 0;  // slot % b_rows: b dim1 row to read
};

struct group {
    int64_t                            n_as    = 0;
    int64_t                            n_used  = 0;
    int64_t                            n_tok   = 0;
    int64_t                            b_rows  = 0;
    std::vector<std::vector<row_ref>>  by_expert;  // [n_as], (token asc, slot asc) = CPU order
    std::vector<std::pair<int32_t, int32_t>> skipped;  // (slot, token) with id == -1, dest zeroed
};

enum class group_status : uint8_t {
    ok         = 0,
    bad_shape  = 1,
    bad_stride = 2,
    bad_id     = 3,
};

// Read `ids` (I32, [n_used, n_tok] with byte strides nb0/nb1 and the view
// offset already applied to `ids`) and bucket every slot. Returns bad_id on
// an id outside [-1, n_as) (the CPU reference asserts; the device path must
// refuse instead of reading out of bounds). On bad_id the output is partial
// and must not be dispatched.
inline group_status group_rows(const void * ids, int64_t n_used, int64_t n_tok, size_t nb0, size_t nb1,
                               int64_t b_rows, int64_t n_as, group * out) {
    if (out == nullptr) {
        return group_status::bad_shape;
    }
    out->n_as  = 0;
    out->n_used = 0;
    out->n_tok  = 0;
    out->b_rows = 0;
    out->by_expert.clear();
    out->skipped.clear();
    if (n_used <= 0 || n_tok <= 0 || b_rows <= 0 || n_as <= 0) {
        return group_status::bad_shape;
    }
    if ((n_used % b_rows) != 0) {
        return group_status::bad_shape;
    }
    if (nb0 == 0 || nb1 == 0 || (nb0 % 4) != 0 || (nb1 % 4) != 0) {
        return group_status::bad_stride;
    }
    if (ids == nullptr) {
        return group_status::bad_shape;
    }
    out->n_as  = n_as;
    out->n_used = n_used;
    out->n_tok  = n_tok;
    out->b_rows = b_rows;
    out->by_expert.resize(static_cast<size_t>(n_as));
    const uint8_t * base = static_cast<const uint8_t *>(ids);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            int32_t id = 0;
            std::memcpy(&id, base + static_cast<size_t>(t) * nb1 + static_cast<size_t>(s) * nb0, sizeof(id));
            if (id == -1) {
                out->skipped.emplace_back(static_cast<int32_t>(s), static_cast<int32_t>(t));
                continue;
            }
            if (id < 0 || id >= n_as) {
                return group_status::bad_id;
            }
            out->by_expert[static_cast<size_t>(id)].push_back(
                row_ref{ static_cast<int32_t>(s), static_cast<int32_t>(t),
                         static_cast<int32_t>(s % b_rows) });
        }
    }
    return group_status::ok;
}

// ---------------------------------------------------------------------------
// Column helpers (h1407 dispatch)
// ---------------------------------------------------------------------------
// b is a dense [K, b_rows, n_tok] f32 tensor whose memory is a [K, b_rows*n_tok]
// column table (element k of column j at k + K*j). The column a bucket row
// reads from b is its (b_row, token) pair; the column it writes in the dense
// [N, n_used, n_tok] destination is slot + n_used*token (the set_rows row
// index).
inline int64_t gather_column(const row_ref & r, int64_t b_rows) {
    return static_cast<int64_t>(r.b_row) + b_rows * static_cast<int64_t>(r.token);
}

inline int64_t scatter_row(const row_ref & r, int64_t n_used) {
    return static_cast<int64_t>(r.slot) + n_used * static_cast<int64_t>(r.token);
}

// ADD_ID gathers b[:, i] (i = ids[slot, token]) and adds it to a[:, slot,
// token]; an id of -1 adds a zero column, placed in the table's extra column
// n_expert (the caller zeroes it), so the gather index for a slot is:
inline int32_t add_id_gather_index(int32_t id, int64_t n_expert) {
    return id < 0 ? static_cast<int32_t>(n_expert) : id;
}

// Chunk planner (h1407 dispatch): split a bucket of `remaining` columns so
// each chunk runs on the multi-column (MME) route when `fits(c)` says so,
// else one column on the single-column route. Greedy largest-first; a single
// column always terminates the loop, so a bucket where no multi-column chunk
// fits degrades to one column per chunk instead of refusing the op.
template <typename FitsFn>
inline std::vector<uint32_t> plan_chunks(uint32_t remaining, FitsFn && fits) {
    std::vector<uint32_t> out;
    while (remaining > 0) {
        uint32_t c = 1;
        for (uint32_t t = remaining; t >= 2; --t) {
            if (fits(t)) {
                c = t;
                break;
            }
        }
        out.push_back(c);
        remaining -= c;
    }
    return out;
}

// F8_E4M3 expert weight chunking: the shared MME one-activation predicate
// (fp8_143_c_bf16, `abt` sense, the same dtype the dense F8 claim asks for).
inline std::vector<uint32_t> plan_chunks_f8(uint32_t remaining, uint32_t n, uint32_t k) {
    return plan_chunks(remaining, [n, k](uint32_t c) {
        return mme::fits_one_activation({ c, n, k }, mme::desc_dtype::fp8_143_c_bf16, /*w_transposed=*/true);
    });
}

// ---------------------------------------------------------------------------
// h1408: quantized expert weights
// ---------------------------------------------------------------------------
// The dense quantized MUL_MAT routes admit these weight types; a 3-D expert
// weight [K, N, n_expert] rides the same per-expert host repacks
// (gaudi-repack.cpp moe_expert_repack_host / gaudi_moe_expert_repack), one
// packed plane set per active expert keyed on the whole tensor's extra.
// K alignment mirrors the dense supports_op contract: 32 for the 32-element
// block types, 256 for the QK_K super-block types.
inline bool quant_weight_type(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

inline bool quant_weight_k_ok(ggml_type t, int64_t k) {
    if (k <= 0) {
        return false;
    }
    switch (t) {
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS:
            return (k % 256) == 0;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_MXFP4:
            return (k % 32) == 0;
        default:
            return false;
    }
}

// Packed plane bytes for one expert slice [K, N] of a quantized weight.
// n_pad = N rounded up to the 256-row MAC block. wm is the affine Q4_K/Q5_K
// min plane (0 for the other types). This is the single source of truth for
// both the host repack helper and the device plane allocator, and for the
// per-type byte accounting record.
struct expert_repack_spec {
    uint32_t n_pad     = 0;
    size_t   src_bytes = 0;  // ggml slice bytes (n * blocks * block_size)
    size_t   wq_bytes  = 0;
    size_t   wd_bytes  = 0;
    size_t   wm_bytes  = 0;
};

inline bool expert_repack_spec_of(ggml_type t, uint32_t k, uint32_t n, expert_repack_spec * out) {
    if (out == nullptr || !quant_weight_type(t) || k == 0 || n == 0 ||
        !quant_weight_k_ok(t, static_cast<int64_t>(k))) {
        return false;
    }
    expert_repack_spec s;
    s.n_pad = (n + 255u) / 256u * 256u;
    switch (t) {
        case GGML_TYPE_Q8_0:
            s.src_bytes = static_cast<size_t>(n) * (k / 32) * 34;
            s.wq_bytes  = static_cast<size_t>(s.n_pad) * k;
            s.wd_bytes  = static_cast<size_t>(s.n_pad) * (k / 32) * 2;
            break;
        case GGML_TYPE_Q4_0:
            s.src_bytes = static_cast<size_t>(n) * (k / 32) * 18;
            s.wq_bytes  = static_cast<size_t>(s.n_pad) * (k / 2);
            s.wd_bytes  = static_cast<size_t>(s.n_pad) * (k / 32) * 2;
            break;
        case GGML_TYPE_Q6_K:
            s.src_bytes = static_cast<size_t>(n) * (k / 256) * 210;
            s.wq_bytes  = static_cast<size_t>(s.n_pad) * k;
            s.wd_bytes  = static_cast<size_t>(s.n_pad) * (k / 16) * 2;
            break;
        case GGML_TYPE_Q4_K:
            s.src_bytes = static_cast<size_t>(n) * (k / 256) * 144;
            s.wq_bytes  = static_cast<size_t>(s.n_pad) * (k / 2);
            s.wd_bytes  = static_cast<size_t>(s.n_pad) * (k / 32) * 2;
            s.wm_bytes  = s.wd_bytes;
            break;
        case GGML_TYPE_Q5_K:
            s.src_bytes = static_cast<size_t>(n) * (k / 256) * 176;
            s.wq_bytes  = static_cast<size_t>(s.n_pad) * k;
            s.wd_bytes  = static_cast<size_t>(s.n_pad) * (k / 32) * 2;
            s.wm_bytes  = s.wd_bytes;
            break;
        case GGML_TYPE_IQ4_XS:
            s.src_bytes = static_cast<size_t>(n) * (k / 256) * 136;
            s.wq_bytes  = static_cast<size_t>(s.n_pad) * (k / 2);
            s.wd_bytes  = static_cast<size_t>(s.n_pad) * (k / 32) * 4;
            break;
        case GGML_TYPE_MXFP4:
            s.src_bytes = static_cast<size_t>(n) * (k / 32) * 17;
            s.wq_bytes  = static_cast<size_t>(s.n_pad) * (k / 2);
            s.wd_bytes  = static_cast<size_t>(s.n_pad) * (k / 32) * 4;
            break;
        default:
            return false;
    }
    *out = s;
    return true;
}

// ---------------------------------------------------------------------------
// Acceptance predicates (Item 1; shared by supports_op and the host gate)
// ---------------------------------------------------------------------------
// Backend state the header-only predicate cannot see. supports_op fills it in
// from backend_knobs / gaudi_hlthunk_is_stub / the placed weight's buffer and
// cached fp8 plane.
struct admit_env {
    bool fp8_enabled      = false;  // GGML_GAUDI_FP8
    bool fp8_stub         = false;  // hlthunk stub: the FP8 kernel path is unavailable
    bool fp8_weight_host  = false;  // placed F8 weight lives in a host buffer
    bool fp8_plane_ready  = true;   // placed F8 weight has its plane materialised
    bool quant_weight_host = false; // placed quantized weight lives in a host buffer
};

// Form-only predicate for GGML_OP_MUL_MAT_ID. Returns nullptr when admitted,
// else a short static refusal reason. Never asserts and never reads tensor
// contents (placement is the caller's env). Admitted subset:
//   - weights F32 / F16 / BF16 / F8_E4M3 and the dense quantized types
//     (Q8_0, Q4_0, Q6_K, Q4_K, Q5_K, IQ4_XS, MXFP4; h1408), 3-D
//     [K, N, n_expert], dim0 dense, rows dense (nb[1] == row_size(type, K)),
//     expert slices non-overlapping (nb[2] >= N*nb[1]: the m_v strided view is
//     admitted); quantized K alignment mirrors the dense supports_op contract
//     (32 for Q8_0/Q4_0/MXFP4, 256 for the QK_K types) and a placed quantized
//     weight must be device-resident (the host repack reads device bytes);
//   - activation F32 [K, b_rows, n_tok] dense, b_rows divides n_used
//     (broadcast when b_rows == 1; b_row = slot % b_rows). BF16/F16 src1 is
//     refused in the first cut (NOT_SUPPORTED, never a wrong result);
//   - ids I32 [n_used, n_tok], any view whose nb[0]/nb[1] are whole int32
//     steps (the test harness' offset view has nb[1] > 4*n_used);
//   - result F32 dense [N, n_used, n_tok];
//   - scale_as/scale_b: null for non-F8 weights (the CPU applies src[3] for
//     non-F8 scale_gran battery cases too — refused here, NOT silently
//     dropped); for F8_E4M3 the forms in scale_as_desc / scale_b_desc, with
//     GGML_GAUDI_FP8 on, not the stub, a device-resident weight with its
//     plane ready, and the shape fitting one MME activation at worst-case
//     n_tok (same generator predicate as the dense FP8 path);
//   - PREC_F32/PREC_BF16 src1 hints refused on F16 and F8 weights (the F16
//     route casts the activation to f16; F8 is the dense h1403 rule), allowed
//     on F32/BF16 weights.
inline const char * mul_mat_id_refusal(const ggml_tensor * op, const admit_env & env) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT_ID) {
        return "not MUL_MAT_ID";
    }
    const ggml_tensor * as  = op->src[0];
    const ggml_tensor * b   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (as == nullptr || b == nullptr || ids == nullptr) {
        return "missing operand";
    }
    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return "dst is not dense F32";
    }
    const bool is_f8    = as->type == GGML_TYPE_F8_E4M3;
    const bool is_quant = quant_weight_type(as->type);
    if (!(is_f8 || is_quant || as->type == GGML_TYPE_F32 || as->type == GGML_TYPE_F16 ||
          as->type == GGML_TYPE_BF16)) {
        return "weight type is not F32/F16/BF16/F8_E4M3/quantized";
    }
    if (is_quant && !quant_weight_k_ok(as->type, as->ne[0])) {
        return "quantized weight K is not block aligned";
    }
    if (is_quant && env.quant_weight_host) {
        return "quantized weight is host-resident";
    }
    if (as->ne[3] != 1 || as->ne[0] <= 0 || as->ne[1] <= 0 || as->ne[2] <= 0) {
        return "weight is not [K, N, n_expert]";
    }
    if (b->ne[3] != 1 || b->ne[0] <= 0 || b->ne[1] <= 0 || b->ne[2] <= 0) {
        return "activation is not [K, b_rows, n_tok]";
    }
    if (ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[0] <= 0 || ids->ne[1] <= 0) {
        return "ids is not [n_used, n_tok]";
    }
    if (as->ne[0] != b->ne[0]) {
        return "K mismatch";
    }
    if (ids->ne[1] != b->ne[2]) {
        return "token count mismatch";
    }
    if ((ids->ne[0] % b->ne[1]) != 0) {
        return "used-expert rows are not a multiple of b rows";
    }
    if (op->ne[0] != as->ne[1] || op->ne[1] != ids->ne[0] || op->ne[2] != b->ne[2] || op->ne[3] != 1) {
        return "dst shape mismatch";
    }
    const size_t ts = ggml_type_size(as->type);
    if (as->nb[0] != ts) {
        return "weight dim0 is not element-contiguous";
    }
    // h1408: quantized types store whole blocks along dim0 (row bytes =
    // row_size(type, K) = K/blck_size * type_size); dense types have block
    // size 1 so this is K*type_size as before.
    if (as->nb[1] != ggml_row_size(as->type, as->ne[0])) {
        return "weight rows are not contiguous";
    }
    if (as->nb[2] < static_cast<size_t>(as->ne[1]) * as->nb[1]) {
        return "weight expert slices overlap";
    }
    if (b->type != GGML_TYPE_F32) {
        return "activation is not F32";
    }
    if (!ggml_is_contiguous(b)) {
        return "activation is not contiguous";
    }
    if (ids->type != GGML_TYPE_I32) {
        return "ids is not I32";
    }
    if (ids->nb[0] == 0 || ids->nb[1] == 0 || (ids->nb[0] % 4) != 0 || (ids->nb[1] % 4) != 0) {
        return "ids strides are not whole int32 steps";
    }
    for (int i = 0; i < 2; ++i) {
        const enum ggml_prec p = ggml_prec_get_src(op, i);
        if ((p == GGML_PREC_F32 || p == GGML_PREC_BF16) && (as->type == GGML_TYPE_F16 || is_f8)) {
            return "src1 prec hint not honoured by the F16/FP8 weight path";
        }
    }
    const ggml_tensor * sa = ggml_get_src_scale(op, 0);
    const ggml_tensor * sb = ggml_get_src_scale(op, 1);
    if (!is_f8) {
        if (sa != nullptr || sb != nullptr) {
            return "scale-carrying weights are admitted only for F8_E4M3";
        }
        return nullptr;
    }
    if (!env.fp8_enabled) {
        return "FP8 is off (GGML_GAUDI_FP8)";
    }
    if (env.fp8_stub) {
        return "FP8 is unavailable on the hlthunk stub";
    }
    if (env.fp8_weight_host) {
        return "FP8 weight is host-resident";
    }
    if (!env.fp8_plane_ready) {
        return "FP8 weight plane is not materialised";
    }
    const char * why = scale_as_desc(sa, /*required=*/true, as->ne[1], as->ne[2], nullptr);
    if (why != nullptr) {
        return why;
    }
    why = scale_b_desc(sb, as->ne[2], nullptr);
    if (why != nullptr) {
        return why;
    }
    if (!ggml::gaudi::mme::fits_one_activation(
            ggml::gaudi::mme::desc_shape{ static_cast<uint32_t>(b->ne[2]),
                                          static_cast<uint32_t>(as->ne[1]),
                                          static_cast<uint32_t>(as->ne[0]) },
            ggml::gaudi::mme::desc_dtype::fp8_143_c_bf16, /*w_transposed=*/true)) {
        return "shape does not fit one MME activation";
    }
    return nullptr;
}

// Form-only predicate for GGML_OP_ADD_ID: F32 only, a [n_embd, n_used,
// n_tok], b [n_embd, n_expert], ids I32 [n_used, n_tok] (strided view ok),
// dense operands, 3-D/4-D with ne[3] == 1, result [n_embd, n_used, n_tok].
inline const char * add_id_refusal(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_ADD_ID) {
        return "not ADD_ID";
    }
    const ggml_tensor * a   = op->src[0];
    const ggml_tensor * b   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (a == nullptr || b == nullptr || ids == nullptr) {
        return "missing operand";
    }
    if (op->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return "ADD_ID is F32 only";
    }
    if (ids->type != GGML_TYPE_I32) {
        return "ids is not I32";
    }
    if (op->ne[3] != 1 || a->ne[3] != 1 || b->ne[3] != 1) {
        return "4-D operands are not admitted";
    }
    if (b->ne[2] != 1) {
        return "expert table is not 2-D";
    }
    if (ids->ne[2] != 1 || ids->ne[3] != 1) {
        return "ids is not [n_used, n_tok]";
    }
    if (a->ne[0] <= 0 || a->ne[1] <= 0 || a->ne[2] <= 0 || b->ne[1] <= 0 || ids->ne[0] <= 0 || ids->ne[1] <= 0) {
        return "empty operand";
    }
    if (a->ne[0] != b->ne[0]) {
        return "hidden-size mismatch";
    }
    if (a->ne[1] != ids->ne[0]) {
        return "used-expert mismatch";
    }
    if (a->ne[2] != ids->ne[1]) {
        return "token count mismatch";
    }
    if (op->ne[0] != a->ne[0] || op->ne[1] != a->ne[1] || op->ne[2] != a->ne[2] || op->ne[3] != a->ne[3]) {
        return "dst shape mismatch";
    }
    if (!ggml_is_contiguous(op) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
        return "operands are not dense";
    }
    if (ids->nb[0] == 0 || ids->nb[1] == 0 || (ids->nb[0] % 4) != 0 || (ids->nb[1] % 4) != 0) {
        return "ids strides are not whole int32 steps";
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// 3-D FP8 expert-weight plane contract (h1407 Item 2 builds it)
// ---------------------------------------------------------------------------
// For an admitted F8_E4M3 `as` [K, N, n_expert] (rows dense, expert stride
// as->nb[2] >= N*K; element (n, k) of expert e at
//   ((const uint8_t *) as->data) + e*as->nb[2] + n*K + k):
//   - each expert is mapped by rule A independently: the mapped [N, K] image
//     (1 B/element) at plane offset e*N*K in the MME `abt` sense;
//   - its row_mult vector (f32, 1.0 or 2.0 per row) at e*N floats.
//     These two are the DEFAULT plane (h1409): 1× weight bytes + row_mult.
//   - OPTIONAL (h1404 geometry, built only with GGML_GAUDI_FP8_TPC_PLANE=1,
//     default OFF): its TPC N-fastest image at e*tpc_padded_rows(N)*K bytes
//     (h1404 map_tpc_plane applied to that expert's mapped image; NP = N
//     rounded up to 256). tpc_expert_bytes()/tpc_bytes() are that opt-in
//     geometry; the default builder does not allocate it.
// A strided `as` view (m_v) may carry rows in its base beyond N; the plane
// builder must use the op view's geometry (N = as->ne[1]) or slice the base
// plane consistently, and the per-expert scale is model scale_as indexed by
// the scale descriptor above.
struct expert_plane_contract {
    uint32_t n_as             = 0;
    uint32_t n                = 0;
    uint32_t k                = 0;
    size_t   mme_expert_bytes = 0;  // N*K
    size_t   row_mult_expert  = 0;  // N floats
    size_t   tpc_expert_bytes = 0;  // padded(N)*K (opt-in TPC image only)

    size_t mme_bytes() const { return static_cast<size_t>(n_as) * mme_expert_bytes; }
    size_t row_mult_floats() const { return static_cast<size_t>(n_as) * row_mult_expert; }
    size_t tpc_bytes() const { return static_cast<size_t>(n_as) * tpc_expert_bytes; }
};

inline expert_plane_contract expert_plane_contract_of(int64_t n_as, int64_t n, int64_t k) {
    expert_plane_contract c;
    if (n_as <= 0 || n <= 0 || k <= 0) {
        return c;
    }
    c.n_as             = static_cast<uint32_t>(n_as);
    c.n                = static_cast<uint32_t>(n);
    c.k                = static_cast<uint32_t>(k);
    c.mme_expert_bytes = static_cast<size_t>(c.n) * static_cast<size_t>(c.k);
    c.row_mult_expert  = static_cast<size_t>(c.n);
    c.tpc_expert_bytes = ((static_cast<size_t>(c.n) + 255u) / 256u) * 256u * static_cast<size_t>(c.k);
    return c;
}

// Byte offset of expert e's dense slice from as->data (honours m_v nb[2]).
inline size_t expert_slice_offset(const ggml_tensor * as, int64_t e) {
    return static_cast<size_t>(e) * as->nb[2];
}

}  // namespace moe
}  // namespace ggml::gaudi

#endif  // GAUDI_MOE_ID_H_INCLUDED
