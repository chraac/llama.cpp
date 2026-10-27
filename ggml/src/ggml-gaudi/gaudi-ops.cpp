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

#include "ggml-impl.h"

#include <cstring>

#if defined(__GNUC__) || defined(__clang__)
// K5 weight repack: the lanes=rows GEMV needs the weights N-fastest (the
// tensor unit will not walk a non-unit dim0 stride — h4-oracle-notes §6), so
// the first GEMV on a tensor materialises a transposed device copy. One-time
// cost per weight tensor, and the copy lives beside the original (2x device
// memory for f32 weights) — GGML_GAUDI_GEMV_LANES=0 disables the whole path.
#include "gaudi-hlthunk-session.h"
#include "gaudi-hlthunk-shim.h"

#include <map>
#include <mutex>
#include <vector>

namespace {

struct repack_entry {
    int      fd;      // the device fd the copy was allocated on
    uint64_t src;     // the tensor's device VA when the copy was taken
    uint64_t handle;  // device allocation holding the N-fastest copy
    uint64_t va;      // its mapped device VA
};

std::map<const ggml_tensor *, repack_entry> g_repack;
std::mutex                                  g_repack_mu;

void repack_release(int fd, repack_entry & e) {
    if (e.va != 0) {
        hlthunk_memory_unmap(fd, e.va);
    }
    if (e.handle != 0) {
        hlthunk_device_memory_free(fd, e.handle);
    }
    e = repack_entry{};
}

// returns the N-fastest device VA for w, materialising it on first use (0 on
// any failure — the caller falls back to the row-per-item kernel)
uint64_t repack_ensure(int fd, const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(g_repack_mu);

    const uint64_t src_va = (uint64_t) w->data;
    auto           it     = g_repack.find(w);
    if (it != g_repack.end() && it->second.src == src_va) {
        return it->second.va;
    }
    if (it != g_repack.end()) {  // the tensor was rewritten underneath us
        repack_release(fd, it->second);
        g_repack.erase(it);
    }

    const uint32_t k     = (uint32_t) w->ne[0];
    const uint32_t n     = (uint32_t) w->ne[1];
    const size_t   count = (size_t) k * n;
    const size_t   bytes = count * sizeof(float);

    ggml::gaudi::hlthunk_session & s = ggml::gaudi::gaudi_session_for_fd(fd);

    std::vector<float> src(count);
    if (!s.copy_d2h(src.data(), src_va, bytes)) {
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

    const uint64_t handle = hlthunk_device_memory_alloc(fd, bytes, 0, /*contiguous*/ true, false);
    if (handle == 0) {
        GGML_LOG_WARN("ggml-gaudi: K5 repack: %.1f MiB allocation failed — using the row kernel\n",
                      bytes / 1024.0 / 1024.0);
        return 0;
    }
    const uint64_t va = hlthunk_device_memory_map(fd, handle, 0);
    if (va == 0 || !s.copy_h2d(va, dst.data(), bytes)) {
        GGML_LOG_WARN("ggml-gaudi: K5 repack: upload failed — using the row kernel\n");
        if (va != 0) {
            hlthunk_memory_unmap(fd, va);
        }
        hlthunk_device_memory_free(fd, handle);
        return 0;
    }
    g_repack[w] = repack_entry{ fd, src_va, handle, va };
    if (getenv("GGML_GAUDI_REPACK_DEBUG") != nullptr) {
        float want[4] = { 0, 0, 0, 0 };  // w[0,0], w[0,1], w[0,2], w[0,3]
        float got[4]  = { 0, 0, 0, 0 };
        s.copy_d2h(want, src_va, 4 * sizeof(float));
        s.copy_d2h(got, va, 4 * sizeof(float));
        GGML_LOG_INFO("ggml-gaudi: repack dbg row0 of w = %.4f %.4f %.4f %.4f | repacked[0..3] = %.4f %.4f %.4f %.4f\n",
                      want[0], want[1], want[2], want[3], got[0], got[1], got[2], got[3]);
    }
    GGML_LOG_INFO("ggml-gaudi: weight %u x %u repacked N-fastest (%.1f MiB)\n", k, n,
                  bytes / 1024.0 / 1024.0);
    return va;
}

}  // namespace

namespace ggml::gaudi {
uint64_t gaudi_gemv_repack(int fd, const struct ggml_tensor * w) {
    return repack_ensure(fd, w);
}
}  // namespace ggml::gaudi

void gaudi_gemv_repack_forget(const struct ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(g_repack_mu);
    auto                        it = g_repack.find(t);
    if (it != g_repack.end()) {
        repack_release(it->second.fd, it->second);
        g_repack.erase(it);
    }
}

void gaudi_gemv_repack_drop_range(uint64_t lo, uint64_t hi) {
    std::lock_guard<std::mutex> lock(g_repack_mu);
    for (auto it = g_repack.begin(); it != g_repack.end();) {
        if (it->second.src >= lo && it->second.src < hi) {
            repack_release(it->second.fd, it->second);
            it = g_repack.erase(it);
        } else {
            ++it;
        }
    }
}

#else
// non-GNU toolchains never reach the hlthunk launcher, so nothing to drop
void gaudi_gemv_repack_forget(const struct ggml_tensor * t) {
    GGML_UNUSED(t);
}
void gaudi_gemv_repack_drop_range(uint64_t lo, uint64_t hi) {
    GGML_UNUSED(lo);
    GGML_UNUSED(hi);
}

namespace ggml::gaudi {
uint64_t gaudi_gemv_repack(int fd, const struct ggml_tensor * w) {
    GGML_UNUSED(fd);
    GGML_UNUSED(w);
    return 0;
}
}  // namespace ggml::gaudi
#endif

// The tensor's data pointer IS its buffer's device VA (under the CI stub that
// VA is a host mmap pointer, which is what makes the whole path testable).
static ggml::gaudi::gaudi_tensor_view gaudi_tensor_view(const ggml_tensor * t) {
    ggml::gaudi::gaudi_tensor_view v = {};

    v.device_addr  = (uint64_t) t->data;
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
static ggml::gaudi::gaudi_tensor_view gaudi_tensor_view_flat(const ggml_tensor * t) {
    ggml::gaudi::gaudi_tensor_view v = gaudi_tensor_view(t);
    const uint64_t                 n = (uint64_t) ggml_nelements(t);
    memset(v.dims, 0, sizeof(v.dims));
    v.dims[0] = (uint32_t) n;
    return v;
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

bool ggml_gaudi_compute_forward(ggml::gaudi::launcher & l, ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ADD:
            {
                // elementwise: 1-D index space, one work item per 64-lane
                // vector (matches the kernel + the glue's index-space geometry)
                ggml::gaudi::gaudi_launch_desc d = {};

                d.kernel_name    = "ggml_add_f32";
                d.index_space[0] = (uint32_t) ((ggml_nelements(dst) + 63) / 64);
                d.tensors[0]     = gaudi_tensor_view_flat(dst->src[0]);
                d.tensors[1]     = gaudi_tensor_view_flat(dst->src[1]);
                d.tensors[2]     = gaudi_tensor_view_flat(dst);
                d.n_inputs       = 2;
                d.n_outputs      = 1;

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

                ggml::gaudi::gaudi_launch_desc d = {};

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
                    if (want && w->type == GGML_TYPE_F32 && n >= 64 && (n % 64) == 0 &&
                        l.device_fd() >= 0) {
                        const uint64_t repacked = ggml::gaudi::gaudi_gemv_repack(l.device_fd(), w);
                        if (repacked != 0) {
                            d.kernel_name    = "ggml_gemv_lanes";
                            d.index_space[0] = n / 64;
                            d.tensors[0]     = gaudi_tensor_view(x);
                            d.tensors[1]     = gaudi_tensor_view(w);
                            d.tensors[1].device_addr = repacked;
                            // {N, K} over the N-fastest copy: dim0 (rows) is
                            // contiguous, so a 64-lane load walks rows
                            d.tensors[1].dims[0]    = n;
                            d.tensors[1].dims[1]    = k;
                            d.tensors[1].strides[0] = 1;
                            d.tensors[1].strides[1] = n;
                            d.tensors[2]     = gaudi_tensor_view(dst);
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
                    d.kernel_name    = w->type == GGML_TYPE_F16 ? "ggml_gemv_f16" : "ggml_gemv_bf16";
                    d.index_space[0] = n;
                    d.tensors[0]     = gaudi_tensor_view(x);
                    d.tensors[1]     = gaudi_tensor_view(w);
                    d.tensors[2]     = gaudi_tensor_view(dst);
                    d.n_inputs       = 2;
                    d.n_outputs      = 1;
                    return l.launch(d) == 0;
                }

                uint32_t rows = 1;
                if (const char * v = getenv("GGML_GAUDI_TPC_ROWS"); v != nullptr && v[0] != '\0') {
                    const uint32_t r = (uint32_t) strtoul(v, nullptr, 0);
                    if (r == 2 || r == 4 || r == 8 || r == 16) {
                        rows = r;
                    }
                }

                d.kernel_name    = gemv_kernel_name(rows);
                d.index_space[0] = (n + rows - 1) / rows;
                d.tensors[0]     = gaudi_tensor_view(x);
                d.tensors[1]     = gaudi_tensor_view(w);
                if (rows > 1) {
                    // the block kernel reads N from the weight descriptor to
                    // bound its tail rows: keep dim1 declared even when N == 1
                    // (the backend otherwise trims a {K,1} weight to 1-D)
                    d.tensors[1].dims[1] = n;
                }
                d.tensors[2]     = gaudi_tensor_view(dst);
                d.n_inputs       = 2;
                d.n_outputs      = 1;

                return l.launch(d) == 0;
            }
        default:
            return false;
    }
}
