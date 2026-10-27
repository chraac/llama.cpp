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

                uint32_t rows = 1;
                if (const char * v = getenv("GGML_GAUDI_TPC_ROWS"); v != nullptr && v[0] != '\0') {
                    const uint32_t r = (uint32_t) strtoul(v, nullptr, 0);
                    if (r == 2 || r == 4 || r == 8 || r == 16) {
                        rows = r;
                    }
                }
                const uint32_t n = (uint32_t) w->ne[1];

                ggml::gaudi::gaudi_launch_desc d = {};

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
