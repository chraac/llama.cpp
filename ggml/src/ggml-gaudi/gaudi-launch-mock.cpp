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

// gaudi-launch-mock.cpp — the CI launcher (design-notes §1/§6): records every
// launch descriptor (debug_dump prints them; future tests assert on geometry)
// and, with GGML_GAUDI_STUB_COMPUTE=1, CPU-computes the supported kernels over
// the stub's mmap pool — device VAs are host pointers there — so
// test-backend-ops compares green end-to-end with zero hardware.

#include "gaudi-launch.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace ggml::gaudi {

namespace {

bool gaudi_mock_env_compute() {
    const char * v = getenv("GGML_GAUDI_STUB_COMPUTE");
    return v != nullptr && v[0] == '1';
}

class mock_launcher : public launcher {
    std::vector<gaudi_launch_desc> records_;
    bool                           compute_ = false;

    // ADD: 2 inputs, 1 output, all element_size == 4, flattened 1-D, and
    // index_space[0] = ceil(elements / 64) work items. Semantics:
    // out[i] = a[i] + b[i].
    int compute_add_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1 || d.index_space[0] == 0) {
            GGML_LOG_ERROR("gaudi-mock: ggml_add_f32: bad descriptor geometry\n");
            return -1;
        }

        const gaudi_tensor_view & a = d.tensors[0];
        const gaudi_tensor_view & b = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];

        if (a.element_size != 4 || b.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_add_f32: non-f32 operand\n");
            return -1;
        }

        // index_space is now in 64-lane work items; the flattened output
        // descriptor carries the element count
        const uint32_t n  = o.dims[0];
        const float *  pa = (const float *) a.device_addr;
        const float *  pb = (const float *) b.device_addr;
        float *        po = (float *) o.device_addr;

        for (uint32_t i = 0; i < n; i++) {
            po[i] = pa[i] + pb[i];
        }

        return 0;
    }

  public:
    mock_launcher() : compute_(gaudi_mock_env_compute()) {
        GGML_LOG_INFO("gaudi-mock: launcher up (compute %s)\n", compute_ ? "on" : "off");
    }

    // MUL_MAT GEMV: w {K,N} FCD-first, x {K}, out {N}; one work item per row
    int compute_gemv_f32(const gaudi_launch_desc & d) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_f32: bad descriptor geometry%c", 10);
            return -1;
        }

        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & w = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];

        if (x.element_size != 4 || w.element_size != 4 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: ggml_gemv_f32: non-f32 operand%c", 10);
            return -1;
        }

        const uint32_t k = w.dims[0];
        // rank trim (gaudi-ops): an N=1 weight goes out 1-D, so dims[1]==0
        // means a single column
        const uint32_t n = w.dims[1] == 0 ? 1u : w.dims[1];

        const float * px = (const float *) x.device_addr;
        const float * pw = (const float *) w.device_addr;
        float *       po = (float *) o.device_addr;

        for (uint32_t row = 0; row < n; row++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < k; i++) {
                acc += px[i] * pw[row * k + i];
            }
            po[row] = acc;
        }

        return 0;
    }

    // MUL_MAT GEMV with 2-byte float weights (bf16 / f16): identical math to
    // the f32 kernel after the upconvert, which is exact for both (a bf16 is
    // the top half of its f32; f16 -> f32 widens the mantissa losslessly), so
    // the mock reference matches what the TPC kernel computes up to
    // accumulation order.
    int compute_gemv_w2(const gaudi_launch_desc & d, bool bf16) {
        if (d.n_inputs != 2 || d.n_outputs != 1) {
            GGML_LOG_ERROR("gaudi-mock: %s: bad descriptor geometry%c", bf16 ? "ggml_gemv_bf16" : "ggml_gemv_f16",
                           10);
            return -1;
        }

        const gaudi_tensor_view & x = d.tensors[0];
        const gaudi_tensor_view & w = d.tensors[1];
        const gaudi_tensor_view & o = d.tensors[2];

        if (x.element_size != 4 || w.element_size != 2 || o.element_size != 4) {
            GGML_LOG_ERROR("gaudi-mock: %s: wrong operand widths (x %u, w %u, o %u)%c",
                           bf16 ? "ggml_gemv_bf16" : "ggml_gemv_f16", x.element_size, w.element_size,
                           o.element_size, 10);
            return -1;
        }

        const uint32_t k = w.dims[0];
        const uint32_t n = w.dims[1] == 0 ? 1u : w.dims[1];

        const float *    px = (const float *) x.device_addr;
        const uint16_t * pw = (const uint16_t *) w.device_addr;
        float *          po = (float *) o.device_addr;

        for (uint32_t row = 0; row < n; row++) {
            float acc = 0.0f;
            for (uint32_t i = 0; i < k; i++) {
                const uint16_t h = pw[row * k + i];
                acc += px[i] * (bf16 ? GGML_BF16_TO_FP32(ggml_bf16_t{ h }) : GGML_FP16_TO_FP32(h));
            }
            po[row] = acc;
        }

        return 0;
    }

    int launch(const gaudi_launch_desc & d) override {
        records_.push_back(d);

        if (!compute_) {
            return 0;
        }

        if (strcmp(d.kernel_name, "ggml_add_f32") == 0) {
            return compute_add_f32(d);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_bf16") == 0) {
            return compute_gemv_w2(d, /*bf16*/ true);
        }

        if (strcmp(d.kernel_name, "ggml_gemv_f16") == 0) {
            return compute_gemv_w2(d, /*bf16*/ false);
        }

        // block-GEMV variants (H4 Phase 2): same CPU math — the blocking is
        // a device-side work-distribution choice, not a semantic one
        if (strcmp(d.kernel_name, "ggml_gemv_f32") == 0 ||
            strncmp(d.kernel_name, "ggml_gemv_f32_r", 15) == 0) {
            return compute_gemv_f32(d);
        }

        GGML_LOG_WARN("gaudi-mock: no CPU compute for kernel %s (recorded only)\n", d.kernel_name);
        return 0;
    }

    int synchronize() override {
        // the mock executes inline; nothing to drain
        return 0;
    }

    void debug_dump() override {
        GGML_LOG_INFO("gaudi-mock: %zu launch(es) recorded\n", records_.size());
        for (const auto & r : records_) {
            GGML_LOG_INFO("gaudi-mock:   %s index_space={%u,%u,%u,%u,%u} in=%u out=%u\n", r.kernel_name,
                          r.index_space[0], r.index_space[1], r.index_space[2], r.index_space[3], r.index_space[4],
                          r.n_inputs, r.n_outputs);
        }
    }
};

}  // namespace

launcher * create_launcher(launch_mode mode, int fd) {
    // $GGML_GAUDI_LAUNCH dispatch (design-notes §8)
    launch_mode m = mode;
    if (m == launch_mode::AUTO) {
        const char * v = getenv("GGML_GAUDI_LAUNCH");
        if (v != nullptr && strcmp(v, "hlthunk") == 0) {
            m = launch_mode::HLTHUNK;
        }
    }

#if defined(__GNUC__) || defined(__clang__)
    if (m == launch_mode::HLTHUNK) {
        if (launcher * l = create_hlthunk_launcher(fd)) {
            return l;
        }
        GGML_LOG_WARN("gaudi-launch: hlthunk launcher unavailable — falling back to mock\n");
        return new mock_launcher();
    }
#else
    if (m == launch_mode::HLTHUNK) {
        GGML_LOG_WARN("gaudi-launch: hlthunk launcher not built on this toolchain — using mock\n");
    }
#endif

    return new mock_launcher();
}

}  // namespace ggml::gaudi
