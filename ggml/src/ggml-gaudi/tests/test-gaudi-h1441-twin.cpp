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

// test-gaudi-h1441-twin.cpp — h1441: host twins for the three h1441 bodies.
//
// The KERNEL SOURCES themselves are compiled on the host here, with the TPC
// intrinsics swapped for the scalar 64-lane loops in h1441-host-twin-shim.h
// (same source as the kernel, same index-space / descriptor walk). The test
// is built with -ffp-contract=off (IEEE RNE, one rounding per op) and compares
// every element's bits against a small C++ reference written in the same
// order as the ggml-cpu op:
//
//   1. kernels/dsv4_hc_post_f32_gaudi2.c  vs  ggml_compute_forward_dsv4_hc_post
//      (ggml-cpu/ops.cpp:11873/11881): `float sum = xv * pv; sum += residual;`
//      at the deployed decode shape x {2048,1}, residual {2048,4,1},
//      post {4,1} and at prefill n_tokens 3, plus a 64-lane tail shape.
//      The shipped ggml-cpu emits vmulss + vaddss (not FMA: the runtime
//      `if (comb)` blocks contraction), so the kernel uses v_f32_mul_b then
//      v_f32_add_b.
//   2. kernels/mul_f32_scalar_bcast_gaudi2.c  vs  binary-ops.cpp:17/26-48:
//      `z[i] = a[i] * b[0]` over the flattened a, at 2048 (shared gate) and
//      8192 (PLE gate {2048,4,1}) and a tail width.
//   3. kernels/copy_f32_gaudi2.c  vs  the dense CONT result at the attention
//      gate's stride: view {256,16} strides {1,512}, dense {256,16} strides
//      {1,256} (4096 elements), plus the 3-token dim2-stride walk.
//
// This runs on the host (no card); it is not a substitute for the card
// exactness runs in test-gaudi-hc-post / test-gaudi-mul-scalar /
// test-gaudi-cont-attn.

#include "h1441-host-twin-shim.h"

#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

#define GAUDI_H1441_HOST_TWIN 1

#define main h1441_dsv4_hc_post_main
#include "../kernels/dsv4_hc_post_f32_gaudi2.c"
#undef main

#define main h1441_mul_scalar_main
#include "../kernels/mul_f32_scalar_bcast_gaudi2.c"
#undef main

#define main h1441_copy_f32_main
#include "../kernels/copy_f32_gaudi2.c"
#undef main

namespace {

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

// Bitwise comparison for every non-NaN result. A NaN result is compared as a
// NaN class, not by payload: x86 SSE picks the NaN payload from whichever
// operand sits in the destination register, so two identical scalar
// expressions can quiet/preserve different payload bits depending on operand
// order (measured here on the HC_POST twin: 24 NaN outputs differed only in
// payload, 0 finite results differed). The inputs that can produce NaN stay in
// the fixture; the count of NaN outputs is reported.
bool same_result(float got, float want, size_t & nan_both) {
    if (std::isnan(got) && std::isnan(want)) {
        nan_both++;
        return true;
    }
    return same_bits(got, want);
}

struct lcg {
    uint32_t s;
    explicit lcg(uint32_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 1664525u + 1013904223u;
        return s;
    }
};

// Special f32 bit patterns: zeros, normals, subnormals, infinities, quiet and
// signalling NaNs (positive and negative), FLT_MAX/MIN, powers of two.
const uint32_t k_specials[] = {
    0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x40000000u, 0xc0000000u,
    0x3f000000u, 0x3fc00000u, 0x7f7fffffu, 0xff7fffffu, 0x00800000u, 0x80800000u,
    0x00000001u, 0x80000001u, 0x00000002u, 0x00400000u, 0x7f800000u, 0xff800000u,
    0x7fc00000u, 0xffc00000u, 0x7f800001u, 0xff800001u, 0x3eaaaaabu, 0xbeaaaaabu,
    0x4b000001u, 0xcb000001u, 0x34000000u, 0x0d000000u,
};

std::vector<float> make_input(size_t n, uint32_t seed) {
    std::vector<float> v(n);
    lcg                rng(seed);
    const size_t       ns = sizeof(k_specials) / sizeof(k_specials[0]);
    for (size_t i = 0; i < n; i++) {
        if ((i % 11) == 0) {
            v[i] = from_bits(k_specials[(i / 11 + seed) % ns]);
        } else {
            const uint32_t r   = rng.next();
            const uint32_t sgn = (r >> 31) << 31;
            const uint32_t exp = (100u + ((r >> 23) % 56u)) << 23;  // ~2^-27 .. ~2^28
            const uint32_t man = r & 0x7fffffu;
            v[i]               = from_bits(sgn | exp | man);
        }
    }
    return v;
}

// mirrors ggml-cpu/ops.cpp:11873/11881 in the CPU's flat `ir` order
std::vector<float> hc_post_reference(int ne, int hc, int nt, const std::vector<float> & x,
                                     const std::vector<float> & post, const std::vector<float> & residual) {
    std::vector<float> out((size_t) ne * hc * nt);
    const int64_t      nr = (int64_t) ne * hc * nt;
    for (int64_t ir = 0; ir < nr; ++ir) {
        const int64_t i0   = ir % ne;
        const int64_t idst = (ir / ne) % hc;
        const int64_t it   = ir / ((int64_t) ne * hc);
        const float   xv   = x[(size_t) (i0 + it * ne)];
        const float   pv   = post[(size_t) (idst + it * hc)];
        const float   rv   = residual[(size_t) (i0 + idst * ne + it * ne * hc)];
        float         sum  = xv * pv;
        sum += rv;
        out[(size_t) (i0 + idst * ne + it * ne * hc)] = sum;
    }
    return out;
}

void run_hc_post_case(int ne, int hc, int nt, uint32_t seed, size_t & compared, size_t & mismatches,
                      size_t & nan_both) {
    std::vector<float> x((size_t) ne * nt);
    std::vector<float> post((size_t) hc * nt);
    std::vector<float> residual((size_t) ne * hc * nt);
    std::vector<float> out((size_t) ne * hc * nt, 0.0f);
    {
        const std::vector<float> xv = make_input(x.size(), seed ^ 0x11u);
        const std::vector<float> pv = make_input(post.size(), seed ^ 0x22u);
        const std::vector<float> rv = make_input(residual.size(), seed ^ 0x33u);
        x        = xv;
        post     = pv;
        residual = rv;
    }

    h1441_host_tensor tx = { x.data(), { ne, nt, 0, 0, 0 }, { 1, ne, 0, 0, 0 } };
    h1441_host_tensor tp = { post.data(), { hc, nt, 0, 0, 0 }, { 1, hc, 0, 0, 0 } };
    h1441_host_tensor tr = { residual.data(), { ne, hc, nt, 0, 0 }, { 1, ne, ne * hc, 0, 0 } };
    h1441_host_tensor to = { out.data(), { ne, hc, nt, 0, 0 }, { 1, ne, ne * hc, 0, 0 } };
    if (nt == 1) {  // trim the trailing uint32-1 axes like gaudi_tensor_view()
        tx.dims[1] = 0;
        tp.dims[1] = 0;
        tr.dims[2] = 0;
        to.dims[2] = 0;
        tx.strides[1] = 0;
        tp.strides[1] = 0;
        tr.strides[2] = 0;
        to.strides[2] = 0;
    }

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { (ne + 63) / 64, hc, nt, 1, 1 };
    h1441_host::set_index_space(off, sz);
    h1441_dsv4_hc_post_main(&tx, &tp, &tr, &to, nullptr, nullptr, nullptr);

    const std::vector<float> ref = hc_post_reference(ne, hc, nt, x, post, residual);
    for (size_t i = 0; i < ref.size(); i++) {
        compared++;
        if (!same_result(out[i], ref[i], nan_both)) {
            mismatches++;
        }
    }
}

TEST(GaudiH1441Twin, HcPostDeployedDecodeAndPrefill) {
    size_t compared = 0, mismatches = 0, nan_both = 0;
    // deployed decode: x {2048,1}, residual {2048,4,1}, post {4,1}
    run_hc_post_case(2048, 4, 1, 0x14411u, compared, mismatches, nan_both);
    // prefill (the op accepts every n_tokens for correctness)
    run_hc_post_case(2048, 4, 3, 0x14412u, compared, mismatches, nan_both);
    // a 64-lane tail shape (exercises v_f32_st_tnsr_partial)
    run_hc_post_case(130, 2, 2, 0x14413u, compared, mismatches, nan_both);
    printf("[h1441-twin] hc_post compared=%zu (bitwise, NaN-as-class=%zu) mismatches=%zu\n", compared, nan_both,
           mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 2048 * 4 + (size_t) 2048 * 4 * 3 + (size_t) 130 * 2 * 2);
}

void run_mul_scalar_case(int n, uint32_t seed, size_t & compared, size_t & mismatches, size_t & nan_both) {
    std::vector<float> a((size_t) n);
    const std::vector<float> av = make_input((size_t) n, seed);
    a = av;
    float b = from_bits(k_specials[(seed >> 4) % (sizeof(k_specials) / sizeof(k_specials[0]))]);
    std::vector<float> out((size_t) n, 0.0f);

    h1441_host_tensor ta = { a.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor tb = { &b, { 1, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };
    h1441_host_tensor to = { out.data(), { n, 0, 0, 0, 0 }, { 1, 0, 0, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { (n + 63) / 64, 1, 1, 1, 1 };
    h1441_host::set_index_space(off, sz);
    h1441_mul_scalar_main(&ta, &tb, &to, nullptr, nullptr, nullptr);

    for (int i = 0; i < n; i++) {
        const float want = a[(size_t) i] * b;  // binary-ops.cpp:17/26-48: op_mul(a[i], b[0])
        compared++;
        if (!same_result(out[(size_t) i], want, nan_both)) {
            mismatches++;
        }
    }
}

TEST(GaudiH1441Twin, MulScalarBcastSharedGateAndPle) {
    size_t compared = 0, mismatches = 0, nan_both = 0;
    run_mul_scalar_case(2048, 0x14421u, compared, mismatches, nan_both);  // shared_expert_gate, 8K
    run_mul_scalar_case(8192, 0x14422u, compared, mismatches, nan_both);  // ple_gate {2048,4,1}, 32K
    run_mul_scalar_case(2050, 0x14423u, compared, mismatches, nan_both);  // tail store
    run_mul_scalar_case(2048, 0x14424u, compared, mismatches, nan_both);
    printf("[h1441-twin] mul_scalar compared=%zu (bitwise, NaN-as-class=%zu) mismatches=%zu\n", compared, nan_both,
           mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 2048 + 8192 + 2050 + 2048);
}

void run_copy_attn_case(int nt, size_t & compared, size_t & mismatches) {
    const int          n_embd_head = 256;
    const int          n_head      = 16;
    const int          n_proj      = 2 * n_embd_head * n_head;  // Qcur_full width (8192)
    // dense Qcur_full {8192, nt}; the gate view starts n_embd_head elements in
    const size_t       src_n = (size_t) n_proj * nt;
    std::vector<float> src_buf = make_input(src_n, 0x14431u ^ (uint32_t) nt);
    // a second fill that includes every special bit pattern verbatim
    for (size_t i = 0; i < src_n; i++) {
        if ((i % 7) == 0) {
            src_buf[i] = from_bits(k_specials[(i / 7) % (sizeof(k_specials) / sizeof(k_specials[0]))]);
        }
    }
    std::vector<float> out((size_t) n_embd_head * n_head * nt, 0.0f);

    h1441_host_tensor ti = { src_buf.data() + n_embd_head,
                             { n_embd_head, n_head, nt > 1 ? nt : 0, 0, 0 },
                             { 1, 2 * n_embd_head, n_proj, 0, 0 } };
    h1441_host_tensor to = { out.data(),
                             { n_embd_head, n_head, nt > 1 ? nt : 0, 0, 0 },
                             { 1, n_embd_head, n_embd_head * n_head, 0, 0 } };

    const int off[5] = { 0, 0, 0, 0, 0 };
    const int sz[5]  = { (n_embd_head + 63) / 64, n_head, nt, 1, 1 };
    h1441_host::set_index_space(off, sz);
    h1441_copy_f32_main(&ti, &to, nullptr, nullptr, nullptr);

    // CPU cont reference: dense {n_embd_head*n_head, nt}; each token's row is
    // the gate half of the packed Q+gate projection.
    for (int t = 0; t < nt; t++) {
        for (int h = 0; h < n_head; h++) {
            for (int e = 0; e < n_embd_head; e++) {
                const size_t si = (size_t) n_embd_head + (size_t) e + (size_t) h * (2 * n_embd_head) +
                                  (size_t) t * n_proj;
                const size_t di = (size_t) e + (size_t) h * n_embd_head +
                                  (size_t) t * (n_embd_head * n_head);
                compared++;
                if (!same_bits(out[di], src_buf[si])) {
                    mismatches++;
                }
            }
        }
    }
}

TEST(GaudiH1441Twin, CopyAttnGateStrided) {
    size_t compared = 0, mismatches = 0;
    run_copy_attn_case(1, compared, mismatches);  // 4096 elements, decode attention stride
    run_copy_attn_case(3, compared, mismatches);  // multi-token dim2 stride
    printf("[h1441-twin] copy_attn compared=%zu mismatches=%zu\n", compared, mismatches);
    EXPECT_EQ(mismatches, 0u);
    EXPECT_EQ(compared, (size_t) 4096 * 4);
}

}  // namespace
