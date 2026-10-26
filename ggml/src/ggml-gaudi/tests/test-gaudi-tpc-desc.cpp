/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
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

// test-gaudi-tpc-desc.cpp — golden bytes for the Gaudi2TpcDesc the launcher
// builds (§26 Phase A). This is the diff target for GGML_GAUDI_DUMP_DESC
// output and for any make_tensor change: field expectations follow the
// captured reference (§24.1) — strides in *elements*, dense over declared
// dims, trailing dims 0/0, valid_dim_mask = declared rank, dims/tid as
// interleaved (size,stride)/(base,size) pairs.

#include "gaudi-tpc-desc.h"

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

using namespace ggml::gaudi;

namespace {

// serialize one tensor_desc record as dwords (the WRegBulk payload order)
std::vector<uint32_t> words_of(const tpc::tensor_desc & t) {
    std::vector<uint32_t> w(sizeof(t) / sizeof(uint32_t));
    memcpy(w.data(), &t, w.size() * sizeof(uint32_t));
    return w;
}

} // namespace

TEST(TpcDesc, ElementSizeType) {
    EXPECT_EQ(tpc::element_size_type(1), 0u);
    EXPECT_EQ(tpc::element_size_type(2), 1u);
    EXPECT_EQ(tpc::element_size_type(4), 2u);
    EXPECT_EQ(tpc::element_size_type(8), 3u);
}

TEST(TpcDesc, Layout) {
    // the register-block layout the WRegBulk lands in: 16 x 0x50 tensor
    // records, sync object at 0x500, non-tensor descriptor at 0x508, total
    // 0x5DC = the captured 1496-byte payload
    EXPECT_EQ(sizeof(tpc::tensor_desc), 0x50u);
    EXPECT_EQ(offsetof(tpc::desc, so), 0x500u);
    EXPECT_EQ(offsetof(tpc::desc, k), 0x508u);
    EXPECT_EQ(sizeof(tpc::desc), 0x5DCu);
    EXPECT_EQ(offsetof(tpc::non_tensor_desc, tid), 0x08u);
    EXPECT_EQ(offsetof(tpc::non_tensor_desc, kernel_config), 0x30u);
    EXPECT_EQ(offsetof(tpc::non_tensor_desc, srf), 0x3Cu);
}

TEST(TpcDesc, GoldenWeight2d) {
    // weight {K=256, N=16} f32 FCD-first — the GEMV operand shape that is
    // wrong on silicon (§25.4). Strides in elements: dim0 = 1, dim1 = 256.
    const uint32_t       dims[5] = {256, 16, 0, 0, 0};
    const tpc::tensor_desc t = tpc::make_tensor(0x0001001800000500ull, dims, 4);

    const std::vector<uint32_t> golden = {
        0x00000500u, 0x00010018u,             // base lo, hi
        0x00000000u,                          // padding value
        0x00010302u,                          // f32 (2) | mask 0b11 << 8 | last dim 1 << 16
        256u, 1u,                             // dim_0 size, stride
        16u,  256u,                           // dim_1 size, stride
        0u, 0u, 0u, 0u, 0u, 0u,               // dims 2-4 (trailing 0/0)
        0u,                                   // pref_stride
        0u, 0u, 0u, 0u, 0u,                   // dim_high (44-bit mode only)
    };
    EXPECT_EQ(words_of(t), golden);
}

TEST(TpcDesc, GoldenActivation1d) {
    // activation {K=256} f32: 1-D short form, config 0x00000102
    const tpc::tensor_desc t = tpc::make_tensor_1d(0x0001001800000100ull, 256, 4);

    const std::vector<uint32_t> golden = {
        0x00000100u, 0x00010018u, 0x00000000u, 0x00000102u, 256u, 1u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    };
    EXPECT_EQ(words_of(t), golden);
}

TEST(TpcDesc, GoldenOutput1d) {
    // output {N=16} f32
    const tpc::tensor_desc t = tpc::make_tensor_1d(0x0001001800000900ull, 16, 4);

    const std::vector<uint32_t> golden = {
        0x00000900u, 0x00010018u, 0x00000000u, 0x00000102u, 16u, 1u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    };
    EXPECT_EQ(words_of(t), golden);
}

TEST(TpcDesc, GoldenBf16Weight) {
    // dtype-ladder entry: 2-byte elements flip only element_size_type (2 -> 1);
    // the 2-D mask/last-dim stay (this is a {K,N} weight, not a vector)
    const uint32_t        dims[5] = {256, 16, 0, 0, 0};
    const tpc::tensor_desc t = tpc::make_tensor(0x0001001800000500ull, dims, 2);

    EXPECT_EQ(t.config, 0x00010301u);
    EXPECT_EQ(t.dim[1][1], 256u);  // strides stay in elements, not bytes
}

TEST(TpcDesc, DefaultKernelConfig) {
    // the captured test-core value 0x01060882 carries 32 SRFs; ours keeps
    // aso_evict_l0 + 32-bit IRF + tokens 8/6 with num_valid_srfs = 0
    EXPECT_EQ(tpc::default_kernel_config(0), 0x01060802u);
    // num_valid_srfs is 6 bits at offset 2
    const uint32_t cfg = tpc::default_kernel_config(4);
    EXPECT_EQ((cfg >> 2) & 0x3F, 4u);
}

TEST(TpcDesc, DumpIsParseable) {
    // GGML_GAUDI_DUMP_DESC / gemv_probe evidence format: one line per record,
    // key=value so field diffs against §24.1 conventions are mechanical
    tpc::desc d = {};
    const uint32_t w_dims[5] = {256, 16, 0, 0, 0};
    d.tensors[0] = tpc::make_tensor_1d(0x0001001800000100ull, 256, 4);
    d.tensors[1] = tpc::make_tensor(0x0001001800000500ull, w_dims, 4);
    d.tensors[2] = tpc::make_tensor_1d(0x0001001800000900ull, 16, 4);
    d.so.message = 0x80000001u;
    d.so.addr    = 0xFC1006D8u;
    d.k.kernel_base_lo = 0;
    d.k.kernel_base_hi = 0x00010018u;
    d.k.tid[0][1]      = 16;
    d.k.kernel_config  = tpc::default_kernel_config(0);

    const std::string dump = tpc::desc_dump(d, 3, "ggml_gemv_f32");

    EXPECT_NE(dump.find("kernel=ggml_gemv_f32 nt=3"), std::string::npos);
    EXPECT_NE(dump.find("tid0=(0,16)"), std::string::npos);
    EXPECT_NE(dump.find("kcfg=0x01060802"), std::string::npos);
    EXPECT_NE(dump.find("so=(0x80000001,0xfc1006d8)"), std::string::npos);
    EXPECT_NE(dump.find("t1  base=0x0001001800000500 cfg=0x00010302 d0=(256,1) d1=(16,256)"),
              std::string::npos);
    EXPECT_NE(dump.find("(unused)"), std::string::npos);
}
