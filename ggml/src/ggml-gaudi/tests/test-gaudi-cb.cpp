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

// test-gaudi-cb.cpp — golden-byte tests for the gaudi-cb packet builder
// (design-notes §9.2 step 4). Each case builds a fixed packet recipe and
// diffs the emitted bytes against tests/cb_golden/<case>.hex plus the packet
// boundary/patch table against <case>.meta.
//
// Regenerating (only after an intentional emitter change — commit the new
// vectors with a message naming the cause):
//   GAUDI_CB_GOLDEN_OUT=<writable dir> ./test-gaudi-cb
//   cp <dir>/* <repo>/ggml/src/ggml-gaudi/tests/cb_golden/
// The builder container maps GAUDI_CB_GOLDEN_OUT into build_gaudi/logs/cb_golden_regen
// so regeneration never writes the (read-only-mounted) source tree.

#include "gaudi-cb.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ggml::gaudi::cb;
using ggml::gaudi::gaudi_tensor_view;

namespace {

// ---- fixed test geometry (identical to gaudi-ops.cpp's ADD descriptor) ----

constexpr uint32_t TCL_BASE_REG = 0xF00;  // placeholder TPC CFG base — real offset is H3
constexpr uint32_t N_ELEM       = 4096;

std::vector<gaudi_tensor_view> add_tensors() {
    std::vector<gaudi_tensor_view> t(3);
    for (auto & v : t) {
        v.device_addr  = 0;  // patched via symbols
        v.dims[0]      = N_ELEM;
        v.element_size = 4;
    }
    return t;
}

// ---- the five recipes (fixed argument values; symbols allocated in order) ----

std::vector<builder> build_cases() {
    std::vector<builder> cases;

    {  // 0: single_op_add_launch — the §6.4 single-op CB skeleton
        builder b;
        auto    t = add_tensors();
        b.fence(0, 1, 1);
        b.tcl_descriptor(TCL_BASE_REG, t[0], b.sym());
        b.tcl_descriptor(TCL_BASE_REG, t[1], b.sym());
        b.tcl_descriptor(TCL_BASE_REG, t[2], b.sym());
        b.cp_dma(b.sym(), 0x1000);
        b.msg_short_sob(0x10, 1, sob_op::inc);
        b.align_to(16);
        cases.push_back(std::move(b));
    }
    {  // 1: lin_dma_h2d — one PDMA copy
        builder b;
        b.lin_dma(b.sym(), b.sym(), N_ELEM * 4);
        cases.push_back(std::move(b));
    }
    {  // 2: sob_monitor_chain — arm monitor + SOB inc + SOB set
        builder b;
        b.msg_short_monitor_arm(0x20, 0x3, 0xFF, 1);
        b.msg_short_sob(0x10, 1, sob_op::inc);
        b.msg_short_sob(0x10, 0, sob_op::set);
        b.fence(0, 1, 1);
        cases.push_back(std::move(b));
    }
    {  // 3: wreg_bulk_descriptor — a WRegBulk block with known contents
        builder b;
        const uint32_t words[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        b.wreg_bulk(TCL_BASE_REG + 0x40, words, 8);
        b.wreg32(TCL_BASE_REG + 0x60, 0xDEADBEEF);
        cases.push_back(std::move(b));
    }
    {  // 4: patch_replay — case 0 rebuilt, then patched with fixed test VAs
        builder b;
        auto    t = add_tensors();
        b.fence(0, 1, 1);
        b.tcl_descriptor(TCL_BASE_REG, t[0], b.sym());
        b.tcl_descriptor(TCL_BASE_REG, t[1], b.sym());
        b.tcl_descriptor(TCL_BASE_REG, t[2], b.sym());
        b.cp_dma(b.sym(), 0x1000);
        b.msg_short_sob(0x10, 1, sob_op::inc);
        b.align_to(16);
        b.apply_patch(0, 0x0000A00000000000ull);
        b.apply_patch(1, 0x0000A00001000000ull);
        b.apply_patch(2, 0x0000A00002000000ull);
        b.apply_patch(3, 0x0000A00010000000ull);
        cases.push_back(std::move(b));
    }
    {  // 5: load_and_exe_scalar — rung-2 primitive (device-resident mini-CB
        // loaded and executed; dst=1 slots it into the CB pointer)
        builder b;
        b.load_and_exe(b.sym(), /*load*/ true, /*exe*/ true, /*dst*/ true);
        b.fence(0, 1, 1);
        cases.push_back(std::move(b));
    }
    {  // 6: msg_long_monitor — full-address message writes (G1
        // addMonitorForNode shape: monitor config words, then a fence)
        builder b;
        b.msg_long(b.sym(), 0x0000BEEF);
        b.msg_long(b.sym(), 1);
        b.fence(0, 1, 1);
        cases.push_back(std::move(b));
    }
    return cases;
}

const std::vector<std::string> CASE_NAMES = {
    "single_op_add_launch",
    "lin_dma_h2d",
    "sob_monitor_chain",
    "wreg_bulk_descriptor",
    "patch_replay",
    "load_and_exe_scalar",
    "msg_long_monitor",
};

// ---- vector serialization ----

std::string to_hex(const std::vector<uint8_t> & bytes) {
    std::ostringstream os;
    char               line[16 * 3 + 16];
    for (size_t i = 0; i < bytes.size(); i += 16) {
        std::snprintf(line, sizeof(line), "%08zx  ", i);
        std::string s = line;
        for (size_t j = 0; j < 16; j++) {
            if (i + j < bytes.size()) {
                std::snprintf(line, sizeof(line), "%02x ", bytes[i + j]);
            } else {
                std::snprintf(line, sizeof(line), "   ");
            }
            s += line;
        }
        s += " |";
        for (size_t j = 0; j < 16 && i + j < bytes.size(); j++) {
            s += (bytes[i + j] >= 0x20 && bytes[i + j] < 0x7f) ? std::string(1, (char) bytes[i + j]) : ".";
        }
        s += "|";
        os << s << "\n";
    }
    return os.str();
}

// A Windows checkout can hand the vectors back with CRLF even though the
// emitter only ever writes LF (see .gitattributes: cb_golden is -text). The
// comparison is byte-for-byte, so normalize before comparing rather than
// making the gate depend on every developer's autocrlf setting.
std::string strip_cr(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), ''), s.end());
    return s;
}

std::string to_meta(const builder & b) {
    std::ostringstream os;
    os << "# packets: " << (b.bytes().size() / 8) << ", patches: " << b.patches().size() << "\n";
    for (const auto & p : b.patches()) {
        os << "patch " << p.id << " offset " << p.offset << " width " << (int) p.width << "\n";
    }
    return os.str();
}

}  // namespace

class GoldenCbTest : public ::testing::TestWithParam<size_t> {};

TEST_P(GoldenCbTest, BytesMatchGoldenVector) {
    const size_t idx     = GetParam();
    const auto   cases   = build_cases();
    const auto & b       = cases[idx];
    const auto   in_dir  = std::string(GAUDI_CB_GOLDEN_DIR) + "/";
    const auto   out_dir = getenv("GAUDI_CB_GOLDEN_OUT");

    if (out_dir != nullptr && *out_dir != '\0') {
        // regeneration mode: write vectors to a writable dir (never the repo)
        std::ofstream hex(out_dir + ("/" + CASE_NAMES[idx] + ".hex"));
        std::ofstream meta(out_dir + ("/" + CASE_NAMES[idx] + ".meta"));
        hex << to_hex(b.bytes());
        meta << to_meta(b);
        SUCCEED();
        return;
    }

    std::ifstream hex(in_dir + CASE_NAMES[idx] + ".hex");
    ASSERT_TRUE(hex.good()) << "missing golden vector " << CASE_NAMES[idx] << ".hex";
    std::stringstream hex_ss;
    hex_ss << hex.rdbuf();

    std::ifstream meta(in_dir + CASE_NAMES[idx] + ".meta");
    ASSERT_TRUE(meta.good()) << "missing golden vector " << CASE_NAMES[idx] << ".meta";
    std::stringstream meta_ss;
    meta_ss << meta.rdbuf();

    EXPECT_EQ(strip_cr(hex_ss.str()), to_hex(b.bytes()))
        << CASE_NAMES[idx] << ": golden bytes diverged — if intentional, regenerate and commit";
    EXPECT_EQ(strip_cr(meta_ss.str()), to_meta(b)) << CASE_NAMES[idx] << ": patch table diverged";
}

INSTANTIATE_TEST_SUITE_P(CbGoldenCases, GoldenCbTest, ::testing::Range<size_t>(0, 7));

// structural sanity independent of the vectors: uapi packet sizes and the
// sentinel/patch machinery
TEST(CbStructural, PacketSizesAndPatching) {
    builder b;
    auto    t = add_tensors();

    EXPECT_EQ(b.bytes().size(), 0u);
    b.fence(0, 1, 1);
    EXPECT_EQ(b.bytes().size(), 8u);
    b.cp_dma(0x1234, 0x100);
    EXPECT_EQ(b.bytes().size(), 24u);  // 8 + 16
    b.align_to(16);
    EXPECT_EQ(b.bytes().size(), 32u);

    // symbol sentinel + patch record + rewrite
    builder c;
    auto    s = c.sym();
    c.lin_dma(s, s, 64);
    EXPECT_EQ(c.bytes().size(), 24u);
    ASSERT_EQ(c.patches().size(), 2u);
    EXPECT_EQ(c.patches()[0].width, 8u);
    EXPECT_EQ(c.patches()[1].width, 8u);
    // sentinels present in the stream
    const auto & buf = c.bytes();
    uint64_t     v   = 0;
    memcpy(&v, buf.data() + 8, 8);
    EXPECT_EQ(v, SYMBOL_SENTINEL64 | s.id);
    // apply_patch rewrites little-endian
    c.apply_patch(s.id, 0x1122334455667788ull);
    memcpy(&v, buf.data() + 8, 8);
    EXPECT_EQ(v, 0x1122334455667788ull);

    // launch template: full §6.4 sequence with per-tensor stride + patch ids
    ggml::gaudi::gaudi_launch_desc desc = {};
    desc.kernel_name                      = "ggml_add_f32";
    desc.index_space[0]                   = N_ELEM;
    desc.n_inputs                         = 2;
    desc.n_outputs                        = 1;
    for (int i = 0; i < 3; i++) {
        desc.tensors[i].dims[0]      = N_ELEM;
        desc.tensors[i].element_size = 4;
    }
    const launch_cb tmpl = build_launch_cb(desc, TCL_BASE_REG, 0x380);
    ASSERT_EQ(tmpl.n_tensors, 3u);
    EXPECT_EQ(tmpl.kernel_addr, 3u);           // syms 0..2 = tensors, 3 = kernel
    EXPECT_EQ(tmpl.bytes.size() % 64u, 0u);    // aligned
    EXPECT_EQ(tmpl.patches.size(), 4u);        // 3 tensor addrs (4B) + kernel addr (8B)
    // byte level: exactly the case-0 recipe with 0x50 tensor strides
    builder expect;
    expect.fence(0, 1, 1);
    expect.tcl_descriptor(TCL_BASE_REG + 0 * TCL_TENSOR_STRIDE, desc.tensors[0], symbol{0});
    expect.tcl_descriptor(TCL_BASE_REG + 1 * TCL_TENSOR_STRIDE, desc.tensors[1], symbol{1});
    expect.tcl_descriptor(TCL_BASE_REG + 2 * TCL_TENSOR_STRIDE, desc.tensors[2], symbol{2});
    expect.cp_dma(symbol{3}, 0x380);
    expect.msg_short_sob(0x10, 1, sob_op::inc);
    expect.align_to(64);
    EXPECT_EQ(tmpl.bytes, expect.bytes());
}
