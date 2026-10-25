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

// test-gaudi-ecb-list.cpp — golden bytes for the H3c ECB lists and the
// scheduler dispatch program. The vectors are hand-derived from the field
// layouts in vendor/scal/gaudi2_stream_pkts.h (evidence: plan §H3c.1 and
// docs/h3-oracle-notes.md §13), mirroring what synapse's
// createSingleValidEcbList()/DispatchComputeEcbListPkt produce.

#include "gaudi-ecb-list.h"

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

using namespace ggml::gaudi;

namespace {

std::vector<uint8_t> bytes_of(const uint8_t * p, uint32_t n) {
    return std::vector<uint8_t>(p, p + n);
}

}  // namespace

TEST(GaudiEcbList, DynamicListGolden) {
    uint8_t buf[ecb::DYNAMIC_LIST_SIZE];
    ASSERT_EQ(ecb::build_dynamic_ecb_list(buf, sizeof(buf)), ecb::DYNAMIC_LIST_SIZE);

    const uint8_t golden[] = {
        // LIST_SIZE: cmd 0, yield, topology_start, list_size = 0x80
        0x30, 0x80, 0x00, 0x00,
        // NOP: cmd 1, padding 30 dwords (fills the 0x80 chunk)
        0x01, 0x3C, 0x00, 0x00,
    };
    const std::vector<uint8_t> bytes = bytes_of(buf, sizeof(buf));
    ASSERT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
    // everything after the padding NOP header is zero fill
    for (size_t i = sizeof(golden); i < bytes.size(); i++) {
        ASSERT_EQ(bytes[i], 0) << "byte " << i;
    }
}

TEST(GaudiEcbList, StaticListGoldenSingleCb) {
    // one broadcast descriptor at recipe base 0, CB payload 0x100 bytes
    const ecb::static_desc d = { 0x100, /*addr_index=*/0, /*addr_offset=*/0, CPU_ID_ALL };

    uint8_t buf[ECB_CHUNK_SIZE];
    ASSERT_EQ(ecb::build_static_ecb_list(buf, sizeof(buf), &d, 1), ECB_CHUNK_SIZE);

    const uint8_t golden[] = {
        // LIST_SIZE: cmd 0, yield, topology_start, list_size = 0x80
        0x30, 0x80, 0x00, 0x00,
        // STATIC_DESC_V2: cmd 4, cpu 0xFE, size 0x100, addr_index 0
        0x04, 0xFE, 0x00, 0x01,
        // addr_offset
        0x00, 0x00, 0x00, 0x00,
        // NOP: cmd 1, padding 28 dwords ((0x80 - 4 - 8 - 4) / 4)
        0x01, 0x38, 0x00, 0x00,
    };
    const std::vector<uint8_t> bytes = bytes_of(buf, sizeof(buf));
    ASSERT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
    for (size_t i = sizeof(golden); i < bytes.size(); i++) {
        ASSERT_EQ(bytes[i], 0) << "byte " << i;
    }
}

TEST(GaudiEcbList, StaticListGoldenTwoCbs) {
    const ecb::static_desc d[2] = {
        { 0x100, /*addr_index=*/0, /*addr_offset=*/0x0000, CPU_ID_TPC_QMAN_ARC0 },
        { 0x040, /*addr_index=*/0, /*addr_offset=*/0x0100, CPU_ID_TPC_QMAN_ARC0 },
    };

    uint8_t buf[ECB_CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_ecb_list(buf, sizeof(buf), d, 2), ECB_CHUNK_SIZE);

    // descriptors are back to back after the 4-byte LIST_SIZE
    EXPECT_EQ(0x00008030u, buf[0] | (buf[1] << 8) | (buf[2] << 16) | (uint32_t(buf[3]) << 24));
    // desc 0: cmd 4, cpu 6, size 0x100
    EXPECT_EQ(0x01000604u, buf[4] | (buf[5] << 8) | (buf[6] << 16) | (uint32_t(buf[7]) << 24));
    EXPECT_EQ(0x00000000u, buf[8] | (buf[9] << 8) | (buf[10] << 16) | (uint32_t(buf[11]) << 24));
    // desc 1: cmd 4, cpu 6, size 0x40, offset 0x100
    EXPECT_EQ(0x00400604u, buf[12] | (buf[13] << 8) | (buf[14] << 16) | (uint32_t(buf[15]) << 24));
    EXPECT_EQ(0x00000100u, buf[16] | (buf[17] << 8) | (buf[18] << 16) | (uint32_t(buf[19]) << 24));
    // trailing NOP with 26 padding dwords ((0x80 - 20 - 4) / 4)
    EXPECT_EQ(0x3401u, buf[20] | (buf[21] << 8));
}

TEST(GaudiEcbList, StaticListFullChunk) {
    // all 15 descriptors fit: 4 + 15*8 = 124, so the trailing NOP has padding 0
    ecb::static_desc d[ecb::MAX_STATIC_DESCS];
    for (uint32_t i = 0; i < ecb::MAX_STATIC_DESCS; i++) {
        d[i] = { 0x10, 0, i * 0x10, CPU_ID_ALL };
    }

    uint8_t buf[ECB_CHUNK_SIZE];
    ASSERT_EQ(ecb::build_static_ecb_list(buf, sizeof(buf), d, ecb::MAX_STATIC_DESCS), ECB_CHUNK_SIZE);
    EXPECT_EQ(0x01u, buf[124]);  // NOP, padding 0, no switch_cq (single chunk)
    EXPECT_EQ(0x00u, buf[125]);
    EXPECT_EQ(0x00u, buf[126]);
    EXPECT_EQ(0x00u, buf[127]);

    // one more descriptor does not fit a single chunk
    EXPECT_EQ(0u, ecb::static_list_size(ecb::MAX_STATIC_DESCS + 1));
    uint8_t small[ECB_CHUNK_SIZE];
    EXPECT_EQ(0u, ecb::build_static_ecb_list(small, sizeof(small), d, ecb::MAX_STATIC_DESCS + 1));
}

TEST(GaudiEcbList, StaticListRejectsSmallBuffer) {
    const ecb::static_desc d = { 0x100, 0, 0, CPU_ID_ALL };
    uint8_t buf[ECB_CHUNK_SIZE];
    EXPECT_EQ(0u, ecb::build_static_ecb_list(buf, ECB_CHUNK_SIZE - 1, &d, 1));
    EXPECT_EQ(0u, ecb::build_dynamic_ecb_list(buf, ecb::DYNAMIC_LIST_SIZE - 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list(nullptr, ECB_CHUNK_SIZE, &d, 1));
}

TEST(GaudiEcbList, ComputeLaunchGolden) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI;  // 0xFFF0F80090000000
    l.recipe_base_index      = 0;
    l.engine_group           = SCHED_GROUP_TPC_COMPUTE;
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;
    l.static_list_core_addr  = CORE_REGION_PCI + 0x10100;
    l.static_list_bytes      = ECB_CHUNK_SIZE;
    l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;

    uint8_t buf[ecb::LAUNCH_PROGRAM_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(buf, sizeof(buf), l), ecb::LAUNCH_PROGRAM_SIZE);

    const uint8_t golden[] = {
        // UPDATE_RECIPE_BASE_V2: opcode 9, 1 addr, 1 engine group, index 0
        0x29, 0x01, 0x00, 0x00,
        // engine_group_type[0] = TPC = 1
        0x01, 0x00, 0x00, 0x00,
        // recipe base device VA, little endian
        0x00, 0x00, 0x00, 0x90, 0x00, 0xF8, 0xF0, 0xFF,
        // DISPATCH_COMPUTE_ECB_LIST_V3: opcode 7, group 1, single static +
        // single dynamic chunk
        0x07, 0xC4, 0x00, 0x00,
        // static_ecb_list_offset = 0x100 >> 8 = 1, eng offset 0
        0x01, 0x00, 0x00, 0x00,
        // dynamic_ecb_list_addr = 0x90010000 >> 8
        0x00, 0x01, 0x90, 0x00,
    };
    const std::vector<uint8_t> bytes = bytes_of(buf, sizeof(buf));
    ASSERT_EQ(static_cast<uint32_t>(bytes.size()), ecb::LAUNCH_PROGRAM_SIZE);
    ASSERT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
}

TEST(GaudiEcbList, ComputeLaunchFieldDecode) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW + CORE_REGION_PCI + 0x20000;
    l.recipe_base_index      = RECIPE_IDX_DYNAMIC;
    l.engine_group           = SCHED_GROUP_MME_COMPUTE;
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x400;
    l.static_list_core_addr  = CORE_REGION_PCI + 0x800;
    l.static_list_bytes      = 0x200;  // two chunks
    l.dynamic_list_bytes     = 0x100;

    uint8_t buf[ecb::LAUNCH_PROGRAM_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(buf, sizeof(buf), l), ecb::LAUNCH_PROGRAM_SIZE);

    uint32_t w[7];
    memcpy(w, buf, sizeof(w));
    // opcode 9, 1 addr, 1 group, index 2 -> bits 16..19
    EXPECT_EQ(0x020129u, w[0]);
    EXPECT_EQ(0x00000000u, w[1]);
    EXPECT_EQ(0x90020000u, w[2]);
    EXPECT_EQ(0xFFF07800u, w[3]);
    // dispatch: group 0, single static = false (0x200 > 0x100), single dynamic
    EXPECT_EQ(0x8007u, w[4]);
    EXPECT_EQ(0x0004u, w[5]);       // (0x800 - 0x400) >> 8
    EXPECT_EQ(0x00900004u, w[6]);   // dynamic addr >> 8, 24-bit field
}

TEST(GaudiEcbList, ComputeLaunchRejectsBadGeometry) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI;
    l.recipe_base_index      = 0;
    l.engine_group           = SCHED_GROUP_TPC_COMPUTE;
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;
    l.static_list_core_addr  = CORE_REGION_PCI + 0x10100;
    l.static_list_bytes      = ECB_CHUNK_SIZE;
    l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;

    uint8_t buf[ecb::LAUNCH_PROGRAM_SIZE];
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, ecb::LAUNCH_PROGRAM_SIZE - 1, l));
    EXPECT_EQ(0u, ecb::build_compute_launch(nullptr, sizeof(buf), l));

    // static list in front of the dynamic list
    ecb::compute_launch backwards = l;
    backwards.static_list_core_addr = CORE_REGION_PCI + 0xFF00;
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, sizeof(buf), backwards));

    // list pair not on a 256-byte boundary
    ecb::compute_launch misaligned = l;
    misaligned.dynamic_list_core_addr = CORE_REGION_PCI + 0x10080;
    misaligned.static_list_core_addr  = CORE_REGION_PCI + 0x10180;
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, sizeof(buf), misaligned));

    // recipe base index out of range
    ecb::compute_launch bad_index = l;
    bad_index.recipe_base_index = 8;
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, sizeof(buf), bad_index));
}

TEST(GaudiEcbList, LaunchProgramFitsOneRingWindow) {
    // the 28-byte pair must fit well inside a single 256-byte FW window so
    // submit_cb() never has to split it
    EXPECT_LE(ecb::LAUNCH_PROGRAM_SIZE, SCHED_ARC_CCB_STREAM_BUFF_SIZE);
}
