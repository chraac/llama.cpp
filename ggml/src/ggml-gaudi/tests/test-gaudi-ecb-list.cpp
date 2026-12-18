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
// h3-oracle-notes.md §13), mirroring what synapse's
// createSingleValidEcbList()/DispatchComputeEcbListPkt produce.

#include "gaudi-ecb-list.h"
#include "gaudi-launch.h"  // h292: the raw-dispatch contract defaults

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

    // h1389: canonical output md5 pin (hand-derived from the golden bytes)
    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("ffe7ddfa1b928a70f6d581dcfdb13b85", md);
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

    // h1389: canonical output md5 pin (hand-derived from the golden bytes)
    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("a7df6325859d5b88a3fcfc4efd457ba4", md);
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
        0x00, 0x00, 0x01, 0x90,
    };
    const std::vector<uint8_t> bytes = bytes_of(buf, sizeof(buf));
    ASSERT_EQ(static_cast<uint32_t>(bytes.size()), ecb::LAUNCH_PROGRAM_SIZE);
    ASSERT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
}

// h586 — the MME two-chunk carrier's dispatch program: two 256-B static
// chunks (0x200), the 256-B dynamic shell, single_static_chunk forced to 1
// (the size derivation would say 0) and static_ecb_list_eng_offset = 1 chunk.
TEST(GaudiEcbList, ComputeLaunchTwoChunkMme) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI;
    l.recipe_base_index      = 0;
    l.engine_group           = SCHED_GROUP_MME_COMPUTE;  // group 0
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;
    l.static_list_core_addr  = CORE_REGION_PCI + 0x10100;
    l.static_list_bytes      = 2 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;  // 0x200
    l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE_2CHUNK;          // 0x100
    l.static_ecb_list_eng_offset_chunks = 1;
    l.single_static_chunk               = 1;

    uint8_t buf[ecb::LAUNCH_PROGRAM_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(buf, sizeof(buf), l), ecb::LAUNCH_PROGRAM_SIZE);

    uint32_t w[7];
    memcpy(w, buf, sizeof(w));
    // dispatch word0: opcode 7, group 0, single_static (bit14) + single_dynamic (bit15)
    EXPECT_EQ(0xC007u, w[4]);
    // static_ecb_list_offset = 0x100 >> 8 = 1 | static_ecb_list_eng_offset = 0x100 >> 8 = 1
    EXPECT_EQ(0x00010001u, w[5]);
}

// h586 — the two-descriptor pair the MME carrier publishes: chunk 0 desc tagged
// cpu_index 0 at 0x820, chunk 1 desc tagged cpu_index 1 at 0xC20.
TEST(GaudiEcbList, StaticPairTwoChunkMme) {
    uint8_t buf[2 * ecb::ECB_LIST_2CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_pair_2chunk(buf, sizeof(buf), 768, 0, 0x820), 2 * ecb::ECB_LIST_2CHUNK_SIZE);

    auto word = [](const uint8_t * p, uint32_t i) {
        return (uint32_t) p[4 * i] | ((uint32_t) p[4 * i + 1] << 8) | ((uint32_t) p[4 * i + 2] << 16) |
               ((uint32_t) p[4 * i + 3] << 24);
    };
    // chunk 0: LIST_SIZE(256, topology_start, yield=0) @0, desc @4
    EXPECT_EQ(0x00010020u, word(buf, 0));         // LIST_SIZE: 256 bytes, topology_start
    EXPECT_EQ(0x03000004u, word(buf + 0, 1));     // desc word0: cmd 4, cpu 0, size 768
    EXPECT_EQ(0x00000820u, word(buf + 0, 2));     // addr_offset 0x820
    // chunk 1: the same chunk with cpu_index 1 and the target moved by 0x400
    EXPECT_EQ(0x00010020u, word(buf + 256, 0));
    EXPECT_EQ(0x03000104u, word(buf + 256, 1));   // desc word0: cmd 4, cpu 1, size 768
    EXPECT_EQ(0x00000C20u, word(buf + 256, 2));   // addr_offset 0xC20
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
    // h627: reserved2:8 precedes the 24-bit field, so the wire dword is
    // ((addr >> 8) & 0xFFFFFF) << 8
    EXPECT_EQ(0x90000400u, w[6]);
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
    // the 28-byte pair (and the 48-byte barrier form) must fit well inside a
    // single 256-byte FW window so submit_cb() never has to split it
    EXPECT_LE(ecb::LAUNCH_PROGRAM_SIZE, SCHED_ARC_CCB_STREAM_BUFF_SIZE);
    EXPECT_LE(ecb::LAUNCH_PROGRAM_BARRIER_SIZE, SCHED_ARC_CCB_STREAM_BUFF_SIZE);
}

// ---------------------------------------------------------------------------
// h292 — the two scheduler barrier packets, byte-pinned per the vendored
// sched_arc_cmd_* layouts (gaudi2_arc_sched_packets.h) and the reference
// encoders (scal sched_pkts.cpp AllocBarrierV2bPkt / DispatchBarrierPkt).
// ---------------------------------------------------------------------------

TEST(GaudiEcbList, AllocBarrierV2MmeGolden) {
    ecb::alloc_barrier a;
    a.comp_group_index         = 0;
    a.target_value             = 5;   // 2 MME engines x 2 signals + force_order
    a.rel_so_set               = 1;
    a.allocate_so_set          = 1;
    a.num_engine_group_type    = 1;
    a.engine_group_type[0]     = SCHED_GROUP_MME_COMPUTE;

    uint8_t buf[12] = {};
    ASSERT_EQ(ecb::build_alloc_barrier_v2(buf, sizeof(buf), a), 12u);
    // opcode 6 | comp_group 0 | target 5 << 9 | rel<<23 | alloc<<24 | n<<28,
    // then the Gaudi3 degrade/discard dword (production capture: 1)
    const uint8_t golden[] = { 0x06, 0x0A, 0x80, 0x11, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(buf, golden, sizeof(golden)));
    // an 8-byte buffer is no longer enough: the packet is 12 B
    EXPECT_EQ(0u, ecb::build_alloc_barrier_v2(buf, 8, a));
}

TEST(GaudiEcbList, AllocBarrierV2TpcGolden) {
    ecb::alloc_barrier a;
    a.comp_group_index      = 0;
    a.target_value          = 25;  // 24 TPC engines + force_order
    a.rel_so_set            = 1;
    a.allocate_so_set       = 1;
    a.num_engine_group_type = 1;
    a.engine_group_type[0]  = SCHED_GROUP_TPC_COMPUTE;

    uint8_t buf[12] = {};
    ASSERT_EQ(ecb::build_alloc_barrier_v2(buf, sizeof(buf), a), 12u);
    const uint8_t golden[] = { 0x06, 0x32, 0x80, 0x11, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(buf, golden, sizeof(golden)));
}

TEST(GaudiEcbList, DispatchBarrierGolden) {
    ecb::dispatch_barrier d;
    d.num_engine_group_type = 1;
    d.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;  // 0

    uint8_t buf[8] = {};
    ASSERT_EQ(ecb::build_dispatch_barrier(buf, sizeof(buf), d), 8u);
    // opcode 3 | watchdog 0 | num 1 << 24
    const uint8_t mme[] = { 0x03, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(buf, mme, sizeof(mme)));

    d.engine_group_type[0] = SCHED_GROUP_TPC_COMPUTE;  // 1
    ASSERT_EQ(ecb::build_dispatch_barrier(buf, sizeof(buf), d), 8u);
    const uint8_t tpc[] = { 0x03, 0x00, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(buf, tpc, sizeof(tpc)));

    // tiny buffer is refused, not truncated
    EXPECT_EQ(0u, ecb::build_dispatch_barrier(buf, 7, d));
    EXPECT_EQ(0u, ecb::build_alloc_barrier_v2(nullptr, 12, ecb::alloc_barrier{}));
}

// The launch program with the barrier packets spliced in, MME group / target 5.
TEST(GaudiEcbList, ComputeLaunchWithMmeBarriersGolden) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI;  // 0xFFF0F80090000000
    l.recipe_base_index      = RECIPE_IDX_PATCHING;
    l.engine_group           = SCHED_GROUP_MME_COMPUTE;
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;
    l.static_list_core_addr  = CORE_REGION_PCI + 0x10100;
    l.static_list_bytes      = ECB_CHUNK_SIZE;
    l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;
    l.barriers.present                     = 1;
    l.barriers.alloc.comp_group_index      = 0;
    l.barriers.alloc.target_value          = 5;
    l.barriers.alloc.rel_so_set            = 1;
    l.barriers.alloc.allocate_so_set       = 1;
    l.barriers.alloc.num_engine_group_type = 1;
    l.barriers.alloc.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;
    l.barriers.dispatch.num_engine_group_type = 1;
    l.barriers.dispatch.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;

    uint8_t buf[ecb::LAUNCH_PROGRAM_BARRIER_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(buf, sizeof(buf), l), ecb::LAUNCH_PROGRAM_BARRIER_SIZE);
    ASSERT_EQ(ecb::LAUNCH_PROGRAM_BARRIER_SIZE, 48u);

    const uint8_t golden[] = {
        // UPDATE_RECIPE_BASE_V2: opcode 9, 1 addr, 1 group, index 0
        0x29, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,  // engine_group_type[0] = MME
        0x00, 0x00, 0x00, 0x90, 0x00, 0xF8, 0xF0, 0xFF,  // recipe base LE
        // ALLOC_BARRIER_V2: group 0, target 5, rel+alloc, degrade=1/discard=0
        0x06, 0x0A, 0x80, 0x11, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        // DISPATCH_COMPUTE_ECB_LIST_V3: group 0, single static + dynamic
        0x07, 0xC0, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x90,
        // DISPATCH_BARRIER: group 0
        0x03, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
    };
    ASSERT_EQ(0, memcmp(buf, golden, sizeof(golden)));

    // every output byte is pinned: flip one at a time and the compare fails
    for (size_t i = 0; i < sizeof(golden); i++) {
        uint8_t perturbed[sizeof(golden)];
        memcpy(perturbed, golden, sizeof(golden));
        perturbed[i] ^= 0x01;
        EXPECT_NE(0, memcmp(buf, perturbed, sizeof(golden))) << "byte " << i;
    }
}

// The same program for the TPC group with its measured target (25); the only
// fields that move are the two group bytes and the barrier target.
TEST(GaudiEcbList, ComputeLaunchWithTpcBarriersGolden) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI;
    l.recipe_base_index      = RECIPE_IDX_PATCHING;
    l.engine_group           = SCHED_GROUP_TPC_COMPUTE;
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;
    l.static_list_core_addr  = CORE_REGION_PCI + 0x10100;
    l.static_list_bytes      = ECB_CHUNK_SIZE;
    l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;
    l.barriers.present                     = 1;
    l.barriers.alloc.target_value          = 25;
    l.barriers.alloc.rel_so_set            = 1;
    l.barriers.alloc.allocate_so_set       = 1;
    l.barriers.alloc.num_engine_group_type = 1;
    l.barriers.alloc.engine_group_type[0]  = SCHED_GROUP_TPC_COMPUTE;
    l.barriers.dispatch.num_engine_group_type = 1;
    l.barriers.dispatch.engine_group_type[0]  = SCHED_GROUP_TPC_COMPUTE;

    uint8_t buf[ecb::LAUNCH_PROGRAM_BARRIER_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(buf, sizeof(buf), l), ecb::LAUNCH_PROGRAM_BARRIER_SIZE);
    uint32_t w[12];
    memcpy(w, buf, sizeof(w));
    EXPECT_EQ(0x00000129u, w[0]);   // update: index 0
    EXPECT_EQ(0x00000001u, w[1]);   // group TPC
    EXPECT_EQ(0x11803206u, w[4]);   // alloc: target 25, group TPC
    EXPECT_EQ(0x00000001u, w[5]);
    EXPECT_EQ(0x00000001u, w[6]);   // alloc dword2: degrade=1, discard=0
    EXPECT_EQ(0x0000C407u, w[7]);   // dispatch: group TPC, single+single
    EXPECT_EQ(0x01000003u, w[10]);  // dispatch barrier
    EXPECT_EQ(0x00000001u, w[11]);
}

// h627 — the E1 launch-program form (GGML_GAUDI_MME_SHAPE=e1), the two-chunk,
// two-engine MME carrier. The packet sequence and every field are copied from
// the proven probe paths: docker-gaudi/h402_c_fp16_probe.c append_launch
// (dword0 0xC007, dword1 0x00010001 with eng_offset = 1, the high-24 dynamic
// address, FENCE_INC 4) plus the two E1-recipe additions in
// docker-gaudi/h495_sob_probe.c append_launch_formA/arm B (a SECOND recipe
// base index 2 and the trailing release-only 0x10800A06). The tail of the
// vector (alloc through fence) is byte-identical to that probe's measured
// arm_B rep0 minus the 8-B ring-window pad.
TEST(GaudiEcbList, ComputeLaunchE1Golden) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI;  // 0xFFF0F80090000000
    l.recipe_base_index      = RECIPE_IDX_PATCHING;
    l.engine_group           = SCHED_GROUP_MME_COMPUTE;
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;                 // 0x90010000
    l.static_list_core_addr  = CORE_REGION_PCI + 0x10100;
    l.static_list_bytes      = 2 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;      // two 256-B chunks
    l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE_2CHUNK;
    l.static_ecb_list_eng_offset_chunks = 1;
    l.single_static_chunk               = 1;
    l.barriers.present                     = 1;
    l.barriers.alloc.comp_group_index      = 0;
    l.barriers.alloc.target_value          = 5;
    l.barriers.alloc.rel_so_set            = 0;  // E1 lifecycle: allocate, never free here
    l.barriers.alloc.allocate_so_set       = 1;
    l.barriers.alloc.num_engine_group_type = 1;
    l.barriers.alloc.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;
    l.barriers.dispatch.num_engine_group_type = 1;
    l.barriers.dispatch.engine_group_type[0]  = SCHED_GROUP_MME_COMPUTE;
    l.e1.present              = 1;
    l.e1.recipe_base2         = l.recipe_base;
    l.e1.recipe_base_index2   = RECIPE_IDX_DYNAMIC;  // 2 = ARC_FW_IDX_DYNAMIC_ADDR_BASE
    l.e1.release_cg_index     = 0;
    l.e1.release_target_value = 5;

    uint8_t buf[ecb::LAUNCH_PROGRAM_E1_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(buf, sizeof(buf), l), ecb::LAUNCH_PROGRAM_E1_SIZE);
    ASSERT_EQ(ecb::LAUNCH_PROGRAM_E1_SIZE, 80u);

    const uint8_t golden[] = {
        // UPDATE_RECIPE_BASE_V2: opcode 9, 2 addrs, 1 group, indices {0,2};
        // both bases = the recipe base (LE)                          +0..24
        0x49, 0x01, 0x20, 0x00,
        0x00, 0x00, 0x00, 0x00,  // engine_group_type[0] = MME
        0x00, 0x00, 0x00, 0x90, 0x00, 0xF8, 0xF0, 0xFF,
        0x00, 0x00, 0x00, 0x90, 0x00, 0xF8, 0xF0, 0xFF,
        // sched NOP 0x00000025 + zero pad                              +24..32
        0x25, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        // ALLOC_BARRIER_V2: opcode 6, cg 0, target 5, rel 0, alloc 1    +32..44
        0x06, 0x0A, 0x00, 0x11, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        // DISPATCH_COMPUTE_ECB_LIST_V3: group MME, ssc=1, sdc=1,
        // offset 1, eng_offset 1, dynamic 0x90010000 in bits 8..31      +44..56
        0x07, 0xC0, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x90,
        // DISPATCH_BARRIER: group MME                                   +56..64
        0x03, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
        // FENCE_INC_IMMEDIATE: opcode 4, fence 0                        +64..68
        0x04, 0x00, 0x00, 0x00,
        // release-only ALLOC_BARRIER_V2: 0x10800A06 (rel 1, alloc 0)    +68..80
        0x06, 0x0A, 0x80, 0x10, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    };
    ASSERT_EQ(sizeof(golden), sizeof(buf));
    ASSERT_EQ(0, memcmp(buf, golden, sizeof(golden)));

    // every output byte is pinned: flip one at a time and the compare fails
    for (size_t i = 0; i < sizeof(golden); i++) {
        uint8_t perturbed[sizeof(golden)];
        memcpy(perturbed, golden, sizeof(golden));
        perturbed[i] ^= 0x01;
        EXPECT_NE(0, memcmp(buf, perturbed, sizeof(golden))) << "byte " << i;
    }

    // the E1 form refuses a carrier it was not proven on (one chunk / no target)
    ecb::compute_launch bad = l;
    bad.static_list_bytes   = ECB_CHUNK_SIZE;
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, sizeof(buf), bad));
    bad                     = l;
    bad.barriers.present    = 0;
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, sizeof(buf), bad));
    // a 48-B buffer is too small for the 80-B form
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, ecb::LAUNCH_PROGRAM_BARRIER_SIZE, l));
}

// OFF arm: the all-zero barrier config is today's 28-byte program, byte for
// byte — the same vector ComputeLaunchGolden pins. This is the control that
// proves the seam did not touch the shipped TPC program.
TEST(GaudiEcbList, ComputeLaunchBarrierOffIsTodayBytes) {
    ecb::compute_launch l = {};
    l.recipe_base            = ARC_HOST_WINDOW_HPAGE + CORE_REGION_PCI;
    l.recipe_base_index      = 0;
    l.engine_group           = SCHED_GROUP_TPC_COMPUTE;
    l.dynamic_list_core_addr = CORE_REGION_PCI + 0x10000;
    l.static_list_core_addr  = CORE_REGION_PCI + 0x10100;
    l.static_list_bytes      = ECB_CHUNK_SIZE;
    l.dynamic_list_bytes     = ecb::DYNAMIC_LIST_SIZE;
    ASSERT_EQ(0u, l.barriers.present);

    uint8_t buf[ecb::LAUNCH_PROGRAM_BARRIER_SIZE] = {};
    ASSERT_EQ(ecb::build_compute_launch(buf, sizeof(buf), l), ecb::LAUNCH_PROGRAM_SIZE);
    const uint8_t golden[] = {
        0x29, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x90, 0x00, 0xF8, 0xF0, 0xFF,
        0x07, 0xC4, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x90,
    };
    ASSERT_EQ(0, memcmp(buf, golden, sizeof(golden)));

    // a barrier-present program needs the larger buffer and is refused without it
    l.barriers.present = 1;
    EXPECT_EQ(0u, ecb::build_compute_launch(buf, ecb::LAUNCH_PROGRAM_SIZE, l));
}

// Item 2's table: qid -> engine ARC cpu -> scal scheduler group. Every row is
// sourced from gaudi-arc-cmds.h's queue table; nothing here is guessed.
TEST(GaudiEcbList, QidToSchedGroupTable) {    struct row { uint32_t qid; uint32_t cpu; uint32_t group; const char * src; };
    static const row rows[] = {
        { 16,  CPU_ID_MME_QMAN_ARC0, SCHED_GROUP_MME_COMPUTE, "dcore0 MME qid block 16..19" },
        { 19,  CPU_ID_MME_QMAN_ARC0, SCHED_GROUP_MME_COMPUTE, "dcore0 MME stream 3" },
        { 92,  CPU_ID_MME_QMAN_ARC1, SCHED_GROUP_MME_COMPUTE, "dcore2 MME qid block 92..95" },
        { 20,  CPU_ID_TPC_QMAN_ARC0, SCHED_GROUP_TPC_COMPUTE, "dcore0 tpc0 launch queue" },
        { 44,  CPU_ID_TPC_QMAN_ARC24, SCHED_GROUP_TPC_COMPUTE, "the isolated 25th TPC" },
        { 60,  CPU_ID_TPC_QMAN_ARC0 + 6, SCHED_GROUP_TPC_COMPUTE, "dcore1 tpc0" },
        { 132, CPU_ID_TPC_QMAN_ARC0 + 18, SCHED_GROUP_TPC_COMPUTE, "dcore3 tpc0" },
        { 56,  CPU_ID_SCHED_ARC4, ecb::SCHED_GROUP_NONE, "MME-slave scheduler ARC4, not a launch queue" },
        { 0,   CPU_ID_PDMA_QMAN_ARC0, ecb::SCHED_GROUP_NONE, "PDMA is not a compute group here" },
        { 260, GAUDI2_ARC_CPU_INVALID, ecb::SCHED_GROUP_NONE, "CPU PQ" },
    };
    for (const row & r : rows) {
        const uint32_t cpu = gaudi2_queue_to_arc_cpu(r.qid);
        EXPECT_EQ(r.cpu, cpu) << r.src << " (qid " << r.qid << ")";
        EXPECT_EQ(r.group, ecb::sched_group_for_arc_cpu(cpu)) << r.src << " (qid " << r.qid << ")";
    }
}

// h292: the contract's defaults and the static descriptor's cpu_index.
// eng_arc_cmd_static_desc_v2_t carries a GROUP-RELATIVE virtual engine index
// (0..N-1, 0xFE = all, 0xFF = ignored), not the engine ARC cpu id — so the raw
// form's default is CPU_INDEX_ALL, the value h289's measured carrier used.
TEST(GaudiEcbList, RawDispatchContractDefaults) {
    const ggml::gaudi::gaudi_raw_dispatch r;
    EXPECT_EQ(0u, r.present);       // the seam is OFF by default
    EXPECT_EQ(0xFEu, r.cpu_index);  // CPU_INDEX_ALL: every engine of the group
    EXPECT_EQ(0u, r.target_value);  // no barrier unless the caller asks for one

    const uint32_t w0 = ecb_static_desc_word0(r.cpu_index, 768, 0, false);
    EXPECT_EQ(0xFEu, (w0 >> 8) & 0xFFu);       // cpu_index, group-relative
    EXPECT_EQ(768u, (w0 >> 16) & 0x1FFFu);     // transfer size in BYTES
    EXPECT_EQ(0x0300FE04u, w0);                // static desc, CPU_INDEX_ALL
}

// h713 — FENCE_WAIT is opcode 0, so the word looks like a NOP. Assert the field
// packing itself (opcode:5 | fence_id:7 | target:6) rather than the size. The
// three vectors are the vendor FenceWaitPkt values; (0,0) is what the vendor
// opens every loop iteration with.
TEST(GaudiEcbList, FenceWaitPacking) {
    union { uint8_t b[4]; uint32_t w; } u;
    u.b[0] = u.b[1] = u.b[2] = u.b[3] = 0xAA;

    EXPECT_EQ(ecb::FENCE_WAIT_BYTES, ecb::build_fence_wait(u.b, sizeof(u.b), 0, 0));
    EXPECT_EQ(0x00000000u, u.w);   // FenceWaitPkt(0,0)

    EXPECT_EQ(ecb::FENCE_WAIT_BYTES, ecb::build_fence_wait(u.b, sizeof(u.b), 1, 1));
    EXPECT_EQ(0x00001020u, u.w);   // opcode 0 | 1<<5 | 1<<12

    EXPECT_EQ(ecb::FENCE_WAIT_BYTES, ecb::build_fence_wait(u.b, sizeof(u.b), 0x7F, 0x3F));
    EXPECT_EQ(0x0003FFE0u, u.w);   // the widest legal fields (7-bit id, 6-bit target)

    // rejects an over-wide field rather than silently truncating
    EXPECT_EQ(0u, ecb::build_fence_wait(u.b, sizeof(u.b), 0x80, 0));
    EXPECT_EQ(0u, ecb::build_fence_wait(u.b, sizeof(u.b), 0, 0x40));
    // capacity / null guards
    EXPECT_EQ(0u, ecb::build_fence_wait(u.b, 3, 0, 0));
    EXPECT_EQ(0u, ecb::build_fence_wait(nullptr, 4, 0, 0));
}

// ---------------------------------------------------------------------------
// h340 — the opt-in 256-B two-chunk shell. These are NEW goldens; every 128-B
// golden above is untouched, so their continued pass proves no default changed.
// The md5s below are the h336 measured control's (run_logs/gaudi/device/
// h336_arm_vendor.log): builder bytes == control bytes, proved card-free.
// ---------------------------------------------------------------------------

TEST(GaudiEcbList, DynamicList2ChunkGolden) {
    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    ASSERT_EQ(ecb::build_dynamic_ecb_list_2chunk(buf, sizeof(buf)), ecb::ECB_LIST_2CHUNK_SIZE);

    const uint8_t golden[] = {
        // LIST_SIZE: cmd 0, yield OFF, topology_start, list_size = 0x100
        0x20, 0x00, 0x01, 0x00,
        // switch_cq NOP at the dynamic list's start: cmd 1, switch_cq, padding 0
        0x01, 0x01, 0x00, 0x00,
        // filler NOP: cmd 1, padding 61 dwords (8 + 4 + 244 = 256)
        0x01, 0x7a, 0x00, 0x00,
    };
    const std::vector<uint8_t> bytes = bytes_of(buf, sizeof(buf));
    ASSERT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
    for (size_t i = sizeof(golden); i < bytes.size(); i++) {
        ASSERT_EQ(bytes[i], 0) << "byte " << i;
    }

    // the card-free gate: the emitted 256-B buffer hashes to the h336 control
    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("6bc6ce121be9f26a82aad20f1ca1279f", md);
}

TEST(GaudiEcbList, StaticList2ChunkGoldenSingleCb) {
    // exactly the descriptor the MME carrier publishes: {size 768, idx 0,
    // offset 0x820, cpu 0xFE}, opcode 5 (the captured vendor cmd).
    const ecb::static_desc d = { 768, /*addr_index=*/0, /*addr_offset=*/0x820, CPU_ID_ALL };

    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    ASSERT_EQ(ecb::build_static_ecb_list_2chunk(buf, sizeof(buf), &d, 1, /*opcode=*/5), ecb::ECB_LIST_2CHUNK_SIZE);

    const uint8_t golden[] = {
        // LIST_SIZE: cmd 0, yield OFF, topology_start, list_size = 0x100
        0x20, 0x00, 0x01, 0x00,
        // STATIC_DESC_V2: cmd 5, cpu 0xFE, size 768 (0x300), addr_index 0
        0x05, 0xFE, 0x00, 0x03,
        // addr_offset 0x820
        0x20, 0x08, 0x00, 0x00,
        // switch_cq NOP after the last command: cmd 1, switch_cq, padding 0
        0x01, 0x01, 0x00, 0x00,
        // filler NOP: cmd 1, padding 59 dwords (16 + 4 + 236 = 256)
        0x01, 0x76, 0x00, 0x00,
    };
    const std::vector<uint8_t> bytes = bytes_of(buf, sizeof(buf));
    ASSERT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
    for (size_t i = sizeof(golden); i < bytes.size(); i++) {
        ASSERT_EQ(bytes[i], 0) << "byte " << i;
    }

    // the card-free gate: the emitted 256-B static hashes to the h336 control
    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("5bcb4b319ec936eed199f37bddffd757", md);
}

TEST(GaudiEcbList, StaticList2ChunkFullChunk) {
    // 15 descriptors: 4 + 15*8 = 124, switch_cq NOP @124, filler @128 (pad 31).
    ecb::static_desc d[ecb::MAX_STATIC_DESCS];
    for (uint32_t i = 0; i < ecb::MAX_STATIC_DESCS; i++) {
        d[i] = { 0x10, 0, i * 0x10, CPU_ID_ALL };
    }

    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    ASSERT_EQ(ecb::build_static_ecb_list_2chunk(buf, sizeof(buf), d, ecb::MAX_STATIC_DESCS),
              ecb::ECB_LIST_2CHUNK_SIZE);
    // switch_cq rides the chunk-terminating NOP, not the final filler.
    EXPECT_EQ(0x01u, buf[124]);
    EXPECT_EQ(0x01u, buf[125]);
    EXPECT_EQ(0x00u, buf[126]);
    EXPECT_EQ(0x00u, buf[127]);
    // filler NOP: padding 31 -> 0x3e01
    EXPECT_EQ(0x01u, buf[128]);
    EXPECT_EQ(0x3eu, buf[129]);
    for (size_t i = 132; i < sizeof(buf); i++) {
        ASSERT_EQ(buf[i], 0) << "byte " << i;
    }

    // the 2-chunk form has room for 30; a 31st descriptor is refused
    EXPECT_EQ(ecb::ECB_LIST_2CHUNK_SIZE, ecb::static_list_size_2chunk(ecb::MAX_STATIC_DESCS_2CHUNK));
    EXPECT_EQ(0u, ecb::static_list_size_2chunk(ecb::MAX_STATIC_DESCS_2CHUNK + 1));
}

TEST(GaudiEcbList, StaticList2ChunkRejectsBadGeometry) {
    const ecb::static_desc d = { 768, 0, 0x820, CPU_ID_ALL };
    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    EXPECT_EQ(0u, ecb::build_static_ecb_list_2chunk(buf, ecb::ECB_LIST_2CHUNK_SIZE - 1, &d, 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_2chunk(nullptr, ecb::ECB_LIST_2CHUNK_SIZE, &d, 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_2chunk(buf, sizeof(buf), &d, ecb::MAX_STATIC_DESCS_2CHUNK + 1));
    EXPECT_EQ(0u, ecb::build_dynamic_ecb_list_2chunk(buf, ecb::ECB_LIST_2CHUNK_SIZE - 1));
    EXPECT_EQ(0u, ecb::build_dynamic_ecb_list_2chunk(nullptr, ecb::ECB_LIST_2CHUNK_SIZE));
}

// ---------------------------------------------------------------------------
// h1311 — the padding-only-end variant. Byte-identical to the 2-chunk static
// list through the last descriptor; the end is ONE switch_cq=0 NOP whose
// padding covers the rest of the chunk (no switch-CQ NOP, no filler). This is
// the form that lets a SECOND launch of the same list execute (record §11.200,
// §11.203; gaudi-bringup.cpp:28102). Each test pins the md5 AND checks the end
// structurally, so the check still fails if the form drifts when the md5 is
// updated.
// ---------------------------------------------------------------------------

TEST(GaudiEcbList, StaticList2ChunkPadEndSingleCb) {
    // the same MME-carrier descriptor the switch-CQ golden uses
    const ecb::static_desc d = { 768, /*addr_index=*/0, /*addr_offset=*/0x820, CPU_ID_ALL };

    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    ASSERT_EQ(ecb::build_static_ecb_list_2chunk_padend(buf, sizeof(buf), &d, 1, /*opcode=*/5),
              ecb::ECB_LIST_2CHUNK_SIZE);

    // identical through the last descriptor ...
    const uint8_t head[] = {
        0x20, 0x00, 0x01, 0x00,  // LIST_SIZE: 256, topology_start, yield OFF
        0x05, 0xFE, 0x00, 0x03,  // desc: cmd 5, cpu 0xFE, size 768, idx 0
        0x20, 0x08, 0x00, 0x00,  // addr_offset 0x820
    };
    ASSERT_EQ(0, memcmp(buf, head, sizeof(head)));
    // ... then ONE padding NOP, switch_cq/dma/yield off, to the chunk's end
    const uint32_t n   = 1;
    const uint32_t off = 4 + 8 * n;  // 12
    uint32_t       nop = 0;
    memcpy(&nop, buf + off, sizeof(nop));
    EXPECT_EQ(ecb_nop_word((ecb::ECB_LIST_2CHUNK_SIZE - off - 4) / 4, /*switch_cq=*/false,
                           /*dma_completion=*/0, /*yield=*/false), nop);
    for (uint32_t i = off + 4; i < ecb::ECB_LIST_2CHUNK_SIZE; i++) {
        ASSERT_EQ(buf[i], 0) << "byte " << i;
    }

    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("be1987f0cb4ac3f88fe422d7bd6d75f3", md);
}

TEST(GaudiEcbList, StaticList2ChunkPadEnd24) {
    // the same descriptor pattern as the full-chunk golden, 24 of them
    ecb::static_desc d[24];
    for (uint32_t i = 0; i < 24; i++) {
        d[i] = { 0x10, 0, i * 0x10, CPU_ID_ALL };
    }

    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    ASSERT_EQ(ecb::build_static_ecb_list_2chunk_padend(buf, sizeof(buf), d, 24), ecb::ECB_LIST_2CHUNK_SIZE);

    const uint32_t n   = 24;
    const uint32_t off = 4 + 8 * n;  // 196
    uint32_t       nop = 0;
    memcpy(&nop, buf + off, sizeof(nop));
    // n = 24 -> (256 - 196 - 4)/4 = 14 padding dwords -> 0x00001C01
    EXPECT_EQ(14u, (ecb::ECB_LIST_2CHUNK_SIZE - off - 4) / 4);
    EXPECT_EQ(ecb_nop_word(14, /*switch_cq=*/false, /*dma_completion=*/0, /*yield=*/false), nop);
    EXPECT_EQ(0x00001C01u, nop);
    EXPECT_EQ(0x01u, buf[off]);
    EXPECT_EQ(0x1Cu, buf[off + 1]);
    EXPECT_EQ(0x00u, buf[off + 2]);
    EXPECT_EQ(0x00u, buf[off + 3]);
    for (uint32_t i = off + 4; i < ecb::ECB_LIST_2CHUNK_SIZE; i++) {
        ASSERT_EQ(buf[i], 0) << "byte " << i;
    }

    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("f64204f1150a06bfd9077416e49251c1", md);
}

TEST(GaudiEcbList, StaticList2ChunkPadEndRejectsBadGeometry) {
    const ecb::static_desc d = { 768, 0, 0x820, CPU_ID_ALL };
    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    EXPECT_EQ(0u, ecb::build_static_ecb_list_2chunk_padend(buf, ecb::ECB_LIST_2CHUNK_SIZE - 1, &d, 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_2chunk_padend(nullptr, ecb::ECB_LIST_2CHUNK_SIZE, &d, 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_2chunk_padend(buf, sizeof(buf), &d, ecb::MAX_STATIC_DESCS_2CHUNK + 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_2chunk_padend(buf, sizeof(buf), nullptr, 1));
}

// Full-chunk edge rows (n == 30) for the two 256-B static variants: the 2-chunk
// switch-CQ form (switch NOP @244, filler pad 1 @248) and the pad-end form (one
// NOP @244, pad 2 = 62 - 2*30). Both were untested at the cap before h1389.
TEST(GaudiEcbList, StaticList2ChunkFull30) {
    ecb::static_desc d[ecb::MAX_STATIC_DESCS_2CHUNK];
    for (uint32_t i = 0; i < ecb::MAX_STATIC_DESCS_2CHUNK; i++) {
        d[i] = { 0x10, 0, i * 0x10, CPU_ID_ALL };
    }
    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_ecb_list_2chunk(buf, sizeof(buf), d, ecb::MAX_STATIC_DESCS_2CHUNK),
              ecb::ECB_LIST_2CHUNK_SIZE);
    // last descriptor @4 + 8*29 = 236: cmd 4, cpu 0xFE, size 0x10, idx 0, offset 0x1D0
    EXPECT_EQ(0x04u, buf[236]);
    EXPECT_EQ(0xFEu, buf[237]);
    EXPECT_EQ(0x10u, buf[238]);
    EXPECT_EQ(0x00u, buf[239]);
    EXPECT_EQ(0xD0u, buf[240]);
    EXPECT_EQ(0x01u, buf[241]);
    EXPECT_EQ(0x00u, buf[242]);
    EXPECT_EQ(0x00u, buf[243]);
    // switch_cq NOP @244 (padding 0), filler NOP @248 (padding 1 = 61 - 2*30)
    const uint8_t tail[] = { 0x01, 0x01, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(buf + 244, tail, sizeof(tail)));
    for (uint32_t i = 252; i < ecb::ECB_LIST_2CHUNK_SIZE; i++) {
        ASSERT_EQ(0u, buf[i]) << "byte " << i;
    }
    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("fdee2188b6c905312705c5c93c3d06a5", md);
}

TEST(GaudiEcbList, StaticList2ChunkPadEndFull30) {
    ecb::static_desc d[ecb::MAX_STATIC_DESCS_2CHUNK];
    for (uint32_t i = 0; i < ecb::MAX_STATIC_DESCS_2CHUNK; i++) {
        d[i] = { 0x10, 0, i * 0x10, CPU_ID_ALL };
    }
    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_ecb_list_2chunk_padend(buf, sizeof(buf), d, ecb::MAX_STATIC_DESCS_2CHUNK),
              ecb::ECB_LIST_2CHUNK_SIZE);
    // last descriptor @236: same word/offset as StaticList2ChunkFull30
    EXPECT_EQ(0x04u, buf[236]);
    EXPECT_EQ(0xFEu, buf[237]);
    EXPECT_EQ(0x10u, buf[238]);
    EXPECT_EQ(0x00u, buf[239]);
    EXPECT_EQ(0xD0u, buf[240]);
    EXPECT_EQ(0x01u, buf[241]);
    EXPECT_EQ(0x00u, buf[242]);
    EXPECT_EQ(0x00u, buf[243]);
    // ONE switch_cq=0 padding NOP @244 with padding 2 = (256 - 244 - 4)/4
    const uint8_t tail[] = { 0x01, 0x04, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(buf + 244, tail, sizeof(tail)));
    for (uint32_t i = 248; i < ecb::ECB_LIST_2CHUNK_SIZE; i++) {
        ASSERT_EQ(0u, buf[i]) << "byte " << i;
    }
    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("8ec47e88eb06553723bdee0e4265d0fc", md);
}

// h1389 — h748 three-descriptor static list: the LAST descriptor carries
// yield=1 (vendor yieldEn on static_desc_v2[2]); the 256-B shell is the
// two-chunk form with switch_cq NOP then filler.
TEST(GaudiEcbList, StaticList3DescGolden) {
    const ecb::static_desc d[3] = {
        { 0x100, /*addr_index=*/0, /*addr_offset=*/0x0000, CPU_ID_ALL },
        { 0x040, /*addr_index=*/1, /*addr_offset=*/0x0200, CPU_ID_TPC_QMAN_ARC0 },
        { 0x300, /*addr_index=*/0, /*addr_offset=*/0x0820, CPU_ID_ALL },
    };
    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_ecb_list_3desc(buf, sizeof(buf), d, 3), ecb::ECB_LIST_2CHUNK_SIZE);

    const uint8_t golden[] = {
        // LIST_SIZE: 256 bytes, topology_start, yield OFF
        0x20, 0x00, 0x01, 0x00,
        // desc 0: cmd 4, yield 0, cpu 0xFE, size 0x100, idx 0; offset 0
        0x04, 0xFE, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
        // desc 1: cmd 4, yield 0, cpu 6, size 0x40, idx 1; offset 0x200
        0x04, 0x06, 0x40, 0x20, 0x00, 0x02, 0x00, 0x00,
        // desc 2 (last): cmd 4, yield 1, cpu 0xFE, size 0x300, idx 0; offset 0x820
        0x14, 0xFE, 0x00, 0x03, 0x20, 0x08, 0x00, 0x00,
        // switch_cq NOP after the last command: cmd 1, switch_cq, padding 0
        0x01, 0x01, 0x00, 0x00,
        // filler NOP: padding 55 = 61 - 2*3 dwords
        0x01, 0x6E, 0x00, 0x00,
    };
    const std::vector<uint8_t> bytes = bytes_of(buf, sizeof(buf));
    ASSERT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
    for (size_t i = sizeof(golden); i < bytes.size(); i++) {
        ASSERT_EQ(bytes[i], 0) << "byte " << i;
    }
    char md[33];
    ecb::md5_hex(buf, sizeof(buf), md);
    EXPECT_STREQ("196af06124696de2cded96b7e9095232", md);

    // h327 opcode overwrite moves only the low nibble; the last desc keeps yield
    uint8_t buf5[ecb::ECB_LIST_2CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_ecb_list_3desc(buf5, sizeof(buf5), d, 3, /*opcode=*/5), ecb::ECB_LIST_2CHUNK_SIZE);
    EXPECT_EQ(0x05u, buf5[4]);
    EXPECT_EQ(0x05u, buf5[12]);
    EXPECT_EQ(0x15u, buf5[20]);

    // n == 0 is valid: LIST_SIZE, switch_cq NOP @4, filler pad 61 @8
    uint8_t buf0[ecb::ECB_LIST_2CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_ecb_list_3desc(buf0, sizeof(buf0), nullptr, 0), ecb::ECB_LIST_2CHUNK_SIZE);
    const uint8_t head0[] = {
        0x20, 0x00, 0x01, 0x00,
        0x01, 0x01, 0x00, 0x00,
        0x01, 0x7A, 0x00, 0x00,
    };
    ASSERT_EQ(0, memcmp(buf0, head0, sizeof(head0)));

    // full chunk: 30 descriptors, last one yields; switch NOP @244, filler @248
    ecb::static_desc d30[ecb::MAX_STATIC_DESCS_2CHUNK];
    for (uint32_t i = 0; i < ecb::MAX_STATIC_DESCS_2CHUNK; i++) {
        d30[i] = { 0x10, 0, i * 0x10, CPU_ID_ALL };
    }
    uint8_t full[ecb::ECB_LIST_2CHUNK_SIZE] = {};
    ASSERT_EQ(ecb::build_static_ecb_list_3desc(full, sizeof(full), d30, ecb::MAX_STATIC_DESCS_2CHUNK),
              ecb::ECB_LIST_2CHUNK_SIZE);
    // desc 29 @236: cmd 4 | yield 1, cpu 0xFE, size 0x10, idx 0; offset 0x1D0
    const uint8_t last[] = { 0x14, 0xFE, 0x10, 0x00, 0xD0, 0x01, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(full + 236, last, sizeof(last)));
    const uint8_t tail30[] = { 0x01, 0x01, 0x00, 0x00, 0x01, 0x02, 0x00, 0x00 };
    ASSERT_EQ(0, memcmp(full + 244, tail30, sizeof(tail30)));
    for (uint32_t i = 252; i < ecb::ECB_LIST_2CHUNK_SIZE; i++) {
        ASSERT_EQ(0u, full[i]) << "byte " << i;
    }
}

TEST(GaudiEcbList, StaticList3DescRejectsBadGeometry) {
    const ecb::static_desc d = { 768, 0, 0x820, CPU_ID_ALL };
    uint8_t buf[ecb::ECB_LIST_2CHUNK_SIZE];
    EXPECT_EQ(0u, ecb::build_static_ecb_list_3desc(buf, ecb::ECB_LIST_2CHUNK_SIZE - 1, &d, 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_3desc(nullptr, ecb::ECB_LIST_2CHUNK_SIZE, &d, 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_3desc(buf, sizeof(buf), &d, ecb::MAX_STATIC_DESCS_2CHUNK + 1));
    EXPECT_EQ(0u, ecb::build_static_ecb_list_3desc(buf, sizeof(buf), nullptr, 1));
}

// h1389 — h748 TPC blobs (previously untested). packet_wreg_bulk header =
// size64 (n) | reg_offset<<8 | opcode 2<<24 | msg_barrier 1<<31, then n LE
// 64-bit addresses; baseRegLatencyWaBlob = WREG_32(1 -> 0xA2C8) + FENCE.
TEST(GaudiEcbList, TpcPatchingBlobGolden) {
    const uint64_t addrs[2] = { 0x1122334455667788ull, 0x0000000090001234ull };
    uint8_t buf[24] = {};
    ASSERT_EQ(24u, ecb::build_tpc_patching_blob(buf, sizeof(buf), addrs, 2));
    const uint8_t golden[] = {
        // size64 = 2
        0x02, 0x00, 0x00, 0x00,
        // reg_offset 0xA900<<8 | WREG_BULK 2<<24 | msg_barrier 1<<31 = 0x82A90000
        0x00, 0x00, 0xA9, 0x82,
        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,
        0x34, 0x12, 0x00, 0x90, 0x00, 0x00, 0x00, 0x00,
    };
    ASSERT_EQ(0, memcmp(buf, golden, sizeof(golden)));
    EXPECT_EQ(ecb::TPC_PATCHING_REG, 0xA900u);

    uint8_t tiny[23];
    EXPECT_EQ(0u, ecb::build_tpc_patching_blob(tiny, sizeof(tiny), addrs, 2));
    EXPECT_EQ(0u, ecb::build_tpc_patching_blob(buf, sizeof(buf), addrs, 0));
    EXPECT_EQ(0u, ecb::build_tpc_patching_blob(buf, sizeof(buf), nullptr, 1));
    EXPECT_EQ(0u, ecb::build_tpc_patching_blob(nullptr, sizeof(buf), addrs, 1));
    EXPECT_EQ(0u, ecb::build_tpc_patching_blob(buf, sizeof(buf), addrs, 0x10000u));
}

TEST(GaudiEcbList, TpcLatencyWaBlobGolden) {
    uint8_t buf[ecb::TPC_LATENCYWA_BYTES] = {};
    ASSERT_EQ(16u, ecb::build_tpc_latencywa_blob(buf, sizeof(buf)));
    const uint8_t golden[] = {
        // WREG_32 value 1
        0x01, 0x00, 0x00, 0x00,
        // reg 0xA2C8<<8 | WREG_32 1<<24 | msg_barrier 1<<31 = 0x81A2C800
        0x00, 0xC8, 0xA2, 0x81,
        // fence dec 1 | target 1<<16 | id 2<<30 = 0x80010001
        0x01, 0x00, 0x01, 0x80,
        // fence opcode 8<<24 = 0x08000000
        0x00, 0x00, 0x00, 0x08,
    };
    ASSERT_EQ(0, memcmp(buf, golden, sizeof(golden)));
    uint8_t tiny[15];
    EXPECT_EQ(0u, ecb::build_tpc_latencywa_blob(tiny, sizeof(tiny)));
    EXPECT_EQ(0u, ecb::build_tpc_latencywa_blob(nullptr, sizeof(buf)));
}

// h1337 Item 3 — the scheduler LBW_WRITE's 12 bytes. dst = 0xFC100000 (dcore0 SM
// OBJS LBU alias) + 0x10000 (monitor config base) + 1300*4 (monitor id), value
// = the arm word for SOB 0x401 (SID 0x80, mask 0xFD, >=, SOD 1).
TEST(GaudiEcbList, SchedLbwWriteGolden) {
    uint8_t buf[16] = {};
    const uint32_t dst = 0xFC100000u + 0x10000u + 1300u * 4u;  // 0xFC111450
    EXPECT_EQ(0xFC111450u, dst);
    EXPECT_EQ(12u, ecb::sched_write_lbw(buf, sizeof(buf), dst, 0x0020FD80u));
    EXPECT_EQ(0x00000001u, buf[0] | (buf[1] << 8) | (buf[2] << 16) | (uint32_t(buf[3]) << 24));  // opcode 1
    EXPECT_EQ(dst,          buf[4] | (buf[5] << 8) | (buf[6] << 16) | (uint32_t(buf[7]) << 24));  // dst LBU
    EXPECT_EQ(0x0020FD80u,  buf[8] | (buf[9] << 8) | (buf[10] << 16) | (uint32_t(buf[11]) << 24));  // value
    EXPECT_EQ(0u, ecb::sched_write_lbw(buf, 11, dst, 0x20FD80u));  // too small
    EXPECT_EQ(0u, ecb::sched_write_lbw(nullptr, sizeof(buf), dst, 0x20FD80u));
}
