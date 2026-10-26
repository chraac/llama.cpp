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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// test-gaudi-arc-cmds.cpp — golden bytes for the sched-ARC dispatch envelope
// (H3 rung-1 v2) and the queue→(cpu, group) routing tables. Vectors pin the
// vendored sched_arc_cmd_dispatch_static_ecb_t layout (hl-thunk-open @
// 2a06732, MIT — see gaudi-arc-cmds.h) for the two queues this backend
// submits on: qid 20 (DCORE0_TPC_0_0 → CPU_ID_TPC_QMAN_ARC0, TPC group) and
// qid 0 (PDMA_0_0 → CPU_ID_PDMA_QMAN_ARC0, PDMA_TX_CMD group).

#include "gaudi-arc-cmds.h"

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

using namespace ggml::gaudi;

namespace {

// little-endian dwords of an envelope, for byte comparison
std::vector<uint8_t> envelope_bytes(const sched_arc_dispatch_cmd & c) {
    std::vector<uint8_t> out(sizeof(c));
    memcpy(out.data(), &c, out.size());
    return out;
}

} // namespace

TEST(SchedArcEnvelope, DispatchGoldenTpcLaunchQueue) {
    // addr 0x0000100000000040, size 0x100, qid 20 -> cpu 6 (TPC_QMAN_ARC0),
    // group 1 (TPC_COMPUTE): ctl = opcode 0 | group 1<<10
    const sched_arc_dispatch_cmd c = make_sched_arc_dispatch_cmd(0x0000100000000040ull, 0x100, 6, 1);

    const uint8_t golden[] = {
        0x00, 0x04, 0x00, 0x00,  // ctl      = 0x400
        0x00, 0x01, 0x00, 0x00,  // size     = 0x100
        0x06, 0x00, 0x00, 0x00,  // cpu id   = 6
        0x40, 0x00, 0x00, 0x00,  // addr lo  = 0x40
        0x00, 0x10, 0x00, 0x00,  // addr hi  = 0x1000
    };
    static_assert(sizeof(golden) == 20, "golden vector must be 20 bytes");
    const std::vector<uint8_t> bytes = envelope_bytes(c);
    ASSERT_EQ(bytes.size(), sizeof(golden));
    EXPECT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));

    // field decode round-trip
    EXPECT_EQ(c.opcode(), SCHED_ARC_CMD_DISPATCH_STATIC_ECB);
    EXPECT_EQ(c.predicate(), 0u);
    EXPECT_EQ(c.engine_group_type(), 1u);
    EXPECT_EQ(c.size(), 0x100u);
    EXPECT_EQ(c.engine_cpu_id(), 6u);
    EXPECT_EQ(c.addr(), 0x0000100000000040ull);
}

TEST(SchedArcEnvelope, DispatchGoldenPdmaCopyQueue) {
    // qid 0 (PDMA_0_0) -> cpu 41 (PDMA_QMAN_ARC0), group 8 (PDMA_TX_CMD):
    // ctl = 8 << 10 = 0x2000
    const sched_arc_dispatch_cmd c = make_sched_arc_dispatch_cmd(0x0000000012345678ull, 0x40, 41, 8);

    const uint8_t golden[] = {
        0x00, 0x20, 0x00, 0x00,  // ctl    = 0x2000
        0x40, 0x00, 0x00, 0x00,  // size   = 0x40
        0x29, 0x00, 0x00, 0x00,  // cpu id = 41
        0x78, 0x56, 0x34, 0x12,  // addr lo
        0x00, 0x00, 0x00, 0x00,  // addr hi
    };
    const std::vector<uint8_t> bytes = envelope_bytes(c);
    ASSERT_EQ(bytes.size(), sizeof(golden));
    EXPECT_EQ(0, memcmp(bytes.data(), golden, sizeof(golden)));
    EXPECT_EQ(c.engine_group_type(), 8u);
    EXPECT_EQ(c.engine_cpu_id(), 41u);
    EXPECT_EQ(c.addr(), 0x0000000012345678ull);
}

TEST(SchedArcRouting, QueueToArcCpu) {
    // rows pinned from gaudi2_engine_arc_queue_to_cpu_id (tests/gaudi2)
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(0), CPU_ID_PDMA_QMAN_ARC0);   // PDMA_0_0
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(3), CPU_ID_PDMA_QMAN_ARC0);   // PDMA_0_3
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(4), CPU_ID_PDMA_QMAN_ARC1);   // PDMA_1_0
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(7), CPU_ID_PDMA_QMAN_ARC1);   // PDMA_1_3
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(20), CPU_ID_TPC_QMAN_ARC0);   // dcore0/tpc0
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(24), CPU_ID_TPC_QMAN_ARC0 + 1);  // dcore0/tpc1
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(40), CPU_ID_TPC_QMAN_ARC0 + 5);  // dcore0/tpc5
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(44), CPU_ID_TPC_QMAN_ARC24);     // the isolated TPC
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(60), CPU_ID_TPC_QMAN_ARC0 + 6);  // dcore1/tpc0 (ARC6+6)
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(80), CPU_ID_TPC_QMAN_ARC0 + 11); // dcore1/tpc5

    // EDMA and MME blocks are mapped too (H4: the MME-slave schedulers ride
    // dcore1/dcore3 MME qmans) — gaudi2_engine_arc_queue_to_cpu_id rows
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(8), CPU_ID_EDMA_QMAN_ARC0);    // dcore0/edma0
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(12), CPU_ID_EDMA_QMAN_ARC0 + 1);  // dcore0/edma1
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(48), CPU_ID_EDMA_QMAN_ARC0 + 2);  // dcore1/edma0
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(120), CPU_ID_EDMA_QMAN_ARC0 + 6); // dcore3/edma0
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(16), CPU_ID_MME_QMAN_ARC0);     // dcore0 MME engine
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(56), CPU_ID_SCHED_ARC4);        // dcore1 MME = sched
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(92), CPU_ID_MME_QMAN_ARC1);     // dcore2 MME engine
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(128), CPU_ID_SCHED_ARC5);       // dcore3 MME = sched
    // unmapped classes (ROT/NIC/CPU) are rejected, not guessed
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(252), GAUDI2_ARC_CPU_INVALID);  // ROT
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(260), GAUDI2_ARC_CPU_INVALID);  // CPU PQ
}

TEST(SchedArcRouting, ArcCpuToEngGroup) {
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(CPU_ID_TPC_QMAN_ARC0), ENG_GROUP_TPC_COMPUTE);
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(CPU_ID_TPC_QMAN_ARC0 + 23), ENG_GROUP_TPC_COMPUTE);
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(CPU_ID_TPC_QMAN_ARC24), ENG_GROUP_INVALID);  // isolated
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(CPU_ID_MME_QMAN_ARC0), ENG_GROUP_MME_COMPUTE);
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(CPU_ID_EDMA_QMAN_ARC0), ENG_GROUP_EDMA_COMPUTE);
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(CPU_ID_PDMA_QMAN_ARC0), ENG_GROUP_PDMA_TX_CMD);
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(CPU_ID_PDMA_QMAN_ARC1), ENG_GROUP_PDMA_TX_CMD);
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(0), ENG_GROUP_INVALID);  // sched ARC is not a target
}

TEST(SchedArcRouting, LaunchAndCopyQueueRoundTrip) {
    // the session's default queues must route through a valid engine ARC
    const uint32_t launch_cpu = gaudi2_queue_to_arc_cpu(gaudi2_tpc_qid(0));
    ASSERT_NE(launch_cpu, GAUDI2_ARC_CPU_INVALID);
    EXPECT_NE(gaudi2_arc_cpu_to_eng_group(launch_cpu), ENG_GROUP_INVALID);

    const uint32_t copy_cpu = gaudi2_queue_to_arc_cpu(gaudi2_pdma_qid(0));
    ASSERT_EQ(copy_cpu, CPU_ID_PDMA_QMAN_ARC0);
    EXPECT_EQ(gaudi2_arc_cpu_to_eng_group(copy_cpu), ENG_GROUP_PDMA_TX_CMD);
}
