// SPDX-License-Identifier: MIT
//
// test-gaudi-scal-init — golden byte/packet check for the H4 M3b per-core
// config program.
//
// The reference is scal's own program for dcore0/tpc0 (arc_num 6, qid 20),
// captured with the LD_PRELOAD CB oracle on the card and decoded in
// docs/h3-oracle-notes.md §16: 376 bytes =
//   10x WReg32 (cp_msg_base2 x5) + 2x WReg32 (cp_msg_base3[4])
//   + WReg32 cp_fence0_cnt[4] + Wait(32,1,0) + Fence(0,1,1)
//   + 32x MsgShort(base 3) in the order hbm0, SRAM, GP0, HBM1, HBM2, HBM3,
//     PCI, GP1..GP5, arc_num, SP0..SP2
// with no barrier bits set anywhere. The only words that legitimately differ
// are the ones carrying our own pool/pci addresses (hbm0/ext/PCI/SP1).

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "gaudi-scal-init.h"

namespace {

using namespace ggml::gaudi;

struct pkt {
    uint8_t  op;
    uint32_t d0;
    uint32_t d1;
};

uint32_t pkt_len(uint8_t op, uint32_t d0) {
    switch (op) {
        case 0x1: return 8;   // WReg32
        case 0x2: return 8 + 8 * (d0 & 0xFFFF);  // WRegBulk
        case 0x3: return 16;  // MsgLong
        case 0x4: return 8;   // MsgShort
        case 0x5: return 16;  // CpDma
        case 0x6: return 8;   // Repeat
        case 0x7: return 16;  // MsgProt
        case 0x8: return 8;   // Fence
        case 0x9: return 24;  // LinDma
        case 0xA: return 8;   // Nop
        case 0xB: return 8;   // Stop
        case 0xC: return 8;   // ArbPoint
        case 0xD: return 8;   // Wait
        case 0xE: return 24;  // CbList
        case 0xF: return 16;  // LoadAndExe
        case 0x10: return 8 + 8 * (d0 & 0xFFFF);
        case 0x12: return 8;  // WReg64Short
        case 0x13: return 16; // WReg64Long
        default: return 0;
    }
}

// walk a program exactly, like the dump decoder: a mis-sized packet is a
// failure, never a short read
std::vector<pkt> walk(const bringup_program & p) {
    std::vector<pkt> out;
    uint32_t off = 0;
    while (off < p.size) {
        uint32_t d0 = 0, d1 = 0;
        memcpy(&d0, p.bytes + off, 4);
        memcpy(&d1, p.bytes + off + 4, 4);
        const uint8_t  op = (uint8_t) ((d1 >> 24) & 0x1F);
        const uint32_t n  = pkt_len(op, d0);
        if (n == 0 || off + n > p.size) {
            return {};  // desync
        }
        out.push_back({op, d0, d1});
        off += n;
    }
    return out;
}

core_config tpc0_config() {
    core_config c;
    c.core_id      = 6;                         // CPU_ID_TPC_QMAN_ARC0
    c.dccm_block   = 0x1000007FFC000000ull;     // dcore0/tpc0 DCCM
    c.config_addr  = 0x501C0000u;               // pool slot 7 core address
    c.config_size  = SCAL_ENGINE_CONFIG_BYTES;  // 252
    c.hbm_base_va  = 0x1001900150000000ull;     // M3a pool: low32 = 0x50000000
    c.hbm_offset   = 6 * 0x40000u;              // coreIdx * 256KB
    c.qman_dccm    = QMAN_LOCAL_ADDRESS;
    c.local        = true;                      // QMAN co-located with the TPC
    return c;
}

}  // namespace

// scal's program for dcore0/tpc0 is 376 B and every packet must parse with the
// vendored lengths — the dump decoder desynchronised on exactly this.
TEST(gaudi_scal_init, full_program_is_376_bytes_and_walks_clean) {
    const bringup_program p = scal_init_build_config_program(tpc0_config());
    EXPECT_EQ(p.size, 376u);
    const std::vector<pkt> pkts = walk(p);
    ASSERT_FALSE(pkts.empty());
    EXPECT_EQ(pkts.size(), 13u + 1 + 1 + 32u);
}

// the QMAN preamble, word for word against the captured program
TEST(gaudi_scal_init, qman_preamble_matches_scal) {
    const bringup_program p = scal_init_build_config_program(tpc0_config());
    const std::vector<pkt> pkts = walk(p);
    ASSERT_GE(pkts.size(), 13u);

    struct w { uint16_t reg; uint32_t value; };
    const w expected[13] = {
        {0xA240, 0xFC000000}, {0xA254, 0x1000007F},  // base2 cp0 = core DCCM
        {0xA244, 0xFC000000}, {0xA258, 0x1000007F},  // cp1
        {0xA248, 0xFC000000}, {0xA25C, 0x1000007F},  // cp2
        {0xA24C, 0xFC000000}, {0xA260, 0x1000007F},  // cp3
        {0xA250, 0xFCA00000}, {0xA264, 0x1000007F},  // cp4 = c_local_address
        {0xA278, 0xFCA08000}, {0xA28C, 0x1000007F},  // base3[4] = local aux
        {0xA2F0, 0x00000000},                        // cp_fence0_cnt[4]
    };
    for (unsigned i = 0; i < 13; i++) {
        SCOPED_TRACE(i);
        EXPECT_EQ(pkts[i].op, 0x1) << "packet " << i << " is not a WReg32";
        EXPECT_EQ(pkts[i].d0, expected[i].value);
        EXPECT_EQ((pkts[i].d1 >> 8) & 0xFFFF, expected[i].reg);
    }
}

// Wait(32,1,0) then Fence(0,1,1): the fence has nothing to retire against
// without the increment, and a fence that never fires stalls the queue.
TEST(gaudi_scal_init, fence_is_preceded_by_the_counter_wait) {
    const bringup_program p = scal_init_build_config_program(tpc0_config());
    const std::vector<pkt> pkts = walk(p);
    ASSERT_GE(pkts.size(), 15u);
    EXPECT_EQ(pkts[13].op, 0xD);
    EXPECT_EQ(pkts[13].d0, 0x01000020u);  // cycles 32, inc_val 1, id 0
    EXPECT_EQ(pkts[14].op, 0x8);
    EXPECT_EQ(pkts[14].d0, 0x00010001u);  // dec 1, target 1, id 0
}

// no packet in the program sets eng_barrier/msg_barrier. Ours did, and the CP
// then waited for an ack from a halted ARC before the first aux write.
TEST(gaudi_scal_init, program_sets_no_barriers) {
    const bringup_program p = scal_init_build_config_program(tpc0_config());
    const std::vector<pkt> pkts = walk(p);
    ASSERT_FALSE(pkts.empty());
    for (size_t i = 0; i < pkts.size(); i++) {
        SCOPED_TRACE(i);
        EXPECT_EQ((pkts[i].d1 >> 29) & 0x3, 0u) << "barrier bits set in packet " << i;
    }
}

// the 32 aux writes, in scal's order, with our pool values substituted
TEST(gaudi_scal_init, aux_writes_match_scal_offsets_and_values) {
    const bringup_program p = scal_init_build_config_program(tpc0_config());
    const std::vector<pkt> pkts = walk(p);
    ASSERT_EQ(pkts.size(), 47u);

    struct aw { uint16_t off; uint32_t value; };
    const uint32_t hbm_msb = 0x10019001;  // our pooled HBM VA (M3a)
    const uint32_t ext_lsb = 0x00000005;  // 0x50000000 >> 28
    const aw expected[32] = {
        {0x154, hbm_msb}, {0x150, ext_lsb}, {0x170, 0x00180000},  // HBM0 + slot 6
        {0x134, hbm_msb}, {0x130, ext_lsb},                        // SRAM
        {0x19C, hbm_msb}, {0x180, ext_lsb},                        // GP0
        {0x15C, hbm_msb}, {0x158, ext_lsb}, {0x174, 0},            // HBM1
        {0x164, hbm_msb}, {0x160, ext_lsb}, {0x178, 0},            // HBM2
        {0x16C, hbm_msb}, {0x168, ext_lsb}, {0x17C, 0},            // HBM3
        {0x13C, 0xFFF07800}, {0x138, 0x00000009},                  // PCI aperture
        {0x1A0, hbm_msb}, {0x184, ext_lsb},                        // GP1
        {0x1A4, hbm_msb}, {0x188, ext_lsb},                        // GP2
        {0x1A8, hbm_msb}, {0x18C, ext_lsb},                        // GP3
        {0x1AC, hbm_msb}, {0x190, ext_lsb},                        // GP4
        {0x1B0, hbm_msb}, {0x194, ext_lsb},                        // GP5
        {0x114, 0x00000006},                                       // arc_num
        {0x300, 0xF4A0A2A0}, {0x304, 0x501C0000}, {0x308, 0x000000FC},  // SP0/1/2
    };
    for (unsigned i = 0; i < 32; i++) {
        SCOPED_TRACE(i);
        const pkt & k = pkts[15 + i];
        EXPECT_EQ(k.op, 0x4) << "packet " << (15 + i) << " is not a MsgShort";
        EXPECT_EQ(k.d1 & 0xFFFF, expected[i].off);
        EXPECT_EQ((k.d1 >> 22) & 0x3, 3u) << "msg_short not sent through cp_msg_base3";
        EXPECT_EQ(k.d0, expected[i].value);
    }
}

// the bisect knob still yields scal's stage sizes (card: 0x01 -> 80 B,
// 0x03 -> 96 B), so a partial run stays comparable with the earlier session
TEST(gaudi_scal_init, stage_sizes_match_the_card_bisect) {
    core_config c = tpc0_config();
    c.stages = CFG_STAGE_BASE2;
    EXPECT_EQ(scal_init_build_config_program(c).size, 80u);
    c.stages = CFG_STAGE_BASE2 | CFG_STAGE_BASE3;
    EXPECT_EQ(scal_init_build_config_program(c).size, 96u);
    c.stages = CFG_STAGE_BASE2 | CFG_STAGE_BASE3 | CFG_STAGE_FLUSH;
    EXPECT_EQ(scal_init_build_config_program(c).size, 120u);
}

// SP0 is scal's LBU-stamped fence address; for the local window it is the
// same 0xF4A0A2A0 scal computes for dcore0/tpc0
TEST(gaudi_scal_init, sp0_is_the_lbu_fence_address) {
    EXPECT_EQ(scal_init_fence_sp_value(tpc0_config()), 0xF4A0A2A0u);
}

// the captured reference blob (oracle-notes §17): the box's 252-B engine config
// layout, whose offsets differ from our 176-B vendored struct
TEST(gaudi_scal_init, reference_engine_config_matches_the_capture) {
    uint8_t  buf[256];
    uint32_t w[63] = {};
    ASSERT_TRUE(scal_init_fill_engine_config_ref(buf, sizeof(buf), 6));
    memcpy(w, buf, sizeof(w));
    EXPECT_EQ(w[0x00 / 4], 0x0000001au);      // version
    EXPECT_EQ(w[0x20 / 4], 1u);               // dccm_queue_count (one DCCM queue)
    EXPECT_EQ(w[0x4c / 4], 0u);               // engine_index: dcore0/tpc0
    EXPECT_EQ(w[0x50 / 4], 24u);              // num_engines_in_group (TPCs)
    EXPECT_EQ(w[0x68 / 4], 0xfcc4b13cu);      // psoc_arc_intr_addr
    EXPECT_EQ(w[0x6c / 4], 1u);               // synapse_params[0] = G2 sync scheme
    // a buffer shorter than the blob is rejected, never truncated
    EXPECT_FALSE(scal_init_fill_engine_config_ref(buf, 251, 6));
}
