// SPDX-License-Identifier: MIT
//
// test-gaudi-scal-sync — the SM environment (gaudi-scal-sync) pinned against
// scal's own captured programs (h3-oracle-notes.md §18):
//
//   - the arc-1 scheduler config blob (1292 B, a LIN_DMA source in the dump)
//   - payload 80, scal's core-config program for arc 1: 52 monitor MsgLongs,
//     3 WReg32 (base3 + fence counter), Wait/Fence, 40 aux MsgShorts (of
//     which 8 are the DUP_ENG tail), no barrier bits
//   - payload 6's first completion-group monitor set (dcore3, mons 16-19)
//   - the CQ-config program shape and the per-cq counter layout
//   - the vendored bitfield encoders (MonitorG2 / SobG2 formulas)

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "gaudi-arc-cmds.h"
#include "gaudi-qids.h"
#include "gaudi-scal-init.h"
#include "gaudi-scal-sync.h"

namespace {

using namespace ggml::gaudi;

struct pkt {
    uint8_t  op;
    uint32_t d0;
    uint32_t d1;
    uint64_t addr;
};

uint32_t pkt_len(uint8_t op, uint32_t d0) {
    switch (op) {
        case 0x1: return 8;   // WReg32
        case 0x2: return 8 + 8 * (d0 & 0xFFFF);  // WRegBulk
        case 0x3: return 16;  // MsgLong
        case 0x4: return 8;   // MsgShort
        case 0x8: return 8;   // Fence
        case 0xD: return 8;   // Wait
        default: return 0;
    }
}

std::vector<pkt> walk(const bringup_program & p) {
    std::vector<pkt> out;
    uint32_t         off = 0;
    while (off < p.size) {
        uint32_t d0 = 0, d1 = 0;
        memcpy(&d0, p.bytes + off, 4);
        memcpy(&d1, p.bytes + off + 4, 4);
        const uint8_t  op = (uint8_t) ((d1 >> 24) & 0x1F);
        const uint32_t n  = pkt_len(op, d0);
        if (n == 0 || off + n > p.size) {
            return {};  // desync
        }
        pkt k{ op, d0, d1, 0 };
        if (op == 0x3 && off + 16 <= p.size) {
            memcpy(&k.addr, p.bytes + off + 8, 8);
        }
        out.push_back(k);
        off += n;
    }
    return out;
}

// arc 1 (scaleout_receive): dcore1 TPC1 qman 64, DCCM 0x1000007FFCEB0000
core_config arc1_config() {
    core_config c;
    c.core_id     = 1;
    c.dccm_block  = 0x1000007FFCEB0000ull;  // mmARC_FARM_ARC1_DCCM0_BASE
    c.config_addr = 0x52000580u;            // scal's own pool slot (SP1 in the capture)
    c.config_size = smsync::SCHEDULER_CONFIG_BYTES;
    c.hbm_base_va = 0x1001600150000000ull;
    c.hbm_offset  = 1 * 0x40000u;
    c.qman_dccm   = 0x1000007FFC210000ull;  // dcore1/tpc1 QM ARC DCCM (qid 64 -> cpu 13)
    c.local       = false;
    return c;
}

}  // namespace

// the vendored bitfield encoders reproduce scal's own words from the capture
TEST(gaudi_scal_sync, encoders_match_the_capture) {
    using namespace sm_objs;
    EXPECT_EQ(mon_config_word(false, true, 0, true), 0x110u);          // cq monitor
    EXPECT_EQ(mon_config_word(false, false, 3, false), 0x60u);         // master, 4 writes
    EXPECT_EQ(mon_arm_word(0, 0xFE, true, 0x4000), 0x8001FE00u);       // master arm
    EXPECT_EQ(sob_obj_word(0, true, false), 0x01000000u);              // long-SO reset
    EXPECT_EQ(sob_obj_word(1, true, true), 0x81000001u);               // long-SO ++
    EXPECT_EQ(sob_obj_word(1, false, true), 0x80000001u);              // plain SO ++
    EXPECT_EQ(sched_mon_exp_comp_fence(0, 16, 3, 0), 0x00060401u);     // scheduler notify
    EXPECT_EQ(sched_mon_exp_comp_fence(0, 20, 3, 1), 0x000e0501u);     // second set
}

// the captured arc-1 scheduler config, field by field (payload 80's blob)
TEST(gaudi_scal_sync, scheduler_config_ref_matches_the_capture) {
    uint8_t blob[smsync::SCHEDULER_CONFIG_BYTES];
    ASSERT_TRUE(smsync::fill_scheduler_config_ref(blob, sizeof(blob)));
    ASSERT_FALSE(smsync::fill_scheduler_config_ref(blob, sizeof(blob) - 4));  // short buffer rejected

    fwcfg::scheduler_config cfg;
    memcpy(&cfg, blob, sizeof(cfg));
    EXPECT_EQ(cfg.version, fwcfg::ARC_FW_INIT_CONFIG_VER);
    EXPECT_EQ(cfg.psoc_arc_intr_addr, 0xfcc4b13cu);
    EXPECT_EQ(cfg.synapse_params.params[0], fwcfg::ARC_FW_GAUDI2_SYNC_SCHEME);
    EXPECT_EQ(cfg.synapse_params.params[1], 0x10001u);

    // four slave completion groups on dcore1's SM: sob 0x2000 + 0x180*i
    for (uint32_t i = 0; i < 4; i++) {
        const fwcfg::comp_sync_group_config & g = cfg.csg_config[i];
        EXPECT_EQ(g.sob_start_id, 0x2000u + 0x180u * i);
        EXPECT_EQ(g.sob_count, 64u);
        EXPECT_EQ(g.credit_sync_sob_id_base, 0x4036u + 2 * i);
        EXPECT_EQ(g.mon_count, 10u);
        EXPECT_EQ(g.mon_group_count, 4u);
        EXPECT_EQ(g.slave_comp_group, 1u);
        EXPECT_EQ(g.in_order_completion, 1u);
    }
    EXPECT_EQ(cfg.csg_config[4].sob_start_id, 0u);  // unused rows stay zero
    EXPECT_EQ(cfg.so_sets_count, 0u);
    EXPECT_EQ(cfg.eng_grp_cfg[1].engine_count_in_group, 1u);  // one TPC queue
    EXPECT_EQ(cfg.eng_grp_cfg[2].engine_count_in_group, 3u);  // three EDMA queues
    EXPECT_EQ(cfg.eng_grp_cfg[1].dup_trans_data_q_addr, 0xf4a09294u);
}

// the master scheduler (arc 0 = compute_media): the completion groups the
// engine configs name, plus 16 SO-sets on dcore3
TEST(gaudi_scal_sync, scheduler_config_ref_arc0_matches_the_capture) {
    uint8_t blob[smsync::SCHEDULER_CONFIG_BYTES];
    ASSERT_TRUE(smsync::fill_scheduler_config_ref(blob, sizeof(blob), 0));
    fwcfg::scheduler_config cfg;
    memcpy(&cfg, blob, sizeof(cfg));

    EXPECT_EQ(cfg.version, fwcfg::ARC_FW_INIT_CONFIG_VER);
    // the compute completion groups: sobs 0x6400+0x80i on dcore3's SM
    for (uint32_t i = 0; i < 3; i++) {
        EXPECT_EQ(cfg.csg_config[i].sob_start_id, 0x6400u + 0x80u * i);
        EXPECT_EQ(cfg.csg_config[i].sob_count, 128u);
        EXPECT_EQ(cfg.csg_config[i].mon_count, 4u);
        EXPECT_EQ(cfg.csg_config[i].mon_group_count, 2u);
        EXPECT_EQ(cfg.csg_config[i].slave_comp_group, 0u);
        EXPECT_EQ(cfg.csg_config[i].watch_dog_sob_addr, 0xfc704000u + 4 * i);
    }
    // the narrow 4-SOB groups (sobs 0x7800..0x783c)
    EXPECT_EQ(cfg.csg_config[3].sob_start_id, 0x7818u);
    EXPECT_EQ(cfg.csg_config[3].sob_count, 4u);
    EXPECT_EQ(cfg.csg_config[14].sob_start_id, 0x783cu);
    EXPECT_EQ(cfg.csg_config[15].sob_start_id, 0u);  // unused row

    // SO sets: 16 of them, (sob, monitor) = (0x6800+0x80i, 0x1800+i)
    EXPECT_EQ(cfg.so_sets_count, 16u);
    for (uint32_t i = 0; i < 16; i++) {
        EXPECT_EQ(cfg.so_set_config[i].sob_start_id, 0x6800u + 0x80u * i);
        EXPECT_EQ(cfg.so_set_config[i].mon_id, 0x1800u + i);
    }
    // the 24-TPC engine group the TPC engine config depends on
    EXPECT_EQ(cfg.eng_grp_cfg[1].engine_count_in_group, 24u);
    EXPECT_EQ(cfg.eng_grp_cfg[2].engine_count_in_group, 5u);  // EDMA queues
}

// the ported fill must reproduce a struct the FW would accept (shape only —
// the ids/values differ from any particular capture)
TEST(gaudi_scal_sync, ported_fill_has_the_captured_shape) {
    fwcfg::scheduler_config    cfg{};
    smsync::scheduler_cfg_params p{};
    p.psoc_arc_intr_addr = 0xfcc4b13cu;
    p.csg_config[0].sob_start_id = 0x6400;
    p.csg_config[0].sob_count = 128;
    p.csg_config[0].mon_count = 4;
    p.csg_config[0].mon_group_count = 2;
    p.eng_grp_cfg[1].engine_count_in_group = 24;
    smsync::fill_scheduler_config(cfg, p);

    EXPECT_EQ(cfg.version, fwcfg::ARC_FW_INIT_CONFIG_VER);
    EXPECT_EQ(cfg.psoc_arc_intr_addr, 0xfcc4b13cu);
    EXPECT_EQ(cfg.csg_config[0].sob_start_id, 0x6400u);
    EXPECT_EQ(cfg.csg_config[0].sob_count, 128u);
    EXPECT_EQ(cfg.eng_grp_cfg[1].engine_count_in_group, 24u);
    EXPECT_EQ(cfg.synapse_params.params[0], fwcfg::ARC_FW_GAUDI2_SYNC_SCHEME);
    EXPECT_EQ(cfg.csg_config[1].sob_count, 0u);
}

// payload 80: scal's program for arc 1 is 1192 B and every packet walks
TEST(gaudi_scal_sync, scheduler_program_matches_payload_80) {
    const bringup_program p = smsync::build_scheduler_program(arc1_config());
    EXPECT_EQ(p.size, 1192u);
    const std::vector<pkt> pkts = walk(p);
    ASSERT_FALSE(pkts.empty());
    EXPECT_EQ(pkts.size(), 52u + 3u + 1u + 1u + 40u);

    // the 52-MsgLong monitor head (dcore2's SM: mons 42-53)
    for (unsigned i = 0; i < 52; i++) {
        ASSERT_EQ(pkts[i].op, 0x3) << i;
        EXPECT_GE(pkts[i].addr, 0x1000007FFC500000ull) << i;
        EXPECT_LT(pkts[i].addr, 0x1000007FFC520000ull) << i;
    }
    // base3 points at the ARC's AUX block (DCCM - 0x8000), fence counter reset
    EXPECT_EQ(pkts[52].op, 0x1);
    EXPECT_EQ(pkts[52].d0, 0xFCEA8000u);
    EXPECT_EQ((pkts[52].d1 >> 8) & 0xFFFF, 0xA278);  // cp_msg_base3_lo[4]
    EXPECT_EQ(pkts[53].d0, 0x1000007Fu);
    EXPECT_EQ((pkts[53].d1 >> 8) & 0xFFFF, 0xA28C);  // cp_msg_base3_hi[4]
    EXPECT_EQ(pkts[54].d0, 0u);
    EXPECT_EQ((pkts[54].d1 >> 8) & 0xFFFF, 0xA2F0);  // cp_fence0_cnt[4]
    EXPECT_EQ(pkts[55].op, 0xD);                     // Wait(32,1,0)
    EXPECT_EQ(pkts[55].d0, 0x01000020u);
    EXPECT_EQ(pkts[56].op, 0x8);                     // Fence(0,1,1)
    EXPECT_EQ(pkts[56].d0, 0x00010001u);

    // no barriers anywhere (an eng barrier on a halted ARC stalls the queue)
    for (size_t i = 0; i < pkts.size(); i++) {
        EXPECT_EQ((pkts[i].d1 >> 29) & 0x3, 0u) << "barrier bits in packet " << i;
    }

    // the 32 standard aux writes then the 8 DUP_ENG-tail writes
    struct aw { uint16_t off; uint32_t value; };
    const aw aux[32] = {
        {0x154, 0x10016001}, {0x150, 0x5}, {0x170, 0x00040000},   // HBM0 + slot 1
        {0x134, 0x10016001}, {0x130, 0x5},                          // SRAM
        {0x19C, 0x10016001}, {0x180, 0x5},                          // GP0
        {0x15C, 0x10016001}, {0x158, 0x5}, {0x174, 0},              // HBM1
        {0x164, 0x10016001}, {0x160, 0x5}, {0x178, 0},              // HBM2
        {0x16C, 0x10016001}, {0x168, 0x5}, {0x17C, 0},              // HBM3
        {0x13C, 0xFFF07800}, {0x138, 0x9},                          // PCI aperture
        {0x1A0, 0x10016001}, {0x184, 0x5},                          // GP1
        {0x1A4, 0x10016001}, {0x188, 0x5},                          // GP2
        {0x1A8, 0x10016001}, {0x18C, 0x5},                          // GP3
        {0x1AC, 0x10016001}, {0x190, 0x5},                          // GP4
        {0x1B0, 0x10016001}, {0x194, 0x5},                          // GP5
        {0x114, 0x1},                                               // arc_num (arc 1)
        {0x300, 0xF421A2A0}, {0x304, 0x52000580}, {0x308, 0x50C},   // SP0/1/2
    };
    for (unsigned i = 0; i < 32; i++) {
        SCOPED_TRACE(i);
        const pkt & k = pkts[57 + i];
        EXPECT_EQ(k.op, 0x4);
        EXPECT_EQ(k.d1 & 0xFFFF, aux[i].off);
        EXPECT_EQ((k.d1 >> 22) & 0x3, 3u) << "not sent through cp_msg_base3";
        EXPECT_EQ(k.d0, aux[i].value);
    }
    const aw tail[8] = { {0x10D4, 0x45D8}, {0x10D8, 0x47C8}, {0x10DC, 0x47D8}, {0x10F4, 0x4C98},
                         {0x1208, 0x7},    {0x120C, 0x1},    {0x12E0, 0x588}, {0x12E4, 0x580} };
    for (unsigned i = 0; i < 8; i++) {
        const pkt & k = pkts[89 + i];
        EXPECT_EQ(k.op, 0x4);
        EXPECT_EQ(k.d1 & 0xFFFF, tail[i].off);
        EXPECT_EQ(k.d0, tail[i].value);
    }
}

// a scheduler program must NOT seed cp_msg_base2 (scal's farm programs only
// program base3) — the difference from the engine program shape
TEST(gaudi_scal_sync, scheduler_program_has_no_base2_seeding) {
    core_config c = arc1_config();
    c.stages      = CFG_STAGE_ALL;
    const bringup_program engine = scal_init_build_config_program(c);  // 376 B, seeds base2
    c.stages = CFG_STAGE_ALL & ~(uint32_t) CFG_STAGE_BASE2;
    const bringup_program no_base2 = scal_init_build_config_program(c);  // 296 B
    EXPECT_EQ(engine.size, 376u);
    EXPECT_EQ(no_base2.size, 296u);
    // the scheduler program = captured head (832) + core program (296) + tail (64)
    EXPECT_EQ(smsync::build_scheduler_program(arc1_config()).size, 832u + 296u + 64u);
}

// CQ config: counter layout and the register sequence scal writes
TEST(gaudi_scal_sync, cq_program_shape) {
    // the counter for (dcore, cq) sits at (cq + dcore*64)*8 — scal's formula
    EXPECT_EQ(smsync::cq_counter_addr(0x1000, 0, 0), 0x1000u);
    EXPECT_EQ(smsync::cq_counter_addr(0x1000, 3, 24), 0x1000u + (24 + 192) * 8);

    const uint64_t buf = 0x1001600150000000ull;
    const bringup_program p = smsync::build_cq_program(3, 24, 1, buf);
    EXPECT_EQ(p.size, 5u * 16u);  // 5 MsgLongs without MSIX
    const std::vector<pkt> pkts = walk(p);
    ASSERT_EQ(pkts.size(), 5u);
    const uint64_t base = sm_glbl::glbl_base(3);
    const uint64_t ctr  = smsync::cq_counter_addr(buf, 3, 24);
    EXPECT_EQ(pkts[0].addr, base + sm_glbl::CQ_BASE_ADDR_L + 4 * 24);
    EXPECT_EQ(pkts[0].d0, (uint32_t) ctr);
    EXPECT_EQ(pkts[1].addr, base + sm_glbl::CQ_BASE_ADDR_H + 4 * 24);
    EXPECT_EQ(pkts[1].d0, (uint32_t) (ctr >> 32));
    EXPECT_EQ(pkts[2].addr, base + sm_glbl::CQ_SIZE_LOG2 + 4 * 24);
    EXPECT_EQ(pkts[2].d0, sm_glbl::CQ_SIZE_LOG2_VAL);
    EXPECT_EQ(pkts[3].addr, base + sm_glbl::CQ_INC_MODE + 4 * 24);
    EXPECT_EQ(pkts[3].d0, 0u);
    EXPECT_EQ(pkts[4].d0, 1u);

    const bringup_program m = smsync::build_cq_program(1, 0, 1, buf, /*msix*/ true, 0x30);
    EXPECT_EQ(m.size, 8u * 16u);  // + doorbell address l/h + interrupt id
}

// scal's captured CQ shape (§20): only the CQs its completion groups name are
// configured, with per-CQ ISR ids, and CQs without an ISR get no LBW doorbell
TEST(gaudi_scal_sync, scal_cq_shape_matches_the_capture) {
    uint32_t n = 0;
    const smsync::cq_slot * d1 = smsync::scal_cq_shape(1, &n);
    ASSERT_NE(d1, nullptr);
    EXPECT_EQ(n, 8u);
    EXPECT_EQ(d1[0].intid, -1);
    EXPECT_EQ(d1[4].intid, 0x30);
    EXPECT_EQ(d1[7].intid, 0x33);
    const smsync::cq_slot * d2 = smsync::scal_cq_shape(2, &n);
    ASSERT_NE(d2, nullptr);
    EXPECT_EQ(n, 16u);
    EXPECT_EQ(d2[0].intid, 0x44);
    EXPECT_EQ(d2[15].intid, 0x53);
    const smsync::cq_slot * d3 = smsync::scal_cq_shape(3, &n);
    ASSERT_NE(d3, nullptr);
    EXPECT_EQ(n, 31u);
    EXPECT_EQ(d3[0].cq, 0u);
    EXPECT_EQ(d3[0].intid, 0x34);
    EXPECT_EQ(d3[1].intid, -1);  // odd CQs carry no ISR
    EXPECT_EQ(d3[30].cq, 30u);
    EXPECT_EQ(d3[30].intid, 0x43);
    EXPECT_EQ(smsync::scal_cq_shape(0, &n), nullptr);

    // the built program touches exactly the configured CQs, in scal's order
    const uint64_t         buf  = 0x1001600150000000ull;
    const bringup_program  p    = smsync::build_cq_program_scal(1, buf);
    const std::vector<pkt> pkts = walk(p);
    ASSERT_EQ(pkts.size(), 4u * 5u + 4u * 8u);  // 4 CQs w/o ISR, 4 with
    const uint64_t base = sm_glbl::glbl_base(1);
    EXPECT_EQ(pkts[0].addr, base + sm_glbl::CQ_BASE_ADDR_L);
    EXPECT_EQ(pkts[20].addr, base + sm_glbl::CQ_BASE_ADDR_L + 4 * 4);
    EXPECT_EQ(pkts[20].d0, (uint32_t) smsync::cq_counter_addr(buf, 1, 4));  // dcore term present
    // CQ 4 is the first with a doorbell: its intid write is the 6th of its block
    EXPECT_EQ(pkts[20 + 5].addr, base + sm_glbl::LBW_DATA + 4 * 4);
    EXPECT_EQ(pkts[20 + 5].d0, 0x30u);
}

// one completion-group monitor set, byte-checked against payload 6's first
// group (dcore3: long-SO 0x1700, SOB 0, mons 16-19, cq 0, mon_index 0)
TEST(gaudi_scal_sync, comp_group_matches_payload_6) {
    cb::builder b;
    smsync::comp_group g;
    g.dcore            = 3;
    g.sob_id           = 0x400;
    g.mon_base         = 16;
    g.cq_id            = 0;
    g.long_sob_id      = 0x5C0;   // captured SOB index (objs + 0x1700 bytes)
    // ARC0 DCCM (farm) — sched_dccm is the 32-bit SM-payload address, so the
    // low half of the 0x1000007FFCE90000 aperture VA is what lands in the packet
    g.sched_dccm       = (uint32_t) 0x1000007FFCE90000ull;
    g.comp_group_index = 0;
    g.mon_index        = 0;
    g.with_isr         = true;  // the captured group wires the MSIX doorbell
    smsync::emit_comp_group_monitors(b, g);

    bringup_program prog = {};
    memcpy(prog.bytes, b.bytes().data(), b.bytes().size());
    prog.size = (uint32_t) b.bytes().size();
    const std::vector<pkt> pkts = walk(prog);
    ASSERT_EQ(pkts.size(), 2u + 4u * 4u + 1u);

    const uint64_t objs = sm_glbl::objs_base(3);
    // long-SO reset + the force-order SOB set (the capture writes the long SO
    // at objs+0x1700 bytes = SOB 0x5C0, and the group's first SOB at 0x1000)
    EXPECT_EQ(pkts[0].addr, objs + 0x5C0 * 4);
    EXPECT_EQ(pkts[0].d0, 0x01000000u);
    EXPECT_EQ(pkts[1].addr, objs + 0x400 * 4);  // the group's first SOB
    EXPECT_EQ(pkts[1].d0, 1u);
    // master monitor 16: config 0x60, payload = long-SO address, data = long++
    EXPECT_EQ(pkts[2].addr, objs + sm_objs::MON_CONFIG_0 + 16 * 4);
    EXPECT_EQ(pkts[2].d0, 0x60u);
    EXPECT_EQ(pkts[3].addr, objs + sm_objs::MON_PAY_ADDRH_0 + 16 * 4);
    EXPECT_EQ(pkts[3].d0, 0x1000007Fu);
    EXPECT_EQ(pkts[4].addr, objs + sm_objs::MON_PAY_ADDRL_0 + 16 * 4);
    EXPECT_EQ(pkts[4].d0, 0xFC701700u);
    EXPECT_EQ(pkts[5].addr, objs + sm_objs::MON_PAY_DATA_0 + 16 * 4);
    EXPECT_EQ(pkts[5].d0, 0x81000001u);
    // CQ monitor 17: payload address = the CQ id (0), data 1
    EXPECT_EQ(pkts[6].d0, 0x110u);
    EXPECT_EQ(pkts[7].d0, 0u);
    EXPECT_EQ(pkts[8].d0, 0u);
    EXPECT_EQ(pkts[9].d0, 1u);
    // in-order monitor 18: increments the next SOB of the group (0x401)
    EXPECT_EQ(pkts[12].addr, objs + sm_objs::MON_PAY_ADDRL_0 + 18 * 4);
    EXPECT_EQ(pkts[12].d0, 0xFC701004u);
    EXPECT_EQ(pkts[13].d0, 0x80000001u);
    // scheduler notification 19: the DCCM queue push register of ARC0
    EXPECT_EQ(pkts[16].addr, objs + sm_objs::MON_PAY_ADDRL_0 + 19 * 4);
    EXPECT_EQ(pkts[16].d0, 0xFCE88580u);  // ARC0 AUX + dccm_queue_push_reg[0]
    EXPECT_EQ(pkts[17].d0, 0x00060401u);
    // the master arm at CMAX, equality on the group's first SOB. The capture
    // shows the *same* formula armed with equality on SOB 0x401: sid 0x80, mask 0xFD
    EXPECT_EQ(pkts[18].addr, objs + sm_objs::MON_ARM_0 + 16 * 4);
    EXPECT_EQ(pkts[18].d0, sm_objs::mon_arm_for_sob(0x400, sm_objs::COMP_SYNC_GROUP_CMAX_TARGET, true));
    EXPECT_EQ(sm_objs::mon_arm_word(0x80, 0xFD, true, 0x4000), 0x8001FD80u);  // captured
}

// qid -> dcore, the SM-reachability rule the environment has to respect
TEST(gaudi_scal_sync, qid_dcore_mapping) {
    EXPECT_EQ(gaudi2_qid_dcore(0), 4u);    // PDMA: global
    EXPECT_EQ(gaudi2_qid_dcore(20), 0u);
    EXPECT_EQ(gaudi2_qid_dcore(60), 1u);
    EXPECT_EQ(gaudi2_qid_dcore(64), 1u);
    EXPECT_EQ(gaudi2_qid_dcore(96), 2u);
    EXPECT_EQ(gaudi2_qid_dcore(128), 3u);  // dcore3 MME (scheduler arc 5)
    EXPECT_EQ(gaudi2_qid_dcore(132), 3u);
    // and the scheduler qid table the rung uses
    EXPECT_EQ(GAUDI2_QID_SCHED_ARCFARM_0, 60u);
    EXPECT_EQ(GAUDI2_QID_SCHED_ARCFARM_1, 64u);
    EXPECT_EQ(GAUDI2_QID_SCHED_ARCFARM_3, 72u);
    EXPECT_EQ(GAUDI2_QID_SCHED_DCORE1_MME, 56u);
    EXPECT_EQ(GAUDI2_QID_SCHED_DCORE3_MME, 128u);
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(56), CPU_ID_SCHED_ARC4);
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(64), CPU_ID_TPC_QMAN_ARC0 + 7);  // dcore1/tpc1
    EXPECT_EQ(gaudi2_queue_to_arc_cpu(128), CPU_ID_SCHED_ARC5);
}

// the DCCM table now covers every core the bring-up path can target
TEST(gaudi_scal_sync, dccm_block_table) {
    EXPECT_EQ(scal_init_dccm_block(4), 0x1000007FFC2C0000ull);  // dcore1 MME scheduler
    EXPECT_EQ(scal_init_dccm_block(5), 0x1000007FFC6C0000ull);  // dcore3 MME scheduler
    EXPECT_EQ(scal_init_dccm_block(12), 0x1000007FFC200000ull); // dcore1/tpc0
    EXPECT_EQ(scal_init_dccm_block(17), 0x1000007FFC250000ull); // dcore1/tpc5
    EXPECT_EQ(scal_init_dccm_block(24), 0x1000007FFC600000ull); // dcore3/tpc0
    EXPECT_EQ(scal_init_dccm_block(29), 0x1000007FFC650000ull); // dcore3/tpc5
    EXPECT_EQ(scal_init_dccm_block(30), 0x1000007FFC060000ull); // the 25th TPC
    EXPECT_EQ(scal_init_dccm_block(32), 0x1000007FFC4C0000ull); // dcore2 MME
}

// the NOP kernel blob is scal's synthesized 288-byte 4xNOP/HALT/4xNOP
TEST(gaudi_scal_sync, nop_kernel_blob) {
    uint8_t blob[TPC_NOP_KERNEL_BYTES];
    scal_init_build_nop_kernel(blob);
    EXPECT_EQ(blob[0], 0x3f);   // NOP sequence opcode
    EXPECT_EQ(blob[4 * 32], 0x20);  // HALT sequence
    EXPECT_EQ(blob[8 * 32 - 4], 0x00);
    // each 32-byte sequence carries the same trailer
    EXPECT_EQ(blob[14], 0x80);
    EXPECT_EQ(blob[14 + 4 * 32], 0x80);
}

// all six schedulers' captured programs and configs are present (scal brings
// them all up in one RUN)
TEST(gaudi_scal_sync, captured_programs_and_configs_cover_all_six_arcs) {
    const uint32_t expect_bytes[6] = { 3584, 1192, 736, 936, 2456, 1656 };
    for (uint32_t arc = 0; arc < 6; arc++) {
        SCOPED_TRACE(arc);
        const std::vector<uint8_t> & prog = smsync::scal_scheduler_program(arc);
        ASSERT_FALSE(prog.empty());
        EXPECT_EQ(prog.size(), expect_bytes[arc]);

        uint8_t blob[smsync::SCHEDULER_CONFIG_BYTES];
        ASSERT_TRUE(smsync::fill_scheduler_config_ref(blob, sizeof(blob), arc));
        fwcfg::scheduler_config cfg;
        memcpy(&cfg, blob, sizeof(cfg));
        EXPECT_EQ(cfg.version, fwcfg::ARC_FW_INIT_CONFIG_VER);
        EXPECT_EQ(cfg.psoc_arc_intr_addr, 0xfcc4b13cu);
        EXPECT_EQ(cfg.synapse_params.params[0], fwcfg::ARC_FW_GAUDI2_SYNC_SCHEME);
    }
    EXPECT_TRUE(smsync::scal_scheduler_program(6).empty());
    uint8_t blob[smsync::SCHEDULER_CONFIG_BYTES];
    EXPECT_FALSE(smsync::fill_scheduler_config_ref(blob, sizeof(blob), 6));

    // the two MME slaves' configs are the scale-up ones (4 slave csgs like
    // arc 1), the master's 15 csgs are arc 0's
    uint8_t blob0[smsync::SCHEDULER_CONFIG_BYTES];
    uint8_t blob4[smsync::SCHEDULER_CONFIG_BYTES];
    ASSERT_TRUE(smsync::fill_scheduler_config_ref(blob0, sizeof(blob0), 0));
    ASSERT_TRUE(smsync::fill_scheduler_config_ref(blob4, sizeof(blob4), 4));
    EXPECT_NE(0, memcmp(blob0, blob4, sizeof(blob0)));
}
