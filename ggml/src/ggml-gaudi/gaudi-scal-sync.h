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

// gaudi-scal-sync.h — the sync-manager environment the production firmware
// needs before any ARC core can leave halt (plan §H4 M4, ported from scal's
// configureSMs). Three parts:
//
//   1. one id allocator for the SM pools — the pools are device-global, so
//      every consumer in the process (the completion DB, the bring-up rungs)
//      must take its sob/mon/cq/interrupt slots from here;
//   2. the CQ + monitor register programming (configureCQs /
//      configureMonitors) as pure builders — the register addresses are
//      absolute, so the submitting QMAN only matters for SM reachability
//      (§17.2: a QMAN messages its own dcore's SM);
//   3. the scheduler half: scheduler_config (the port of fillSchedulerConfigs
//      plus scal's own captured blob as the reference) and the scheduler
//      core-config program, replayed around the captured per-cluster head and
//      dup-eng tail of scal's arc-1 program.
//
// Everything here is byte-checked against the CB-oracle capture of a real scal
// init (h3-oracle-notes.md §18). GNU/Clang only, like gaudi-cb.cpp.

#pragma once

#include "gaudi-cb.h"
#include "gaudi-hlthunk-shim.h"
#include "gaudi-scal-init.h"

#include "vendor/asic_reg/gaudi2/qman_arc_aux_regs.h"
#include "vendor/asic_reg/gaudi2/sob_glbl_regs.h"
#include "vendor/asic_reg/gaudi2/sob_objs_regs.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ggml::gaudi::smsync {

// ---------------------------------------------------------------------------
// SM id allocator
// ---------------------------------------------------------------------------

// consecutive ids in one dcore's pools (base + slot)
struct sm_id_range {
    uint32_t sob   = 0;
    uint32_t mon   = 0;
    uint32_t cq    = 0;
    uint32_t intid = 0;  // hw_ip interrupt pool, not an SM pool — same slotting
};

class sm_ids {
  public:
    // process-wide: the pools are device-global and shared across our fds
    static sm_ids & instance();

    // query first-available ids for `dcore` once (driver ioctls; hw_ip
    // supplies the interrupt-id base, which is a device pool, not an SM one)
    bool ensure(int fd, uint32_t dcore, const hlthunk_hw_ip_info * hw_ip = nullptr,
                std::string * err = nullptr);

    // hand out the next `n` consecutive slots (n > 1 reserves a range; the
    // returned range is the first slot)
    sm_id_range acquire(uint32_t dcore, uint32_t n = 1);

    sm_id_range first(uint32_t dcore) const;
    uint32_t    used(uint32_t dcore) const;

  private:
    struct dcore_pools {
        bool        init  = false;
        uint32_t    next  = 0;
        sm_id_range first{};
    };
    dcore_pools pools_[4];
};

// ---------------------------------------------------------------------------
// configureCQs — point completion queues at real memory
// ---------------------------------------------------------------------------

// scal's counter layout: one buffer, per-cq offset (cq + dcore*64) * 8 — the
// dcore term is why a 4-dcore buffer needs 2 KB
inline uint64_t cq_counter_addr(uint64_t counter_buffer_va, uint32_t dcore, uint32_t cq_id) {
    return counter_buffer_va + (uint64_t) (cq_id + dcore * sm_glbl::CQS_PER_SM) * 8;
}

// one CQ: base address l/h, size_log2, [MSIX doorbell + interrupt id],
// inc_mode 0 -> 1 (32-bit mode zeroes the counter, then 64-bit increments).
// `counter_va` is the exact address of this CQ's 8-byte counter (for the
// scal layout, pass cq_counter_addr(buffer, dcore, cq)).
void emit_cq_config(cb::builder & b, uint32_t dcore, uint32_t cq_id, uint64_t counter_va,
                    bool with_msix, uint32_t intid);

// CQs [cq_first, cq_first + cq_count) of `dcore`, scal's configureCQs shape
// (counters at the cq_counter_addr layout inside `counter_buffer_va`)
bringup_program build_cq_program(uint32_t dcore, uint32_t cq_first, uint32_t cq_count,
                                 uint64_t counter_buffer_va, bool with_msix = false,
                                 uint32_t intid = 0);

// scal's captured configureCQs shape (the CB oracle's payloads 1/2/4/8, §20):
// the CQs its completion groups actually name. Only these slots are
// configured; every other CQ is left at reset defaults (base 0, size_log2 8,
// inc_mode 0, no LBW doorbell) — exactly as scal leaves them.
//   dcore1: CQs 0-7,  ISR 0x30-0x33 on CQs 4-7
//   dcore2: CQs 0-15, ISR 0x44-0x53 on all
//   dcore3: CQs 0-30, ISR on the even CQs, 0x34 + cq/2
struct cq_slot {
    uint32_t cq;
    int32_t  intid;  // < 0: no LBW doorbell for this CQ
};
const cq_slot * scal_cq_shape(uint32_t dcore, uint32_t * count);

// the same, built with our counter buffer (counter addresses differ from
// scal's by design; the register *shape* is what the FW sees)
bringup_program build_cq_program_scal(uint32_t dcore, uint64_t counter_buffer_va);

// ---------------------------------------------------------------------------
// configureMonitors — long-form MsgLong monitor programming
// ---------------------------------------------------------------------------

// absolute register addresses (dcore's OBJS block)
inline uint64_t sob_addr(uint32_t dcore, uint32_t sob_id) {
    return sm_glbl::objs_base(dcore) + sm_objs::SOB_OBJ_0 + (uint64_t) sob_id * 4;
}
enum class mon_reg : uint32_t {
    pay_addrl = sm_objs::MON_PAY_ADDRL_0,
    pay_addrh = sm_objs::MON_PAY_ADDRH_0,
    pay_data  = sm_objs::MON_PAY_DATA_0,
    arm       = sm_objs::MON_ARM_0,
    config    = sm_objs::MON_CONFIG_0,
};
inline uint64_t mon_addr(uint32_t dcore, uint32_t mon_id, mon_reg r) {
    return sm_glbl::objs_base(dcore) + (uint32_t) r + (uint64_t) mon_id * 4;
}

// one monitor, scal's configureOneMonitor order: config, payload addr hi, lo,
// data (Monitor::configure — the arm is separate). `bar` is the packet barrier
// for the four writes: scal emits none, the vendor's runtime wait CB carries
// REGISTER|MESSAGE (eng_msg) — the S26 fence carrier exposes it as an A/B.
struct monitor_desc {
    uint32_t dcore       = 0;
    uint32_t mon_id      = 0;
    uint32_t config      = 0;  // sm_objs::mon_config_word(...)
    uint64_t payload_addr = 0; // full address, or the CQ id when cq-targeted
    uint32_t payload_data = 0;
};
// `vendor_order` reproduces Synapse CommandBufferPktGenerator::generateWaitCommand
// byte for byte: payload LOW then HIGH, then data, and NO config write at all
// (the vendor never programs mon_config on the wait path — the register keeps
// whatever the previous user left, i.e. 0). The default is scal's
// Monitor::configure order.
void emit_monitor(cb::builder & b, const monitor_desc & m,
                  cb::barrier bar = cb::barrier::none, bool vendor_order = false);

// one completion-group monitor set — scal's configureMonitors for the
// 4-monitor shape the capture shows (master + CQ + in-order + scheduler
// notification; HCL slave sets are out of scope, plan §Out of scope):
//
//   long-SO reset; force-order SOB set; master (increments the long SO when
//   the group's SOB count is reached); CQ monitor (counter++); in-order
//   monitor (increments the next SOB); scheduler notification (writes
//   sched_mon_exp_comp_fence_t into the scheduler's DCCM push register); arm.
struct comp_group {
    uint32_t dcore            = 0;   // SM the monitors live on
    uint32_t sob_id           = 0;   // watched SOB (SM-local)
    uint32_t mon_base         = 0;   // master monitor; set = base .. base+3
    uint32_t cq_id            = 0;   // the CQ the CQ monitor bumps
    uint32_t long_sob_id      = 0;   // the long SO the master increments
    uint32_t sched_dccm       = 0;   // scheduler ARC's DCCM block VA (farm or MME slave)
    uint32_t comp_group_index = 0;   // cq->idxInScheduler
    uint32_t mon_index        = 0;   // mIdx within the group
    uint32_t master_writes    = 4;   // wr_num+1 in the master's config word
    bool     with_isr         = false;
};
void emit_comp_group_monitors(cb::builder & b, const comp_group & g);

// the scheduler-notification payload target: the farm ARC's AUX block sits
// 0x8000 below its DCCM; the push register is the 1st DCCM queue
inline uint64_t sched_notify_addr(uint64_t sched_dccm) {
    return sched_dccm - 0x8000 + qman_arc_aux::DCCM_QUEUE_PUSH_REG;
}

// ---------------------------------------------------------------------------
// the completion value an S26 launch writes into its queue's ordering SOB
// ---------------------------------------------------------------------------
//
// A launch's descriptor carries `desc.so.message = (generation << 8) | index`,
// where index counts the launches pushed on that queue this pass and the
// consumer's arm targets the *last* index, so `>=` means "every partition of
// the producer retired". Both fields are exactly as wide as the hardware:
//   * index: 8 bits, so a queue may push at most 256 launches (indices 0..255)
//     before `(n - 1) & 0xFF` aliases an earlier launch of the same pass;
//   * generation: 7 bits, 1..127 (0 is never written), so the arm's `>=`
//     compare would be satisfied by the previous cycle's 127 as soon as the
//     counter returns to 1 unless the SOB is reset at the wrap.
// These are pure arithmetic on purpose: the host launcher test pins them
// without a device (tests/test-gaudi-launch-hlthunk.cpp).
constexpr uint32_t FENCE_GENERATIONS     = 127;   // 7-bit field, values 1..127
constexpr uint32_t FENCE_SO_INDEX_LIMIT  = 256;   // 8-bit field: indices 0..255

// the generation a pass with this (0-based) index writes; the wrap is when a
// pass's generation restarts at 1 after a non-zero pass count
inline uint32_t fence_generation(uint64_t pass) { return (uint32_t) (pass % FENCE_GENERATIONS) + 1u; }
inline bool fence_generation_wrap(uint64_t pass) {
    return pass != 0 && pass % FENCE_GENERATIONS == 0;
}

// `launches` is the number of launches a producer queue pushed this pass; the
// arm target is launches - 1, which must fit the 8-bit index.
inline bool fence_index_fits(uint32_t launches) {
    return launches >= 1 && launches <= FENCE_SO_INDEX_LIMIT;
}

inline uint32_t fence_so_value(uint32_t generation, uint32_t index) {
    return ((generation & 0x7Fu) << 8) | (index & 0xFFu);
}

// ---------------------------------------------------------------------------
// the captured sync-manager monitor environment (configureMonitors)
// ---------------------------------------------------------------------------

struct sm_replay_pair {
    uint64_t addr;
    uint32_t value;
};

// one captured program: the qid scal submitted it on plus its writes
// TODO(h888): the pointer+count pair is a non-owning view; a const
// std::vector<sm_replay_pair> * would be the STL form (C++17 -- no std::span).
struct sm_replay_program {
    uint32_t            qid;
    const sm_replay_pair * pairs;
    uint32_t            count;
};

// the four captured configureMonitors workloads (qids 56/60/72/96)
const sm_replay_program * scal_sm_replay(uint32_t * n);

// one program as a MsgLong stream (no barriers, like everything scal submits)
std::vector<uint8_t> build_sm_replay_program(const sm_replay_program & p);

// scal's captured core-config program for a scheduler arc (arc 0 today); an
// empty vector means no capture - synthesize with build_scheduler_program
const std::vector<uint8_t> & scal_scheduler_program(uint32_t sched_arc);

// replay a captured program, substituting only our pool/aperture/scratchpad
// values (the DUP_ENG tail and monitor head stay scal's)
bringup_program build_scheduler_program_replay(const uint8_t * bytes, uint32_t size,
                                               const core_config & c);

// ---------------------------------------------------------------------------
// scheduler config (configSchedulers)
// ---------------------------------------------------------------------------

// what scal registers in SP2 for every scheduler core (our struct matches it
// byte-for-byte, so no zero-padding dance like the engine's 252 B)
constexpr uint32_t SCHEDULER_CONFIG_BYTES = sizeof(fwcfg::scheduler_config);

struct scheduler_cfg_params {
    // per completion group (csg_config[i]): scal's formulas, ids carry their
    // per-SM term (sob + 8192*dcore, mon + 2048*dcore)
    struct csg {
        uint32_t sob_start_id = 0;
        uint32_t sob_count    = 0;
        uint32_t mon_count    = 0;
        uint32_t mon_group_count = 0;
        uint32_t slave_comp_group = 0;
        uint32_t in_order_completion = 0;
        uint32_t in_order_monitor_offset = 0;
        uint32_t credit_sync_sob_id_base = 0;
    };
    csg csg_config[fwcfg::COMP_SYNC_GROUP_COUNT];

    uint32_t so_sets_count = 0;
    struct so_set {
        uint32_t sob_start_id = 0;
        uint32_t mon_id       = 0;
    };
    so_set so_set_config[fwcfg::SO_SET_COUNT];

    struct eng_grp {
        uint32_t engine_count_in_group = 0;
        uint32_t dup_trans_data_q_addr = 0;  // LBU-stamped dup address
    };
    eng_grp eng_grp_cfg[fwcfg::QMAN_ENGINE_GROUP_TYPE_COUNT];

    uint32_t psoc_arc_intr_addr = 0;
    // synapse_params[0] = sync scheme (ARC_FW_GAUDI2_SYNC_SCHEME for this FW)
    uint32_t sync_scheme = fwcfg::ARC_FW_GAUDI2_SYNC_SCHEME;
};

void fill_scheduler_config(fwcfg::scheduler_config & cfg, const scheduler_cfg_params & p);

// scal's own scheduler_config for arc 1 (scaleout_receive), captured with the
// CB oracle (oracle-notes §18): the only blob the box's FW has run with.
bool fill_scheduler_config_ref(uint8_t * dst, uint32_t size, uint32_t sched_arc = 1);

// ---------------------------------------------------------------------------
// the scheduler core-config program (payload 80, arc 1)
// ---------------------------------------------------------------------------

// scal's program for a farm scheduler is the standard core-config program
// (base3 = DCCM - 0x8000, Wait/Fence, the region/arc_num/SP writes — NO base2
// seeding) wrapped in a per-cluster monitor head (52 MsgLongs into dcore2's
// SM) and a dup-eng tail (8 MsgShorts into the ARC's DUP_ENG block). The
// head/tail are pure register writes, so they are replayed from the capture;
// the knobs below let a card run bisect them off.
// `captured_tail` replays the arc-1 capture's monitor head and dup-eng tail;
// other schedulers get the plain core program
bringup_program build_scheduler_program(const core_config & c, bool captured_tail = true);

// the captured head is ~832 B and the tail 64 B; both fit the 4 KB program
constexpr uint32_t SCHED_HEAD_BYTES = 832;
constexpr uint32_t SCHED_TAIL_BYTES = 64;

} // namespace ggml::gaudi::smsync
