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

// vendor/scal/gaudi2_fw_config.h — the per-core configuration the production
// ARC firmware reads at post-init (plan §H4 M3b). Vendored field-for-field from
// qman_fw/engines-arc/include/gaudi2_arc_host_packets.h (MIT), which is the
// same header that defines sched_registers_t in gaudi2_stream_pkts.h.
//
// The host writes one of these structs into ARC-reachable memory and hands the
// ARC its 32-bit address + size through the scheduler/engine AUX scratchpads
// (SP1/SP2). Field semantics are documented at the source; this header only
// pins layout, so a size/shape mismatch is a compile error rather than a
// firmware assert on the card.
//
// Layout evidence: h3-oracle-notes §14; the reference writer is
// Scal_Gaudi2::configSchedulers/configEngines (scal_init_gaudi2.cpp).

#pragma once

#include <cstdint>

namespace ggml::gaudi::fwcfg {

constexpr uint32_t ARC_FW_INIT_CONFIG_VER = 0x1A;  // same value as the image metadata

// SO-set / completion-group geometry (host_packets.h)
constexpr uint32_t SO_SET_COUNT            = 16;
constexpr uint32_t NUM_SOS_PER_SO_SET      = 128;
constexpr uint32_t COMP_SYNC_GROUP_COUNT   = 16;
constexpr uint32_t COMP_SYNC_GROUP_MAX_MON_GROUP_COUNT = 4;
constexpr uint32_t QMAN_ENGINE_GROUP_TYPE_COUNT = 16;
constexpr uint32_t DCCM_QUEUE_COUNT        = 5;
constexpr uint32_t ARC_FW_SYNAPSE_CONFIG_DWORDS = 16;  // ARC_FW_SYNAPSE_CONFIG_SIZE, in dwords
constexpr uint32_t SCHED_ARC_VIRTUAL_SOB_INDEX_COUNT = 5;
constexpr uint32_t SCHED_CMPT_ENG_SYNC_SCHEME_MON_COUNT = 4;
constexpr uint32_t SCHED_CMPT_ENG_B2B_MON_COUNT         = 1;
constexpr uint32_t SCHED_CMPT_ENG_SYNC_SCHEME_DBG_MON_COUNT = 4;

// arc_fw_sync_scheme_t
constexpr uint32_t ARC_FW_LEGACY_SYNC_SCHEME = 0;
constexpr uint32_t ARC_FW_GAUDI2_SYNC_SCHEME = 1;

// scal_illegal_index: written for fields that must be ignored
constexpr uint32_t FWCFG_ILLEGAL_INDEX = 0xFFFFFFFFu;

// virtual SOB index of the TPC cluster (gaudi2_arc_common_packets.h)
constexpr uint32_t VIRTUAL_SOB_INDEX_TPC = 0;

// scal.h ScalComputeGroups
constexpr uint32_t SCAL_TPC_COMPUTE_GROUP = 1;

struct arc_fw_synapse_config {
    uint32_t params[ARC_FW_SYNAPSE_CONFIG_DWORDS];  // [0] = sync_scheme_mode
};

struct comp_sync_group_config {
    uint32_t sob_start_id;
    uint32_t sob_count;
    uint32_t credit_sync_sob_id_base;
    uint32_t mon_count;
    uint32_t mon_group_count;
    uint32_t slave_comp_group;
    uint32_t in_order_completion;
    uint32_t in_order_monitor_offset;
    uint32_t num_slaves;
    uint32_t watch_dog_sob_addr;
};
static_assert(sizeof(comp_sync_group_config) == 40, "comp_sync_group_config is 10 dwords");

struct so_set_entry {
    uint32_t sob_start_id;
    uint32_t mon_id;
};
static_assert(sizeof(so_set_entry) == 8, "so_set entry is 2 dwords");

struct sched_engine_group_config {
    uint32_t engine_count_in_group;
    uint32_t eng_resp_sob_start_id;
    uint32_t eng_resp_mon_id;
    uint32_t dup_trans_data_q_addr;
    uint32_t dup_mask_addr;
    uint32_t sec_dup_trans_data_q_addr;
    uint32_t sec_dup_mask_addr;
};
static_assert(sizeof(sched_engine_group_config) == 28, "sched_engine_group_config is 7 dwords");

// The scheduler reads this at post-init (1292 bytes: 4 + 640 + 4 + 128 + 448 + 4 + 64).
struct scheduler_config {
    uint32_t                  version;
    comp_sync_group_config    csg_config[COMP_SYNC_GROUP_COUNT];
    uint32_t                  so_sets_count;
    so_set_entry              so_set_config[SO_SET_COUNT];
    sched_engine_group_config eng_grp_cfg[QMAN_ENGINE_GROUP_TYPE_COUNT];
    uint32_t                  psoc_arc_intr_addr;
    arc_fw_synapse_config     synapse_params;
};
static_assert(sizeof(scheduler_config) == 1292, "scheduler_config layout drifted");

struct engine_resp_sob_set_config {
    uint32_t sob_start_id;  // two SOBs per queue are used from here
};

// engine_config_t from gaudi2_arc_host_packets.h
struct engine_config {
    uint32_t version;
    uint32_t soset_pool_start_sob_id;
    uint32_t mon_start_id;
    uint32_t soset_dbg_mon_start_id;
    uint32_t b2b_mon_id;
    uint32_t tpc_nop_kernel_addr_lo;
    uint32_t tpc_nop_kernel_addr_hi;
    uint32_t dccm_queue_count;
    engine_resp_sob_set_config eng_resp_config[DCCM_QUEUE_COUNT];
    uint32_t engine_count_in_asic[SCHED_ARC_VIRTUAL_SOB_INDEX_COUNT];
    uint32_t engine_index;
    uint32_t num_engines_in_group;
    uint32_t cmpt_csg_sob_id_base;
    uint32_t cmpt_csg_sob_id_count;
    uint32_t sfg_sob_base_id;
    uint32_t sfg_sob_per_stream;
    uint32_t psoc_arc_intr_addr;
    arc_fw_synapse_config synapse_params;
    uint32_t nic_edma_pm_cpu_id;
    uint32_t nic_edma_sm_cpu_id;
    uint32_t nic_edma_sl_cpu_id;
};
static_assert(sizeof(engine_config) == 176, "engine_config layout drifted");

}  // namespace ggml::gaudi::fwcfg
