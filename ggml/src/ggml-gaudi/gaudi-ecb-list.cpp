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

// gaudi-ecb-list.cpp — see gaudi-ecb-list.h for the wire shapes.

#include "gaudi-ecb-list.h"

#include <cstring>

namespace ggml::gaudi::ecb {

namespace {

void put_u32(uint8_t * p, uint32_t offset, uint32_t value) {
    memcpy(p + offset, &value, sizeof(value));
}

// A trailing NOP that pads the rest of the chunk: 4 bytes of header plus
// `pad_dwords` dwords of payload (eng_arc_cmd_nop_t.padding). h340: the
// chunk-terminating NOP of a 256-B list carries switch_cq; the shipped
// one-chunk call sites leave it false, so their bytes are unchanged.
void put_pad_nop(uint8_t * p, uint32_t offset, uint32_t chunk_end, bool switch_cq = false) {
    const uint32_t remaining = chunk_end - offset;
    const uint32_t pad_dwords = (remaining - 4) / 4;
    put_u32(p, offset, ecb_nop_word(pad_dwords, switch_cq, /*dma_completion=*/0, /*yield=*/false));
}

}  // namespace

uint32_t build_static_ecb_list(uint8_t * out, uint32_t out_capacity, const static_desc * descs, uint32_t n_descs,
                               uint32_t opcode) {
    const uint32_t total = static_list_size(n_descs);
    if (out == nullptr || total == 0 || out_capacity < total || (n_descs > 0 && descs == nullptr)) {
        return 0;
    }

    memset(out, 0, total);

    // LIST_SIZE first: total list bytes including this command, start of a
    // new topology, yield on list end (reference: createSingleValidEcbList).
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/true));

    uint32_t off = 4;
    for (uint32_t i = 0; i < n_descs; i++) {
        ecb_write_static_desc(out + off, descs[i].cpu_index, descs[i].size_bytes & 0x1FFF, descs[i].addr_index,
                              descs[i].addr_offset, /*yield=*/false);
        // h327: the vendored writer hard-codes ECB_CMD_STATIC_DESC_V2 in the
        // low nibble; overwrite it with the caller's opcode. The default is
        // that same value, so the default path stays byte-identical.
        uint32_t w0 = 0;
        memcpy(&w0, out + off, sizeof(w0));
        w0 = (w0 & ~0xFu) | (opcode & 0xFu);
        memcpy(out + off, &w0, sizeof(w0));
        off += ECB_PKT_STATIC_DESC_WORDS * 4;
    }

    put_pad_nop(out, off, total);
    return total;
}

uint32_t build_dynamic_ecb_list(uint8_t * out, uint32_t out_capacity) {
    if (out == nullptr || out_capacity < DYNAMIC_LIST_SIZE) {
        return 0;
    }
    memset(out, 0, DYNAMIC_LIST_SIZE);
    put_u32(out, 0, ecb_list_size_word(DYNAMIC_LIST_SIZE, /*topology_start=*/true, /*yield=*/true));
    put_pad_nop(out, 4, DYNAMIC_LIST_SIZE);
    return DYNAMIC_LIST_SIZE;
}

// h340 — the opt-in 256-B two-chunk shell (see gaudi-ecb-list.h). The shipped
// one-chunk builders above are untouched; their goldens are the no-change proof.
uint32_t build_dynamic_ecb_list_2chunk(uint8_t * out, uint32_t out_capacity) {
    const uint32_t total = DYNAMIC_LIST_SIZE_2CHUNK;  // 256
    if (out == nullptr || out_capacity < total) {
        return 0;
    }
    memset(out, 0, total);
    // LIST_SIZE: total bytes, start of topology, yield OFF (inert on HL-225).
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));
    // The dynamic list's start carries a switch_cq NOP (GC recipe_ecb.cpp:80-82).
    put_u32(out, 4, ecb_nop_word(/*padding_dwords=*/0, /*switch_cq=*/true, /*dma_completion=*/0, /*yield=*/false));
    // Filler NOP (switch_cq off) to the 256-byte end.
    put_pad_nop(out, 8, total);
    return total;
}

uint32_t build_static_ecb_list_2chunk(uint8_t * out, uint32_t out_capacity, const static_desc * descs,
                                      uint32_t n_descs, uint32_t opcode) {
    const uint32_t total = static_list_size_2chunk(n_descs);
    if (out == nullptr || total == 0 || out_capacity < total || (n_descs > 0 && descs == nullptr)) {
        return 0;
    }

    memset(out, 0, total);

    // LIST_SIZE: 256 bytes, start of topology, yield OFF.
    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));

    uint32_t off = 4;
    for (uint32_t i = 0; i < n_descs; i++) {
        ecb_write_static_desc(out + off, descs[i].cpu_index, descs[i].size_bytes & 0x1FFF, descs[i].addr_index,
                              descs[i].addr_offset, /*yield=*/false);
        // opcode overwrite (h327 mechanism), default = the vendored writer's.
        uint32_t w0 = 0;
        memcpy(&w0, out + off, sizeof(w0));
        w0 = (w0 & ~0xFu) | (opcode & 0xFu);
        memcpy(out + off, &w0, sizeof(w0));
        off += ECB_PKT_STATIC_DESC_WORDS * 4;
    }

    // The static list's END carries the switch_cq NOP (GC recipe_ecb.cpp:139-145):
    // a 4-byte NOP (padding 0) immediately after the last command.
    put_u32(out, off, ecb_nop_word(/*padding_dwords=*/0, /*switch_cq=*/true, /*dma_completion=*/0, /*yield=*/false));
    off += 4;
    // Filler NOP (switch_cq off) to the 256-byte end.
    put_pad_nop(out, off, total);
    return total;
}

// h1311 — padding-only-end variant (see gaudi-ecb-list.h). Byte-identical to
// build_static_ecb_list_2chunk through the last descriptor; the end is ONE
// switch_cq=0 NOP whose padding covers every remaining word of the 256-B chunk
// (no switch-CQ NOP, no separate filler). This is the card-proved replacement
// (gaudi-bringup.cpp:28102): the switch-CQ NOP at the static list's end is what
// stops a SECOND launch of the same list from executing (record §11.200,
// §11.203). The padding count is (total - off - 4)/4 (n == 30 -> off 244,
// pad 2); the cap keeps it non-negative. No caller yet.
uint32_t build_static_ecb_list_2chunk_padend(uint8_t * out, uint32_t out_capacity, const static_desc * descs,
                                             uint32_t n_descs, uint32_t opcode) {
    const uint32_t total = static_list_size_2chunk(n_descs);
    if (out == nullptr || total == 0 || out_capacity < total || (n_descs > 0 && descs == nullptr)) {
        return 0;
    }

    memset(out, 0, total);

    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));

    uint32_t off = 4;
    for (uint32_t i = 0; i < n_descs; i++) {
        ecb_write_static_desc(out + off, descs[i].cpu_index, descs[i].size_bytes & 0x1FFF, descs[i].addr_index,
                              descs[i].addr_offset, /*yield=*/false);
        // opcode overwrite (h327 mechanism), default = the vendored writer's.
        uint32_t w0 = 0;
        memcpy(&w0, out + off, sizeof(w0));
        w0 = (w0 & ~0xFu) | (opcode & 0xFu);
        memcpy(out + off, &w0, sizeof(w0));
        off += ECB_PKT_STATIC_DESC_WORDS * 4;
    }

    // ONE padding NOP immediately after the last descriptor, switch_cq/dma/yield
    // off; put_pad_nop emits ecb_nop_word((total - off - 4)/4, false, 0, false).
    put_pad_nop(out, off, total);
    return total;
}

// h748 — the vendor three-descriptor static list (tpc_template_gen.h:325-370).
// Same 256-B two-chunk shell as build_static_ecb_list_2chunk, but the LAST
// descriptor carries yield=1 (the vendor sets `yieldEn` only on
// static_desc_v2[2], the mainExecBlob); [0] and [1] carry yield=0.
uint32_t build_static_ecb_list_3desc(uint8_t * out, uint32_t out_capacity, const static_desc * descs,
                                     uint32_t n_descs, uint32_t opcode) {
    const uint32_t total = static_list_size_2chunk(n_descs);
    if (out == nullptr || total == 0 || out_capacity < total || (n_descs > 0 && descs == nullptr)) {
        return 0;
    }

    memset(out, 0, total);

    put_u32(out, 0, ecb_list_size_word(total, /*topology_start=*/true, /*yield=*/false));

    uint32_t off = 4;
    for (uint32_t i = 0; i < n_descs; i++) {
        const bool last = (i + 1 == n_descs);
        ecb_write_static_desc(out + off, descs[i].cpu_index, descs[i].size_bytes & 0x1FFF, descs[i].addr_index,
                              descs[i].addr_offset, /*yield=*/last);
        uint32_t w0 = 0;
        memcpy(&w0, out + off, sizeof(w0));
        w0 = (w0 & ~0xFu) | (opcode & 0xFu);
        memcpy(out + off, &w0, sizeof(w0));
        off += ECB_PKT_STATIC_DESC_WORDS * 4;
    }

    put_u32(out, off, ecb_nop_word(/*padding_dwords=*/0, /*switch_cq=*/true, /*dma_completion=*/0, /*yield=*/false));
    off += 4;
    put_pad_nop(out, off, total);
    return total;
}

// h748 — packet_wreg_bulk (gaudi2_packets.h:90-106): word0 = size64:16;
// word1 = pred:5 | :3 | reg_offset:16 | opcode:5 | eng_barrier:1 | swtc:1 |
// msg_barrier:1. The vendor wrapper (command_packets_wrappers.h:47-56) sets
// opcode = PACKET_WREG_BULK (2), reg_offset = cacheBaseRegBase, size64 = the
// number of 64-bit values, msg_barrier = 1, everything else 0.
uint32_t build_tpc_patching_blob(uint8_t * out, uint32_t out_capacity, const uint64_t * addrs, uint32_t n) {
    const uint32_t total = 8u + n * 8u;
    if (out == nullptr || addrs == nullptr || n == 0 || n > 0xFFFFu || out_capacity < total) {
        return 0;
    }
    put_u32(out, 0, n);                                                    // size64
    put_u32(out, 4, (TPC_PATCHING_REG << 8) | (0x2u << 24) | (1u << 31));  // reg_offset | WREG_BULK | msg_barrier
    for (uint32_t i = 0; i < n; i++) {
        memcpy(out + 8 + 8 * i, &addrs[i], sizeof(uint64_t));
    }
    return total;
}

// h748 — the vendor baseRegLatencyWaBlob (template_structs.h:156-171) for
// Gaudi2: WREG_32 to QMAN `cp_fence2_rdata[4]` = 1, then a fence.
//   reg = QMAN_BLOCK_BASE(0xA000) + offsetof(block_qman,cp_fence2_rdata)[0x2B8]
//         + sizeof(reg_cp_fence2_rdata)(4) * 4  = 0xA2C8
//   wreg32 word0 = value (1); word1 = reg_offset:16|opcode(WREG_32=1):5|msg_barrier
//   fence  word0 = dec_val(1) | target_val(1)<<16 | id(ID_2=2)<<30
//          word1 = opcode(PACKET_FENCE=8)<<24  (fence::init() leaves msg_barrier 0)
uint32_t build_tpc_latencywa_blob(uint8_t * out, uint32_t out_capacity) {
    if (out == nullptr || out_capacity < TPC_LATENCYWA_BYTES) {
        return 0;
    }
    put_u32(out, 0, 1u);
    put_u32(out, 4, (0xA2C8u << 8) | (0x1u << 24) | (1u << 31));
    put_u32(out, 8, 1u | (1u << 16) | (2u << 30));
    put_u32(out, 12, 0x8u << 24);
    return TPC_LATENCYWA_BYTES;
}

uint32_t build_static_pair_2chunk(uint8_t * out, uint32_t out_capacity, uint32_t size_bytes, uint32_t addr_index,
                                  uint32_t addr_offset, uint32_t opcode) {
    const uint32_t total = 2 * ECB_LIST_2CHUNK_SIZE;
    if (out == nullptr || out_capacity < total) {
        return 0;
    }
    const static_desc d0 = { size_bytes, addr_index, addr_offset, 0 };
    const static_desc d1 = { size_bytes, addr_index, addr_offset + 0x400, 1 };
    if (build_static_ecb_list_2chunk(out, out_capacity, &d0, 1, opcode) == 0 ||
        build_static_ecb_list_2chunk(out + ECB_LIST_2CHUNK_SIZE, out_capacity - ECB_LIST_2CHUNK_SIZE, &d1, 1,
                                     opcode) == 0) {
        return 0;
    }
    return total;
}

uint32_t build_alloc_barrier_v2(uint8_t * out, uint32_t out_capacity, const alloc_barrier & a) {
    const uint32_t total = ALLOC_BARRIER_V2_WORDS * 4;
    if (out == nullptr || out_capacity < total) {
        return 0;
    }
    // sched_arc_cmd_alloc_barrier_v2_t (gaudi3_arc_sched_packets.h:672-687;
    // the G2 header omits the trailing word):
    //   opcode:5 | comp_group_index:4 | target_value:14 | rel_so_set:1 |
    //   allocate_so_set:1 | b2b_exec_with_no_fence:1 | reserved:2 |
    //   num_engine_group_type:4 ; then engine_group_type[4] ; then
    //   degrade_mcid_count:16 | discard_mcid_count:16.
    const uint32_t word0 = (SCHED_CMD_ALLOC_BARRIER_V2 & 0x1F) |
                           ((a.comp_group_index & 0xF) << 5) |
                           ((a.target_value & 0x3FFF) << 9) |
                           ((a.rel_so_set ? 1u : 0u) << 23) |
                           ((a.allocate_so_set ? 1u : 0u) << 24) |
                           ((a.b2b_exec_with_no_fence ? 1u : 0u) << 25) |
                           ((a.num_engine_group_type & 0xF) << 28);
    uint32_t word1 = 0;
    const uint32_t n = a.num_engine_group_type > 4 ? 4 : a.num_engine_group_type;
    for (uint32_t i = 0; i < n; i++) {
        word1 |= (a.engine_group_type[i] & 0xFF) << (8 * i);
    }
    // production's captured program carries 1 here (degrade=1, discard=0)
    const uint32_t word2 = (a.degrade_mcid_count & 0xFFFF) | ((a.discard_mcid_count & 0xFFFF) << 16);
    put_u32(out, 0, word0);
    put_u32(out, 4, word1);
    put_u32(out, 8, word2);
    return total;
}

uint32_t build_dispatch_barrier(uint8_t * out, uint32_t out_capacity, const dispatch_barrier & d) {
    const uint32_t total = DISPATCH_BARRIER_WORDS * 4;
    if (out == nullptr || out_capacity < total) {
        return 0;
    }
    // sched_arc_cmd_dispatch_barrier_t:
    //   opcode:5 | watch_dog_sig_value:15 | reserved:4 |
    //   num_engine_group_type:8 ; then engine_group_type[4].
    const uint32_t word0 = (SCHED_CMD_DISPATCH_BARRIER & 0x1F) |
                           ((d.watchdog & 0x7FFF) << 5) |
                           ((d.num_engine_group_type & 0xFF) << 24);
    uint32_t word1 = 0;
    const uint32_t n = d.num_engine_group_type > 4 ? 4 : d.num_engine_group_type;
    for (uint32_t i = 0; i < n; i++) {
        word1 |= (d.engine_group_type[i] & 0xFF) << (8 * i);
    }
    put_u32(out, 0, word0);
    put_u32(out, 4, word1);
    return total;
}

uint32_t build_fence_inc_immediate(uint8_t * out, uint32_t out_capacity) {
    if (out == nullptr || out_capacity < FENCE_INC_IMMEDIATE_BYTES) {
        return 0;
    }
    // sched_arc_cmd_fence_inc_immediate_t.dword0: opcode 4, fence_count 0,
    // fence_index 0. The probe carriers emit only this dword (the fence_id
    // array is unused for fence 0).
    put_u32(out, 0, SCHED_CMD_FENCE_INC_IMMEDIATE & 0x1F);
    return FENCE_INC_IMMEDIATE_BYTES;
}

// h713 — one FENCE_WAIT. sched_arc_cmd_fence_wait_t: opcode:5, fence_id:7,
// target:6, reserved:14. Opcode 0 makes the word NOP-looking, so the field
// packing is asserted in test-gaudi-ecb-list.cpp rather than by size.
uint32_t build_fence_wait(uint8_t * out, uint32_t out_capacity, uint8_t fence_id, uint8_t target) {
    if (out == nullptr || out_capacity < FENCE_WAIT_BYTES) {
        return 0;
    }
    if (fence_id > 0x7Fu || target > 0x3Fu) {
        return 0;  // 7-bit fence_id, 6-bit target
    }
    const uint32_t word = (SCHED_CMD_FENCE_WAIT & 0x1Fu) |
                          ((uint32_t) fence_id << 5) |
                          ((uint32_t) target << 12);
    put_u32(out, 0, word);
    return FENCE_WAIT_BYTES;
}

// h1337 Item 3 — scheduler LBW_WRITE (opcode 1, 12 B). See gaudi-ecb-list.h.
uint32_t sched_write_lbw(uint8_t * out, uint32_t out_capacity, uint32_t dst_lbu, uint32_t value) {
    if (out == nullptr || out_capacity < SCHED_LBW_WRITE_BYTES) {
        return 0;
    }
    put_u32(out, 0, SCHED_CMD_LBW_WRITE & 0x1Fu);  // opcode 1; block_next=0, wait_for_completion=0
    put_u32(out, 4, dst_lbu);
    put_u32(out, 8, value);
    return SCHED_LBW_WRITE_BYTES;
}

// h627 — the E1 form. Byte-for-byte the packet sequence of
// h495_sob_probe.c append_launch_formA / arm B (run_logs/gaudi/device/
// arm_B.log:30) and h402_c_fp16_probe.c append_launch: the 2-base UPDATE,
// the 0x25 NOP, the (1,0) alloc barrier, the MME dispatch, the dispatch
// barrier, FENCE_INC and the trailing release-only barrier.
uint32_t build_e1_launch(uint8_t * out, uint32_t out_capacity, const compute_launch & launch) {
    // h627.27: the alloc unit and the release-only barrier are independent. A
    // repeat launch spends ONE alloc unit (rep 0) and ONE release, and puts the
    // release after the LAST dispatch -- otherwise the completion group credits
    // while later reps are still queued.
    const bool have_alloc   = launch.e1.rep_following == 0;
    const bool have_release = launch.e1.skip_release == 0 && launch.e1.form_a == 0;
    const uint32_t need = LAUNCH_PROGRAM_E1_REP_SIZE + (have_alloc ? E1_ALLOC_BYTES : 0u) +
                          (have_release ? E1_ALLOC_BYTES : 0u);
    if (out == nullptr || out_capacity < need || launch.e1.present == 0) {
        return 0;
    }
    if (launch.e1.rep_following != 0 && launch.e1.form_a != 0) {
        return 0;  // form A has no alloc unit to omit; the two forms do not combine
    }
    if (launch.e1.skip_release != 0 && launch.e1.rep_following == 0 && launch.e1.form_a != 0) {
        return 0;
    }
    // The E1 recipe carries the two-chunk, two-engine pair and the two-chunk
    // dynamic shell; anything else is not this form.
    if (launch.production.present != 0 || launch.barriers.present == 0 ||
        launch.static_list_bytes != 2 * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE ||
        launch.dynamic_list_bytes != DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE ||
        launch.recipe_base_index > 7 || launch.e1.recipe_base_index2 > 7) {
        return 0;
    }
    if (launch.dynamic_list_core_addr % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0 ||
        launch.static_list_core_addr < launch.dynamic_list_core_addr) {
        return 0;
    }
    const uint32_t static_offset = launch.static_list_core_addr - launch.dynamic_list_core_addr;
    if (static_offset % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0) {
        return 0;
    }
    const uint32_t eng_offset_bytes = launch.static_ecb_list_eng_offset_chunks * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;

    uint32_t written = 0;

    // UPDATE_RECIPE_BASE_V2 with TWO bases: index 0 (the CB) and index
    // RECIPE_IDX_DYNAMIC (the captured WorkDist's sched_dma resolves through
    // it). Both resolve to the same region base, as in the probe.
    const uint64_t addrs[2]   = { launch.recipe_base, launch.e1.recipe_base2 };
    const uint8_t  indices[2] = { (uint8_t) launch.recipe_base_index, (uint8_t) launch.e1.recipe_base_index2 };
    const uint8_t  groups[1]  = { (uint8_t) launch.engine_group };
    const uint32_t n_bases    = launch.e1.form_a ? 1u : 2u;
    const uint32_t nu        = sched_write_update_recipe_base(out, addrs, indices, n_bases, 1, groups);
    if (nu != (SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + n_bases * 2) * 4) {
        return 0;
    }
    written += nu;

    // The sched NOP the probe writes after the recipe update (0x00000025:
    // opcode 5, padding_count 1), 8 bytes including its zero pad dword.
    put_u32(out, written, sched_nop_word(1));
    put_u32(out, written + 4, 0);
    written += E1_NOP_BYTES;

    // h627.27: a following rep of a repeat launch carries no alloc unit — the
    // fixture emits it only for rep 0 (`with_alloc = r == 0`).
    if (launch.e1.rep_following == 0) {
        const uint32_t na = build_alloc_barrier_v2(out + written, out_capacity - written, launch.barriers.alloc);
        if (na == 0) {
            return 0;
        }
        written += na;
    }

    // DISPATCH_COMPUTE_ECB_LIST_V3. single_static_chunk is 1 (the native value
    // for a 256-B per-engine offset, sched_pkts.cpp:53-55), single_dynamic is
    // 1, and dword2 carries the dynamic address in the packet's 24-bit field
    // (bits 8..31 — see sched_dispatch_ecb_list_word2_hi24).
    uint32_t * w = reinterpret_cast<uint32_t *>(out + written);
    w[0] = sched_dispatch_ecb_list_word0(launch.engine_group, /*single_static_chunk=*/true,
                                         /*single_dynamic_chunk=*/true, /*cmpt_stream_index=*/0,
                                         /*use_gc_nop=*/false);
    w[1] = sched_dispatch_ecb_list_word1(static_offset, eng_offset_bytes);
    w[2] = sched_dispatch_ecb_list_word2_hi24(launch.dynamic_list_core_addr);
    written += SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4;

    const uint32_t nd = build_dispatch_barrier(out + written, out_capacity - written, launch.barriers.dispatch);
    if (nd == 0) {
        return 0;
    }
    written += nd;

    const uint32_t nf = build_fence_inc_immediate(out + written, out_capacity - written);
    if (nf == 0) {
        return 0;
    }
    written += nf;

    if (!have_release) {
        // form A has no release barrier; a mid-sequence rep of a repeat launch
        // holds it back so it lands after the last dispatch.
        return written == need ? written : 0;
    }
    // Trailing release-only barrier (the E1 recipe's 0x10800A06): opcode 6,
    // rel=1, alloc=0, target 5, one MME group, Gaudi3 trailer dword2 = 1.
    alloc_barrier rel{};
    rel.comp_group_index      = launch.e1.release_cg_index;
    rel.target_value          = launch.e1.release_target_value;
    rel.rel_so_set            = 1;
    rel.allocate_so_set       = 0;
    rel.b2b_exec_with_no_fence = 0;
    rel.num_engine_group_type = 1;
    rel.engine_group_type[0]  = (uint8_t) launch.engine_group;
    const uint32_t nr = build_alloc_barrier_v2(out + written, out_capacity - written, rel);
    if (nr == 0) {
        return 0;
    }
    written += nr;

    return written == need ? written : 0;
}

uint32_t build_compute_launch(uint8_t * out, uint32_t out_capacity, const compute_launch & launch) {
    // h627: the opt-in E1 form owns its whole packet sequence, so it is
    // dispatched before the size-derived forms. Absent (0), every byte below
    // is unchanged.
    if (launch.e1.present != 0) {
        return build_e1_launch(out, out_capacity, launch);
    }
    const bool     production = launch.production.present != 0;
    const bool     barriers   = launch.barriers.present != 0;
    const uint32_t required   = production ? LAUNCH_PROGRAM_PRODUCTION_SIZE
                                           : (barriers ? LAUNCH_PROGRAM_BARRIER_SIZE : LAUNCH_PROGRAM_SIZE);
    if (out == nullptr || out_capacity < required) {
        return 0;
    }
    if (launch.recipe_base_index > 7 || launch.dynamic_list_bytes == 0 || launch.static_list_bytes == 0) {
        return 0;
    }
    if (launch.static_list_core_addr < launch.dynamic_list_core_addr) {
        return 0;
    }
    // h586: the explicit override (MME two-chunk pair = 1) or today's
    // size-derived bit. The default path is unchanged byte for byte.
    const bool single_static =
        launch.single_static_chunk == SSC_DERIVE
            ? launch.static_list_bytes <= STATIC_COMPUTE_ECB_LIST_BUFF_SIZE
            : launch.single_static_chunk != 0;
    const uint32_t eng_offset_bytes = launch.static_ecb_list_eng_offset_chunks * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
    // both offsets must be whole 256-byte chunks (sched_pkts.cpp asserts)
    const uint32_t static_offset = launch.static_list_core_addr - launch.dynamic_list_core_addr;
    if (static_offset % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0 ||
        launch.dynamic_list_core_addr % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0) {
        return 0;
    }

    if (production) {
        // h324 — production's dispatch shape, opt-in. Production's captured
        // 44-byte program carries ALLOC_BARRIER_V2, TWO dispatches (MME group 0
        // at +0x0c, TPC group 1 at +0x18) and DISPATCH_BARRIER, but NO
        // UPDATE_RECIPE_BASE_V2: it registers its four bases (indices 0/1/2/7)
        // elsewhere. We have no other base path, so the UPDATE_RECIPE packet
        // stays and is widened to production's 4-addr form. There is ONE real
        // recipe base here (the MME CB at region+0x820), so it is duplicated
        // into all four slots with the same index RECIPE_IDX_PATCHING; the
        // group bytes are the engine-group types {0,1,2,3} the dispatches and
        // barriers name.
        const production_dispatch & p = launch.production;
        if (p.dynamic_list_bytes == 0 || p.static_list_bytes == 0 ||
            p.static_list_core_addr < p.dynamic_list_core_addr) {
            return 0;
        }
        const uint32_t static_offset2 = p.static_list_core_addr - p.dynamic_list_core_addr;
        if (static_offset2 % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0 ||
            p.dynamic_list_core_addr % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0) {
            return 0;
        }

        const uint64_t addrs[4]   = { launch.recipe_base, launch.recipe_base, launch.recipe_base,
                                      launch.recipe_base };
        const uint8_t  indices[4] = { (uint8_t) launch.recipe_base_index, (uint8_t) launch.recipe_base_index,
                                      (uint8_t) launch.recipe_base_index, (uint8_t) launch.recipe_base_index };
        const uint8_t  groups[4]  = { 0, 1, 2, 3 };
        uint32_t       written    = sched_write_update_recipe_base(out, addrs, indices, 4, 4, groups);
        if (written == 0) {
            return 0;
        }
        const uint32_t na = build_alloc_barrier_v2(out + written, out_capacity - written, launch.barriers.alloc);
        if (na == 0) {
            return 0;
        }
        written += na;
        // group 0 (MME): the existing dispatch encoding (gc_nop = 0, eng_off 0),
        // just pointing at the pool-resident pair the caller hands us. h586
        // threads the explicit single_static_chunk / eng-offset fields here;
        // their defaults reproduce the previous bytes.
        written += sched_write_dispatch_ecb_list(
            out + written, launch.engine_group, single_static,
            /*single_dynamic_chunk=*/launch.dynamic_list_bytes <= DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE,
            static_offset, eng_offset_bytes, launch.dynamic_list_core_addr);
        // group 1 (TPC): production's +0x18 word0 is 0x0000c607 — use_gc_nop = 1
        // on top of the group-1 single/single bits. The vendored
        // sched_write_dispatch_ecb_list hard-codes gc_nop = 0, so encode the
        // three words here from the same vendored field helpers.
        uint32_t * w = reinterpret_cast<uint32_t *>(out + written);
        w[0]         = sched_dispatch_ecb_list_word0(
            p.engine_group, /*single_static_chunk=*/p.static_list_bytes <= STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
            /*single_dynamic_chunk=*/p.dynamic_list_bytes <= DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE,
            /*cmpt_stream_index=*/0, /*use_gc_nop=*/true);
        w[1] = sched_dispatch_ecb_list_word1(static_offset2, /*static_list_eng_offset=*/0);
        w[2] = sched_dispatch_ecb_list_word2(p.dynamic_list_core_addr);
        written += SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4;
        const uint32_t nd =
            build_dispatch_barrier(out + written, out_capacity - written, launch.barriers.dispatch);
        if (nd == 0) {
            return 0;
        }
        written += nd;
        return written == LAUNCH_PROGRAM_PRODUCTION_SIZE ? written : 0;
    }

    const uint64_t addrs[1]   = { launch.recipe_base };
    const uint8_t  indices[1] = { (uint8_t) launch.recipe_base_index };
    const uint8_t  groups[1]  = { (uint8_t) launch.engine_group };

    uint32_t written = sched_write_update_recipe_base(out, addrs, indices, 1, 1, groups);
    if (written == 0) {
        return 0;
    }
    // scal's packet order (synapse ScalStreamCompute::addAllocBarrierV2 then
    // addDispatchBarrier): alloc barrier, dispatch, dispatch barrier.
    if (barriers) {
        const uint32_t n = build_alloc_barrier_v2(out + written, out_capacity - written, launch.barriers.alloc);
        if (n == 0) {
            return 0;
        }
        written += n;
    }
    written += sched_write_dispatch_ecb_list(
        out + written, launch.engine_group, single_static,
        /*single_dynamic_chunk=*/launch.dynamic_list_bytes <= DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE,
        static_offset, eng_offset_bytes, launch.dynamic_list_core_addr);
    if (barriers) {
        const uint32_t n = build_dispatch_barrier(out + written, out_capacity - written, launch.barriers.dispatch);
        if (n == 0) {
            return 0;
        }
        written += n;
    }
    return written;
}

}  // namespace ggml::gaudi::ecb
