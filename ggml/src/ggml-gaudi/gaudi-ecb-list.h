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

// gaudi-ecb-list.h — ECB list + dispatch-program builders for the scal-ccb
// transport (plan §H3c.2 item 2). Pure byte builders: no allocation, no
// device access, no arming — every argument is an explicit value, so
// tests/test-gaudi-ecb-list.cpp pins byte-exact output.
//
// Shape of one launch (all facts from Intel_Gaudi3_Software, MIT):
//
//   dynamic list (core mem, 0x100 apart from the static list)
//     LIST_SIZE(128, topology_start) + NOP(pad)
//   static list (core mem)
//     LIST_SIZE(128, topology_start) + STATIC_DESC_V2(cb) + NOP(pad)
//   scheduler ring program
//     UPDATE_RECIPE_BASE_V2 { base[0] = CB device VA, group = TPC }
//     DISPATCH_COMPUTE_ECB_LIST_V3 { group, dyn core addr, static offset }
//
// The engine ARC then fetches `recipe_base[0] + addr_offset` over PCIe and
// pushes those QMAN bytes into the TPC's CQ — the same CB the sched-ARC
// transport submits directly today, so the packet layer is unchanged.
//
// Reference: synapse/tests/utils/test_dummy_recipe.cpp
// createSingleValidEcbList() — the "minimal valid ECB list" recipe, and
// scal/src/infra/packets/common/sched_pkts.cpp for the field math.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "gaudi-arc-cmds.h"  // CPU_ID_* live next to the other transports' tables
#include "vendor/scal/gaudi2_stream_pkts.h"

// The ECB list wire format is little-endian; the packet structs below are
// memcpy'd to the wire directly, so a big-endian target must not build this.
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "gaudi-ecb-list wire packets require a little-endian target"
#endif

namespace ggml::gaudi::ecb {

// ---------------------------------------------------------------------------
// h824 — the static-descriptor command nibble, named for the FW enum the card
// actually decodes. The vendored header (vendor/scal/gaudi2_stream_pkts.h,
// namespace ggml::gaudi) carries the OLD enum: ECB_CMD_STATIC_DESC_V2 = 4,
// ECB_CMD_SFG = 5. Intel's native-runtime patch inserts SCHED_DMA_V2 = 4 and
// shifts the rest, so the byte the FW the card runs decodes is:
//     STATIC_DESC_V2 = 5   push a descriptor buffer into the engine's CQ
//     SFG            = 6   "Signal From Graph" — a bare SOB increment and NO
//                          descriptor fetch (gaudi2_arc_eng_packets.h)
// The shipped MME carrier emits 5 (kStaticDescV2Fw); kSfgFw = 6 is the
// one-value-away negative control (GGML_GAUDI_MME_STATIC_OPCODE=6|sfg6): a list
// whose word0 nibble is 6 is the FW's SFG, so it must NOT fetch/execute.
// The vendored enum's VALUES are deliberately untouched — other code and the
// byte records depend on them; this alias is the FW-faithful spelling of the
// same bytes (h824 refuted the old "the carrier emits SFG" reading).
// ---------------------------------------------------------------------------
constexpr uint32_t kStaticDescV2Fw = 5;
constexpr uint32_t kSfgFw          = 6;

// ---------------------------------------------------------------------------
// h1389 — ECB list wire packets. Every member is uint32_t, so natural
// alignment adds no hidden padding; the bit packing stays in the vendored
// ecb_*_word helpers. A NOP's header is followed in the list by
// `padding_dwords` zero dwords (the stage's zero-initialised bytes).
// ---------------------------------------------------------------------------
namespace wire {

struct ecb_list_size_pkt {
    uint32_t word0;  // @0, 4 B: cmd:4 | yield:1 | topology_start:1 | list_bytes:24
    static inline ecb_list_size_pkt make(uint32_t list_bytes, bool topology_start, bool yield) {
        return { ecb_list_size_word(list_bytes, topology_start, yield) };
    }
};

struct ecb_nop_pkt {
    uint32_t word0;  // @0, 4 B header; padding_dwords zero dwords follow in the list
    static inline ecb_nop_pkt make(uint32_t padding_dwords, bool switch_cq, uint32_t dma_completion, bool yield) {
        return { ecb_nop_word(padding_dwords, switch_cq, dma_completion, yield) };
    }
};

struct ecb_static_desc_pkt {
    uint32_t word0;        // @0, cmd|yield|cpu_index|size_bytes|addr_index
    uint32_t addr_offset;  // @4, bytes
    static inline ecb_static_desc_pkt make(uint32_t cpu_index, uint32_t size_bytes, uint32_t addr_index,
                                           uint32_t addr_offset, bool yield, uint32_t opcode) {
        uint32_t w0 = ecb_static_desc_word0(cpu_index, size_bytes, addr_index, yield);
        w0          = (w0 & ~0xFu) | (opcode & 0xFu);  // h327 opcode overwrite, same as before
        return { w0, addr_offset };
    }
};

static_assert(sizeof(ecb_list_size_pkt) == 4 && alignof(ecb_list_size_pkt) == 4);
static_assert(sizeof(ecb_nop_pkt) == 4 && alignof(ecb_nop_pkt) == 4);
static_assert(sizeof(ecb_static_desc_pkt) == 8 && alignof(ecb_static_desc_pkt) == 4);
static_assert(offsetof(ecb_list_size_pkt, word0) == 0);
static_assert(offsetof(ecb_nop_pkt, word0) == 0);
static_assert(offsetof(ecb_static_desc_pkt, word0) == 0);
static_assert(offsetof(ecb_static_desc_pkt, addr_offset) == 4);
static_assert(std::is_trivially_copyable_v<ecb_list_size_pkt>);
static_assert(std::is_trivially_copyable_v<ecb_nop_pkt>);
static_assert(std::is_trivially_copyable_v<ecb_static_desc_pkt>);

}  // namespace wire

// ---------------------------------------------------------------------------
// ECB lists
// ---------------------------------------------------------------------------

// One "push this QMAN command buffer into the engine's CQ" command.
struct static_desc {
    uint32_t size_bytes;   // CB payload size; STATIC_DESC_V2 field is 13 bits
    uint32_t addr_index;   // recipe base register index (0..7)
    uint32_t addr_offset;  // byte offset from recipe_base[addr_index]
    uint32_t cpu_index;    // GROUP-LOCAL engine index 0..N-1 (TPC: the linear
                           // tpc index 0..23, record §11.206) — NOT the global
                           // engine ARC cpu id (CPU_ID_*). 0xFE = CPU_INDEX_ALL
                           // broadcast, 0xFF = ignored.
};

// A single 128-byte chunk holds LIST_SIZE(4) + descs(8 each) + trailing NOP(4):
// 15 descriptors fit exactly. Larger lists would need multi-chunk emission
// plus single_static_chunk = false; nothing in this backend needs that yet.
//
// h340: the opt-in 256-B two-chunk form below has room for 30 descriptors
// (4 + 8*30 + 4 switch-CQ NOP + 4 filler = 252 <= 256). This public cap stays
// 15 — it is the value the shipped builder and the stream use; the 2-chunk
// emitter carries its own MAX_STATIC_DESCS_2CHUNK.
constexpr uint32_t MAX_STATIC_DESCS = 15;

// list_size counting the LIST_SIZE command itself (eng_pkts.cpp EngEcbSizePkt)
inline constexpr uint32_t static_list_size(uint32_t n_descs) {
    return n_descs > MAX_STATIC_DESCS ? 0u : ECB_CHUNK_SIZE;
}

// Byte size of the dynamic list (LIST_SIZE + filler NOP, one chunk).
constexpr uint32_t DYNAMIC_LIST_SIZE = ECB_CHUNK_SIZE;

// ---------------------------------------------------------------------------
// h340 — the 256-B two-chunk shell, OPT-IN
//
// h336 measured on HL-225 that the 256-byte two-chunk ECB list carrying
// switch_cq on the chunk-terminating NOP is the only shell that computes: the
// Gaudi2 list buffer is 256 B (gaudi2_arc_eng_packets.h:226) and GC puts a
// SwitchCQ NOP at the dynamic list's start and the static list's end
// (synapse recipe_ecb.cpp:80-82,139-145). The shipped 1-chunk builders above
// are LEFT EXACTLY AS-IS: build_static_ecb_list is called for every scal-stream
// compute launch (TPC and MME alike), so changing it would move the shipped
// TPC dispatch bytes. This second emitter has no caller in the graph yet; an
// adoption item wires it (the supported seam is SCAL_MME_COMPUTE_GROUP).
//
// Do NOT change the vendored ECB_CHUNK_SIZE (0x80): it is scal's packet-writer
// constant, not the list-buffer size.
constexpr uint32_t ECB_LIST_2CHUNK_SIZE = 256;

// Room for 30 descriptors: 4 (LIST_SIZE) + 8*n + 4 (switch_cq NOP) + 4 (filler).
constexpr uint32_t MAX_STATIC_DESCS_2CHUNK = 30;

// 256-byte form: topology_start, yield=0 (the yield bit is inert, h336).
inline constexpr uint32_t static_list_size_2chunk(uint32_t n_descs) {
    return n_descs > MAX_STATIC_DESCS_2CHUNK ? 0u : ECB_LIST_2CHUNK_SIZE;
}
constexpr uint32_t DYNAMIC_LIST_SIZE_2CHUNK = ECB_LIST_2CHUNK_SIZE;

// Build a 256-B two-chunk static ECB list: LIST_SIZE(topology_start, yield=0),
// descs @4+8i, a switch_cq=1 NOP (padding 0) immediately after the last
// command, then a filler NOP to 256. `out` must be 4-byte aligned; returns the
// written byte count (256) or 0 on error. With desc {768, idx 0, off 0x820,
// cpu 0xFE} and opcode 5 this emits exactly the h336 control
// (md5 5bcb4b319ec936eed199f37bddffd757).
uint32_t build_static_ecb_list_2chunk(uint8_t * out, uint32_t out_capacity, const static_desc * descs,
                                      uint32_t n_descs, uint32_t opcode = ECB_CMD_STATIC_DESC_V2);

// h1311 — padding-only-end variant of build_static_ecb_list_2chunk: the same
// bytes through the last descriptor, then ONE switch_cq=0 NOP whose padding
// covers the rest of the 256-B chunk (no switch-CQ NOP, no separate filler).
// On the card the switch-CQ NOP at the static list's end stops a SECOND launch
// of the same list from executing (record §11.200, §11.203). No caller yet; a
// later unit wires it. Returns 256 or 0.
uint32_t build_static_ecb_list_2chunk_padend(uint8_t * out, uint32_t out_capacity, const static_desc * descs,
                                             uint32_t n_descs, uint32_t opcode = ECB_CMD_STATIC_DESC_V2);

// h748 — the vendor TPC three-descriptor static list (tpc_template_gen.h:325-370):
// descs[0..n-2] with yield=0 and the LAST descriptor (the mainExecBlob) with
// yield=1, exactly as the vendor sets `yieldEn` only on static_desc_v2[2]. The
// bytes of build_static_ecb_list_2chunk are untouched; this is a separate
// emitter. The 256-B two-chunk shell (LIST_SIZE + descs + switch_cq NOP +
// filler) is reused. Returns 256 or 0.
uint32_t build_static_ecb_list_3desc(uint8_t * out, uint32_t out_capacity, const static_desc * descs,
                                     uint32_t n_descs, uint32_t opcode = ECB_CMD_STATIC_DESC_V2);

// h748 — the vendor TPC patching blob (template_structs.h:42-56): ONE WREG_BULK
// writing `cacheBaseRegBase`, the QMAN base-address register block. `addrs` are
// the n 64-bit tensor/kernel addresses the recipe patches; emits
// packet_wreg_bulk (gaudi2_packets.h:90-106) = 8-byte header + n*8 payload.
// TPC_PATCHING_REG is derived from the QMAN headers, not guessed:
//   recipe_hal_defs.h:18  cacheBaseRegBase =
//       GET_ADDR_OF_QMAN_BLOCK_FIELD(qman_wr64_base_addr0)
//   block_data.h:34/36    QMAN_BLOCK_BASE = 0xA000; ... = offsetof(block_qman,field)+0xA000
//   qman_regs.h:2985-2986 _pad2296[2] then qman_wr64_base_addr0 => offset 0x900
//   (corroborated by the driver's mmDCORE0_TPC0_QM_QMAN_WR64_BASE_ADDR0_BASE 0x4C900)
constexpr uint32_t TPC_PATCHING_REG = 0xA900;  // 0xA000 + 0x900

uint32_t build_tpc_patching_blob(uint8_t * out, uint32_t out_capacity, const uint64_t * addrs, uint32_t n);

// h748 — the vendor baseRegLatencyWaBlob (template_structs.h:156-171): one
// WREG_32 to QMAN `cp_fence2_rdata[4]` (=1) followed by a fence (ID_2, dec 1,
// target 1) — the H6-3262 latency workaround. 8 + 8 = 16 bytes.
constexpr uint32_t TPC_LATENCYWA_BYTES = 16;

uint32_t build_tpc_latencywa_blob(uint8_t * out, uint32_t out_capacity);

// Build the 256-B two-chunk dynamic list: LIST_SIZE @0, switch_cq=1 NOP @4,
// filler NOP @8 to 256 (md5 6bc6ce121be9f26a82aad20f1ca1279f).
uint32_t build_dynamic_ecb_list_2chunk(uint8_t * out, uint32_t out_capacity);

// h586 — the MME's two 256-B static chunks (§11.108): chunk 0 carries one
// STATIC_DESC_V2 tagged cpu_index 0 at `addr_offset` (CB +0x820); chunk 1 is
// the same chunk with cpu_index 1 and the target moved by 0x400 (CB +0xC20).
// `out` receives 512 B; returns 512 or 0. The dispatch pairs this with
// single_static_chunk = 1 and static_ecb_list_eng_offset = 1 (256-B units).
uint32_t build_static_pair_2chunk(uint8_t * out, uint32_t out_capacity, uint32_t size_bytes, uint32_t addr_index,
                                  uint32_t addr_offset, uint32_t opcode = ECB_CMD_STATIC_DESC_V2);

// Build a one-chunk static ECB list. `out` must be 4-byte aligned; returns
// the written byte count (0 on error). Follows the reference exactly:
// LIST_SIZE carries yield + topology_start, the chunk's trailing NOP does NOT
// carry switch_cq for a single-chunk list (createSingleValidEcbList only sets
// it on chunks >= 1; the single-chunk shape is what synapse's own tests run).
//
// h327: `opcode` overwrites the low nibble of each descriptor's word0. The
// default (ECB_CMD_STATIC_DESC_V2) leaves every byte exactly as the vendored
// ecb_write_static_desc writes it; GAUDI_RAW_ECB_OPCODE=5 gives the captured
// vendor descriptor's cmd=5 without editing the vendored header.
uint32_t build_static_ecb_list(uint8_t * out, uint32_t out_capacity, const static_desc * descs, uint32_t n_descs,
                               uint32_t opcode = ECB_CMD_STATIC_DESC_V2);

// Build the dynamic ECB list that the dispatch points at. It carries no
// commands of its own — the engine FW only needs a valid LIST_SIZE header to
// locate/validate the pair.
uint32_t build_dynamic_ecb_list(uint8_t * out, uint32_t out_capacity);

// ---------------------------------------------------------------------------
// scheduler ring program
// ---------------------------------------------------------------------------

// One dispatch to one engine group. All addresses explicitly supplied by the
// caller (core addrs are 32-bit ARC addresses; recipe_base is a 64-bit device
// VA fetched by QMAN HW).
//
// h292: `barriers.present != 0` splices the two scheduler barrier packets in
// scal's order (UPDATE_RECIPE_BASE_V2, ALLOC_BARRIER_V2,
// DISPATCH_COMPUTE_ECB_LIST_V3, DISPATCH_BARRIER). present == 0 reproduces
// today's 28-byte program byte for byte (pinned by test-gaudi-ecb-list).
struct alloc_barrier {
    // sched_arc_cmd_alloc_barrier_v2_t dword0 bit fields
    uint32_t comp_group_index = 0;      // 4 bits
    uint32_t target_value = 0;          // 14 bits
    uint32_t rel_so_set = 0;            // 1 bit
    uint32_t allocate_so_set = 0;       // 1 bit
    uint32_t b2b_exec_with_no_fence = 0;// 1 bit
    uint32_t num_engine_group_type = 0; // 4 bits
    uint32_t engine_group_type[4] = {}; // dword1, four bytes
    // dword2. The G2 header under-declares the shipping packet: the Gaudi3
    // header carries this dword (gaudi3/gaudi3_arc_sched_packets.h:672-687)
    // and production's captured program (h267probe/cap/ccb_00000a00_00000a2c.bin)
    // has the third dword = 0x00000001, i.e. degrade=1, discard=0. Used only
    // when allocate_so_set = 1. h289 emitted this dword explicitly and retired.
    uint32_t degrade_mcid_count = 1;    // 16 bits, low half of dword2
    uint32_t discard_mcid_count = 0;    // 16 bits, high half of dword2
};

struct dispatch_barrier {
    // sched_arc_cmd_dispatch_barrier_t dword0 bit fields
    uint32_t watchdog = 0;              // 15 bits, watch_dog_sig_value
    uint32_t num_engine_group_type = 0; // 8 bits
    uint32_t engine_group_type[4] = {}; // dword1, four bytes
};

// The dispatch barrier is two dwords: one bit-field word + engine_group_type[4].
// The alloc barrier is THREE dwords: the Gaudi3 packet adds degrade/discard
// mcid counts after engine_group_type[4] (see the struct comment). Emitting
// only two makes the FW consume the following dispatch's first word.
constexpr uint32_t ALLOC_BARRIER_V2_WORDS  = 3;
constexpr uint32_t DISPATCH_BARRIER_WORDS = 2;

// Write one ALLOC_BARRIER_V2 (12 B). Returns the bytes written, 0 on error.
uint32_t build_alloc_barrier_v2(uint8_t * out, uint32_t out_capacity, const alloc_barrier & a);

// Write one DISPATCH_BARRIER (8 B). Returns the bytes written, 0 on error.
uint32_t build_dispatch_barrier(uint8_t * out, uint32_t out_capacity, const dispatch_barrier & d);

struct barrier_cfg {
    uint32_t present = 0;  // 0 = today's UPDATE+DISPATCH program
    alloc_barrier alloc;
    dispatch_barrier dispatch;
};

// h324 — the production scheduler program's SECOND dispatch. Production's
// captured 44-byte program (h267probe/cap/ccb_00000a00_00000a2c.bin) dispatches
// TWO engine groups — MME (0) at +0x0c and TPC (1) at +0x18 — then barriers on
// all four engine-group types. This struct carries the second pair; all-zero
// (`present == 0`) reproduces today's program byte for byte.
struct production_dispatch {
    uint32_t present = 0;                 // 0 = today's program
    uint32_t engine_group = 0;            // second dispatch's group (TPC = 1)
    uint32_t dynamic_list_core_addr = 0;  // second pair; 256-byte aligned
    uint32_t static_list_core_addr = 0;
    uint32_t static_list_bytes = 0;
    uint32_t dynamic_list_bytes = 0;
};

// h586 — `single_static_chunk` sentinel: derive the bit from the list size
// exactly as before. Any other value forces the bit (0/1).
constexpr uint32_t SSC_DERIVE = 0xFFFFFFFFu;

// h627 — the E1 launch-program form, OPT-IN (GGML_GAUDI_MME_SHAPE=e1).
//
// This is the packet sequence of the one MME carrier that retires with the
// completion-group credit (record §11.104.1; docker-gaudi/h495_sob_probe.c
// append_launch_formA, arm B, the exact bytes in
// run_logs/gaudi/device/arm_B.log:30). It is the production probe's
// append_launch (docker-gaudi/h402_c_fp16_probe.c:710, the path behind
// §11.106-§11.114) plus the two packets the E1 recipe names: a SECOND recipe
// base (index 2 = ARC_FW_IDX_DYNAMIC_ADDR_BASE, for the captured WorkDist
// list's sched_dma) and a trailing release-only ALLOC_BARRIER_V2.
//
// The sequence (80 B built at offset 0):
//   UPDATE_RECIPE_BASE_V2, 2 addrs {index 0, index 2}, group MME  24 B
//   0x00000025 (sched NOP, padding 1) + zero                          8 B
//   ALLOC_BARRIER_V2  cg=N, target 5, rel=0, alloc=1, b2b=0, MME     12 B
//   DISPATCH_COMPUTE_ECB_LIST_V3  group MME, ssc=1, sdc=1,
//       static_ecb_list_offset=1, eng_offset=1, dynamic=core+0x8400   12 B
//   DISPATCH_BARRIER  group MME                                        8 B
//   FENCE_INC_IMMEDIATE (opcode 4, fence 0)                            4 B
//   ALLOC_BARRIER_V2  release-only 0x10800A06 (rel=1, alloc=0)         12 B
//
// The probe's "304-byte program" is this 80 B launch after 3 PDMA chunk pairs
// (6 x 36 = 216 B) plus an 8-B ring-window pad (216 + 8 + 80 = 304); the PDMA
// staging is a carrier outside build_compute_launch.
struct e1_program {
    uint32_t present = 0;                      // 0 = not the E1 form
    // h627.10: the probes that retire (h402 append_launch, h495 arm B) emit ONE
    // recipe base and NO release-only barrier. form_a = 1 selects exactly that
    // (60 B) instead of the full E1 form (80 B).
    uint32_t form_a  = 0;
    // h627.27: a repeat launch. The fixture's append_launch_formA emits the
    // alloc unit ONLY for rep 0 (`with_alloc = r == 0`, h495_sob_probe.c:1567),
    // so reps 1..N-1 are the recipe + NOP + dispatch + barrier + FENCE_INC and
    // nothing else (56 B). One alloc unit, N dispatches, one submit.
    uint32_t rep_following = 0;
    // h627.27: hold the trailing release-only barrier back. With N > 1 the
    // release must sit AFTER the last dispatch or the completion group credits
    // before the later reps have run; rep 0..N-2 set this and the last rep
    // carries the release.
    uint32_t skip_release = 0;
    uint64_t recipe_base2 = 0;                 // second base; E1 uses recipe_base
    uint32_t recipe_base_index2 = RECIPE_IDX_DYNAMIC;  // 2
    uint32_t release_cg_index = 0;             // trailing release-only barrier
    uint32_t release_target_value = 5;
};

struct compute_launch {
    uint64_t recipe_base;             // where the engine fetches the CB from
    uint32_t recipe_base_index;       // recipe base register (0..7)
    uint32_t engine_group;            // SCHED_GROUP_*, e.g. SCHED_GROUP_TPC_COMPUTE
    uint32_t dynamic_list_core_addr;  // 256-byte aligned
    uint32_t static_list_core_addr;   // >= dynamic, 256-byte apart
    uint32_t static_list_bytes;
    uint32_t dynamic_list_bytes;
    // h586: DISPATCH_COMPUTE_ECB_LIST's static_ecb_list_eng_offset in 256-B
    // units. The MME two-engine pair needs 1; 0 is today's program.
    uint32_t static_ecb_list_eng_offset_chunks = 0;
    // h586: explicit single_static_chunk. SSC_DERIVE (the {} default) keeps
    // the size-derived bit; 0/1 force it (the 512-B MME pair needs 1).
    uint32_t single_static_chunk = SSC_DERIVE;
    barrier_cfg barriers;             // h292: all-zero = no barrier packets
    production_dispatch production;   // h324: all-zero = today's program
    e1_program e1;                    // h627: all-zero = not the E1 form
};

// UPDATE_RECIPE_BASE_V2 (one address) + DISPATCH_COMPUTE_ECB_LIST_V3.
constexpr uint32_t LAUNCH_PROGRAM_SIZE =
    (SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + 2) * 4 + SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4;  // 16 + 12
// h292/h317: the same program with the two barrier packets spliced in (48 B:
// alloc 12 + dispatch barrier 8). LAUNCH_PROGRAM_SIZE itself stays 28 — the
// alloc barrier is emitted only under `if (barriers)`.
constexpr uint32_t LAUNCH_PROGRAM_BARRIER_SIZE =
    LAUNCH_PROGRAM_SIZE + (ALLOC_BARRIER_V2_WORDS + DISPATCH_BARRIER_WORDS) * 4;

// h324 — the production-shaped program (opt-in): UPDATE_RECIPE_BASE_V2 with
// FOUR addrs (2 header + 8 addr words = 40 B), ALLOC_BARRIER_V2 (12 B), TWO
// DISPATCH_COMPUTE_ECB_LIST_V3 (24 B), DISPATCH_BARRIER (8 B) = 84 B.
constexpr uint32_t LAUNCH_PROGRAM_PRODUCTION_SIZE =
    (SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + 4 * 2) * 4 + ALLOC_BARRIER_V2_WORDS * 4 +
    SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4 * 2 + DISPATCH_BARRIER_WORDS * 4;  // 40+12+24+8

// h627 — the E1 form (see `e1_program`): UPDATE with 2 bases (24) + the 8-B
// NOP scal carries after it + alloc (12) + dispatch (12) + dispatch barrier
// (8) + FENCE_INC (4) + release-only barrier (12) = 80 B.
constexpr uint32_t E1_UPDATE_WORDS = SCHED_PKT_UPDATE_RECIPE_HEADER_WORDS + 2 * 2;  // 6 -> 24 B
constexpr uint32_t E1_NOP_BYTES    = 8;
constexpr uint32_t FENCE_INC_IMMEDIATE_BYTES = 4;
// h713 — one FENCE_WAIT packet (4 B): opcode 0, fence_id 7 bits, target 6 bits.
constexpr uint32_t FENCE_WAIT_BYTES = 4;
constexpr uint32_t LAUNCH_PROGRAM_E1_SIZE =
    E1_UPDATE_WORDS * 4 + E1_NOP_BYTES + ALLOC_BARRIER_V2_WORDS * 4 + SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4 +
    DISPATCH_BARRIER_WORDS * 4 + FENCE_INC_IMMEDIATE_BYTES + ALLOC_BARRIER_V2_WORDS * 4;  // 24+8+12+12+8+4+12
// h627.27 — one rep of a repeat launch: the packet sequence without the alloc
// unit (56 B). The alloc unit (12 B) and the release-only barrier (12 B) are
// each added back when the rep carries them, so 56 / 68 / 68 / 80.
constexpr uint32_t LAUNCH_PROGRAM_E1_REP_SIZE =
    E1_UPDATE_WORDS * 4 + E1_NOP_BYTES + SCHED_PKT_DISPATCH_ECB_LIST_WORDS * 4 +
    DISPATCH_BARRIER_WORDS * 4 + FENCE_INC_IMMEDIATE_BYTES;  // 24+8+12+8+4
constexpr uint32_t E1_ALLOC_BYTES = ALLOC_BARRIER_V2_WORDS * 4;  // 12

// Write one FENCE_INC_IMMEDIATE (4 B: opcode 4, fence count/index 0). Returns
// the bytes written, 0 on error.
uint32_t build_fence_inc_immediate(uint8_t * out, uint32_t out_capacity);

// Write one FENCE_WAIT (4 B: opcode 0 | fence_id<<5 | target<<12), the packet
// the vendor opens each loop iteration with (FenceWaitPkt(0,0) = 0x00000000).
// FENCE_WAIT *subtracts* target, so a balanced INC/WAIT returns the counter to
// its start each pass. Returns the bytes written, 0 on error (fence_id > 0x7F,
// target > 0x3F, or no room).
uint32_t build_fence_wait(uint8_t * out, uint32_t out_capacity, uint8_t fence_id, uint8_t target);

// h1337 Item 3 — one scheduler LBW_WRITE (opcode 1, 12 B): write `value` to the
// LBU address `dst_lbu`. The vendored struct
// (qman_fw/engines-arc/include/gaudi2_arc_sched_packets.h:772-798) is
// `opcode:5 | reserved:25 | block_next:1 | wait_for_completion:1`, then
// `dst_addr` (an LBU address, 0xFxxxxxxx — the low-32 alias of a
// 0x1000007FF... register block), then `src_data`. block_next and
// wait_for_completion are 0 (GaudiInfer's `lbw()`, direct_mme.cpp:477-483).
// This is what arms the SM monitor registers ahead of the dispatches. Returns
// 12, or 0 on a null/small buffer.
constexpr uint32_t SCHED_LBW_WRITE_BYTES = 12;
uint32_t sched_write_lbw(uint8_t * out, uint32_t out_capacity, uint32_t dst_lbu, uint32_t value);

// Write the E1 launch program (LAUNCH_PROGRAM_E1_SIZE, 80 B). Returns the byte
// count or 0 on error. Requires the two-chunk, two-engine carrier (a 512-B
// static pair), the two-chunk dynamic list, and barriers.present with the
// E1 lifecycle (rel=0, alloc=1); all other defaults are byte-identical.
uint32_t build_e1_launch(uint8_t * out, uint32_t out_capacity, const compute_launch & launch);

// Writes the ring program; returns its byte size (0 on error). `out` must be
// 4-byte aligned. The pair is 28 bytes, so a caller keeping all commands
// inside one 256-byte FW window has ample room.
uint32_t build_compute_launch(uint8_t * out, uint32_t out_capacity, const compute_launch & launch);

// ---------------------------------------------------------------------------
// h292 — engine ARC cpu id -> scal scheduler group
//
// The ccb-ring packets name the scal/SCHED_GROUP_* numbering, not the BFM
// ENG_GROUP_* (they agree for MME and TPC and differ for PDMA, which this
// backend does not dispatch). The TPC range includes ARC30, the isolated 25th
// TPC (gaudi2_queue_to_arc_cpu(qid 44)); the MME range is ARC31/32
// (dcore0/dcore2 engine QMANs). Everything else — PDMA, EDMA, the MME-slave
// Scheduler ARCs 4/5 — is not a launch target of this transport.
constexpr uint32_t SCHED_GROUP_NONE = 0xFFFFFFFFu;

inline uint32_t sched_group_for_arc_cpu(uint32_t cpu) {
    if (cpu == CPU_ID_MME_QMAN_ARC0 || cpu == CPU_ID_MME_QMAN_ARC0 + 1) {
        return SCHED_GROUP_MME_COMPUTE;
    }
    if (cpu >= CPU_ID_TPC_QMAN_ARC0 && cpu <= CPU_ID_TPC_QMAN_ARC24) {
        return SCHED_GROUP_TPC_COMPUTE;
    }
    return SCHED_GROUP_NONE;
}

// ---------------------------------------------------------------------------
// h292 — MD5 (RFC 1321) over a command buffer, for CB identity checks
//
// The mock gate pins the h289 CB at 6e550409f220be04582c20502a57a6ba; the card
// arm prints the CB it is about to submit so the two can be compared (they
// differ only in the 8 operand-address dwords). Header-only, device-free.
// ---------------------------------------------------------------------------

inline uint32_t md5_rol(uint32_t x, uint32_t c) {
    return (x << c) | (x >> (32 - c));
}

inline void md5_block(uint32_t st[4], const uint8_t * p) {
    static const uint32_t k[64] = {
        0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
        0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
        0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
        0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
        0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
        0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
        0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
        0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};
    static const uint32_t s[64] = { 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                                    5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
                                    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                                    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21 };
    uint32_t m[16];
    for (int i = 0; i < 16; i++) {
        m[i] = (uint32_t) p[4 * i] | ((uint32_t) p[4 * i + 1] << 8) | ((uint32_t) p[4 * i + 2] << 16) |
               ((uint32_t) p[4 * i + 3] << 24);
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    for (int i = 0; i < 64; i++) {
        uint32_t f;
        int      g;
        if (i < 16) {
            f = (b & c) | (~b & d);
            g = i;
        } else if (i < 32) {
            f = (d & b) | (~d & c);
            g = (5 * i + 1) % 16;
        } else if (i < 48) {
            f = b ^ c ^ d;
            g = (3 * i + 5) % 16;
        } else {
            f = c ^ (b | ~d);
            g = (7 * i) % 16;
        }
        const uint32_t tmp = d;
        d = c;
        c = b;
        b = b + md5_rol(a + f + k[i] + m[g], s[i]);
        a = tmp;
    }
    st[0] += a;
    st[1] += b;
    st[2] += c;
    st[3] += d;
}

inline void md5_hex(const uint8_t * data, size_t n, char out[33]) {
    uint32_t st[4] = { 0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u };
    const size_t full = n / 64;
    for (size_t i = 0; i < full; i++) {
        md5_block(st, data + i * 64);
    }
    uint8_t tail[128] = {};
    const size_t rem = n - full * 64;
    if (rem != 0) {
        memcpy(tail, data + full * 64, rem);
    }
    tail[rem] = 0x80;
    const size_t tlen = rem < 56 ? 64 : 128;
    const uint64_t bits = (uint64_t) n * 8;
    for (int i = 0; i < 8; i++) {
        tail[tlen - 8 + i] = (uint8_t) (bits >> (8 * i));
    }
    md5_block(st, tail);
    if (tlen == 128) {
        md5_block(st, tail + 64);
    }
    uint8_t digest[16];
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            digest[4 * i + j] = (uint8_t) (st[i] >> (8 * j));
        }
    }
    for (int i = 0; i < 16; i++) {
        snprintf(out + 2 * i, 3, "%02x", digest[i]);
    }
}


}  // namespace ggml::gaudi::ecb
