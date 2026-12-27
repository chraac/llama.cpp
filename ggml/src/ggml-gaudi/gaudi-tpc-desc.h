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
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

// gaudi-tpc-desc.h — the Gaudi2 TPC descriptor and its launch packet sequence.
//
// Ground truth (2026-10-26, h3-oracle-notes §23/§24): the HCK test core's
// per-TPC command buffer was captured with the LD_PRELOAD oracle and decoded.
// Its 1496-byte WRegBulk is not a mystery blob — it is a `Gaudi2TpcDesc`
// (16 tensor descriptors + sync object + non-tensor descriptor) written at
// qm_tensor_0+4, with the first dword (tensor 0's base address low) written by
// the preceding WReg32. The register offsets below are the vendor block
// headers' (specs/gaudi2/asic_reg_structs/tpc_regs.h, `block_tpc`), i.e.
// `0xB000 + offsetof(block_tpc, field)` in the QMAN engine-cfg window.
//
// Field semantics for the tensor block are documented by Synapse's own
// generator (synapse/src/platform/gaudi2/graph_compiler/tpc_descriptor_generator.cpp)
// and by the test core's `TensorDesc2` (tpc_test_core_types.h), which is a
// byte-for-byte prefix of `block_tpc_tensor`.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_set>

#include "gaudi-cb.h"

namespace ggml::gaudi {
// gaudi-ops.cpp: the typed env reader the rest of the backend uses (records the
// knob for the one `[gaudi-knobs]` census line). Declared here so this header
// can read GGML_GAUDI_TPC_CMD without dragging gaudi-ops.h into the TPC layer.
const char * knob_getenv(const char * name);
}  // namespace ggml::gaudi

namespace ggml::gaudi::tpc {

// ---- register map (QMAN engine-cfg window, TPC block base 0xB000) ----
//
//   block_tpc layout: kernel_tensor_0..15 (0x000, 0x50 stride),
//   kernel_sync_object (0x500), kernel non-tensor (0x508),
//   qm_tensor_0..15 (0x5DC, 0x50 stride), qm_sync_object (0xADC),
//   qm non-tensor (0xAE4), tpc_count (0xC18), ..., tpc_cmd (0xD94),
//   tpc_execute (0xD98), icache base (0xDA0/0xDA4), LUT bases (0xDC4..0xDE0),
//   axuser (0xE00), special (0xE80).
inline constexpr uint32_t tpc_block_base   = 0xB000;
inline constexpr uint32_t qm_tensor_0      = tpc_block_base + 0x5DC;
inline constexpr uint32_t qm_tensor_stride = 0x50;
inline constexpr uint32_t qm_sync_object   = tpc_block_base + 0xADC;
inline constexpr uint32_t qm_desc          = tpc_block_base + 0xAE4;
inline constexpr uint32_t tpc_cmd          = tpc_block_base + 0xD94;
inline constexpr uint32_t tpc_execute      = tpc_block_base + 0xD98;
inline constexpr uint32_t icache_base_lo   = tpc_block_base + 0xDA0;
inline constexpr uint32_t icache_base_hi   = tpc_block_base + 0xDA4;
inline constexpr uint32_t lut_func32_lo    = tpc_block_base + 0xDC4;
inline constexpr uint32_t lut_func32_hi    = tpc_block_base + 0xDC8;
inline constexpr uint32_t lut_func64_lo    = tpc_block_base + 0xDCC;
inline constexpr uint32_t lut_func64_hi    = tpc_block_base + 0xDD0;
inline constexpr uint32_t lut_func128_lo   = tpc_block_base + 0xDD4;
inline constexpr uint32_t lut_func128_hi   = tpc_block_base + 0xDD8;
inline constexpr uint32_t lut_func256_lo   = tpc_block_base + 0xDDC;
inline constexpr uint32_t lut_func256_hi   = tpc_block_base + 0xDE0;

// ---- descriptor records ----

// 0x50 bytes; same layout as the test core's TensorDesc2
struct tensor_desc {
    uint32_t base_addr_lo;   // 0x00
    uint32_t base_addr_hi;   // 0x04
    uint32_t padding_value;  // 0x08
    uint32_t config;         // 0x0C: element size type | valid dim mask << 8 | last dim << 16
    // the five (size, stride) pairs are interleaved in the register block:
    // dim_0_size, dim_0_stride, dim_1_size, ... (0x10 .. 0x37)
    uint32_t dim[5][2];      // 0x10: [dim][0] = size, [dim][1] = stride
    uint32_t pref_stride;    // 0x38
    uint32_t dim_high[5];    // 0x3C (size_high<<16 | stride_high, 44-bit mode only)
} __attribute__ ((aligned(4), __packed__));
static_assert(sizeof(tensor_desc) == 0x50, "block_tpc_tensor layout");

// 0x8 bytes
struct sync_object {
    uint32_t message;  // 0x00: SO operation | write value (0x80000001 = add 1)
    uint32_t addr;     // 0x04: SOB address low
} __attribute__ ((aligned(4), __packed__));

// 0xD4 bytes
struct non_tensor_desc {
    uint32_t kernel_base_lo;  // 0x00
    uint32_t kernel_base_hi;  // 0x04
    // index space per dim: base (offset), size — interleaved in the register
    // block (tid_base_dim_0, tid_size_dim_0, tid_base_dim_1, ...)
    uint32_t tid[5][2];       // 0x08: [dim][0] = base, [dim][1] = size
    uint32_t kernel_config;   // 0x30
    uint32_t kernel_id;       // 0x34: profiler id
    uint32_t power_loop;      // 0x38
    uint32_t srf[32];         // 0x3C: SRF preloads
    uint32_t kernel_id_inc;   // 0xBC
    uint32_t tid_high[5];     // 0xC0: base/size high halves (44-bit mode)
} __attribute__ ((aligned(4), __packed__));
static_assert(sizeof(non_tensor_desc) == 0xD4, "block_tpc_non_tensor_descriptor layout");

struct desc {
    tensor_desc    tensors[16];  // 0x000
    sync_object    so;           // 0x500
    non_tensor_desc k;           // 0x508
} __attribute__ ((aligned(4), __packed__));
static_assert(offsetof(desc, so) == 0x500, "qm_sync_object offset");
static_assert(offsetof(desc, k) == 0x508, "qm non-tensor offset");
static_assert(sizeof(desc) == 0x5DC, "Gaudi2TpcDesc size");

// ---- fill helpers ----

// element size type: 0 = 1 B, 1 = 2 B, 2 = 4 B, 3 = 8 B (VPE
// VpeTensorDescriptorElementSizeTypeFromElementSizeInBytes)
inline uint32_t element_size_type(uint32_t bytes) {
    switch (bytes) {
        case 1: return 0;
        case 2: return 1;
        case 4: return 2;
        case 8: return 3;
        default: return 0;
    }
}

// N-D tensor descriptor. dims are FCD-first with trailing zeros (the ggml
// operand convention); strides are in elements. `config` packs the element
// size type, the valid-dim mask and the last valid dim — e.g. 1-D f32 is
// 0x00000102, matching the captured test-core records.
inline tensor_desc make_tensor(uint64_t addr, const uint32_t dims[5], uint32_t element_bytes,
                               uint32_t padding = 0) {
    tensor_desc t = {};
    t.base_addr_lo  = (uint32_t) (addr & 0xFFFFFFFFu);
    t.base_addr_hi  = (uint32_t) (addr >> 32);
    t.padding_value = padding;

    uint32_t mask = 0;
    uint32_t last = 0;
    uint32_t stride = 1;
    for (uint32_t i = 0; i < 5; i++) {
        if (dims[i] == 0) {
            break;
        }
        t.dim[i][0] = dims[i];
        t.dim[i][1] = stride;
        stride *= dims[i];
        mask |= 1u << i;
        last = i;
    }
    t.config = element_size_type(element_bytes) | (mask << 8) | (last << 16);
    return t;
}

// 1-D short form (elementwise kernels)
inline tensor_desc make_tensor_1d(uint64_t addr, uint64_t elements, uint32_t element_bytes,
                                  uint32_t padding = 0) {
    const uint32_t dims[5] = { (uint32_t) elements, 0, 0, 0, 0 };
    return make_tensor(addr, dims, element_bytes, padding);
}

// N-D tensor with EXPLICIT element strides (K5 lanes=rows probe): the same
// weight buffer viewed as {N, K} with strides {K, 1} so a 64-lane load walks
// rows instead of k. Valid-dim mask / last-dim are derived from `dims`.
inline tensor_desc make_tensor_strided(uint64_t addr, const uint32_t dims[5], const uint32_t strides[5],
                                       uint32_t element_bytes, uint32_t padding = 0) {
    tensor_desc t = {};
    t.base_addr_lo  = (uint32_t) (addr & 0xFFFFFFFFu);
    t.base_addr_hi  = (uint32_t) (addr >> 32);
    t.padding_value = padding;

    uint32_t mask = 0;
    uint32_t last = 0;
    for (uint32_t i = 0; i < 5; i++) {
        if (dims[i] == 0) {
            break;
        }
        t.dim[i][0] = dims[i];
        t.dim[i][1] = strides[i];
        mask |= 1u << i;
        last = i;
    }
    t.config = element_size_type(element_bytes) | (mask << 8) | (last << 16);
    return t;
}

// kernel_config: small_vlm:1 | aso_evict_l0:1 | num_valid_srfs:6 |
// rd_rate_limit_rst_token:8 | wr_rate_limit_rst_token:8 |
// irf_32bit_compatibility:1. The captured test-core value is 0x01060882
// (aso_evict_l0, 32 SRFs, tokens 8/6, 32-bit IRF); Synapse's generator uses the
// same shape with 0x20/0x6 tokens. Keep aso_evict_l0 + 32-bit IRF, no SRFs.
inline uint32_t default_kernel_config(uint32_t num_srfs) {
    return 1u << 1                        // aso_evict_l0
           | ((num_srfs & 0x3F) << 2)     // num_valid_srfs
           | (0x08u << 8)                 // rd_rate_limit_rst_token
           | (0x06u << 16)                // wr_rate_limit_rst_token
           | (1u << 24);                  // irf_32bit_compatibility
}

// Parseable dump of a built descriptor — one line per tensor record plus one
// for the non-tensor fields (GGML_GAUDI_DUMP_DESC / gemv_probe). This is the
// diff target against the simulator's TensorDesc2 and the §24.1 capture:
// strides in elements, dense over declared dims, trailing dims 0/0,
// valid_dim_mask = declared rank.
inline std::string desc_dump(const desc & d, uint32_t n_tensors, const char * kernel_name) {
    char        line[512];
    std::string out;
    snprintf(line, sizeof(line), "[gaudi-desc] kernel=%s nt=%u kbase=0x%08x%08x tid0=(%u,%u) "
              "tid1=(%u,%u) tid2=(%u,%u) tid3=(%u,%u) tid4=(%u,%u) kcfg=0x%08x kid=%u "
              "so=(0x%08x,0x%08x)\n", kernel_name, n_tensors, d.k.kernel_base_hi,
              d.k.kernel_base_lo, d.k.tid[0][0], d.k.tid[0][1], d.k.tid[1][0], d.k.tid[1][1],
              d.k.tid[2][0], d.k.tid[2][1], d.k.tid[3][0], d.k.tid[3][1], d.k.tid[4][0],
              d.k.tid[4][1], d.k.kernel_config, d.k.kernel_id, d.so.message, d.so.addr);
    out += line;
    for (uint32_t i = 0; i < 16; i++) {
        const tensor_desc & t = d.tensors[i];
        snprintf(line, sizeof(line),
                 "[gaudi-desc] t%-2u base=0x%08x%08x cfg=0x%08x d0=(%u,%u) d1=(%u,%u) d2=(%u,%u) "
                 "d3=(%u,%u) d4=(%u,%u) pref=%u hi=(%x,%x,%x,%x,%x)%s\n", i, t.base_addr_hi,
                 t.base_addr_lo, t.config, t.dim[0][0], t.dim[0][1], t.dim[1][0], t.dim[1][1],
                 t.dim[2][0], t.dim[2][1], t.dim[3][0], t.dim[3][1], t.dim[4][0], t.dim[4][1],
                 t.pref_stride, t.dim_high[0], t.dim_high[1], t.dim_high[2], t.dim_high[3],
                 t.dim_high[4], (i < n_tensors) ? "" : " (unused)");
        out += line;
    }
    return out;
}

// ---- program layout (build once per op, re-point per partition) ----
//
// Every partition of one launch executes the same program: same kernel, same
// tensors, same packet sequence. Only four descriptor words move — the index
// space base/size and the completion SO address — plus (in batch mode) the
// partition's mailbox word and, on the A/B msg_long carrier, its publish
// address. Building the program per partition therefore re-emitted ~1.7 KiB of
// identical bytes 12-24 times per op; measured at 5.8 us per op under
// GGML_GAUDI_LAUNCH_TIMING, which is a copy cost, not a work cost (h10 item 0).
//
// The offsets below are packet facts from vendor/gaudi2_packets.h, pinned by
// static_asserts in gaudi-cb.cpp: a wreg32's value is its first word, a
// wreg_bulk's payload follows its two-word header.
inline constexpr uint32_t cb_wreg32_value_off    = 0;
inline constexpr uint32_t cb_wreg_bulk_data_off  = 8;
inline constexpr uint32_t cb_msg_long_addr_off   = 8;

struct program_layout {
    uint32_t bytes = 0;  // stream size after build_program (before align_to)
    uint32_t t0    = 0;  // CB offset of tensors[0].base_addr_lo (+4 = its high word)
    uint32_t bulk  = 0;  // CB offset of descriptor byte 4 (every other desc byte)
    // h1326: did THIS program carry the vendor icache-prefetch prefix? True for
    // every vendor form's program when the class still has the 0x10 bit, and
    // (under vendor_init) only for the program that is first on its engine in
    // the pass. It is the per-program fact the launcher records in the chunk's
    // scal_pass_chunk flags so a cached list is only served for a matching
    // prefix layout. Default-initialised, so every pre-h1326 caller is unchanged.
    bool     prefixed = false;

    // descriptor-relative offsets of the per-partition words
    static constexpr uint32_t so_msg    = offsetof(desc, so);                                 // 0x500
    static constexpr uint32_t so_addr   = offsetof(desc, so) + offsetof(sync_object, addr);   // 0x504
    static constexpr uint32_t tid0_base = offsetof(desc, k) + offsetof(non_tensor_desc, tid); // 0x510
    static constexpr uint32_t tid0_size = tid0_base + 4;                                      // 0x514
    // a tensor record is 0x50 apart; its base address is the record's first two
    // words (tensor 0's low word is the standalone wreg32 — see t0)
    static constexpr uint32_t tensor_off(uint32_t i) { return 0x50u * i; }

    // descriptor offset -> CB offset (offsets 0..3 are the standalone wreg32)
    uint32_t at(uint32_t desc_off) const {
        return bulk + (desc_off - 4);
    }
};

// ---- launch program ----
//
// The packet order copies the captured per-TPC program verbatim (§24) minus the
// completion monitor arm. The test core's Fence(0,1,1) is *not* reproduced: on a
// device whose QMAN fence counters were never initialised (no scal/FW init) it
// aborts the CS, and the reference kernel runs without it
// (gaudi-bringup tpc_replay, 2026-10-26).
//   WReg32 icache hi             point the TPC at its code
//   WReg32 lut{32,64,128,256}    optional SFU function-table bases
//   WReg32 icache lo
//   WReg32 qm_tensor_0 base lo   tensor 0's base address (first dword)
//   WRegBulk qm_tensor_0 + 4      the remaining 1496 bytes of the descriptor
//   N x  WReg32 0xB0E0 = 1        NOT needed (card A/B 2026-10-26); kept as
//                                 an opt-in for replay fidelity
//   WReg32 tpc_cmd = 0x1F        invalidate i/d/l/t caches (+ prefetch)
//   WReg32 tpc_execute = 1       push the descriptor
//
// The barrier bits copy the capture: plain writes carry no barriers, tpc_cmd
// carries an engine barrier (its write must retire before execute).
// `exec_eng_barrier` puts an engine barrier on the execute write: the QMAN then
// does not retire the packet (and therefore the CS) until the TPC's queue is
// empty. That is what makes `hlthunk_wait_for_cs` a real completion for a TPC
// launch (card A/B: without it a large kernel is still running at CS time).
// Returns the CB offsets of the fields a launcher re-points per partition (see
// program_layout); callers that build a one-off program ignore the result.
// h1317 Item 16/17: the launch-time tpc_cmd value, split by launch class.
//   OP launches (op chunks)      : GGML_GAUDI_TPC_CMD
//   SYNC launches (publish/tail signal, wait, closer wait, closer signal):
//                                  GGML_GAUDI_TPC_CMD_SYNC
// For each knob: unset/empty -> 0x1F (the class's value; the sync class also
// follows GGML_GAUDI_TPC_CMD when its own knob is unset, so with both unset
// every launch is 0x1F byte for byte as before); exactly "0x0F"/"0x0f"/"15" ->
// 0x0F for that class (one INFO line per class when a non-0x1F value is in
// force); any other value -> ONE named error and the launch is refused (for
// build_program's default: no bytes are emitted and the caller/unit refuses a
// zero-length command buffer; the sync call sites pre-check `tpc_cmd_sync_ok`).
// Never a silent fallback to 0x1F. The function-local statics are parsed once,
// before the first program is built (trap 77).
struct tpc_cmd_knob_state {
    bool     ok;      // false: an invalid value was seen (the error was printed)
    bool     active;  // true: a non-default value is in force for this class
    uint32_t value;   // 0x1F (default) or 0x0F (active)
};

inline bool tpc_cmd_knob_is_0f(const char * v) {
    return std::strcmp(v, "0x0F") == 0 || std::strcmp(v, "0x0f") == 0 || std::strcmp(v, "15") == 0;
}

inline const tpc_cmd_knob_state & tpc_cmd_op_state() {
    static const tpc_cmd_knob_state s = []() -> tpc_cmd_knob_state {
        const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_TPC_CMD");
        if (v == nullptr || v[0] == '\0') {
            return tpc_cmd_knob_state{ true, false, 0x1F };
        }
        if (tpc_cmd_knob_is_0f(v)) {
            std::fprintf(stderr, "ggml-gaudi: tpc: tpc_cmd 0x0f on op launches (GGML_GAUDI_TPC_CMD)\n");
            return tpc_cmd_knob_state{ true, true, 0x0F };
        }
        std::fprintf(stderr,
                     "ggml-gaudi: tpc: GGML_GAUDI_TPC_CMD must be unset/empty, 0x0F/0x0f or 15 (got \"%s\"); "
                     "refusing the launch\n",
                     v);
        return tpc_cmd_knob_state{ false, false, 0x1F };
    }();
    return s;
}

inline const tpc_cmd_knob_state & tpc_cmd_sync_state() {
    static const tpc_cmd_knob_state s = []() -> tpc_cmd_knob_state {
        const tpc_cmd_knob_state & op = tpc_cmd_op_state();
        const char *               v  = ggml::gaudi::knob_getenv("GGML_GAUDI_TPC_CMD_SYNC");
        if (v == nullptr || v[0] == '\0') {
            // follow the OP class (so Item 16's global knob keeps its meaning)
            if (!op.ok) {
                return tpc_cmd_knob_state{ false, false, 0x1F };
            }
            if (op.value != 0x1F) {
                std::fprintf(stderr,
                             "ggml-gaudi: tpc: tpc_cmd 0x0f on sync launches: publish, wait, closer "
                             "(follows GGML_GAUDI_TPC_CMD)\n");
            }
            return tpc_cmd_knob_state{ true, op.active, op.value };
        }
        if (tpc_cmd_knob_is_0f(v)) {
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: tpc_cmd 0x0f on sync launches: publish, wait, closer "
                         "(GGML_GAUDI_TPC_CMD_SYNC)\n");
            return tpc_cmd_knob_state{ true, true, 0x0F };
        }
        std::fprintf(stderr,
                     "ggml-gaudi: tpc: GGML_GAUDI_TPC_CMD_SYNC must be unset/empty, 0x0F/0x0f or 15 (got "
                     "\"%s\"); refusing the launch\n",
                     v);
        return tpc_cmd_knob_state{ false, false, 0x1F };
    }();
    return s;
}

inline uint32_t tpc_cmd_op() { return tpc_cmd_op_state().value; }
inline uint32_t tpc_cmd_sync() { return tpc_cmd_sync_state().value; }
inline bool     tpc_cmd_op_ok() { return tpc_cmd_op_state().ok; }
inline bool     tpc_cmd_sync_ok() { return tpc_cmd_sync_state().ok; }

// The default argument's sentinel: "use the OP class's knob value".
inline constexpr uint32_t tpc_cmd_from_knob = 0xFFFFFFFFu;

// h1326: the program class, for the class-scoped vendor forms (vendor_wait /
// vendor_op). It is passed explicitly because the launch value cannot name the
// class — with the tpc_cmd knobs unset, tpc_cmd_sync() and tpc_cmd_op() are
// both 0x1F. Defaults to op so every call site that does not name a role keeps
// its bytes under the existing forms (the role is read only by the new forms).
enum class program_role : uint8_t { op = 0, sync = 1 };

// h1326 Item 1: the per-pass record of which TPC engines have already received
// the vendor icache-prefetch prefix. Under the vendor_init launch form (5) the
// prefix is the head of each engine's FIRST program in a pass and omitted on
// every later program on that engine, so a program with no prefix can never be
// first on its engine. The launcher owns one set, clears it when a pass starts
// and threads each chunk's launch queue id into build_program; build_program
// claims the engine into the caller-owned pass object (h1464 A2: no
// process-wide function-local slot; bounded by the 24 TPC engines). It is
// touched ONLY when the resolved form is vendor_init, so every other form pays
// nothing for it.
//
// A caller that names no engine (tpc_engine_none, the default) gets the legacy
// "prefix on every program" bytes, which is the vendor form's safe over-prefetch.
inline constexpr uint32_t tpc_engine_none = 0xFFFFFFFFu;

class tpc_prefetch_pass {
  public:
    tpc_prefetch_pass() { seen_.reserve(24); }
    void   clear() { seen_.clear(); }
    bool   contains(uint32_t engine) const { return seen_.count(engine) != 0; }
    bool   claim(uint32_t engine) { return seen_.insert(engine).second; }  // true on first sight
    void   mark(uint32_t engine) { seen_.insert(engine); }
    size_t size() const { return seen_.size(); }

  private:
    std::unordered_set<uint32_t> seen_;
};

// h1317 Item 18: Synapse's launch form, behind GGML_GAUDI_TPC_LAUNCH_FORM.
//   unset / empty -> today's form (one combined tpc_cmd write), byte for byte —
//                    unless the scal pass is engaged (h1317 Item 36), in which
//                    case Synapse's vendor form is the process default and ONE
//                    engagement line is printed (armed by the launcher
//                    constructor, see tpc_arm_scal_pass_default below).
//   "default"     -> today's form EVERYWHERE, including under the scal pass
//                    (the h1317 Item 36 A/B control, loadable by name).
//   "vendor"      -> when the class's tpc_cmd still has the 0x10 prefetch bit
//                    (today's 0x1F), prepend the vendor's separate prefetch
//                    command: 13 padding WReg32s to tsb_cfg_mtrr_2 (value 0),
//                    icache base low masked to 0xFFFFE000, icache base high,
//                    then tpc_cmd = 0x10 with the engine barrier; the main
//                    tpc_cmd write then carries the class value with 0x10
//                    cleared (0x0F). When the class value has no 0x10 bit
//                    (0x0F via the Item 16/17 knobs) no prefix is emitted and
//                    only the class value is written.
//   "vendor_nomask" -> the same with the icache base low written unmasked.
//   "vendor_wait" -> h1326: the vendor prefix emitted for the SYNC class only
//                    (the wait and signal programs, told apart by the explicit
//                    program_role parameter below); op programs are written
//                    without the prefix. Both classes still launch with the
//                    class value's 0x10 bit cleared (0x0F).
//   "vendor_op"   -> the mirror: the prefix for OP programs only.
//   "vendor_init" -> h1326 Item 1: the prefix is emitted ONCE PER TPC ENGINE
//                    PER PASS — as the head of that engine's FIRST program in
//                    the pass (op or sync alike) and on no later program on
//                    that engine. The icache base is masked (the rule of forms
//                    1/3/4). Every launch still writes the class value with the
//                    0x10 bit cleared (0x0f). The engine is the chunk's launch
//                    queue id, threaded from the launcher; the per-pass set of
//                    prefetched engines (tpc_prefetch_pass below) is consulted
//                    by build_program and cleared when a pass starts. Only ever
//                    a candidate together with the scal pass.
//   any other value -> one named error and the launch is refused (build_program
//                    emits no bytes; the caller/unit refuses a zero-length CB).
//
// The padding register is tsb_cfg_mtrr_2 in the TPC block ("using
// TSB_CFG_MTRR_2 for EB bug Padding", Synapse gaudi2 graph_compiler
// block_data.h). Its offset was derived on 2026-12-07 by compiling against
// specs/gaudi2/asic_reg_structs/tpc_regs.h from Intel_Gaudi3_Software with
// g++ 13.3: offsetof(gaudi2::block_tpc, tsb_cfg_mtrr_2) = 0xC38, and the same
// header asserts tpc_cmd = 0xD94, tpc_execute = 0xD98, icache_base_adderess_low
// = 0xDA0, icache_base_adderess_high = 0xDA4 (all matching this file's map).
inline constexpr uint32_t tpc_pad_reg                 = tpc_block_base + 0xC38u;  // 0xBC38
inline constexpr uint32_t tpc_prefetch_align_mask     = 0xFFFFE000u;  // 13-bit alignment
inline constexpr uint32_t tpc_prefetch_padding_packets = 13;          // Synapse numUploadKernelEbPad
inline constexpr uint32_t tpc_cmd_prefetch            = 0x10u;        // icache_prefetch_64kb

struct tpc_launch_form_state {
    bool     ok;    // false: an invalid value was seen (the error was printed)
    uint32_t form;  // 0 = today, 1 = vendor (masked), 2 = vendor_nomask,
                    // 3 = vendor_wait, 4 = vendor_op, 5 = vendor_init (per-engine)
};

// h1317 Item 36: the scal-pass engagement, a process-wide flag. The launcher
// constructor arms it (GGML_GAUDI_SCAL_PASS on AND the scal session up) before
// any build_program call; tpc_launch_form() reads it at call time, so the
// default is in force for every program the process builds after arming.
inline bool & tpc_scal_pass_default_armed_slot() {
    static bool armed = false;
    return armed;
}
inline void tpc_arm_scal_pass_default(bool on) { tpc_scal_pass_default_armed_slot() = on; }
inline bool tpc_scal_pass_default_armed() { return tpc_scal_pass_default_armed_slot(); }

// The GGML_GAUDI_TPC_LAUNCH_FORM value, parsed ONCE per process (trap 77; the
// read costs a getenv plus strcmps, and this is the per-program-build path).
// Only the explicit value is cached here; the scal-pass default is applied at
// call time so arming is order-independent. A test-only resetter follows.
struct tpc_launch_form_env {
    bool     parsed;        // the cache below is filled
    bool     ok;            // false: an invalid explicit value (error printed)
    bool     explicit_set;  // a non-empty value was given (including "default")
    uint32_t explicit_form; // 0 today, 1 vendor (masked), 2 vendor_nomask, 3 vendor_wait, 4 vendor_op, 5 vendor_init
};
inline tpc_launch_form_env & tpc_launch_form_env_slot() {
    static tpc_launch_form_env s{ false, true, false, 0 };
    return s;
}
inline bool & tpc_launch_form_engagement_line_printed() {
    static bool printed = false;
    return printed;
}

inline const tpc_launch_form_state & tpc_launch_form() {
    static const tpc_launch_form_state ours{ true, 0 };
    static const tpc_launch_form_state vendor{ true, 1 };
    static const tpc_launch_form_state vendor_nomask{ true, 2 };
    static const tpc_launch_form_state vendor_wait{ true, 3 };
    static const tpc_launch_form_state vendor_op{ true, 4 };
    static const tpc_launch_form_state vendor_init{ true, 5 };
    static const tpc_launch_form_state refused{ false, 0 };

    tpc_launch_form_env & e = tpc_launch_form_env_slot();
    if (!e.parsed) {
        e.parsed        = true;
        const char * v  = ggml::gaudi::knob_getenv("GGML_GAUDI_TPC_LAUNCH_FORM");
        if (v == nullptr || v[0] == '\0') {
            e.explicit_set  = false;
            e.explicit_form = 0;
        } else if (std::strcmp(v, "default") == 0) {
            e.explicit_set  = true;
            e.explicit_form = 0;
        } else if (std::strcmp(v, "vendor") == 0) {
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: launch form vendor — 13-packet prefetch to tsb_cfg_mtrr_2, "
                         "icache base masked to 0xFFFFE000, prefetch tpc_cmd 0x10, launch tpc_cmd 0x0f "
                         "(GGML_GAUDI_TPC_LAUNCH_FORM)\n");
            e.explicit_set  = true;
            e.explicit_form = 1;
        } else if (std::strcmp(v, "vendor_nomask") == 0) {
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: launch form vendor_nomask — 13-packet prefetch to "
                         "tsb_cfg_mtrr_2, icache base UNMASKED, prefetch tpc_cmd 0x10, launch tpc_cmd 0x0f "
                         "(GGML_GAUDI_TPC_LAUNCH_FORM)\n");
            e.explicit_set  = true;
            e.explicit_form = 2;
        } else if (std::strcmp(v, "vendor_wait") == 0) {
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: launch form vendor_wait — 13-packet prefetch to "
                         "tsb_cfg_mtrr_2, icache base masked to 0xFFFFE000, prefetch tpc_cmd 0x10, "
                         "launch tpc_cmd 0x0f; the prefix is emitted for the WAIT/SIGNAL programs only "
                         "(GGML_GAUDI_TPC_LAUNCH_FORM)\n");
            e.explicit_set  = true;
            e.explicit_form = 3;
        } else if (std::strcmp(v, "vendor_op") == 0) {
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: launch form vendor_op — 13-packet prefetch to "
                         "tsb_cfg_mtrr_2, icache base masked to 0xFFFFE000, prefetch tpc_cmd 0x10, "
                         "launch tpc_cmd 0x0f; the prefix is emitted for the OP programs only "
                         "(GGML_GAUDI_TPC_LAUNCH_FORM)\n");
            e.explicit_set  = true;
            e.explicit_form = 4;
        } else if (std::strcmp(v, "vendor_init") == 0) {
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: launch form vendor_init — 13-packet prefetch to "
                         "tsb_cfg_mtrr_2, icache base masked to 0xFFFFE000, prefetch tpc_cmd 0x10, "
                         "launch tpc_cmd 0x0f; the prefix is emitted once per TPC engine per pass, as "
                         "the head of that engine's first program (GGML_GAUDI_TPC_LAUNCH_FORM)\n");
            e.explicit_set  = true;
            e.explicit_form = 5;
        } else {
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: GGML_GAUDI_TPC_LAUNCH_FORM must be unset/empty, \"vendor\", "
                         "\"vendor_nomask\", \"vendor_wait\", \"vendor_op\", \"vendor_init\" or \"default\" "
                         "(got \"%s\"); refusing the launch\n",
                         v);
            e.ok = false;
        }
    }
    if (!e.ok) {
        return refused;
    }
    if (e.explicit_set) {
        switch (e.explicit_form) {
            case 1: return vendor;
            case 2: return vendor_nomask;
            case 3: return vendor_wait;
            case 4: return vendor_op;
            case 5: return vendor_init;
            default: return ours;
        }
    }
    // unset/empty: the scal-pass default. h1317 Item 36 armed `vendor` (the
    // prefix before every kernel program); h1331 makes it `vendor_init` (the
    // prefix once per TPC engine per pass), the user's decision of 2026-12-10
    // after the four-process interleaves: the pass reads -4.16 % against
    // shipped on the 27B tg64 and -5.52 % on the 1B with it, against -10.18 %
    // and -15.52 % with `vendor`. `vendor` stays reachable by name as the A/B
    // control; `default` still restores our form.
    if (tpc_scal_pass_default_armed()) {
        if (!tpc_launch_form_engagement_line_printed()) {
            tpc_launch_form_engagement_line_printed() = true;
            std::fprintf(stderr,
                         "ggml-gaudi: tpc: launch form vendor_init (scal pass default — 13-packet "
                         "prefetch to tsb_cfg_mtrr_2, icache base masked to 0xFFFFE000, prefetch "
                         "tpc_cmd 0x10, launch tpc_cmd 0x0f; the prefix is emitted once per TPC engine "
                         "per pass, as the head of that engine's first program; "
                         "GGML_GAUDI_TPC_LAUNCH_FORM=vendor restores the prefix before every program, "
                         "=default restores our form)\n");
        }
        return vendor_init;
    }
    return ours;
}

// h1326: true when the resolved (once, at init) form is vendor_init. The scal
// pass and the launcher read this instead of re-deriving the number.
inline bool tpc_launch_form_is_vendor_init() {
    const tpc_launch_form_state & lf = tpc_launch_form();
    return lf.ok && lf.form == 5;
}

// h1414: the prefix decision's form/class/command predicate, shared by
// build_program and the launcher's build-cache prefix state so the two cannot
// drift. `claimed_first` is build_program's per-engine claim result under
// form 5 (ignored for every other form and for an unnamed engine).
inline bool program_prefetch_eligible(const tpc_launch_form_state & lf, uint32_t cmd, program_role role) {
    bool prefetch = lf.form != 0 && (cmd & tpc_cmd_prefetch) != 0;
    if ((lf.form == 3 && role != program_role::sync) || (lf.form == 4 && role != program_role::op)) {
        prefetch = false;  // the class-scoped forms emit the prefix for one class only
    }
    return prefetch;
}

// h1414: what build_program WILL decide for an OP launch built with
// tpc_cmd_from_knob and an engine already chosen by the launcher, WITHOUT
// claiming it: `engine_supplied` is true when the caller will pass an engine
// id (form 5 under batch); `engine_is_first` is whether that engine is not yet
// in the per-pass set (i.e. claim() would return true). The short-circuit
// matches build_program: no prefetch command means no claim.
inline bool op_program_prefetch(const tpc_cmd_knob_state & k, const tpc_launch_form_state & lf,
                                bool engine_supplied, bool engine_is_first) {
    if (!k.ok || !lf.ok) {
        return false;
    }
    if (!program_prefetch_eligible(lf, k.value, program_role::op)) {
        return false;
    }
    if (lf.form == 5 && engine_supplied) {
        return engine_is_first;
    }
    return true;
}
inline bool op_program_prefetch(bool engine_supplied, bool engine_is_first) {
    return op_program_prefetch(tpc_cmd_op_state(), tpc_launch_form(), engine_supplied, engine_is_first);
}

// Test-only: clear the process-wide caches so one test process can walk every
// GGML_GAUDI_TPC_LAUNCH_FORM value and the scal-pass arming in turn. No
// production caller invokes it (the state is deliberately process-lifetime).
inline void tpc_launch_form_reset_for_test() {
    tpc_launch_form_env_slot()                = tpc_launch_form_env{ false, true, false, 0 };
    tpc_launch_form_engagement_line_printed() = false;
    tpc_scal_pass_default_armed_slot()        = false;
}

// h1337 Item 3 fix: whether the per-partition `so.message` word is patched into
// a TPC command buffer. The S26 ordering-fence path writes it; the armed MME
// cast (GGML_GAUDI_MME_IN_PASS) writes it too, independent of the fence, so its
// +1 producer signal reaches the descriptor. The default path writes nothing.
// Pure and card-free, so a host test pins the decision the launcher applies.
inline bool tpc_so_msg_written(bool order_fence, bool order_so_write, bool order_signal_qman, bool mme_cast) {
    return (order_fence && order_so_write && !order_signal_qman) || mme_cast;
}

inline program_layout build_program(cb::builder & b, const tpc::desc & d, uint64_t kernel_va,
                                    const uint64_t lut[4] = nullptr, uint32_t pulses = 0,
                                    bool exec_eng_barrier = false,
                                    uint32_t tpc_cmd_value = tpc_cmd_from_knob,
                                    program_role role = program_role::op,
                                    uint32_t engine = tpc_engine_none,
                                    tpc_prefetch_pass * prefetch_pass = nullptr,
                                    const tpc_cmd_knob_state * cmd_state = nullptr,
                                    const tpc_launch_form_state * launch_form_state = nullptr) {
    const tpc_cmd_knob_state & k = cmd_state != nullptr ? *cmd_state : tpc_cmd_op_state();
    if (!k.ok) {
        return program_layout{};  // refused: no bytes emitted, the caller's check rejects the launch
    }
    const tpc_launch_form_state & lf = launch_form_state != nullptr ? *launch_form_state : tpc_launch_form();
    if (!lf.ok) {
        return program_layout{};  // refused: no bytes emitted
    }
    const uint32_t cmd = tpc_cmd_value == tpc_cmd_from_knob ? k.value : tpc_cmd_value;
    // h1326: the launch write clears 0x10 for EVERY program under every vendor
    // form, whether or not the prefetch prefix was emitted. Keying it on the
    // form (not on the per-program prefix) is byte-identical for forms 0/1/2 and
    // is what makes vendor_wait/vendor_op differ from vendor only in the
    // prefix's presence.
    const bool vendor_launch = lf.form != 0;
    // h1414: the form/class/cmd half of the decision lives in
    // program_prefetch_eligible so the launcher's build-cache prefix state
    // (op_program_prefetch) uses the same predicate.
    bool prefetch = program_prefetch_eligible(lf, cmd, role);
    // h1326 Item 1 (vendor_init): the prefix is the head of each TPC engine's
    // FIRST program in a pass and is omitted on every later program on that
    // engine, so a no-prefix program can never be first on its engine. The
    // engine is the chunk's launch queue id, threaded from the launcher. A
    // caller that names none keeps the legacy per-program prefix (safe
    // over-prefetch, the vendor form). The claim is short-circuited away when
    // the class value has no 0x10 bit, so a knob that disables the prefetch
    // command disables the tracking too.
    if (lf.form == 5 && engine != tpc_engine_none && prefetch_pass != nullptr) {
        prefetch = prefetch && prefetch_pass->claim(engine);
    }
    program_layout lay;
    // The prefix decision, reported to the caller. Set before emission so the
    // refusal returns above (empty layout) stay `prefixed == false`.
    lay.prefixed = prefetch;
    const size_t   start = b.bytes().size();
    if (prefetch) {
        // Synapse's separate prefetch command (Prefetch HW Bug WA): 13 padding
        // WReg32s, the 13-bit-aligned icache base, then tpc_cmd = 0x10 with the
        // engine barrier on the tpc_cmd write only.
        for (uint32_t i = 0; i < tpc_prefetch_padding_packets; i++) {
            b.wreg32(tpc_pad_reg, 0, cb::barrier::none);
        }
        // h1331: every form whose engagement line says "icache base masked to
        // 0xFFFFE000" masks it. Only vendor_nomask (form 2) writes it unmasked.
        // The class-scoped forms (3, 4) were built writing the unmasked base
        // while their lines said masked; with the 0x2000-aligned VA the unit
        // test pins use, the two are the same bytes, so nothing caught it.
        b.wreg32(icache_base_lo,
                 lf.form == 2 ? (uint32_t) kernel_va : (uint32_t) (kernel_va & tpc_prefetch_align_mask),
                 cb::barrier::none);
        b.wreg32(icache_base_hi, (uint32_t) (kernel_va >> 32), cb::barrier::none);
        b.wreg32(tpc_cmd, tpc_cmd_prefetch, cb::barrier::eng);
    }
    b.wreg32(icache_base_hi, (uint32_t) (kernel_va >> 32), cb::barrier::none);
    if (lut != nullptr) {
        b.wreg32(lut_func256_lo, (uint32_t) lut[3], cb::barrier::none);
        b.wreg32(lut_func256_hi, (uint32_t) (lut[3] >> 32), cb::barrier::none);
        b.wreg32(lut_func128_lo, (uint32_t) lut[2], cb::barrier::none);
        b.wreg32(lut_func128_hi, (uint32_t) (lut[2] >> 32), cb::barrier::none);
        b.wreg32(lut_func64_lo, (uint32_t) lut[1], cb::barrier::none);
        b.wreg32(lut_func64_hi, (uint32_t) (lut[1] >> 32), cb::barrier::none);
        b.wreg32(lut_func32_lo, (uint32_t) lut[0], cb::barrier::none);
        b.wreg32(lut_func32_hi, (uint32_t) (lut[0] >> 32), cb::barrier::none);
    }
    b.wreg32(icache_base_lo, (uint32_t) (kernel_va & 0xFFFFFFFFu), cb::barrier::none);
    lay.t0 = (uint32_t) b.bytes().size() + cb_wreg32_value_off;
    b.wreg32(qm_tensor_0, d.tensors[0].base_addr_lo, cb::barrier::none);
    lay.bulk = (uint32_t) b.bytes().size() + cb_wreg_bulk_data_off;
    b.wreg_bulk(qm_tensor_0 + 4, reinterpret_cast<const uint32_t *>(&d) + 1,
                (sizeof(desc) - 4) / sizeof(uint32_t), cb::barrier::none);
    for (uint32_t i = 0; i < pulses; i++) {
        b.wreg32(tpc_block_base + 0xE0, 1, cb::barrier::none);
    }
    // h1317 Item 18: the launch's tpc_cmd. Under the vendor form the prefetch
    // command above already carried 0x10, so this write clears it (0x0F); a
    // class value without the bit is written as given. (h1317 Items 16/17 bug:
    // this write used the raw parameter instead of the resolved `cmd`, so a
    // default-path program wrote the 0xFFFFFFFF sentinel — fixed here.)
    // h1326: keyed on the form, so a vendor_wait/vendor_op program that emitted
    // no prefix still launches with the 0x10 bit cleared.
    b.wreg32(tpc_cmd, vendor_launch ? (cmd & ~tpc_cmd_prefetch) : cmd, cb::barrier::eng);
    b.wreg32(tpc_execute, 1, exec_eng_barrier ? cb::barrier::eng : cb::barrier::none);
    lay.bytes = (uint32_t) (b.bytes().size() - start);
    return lay;
}

} // namespace ggml::gaudi::tpc
