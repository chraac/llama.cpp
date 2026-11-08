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

// gaudi-cb.h — QMAN command-buffer packet builder (route plan §0/§4; design-
// notes §6.4). Emits raw Gaudi2 CP packets (vendor/gaudi2_packets.h) into a
// byte stream plus a patch table, so the H3 hlthunk loader can prebuild CB
// templates, patch device addresses, and submit with one ioctl.
//
// H2 scope: the deterministic packet stream only — the hlthunk CB envelope,
// mmap'd buffers and ioctl submission are H3. All emitter arguments are
// explicit values or `symbol`s (fixed sentinels + a recorded patch point), so
// golden-byte tests (tests/test-gaudi-cb.cpp) pin byte-exact output.
//
// HONESTY NOTE: G2's true TCL descriptor layout and packet semantics on real
// QMANs are the H3 unknowns. What these emitters pin is *structure and
// determinism* of our stream, not hardware correctness; reg offsets are
// explicit arguments so an H3 correction is a data change, not an API change.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "gaudi-launch.h"

namespace ggml::gaudi::cb {

// a field in the byte stream to be rewritten at launch time (device addresses
// etc.). width is in bytes (4 or 8).
struct patch_point {
    uint32_t id;
    size_t   offset;
    uint8_t  width;
};

// an unpatched field: the builder writes a fixed sentinel (0xC0DE…|id) and
// records the offset, so template bytes are identical across builds.
struct symbol {
    uint32_t id;
};

// barrier bits for the packet ctl word (eng_barrier/msg_barrier)
enum class barrier : uint8_t {
    none    = 0,
    eng     = 1,
    msg     = 2,
    eng_msg = 3,
};

// so_upd.mode — set vs. add (semantics confirmed against HW in H3)
enum class sob_op : uint8_t {
    set = 0,
    inc = 1,
};

class builder {
  public:
    builder() = default;

    // allocate the next patch symbol
    symbol sym();

    // pre-size the byte stream: a launch program is ~1.7 KiB, and growing the
    // vector from zero costs ten-odd reallocations per build
    builder & reserve(size_t bytes) {
        buf_.reserve(bytes);
        return *this;
    }

    // ---- config writes (reg_offset is 16-bit, TPC-CFG-relative in practice) ----
    builder & wreg32(uint32_t reg_offset, uint32_t value, barrier b = barrier::eng_msg);
    builder & wreg32(uint32_t reg_offset, symbol value, barrier b = barrier::eng_msg);
    builder & wreg_bulk(uint32_t reg_offset, const uint32_t * values, size_t count,
                        barrier b = barrier::eng_msg);

    // ---- G1 AddTclSeq-shaped tensor descriptor (one per gaudi_tensor_view).
    // Emits dims/element_size words + the base address as a patched symbol.
    // NOTE: G2 TCL layout is an H3 unknown — tcl_base_reg and word order are
    // explicit so a correction only regenerates the golden vectors.
    builder & tcl_descriptor(uint32_t tcl_base_reg, const gaudi_tensor_view & t, symbol addr);

    // ---- engine data movement / launch ----
    builder & lin_dma(uint64_t src, uint64_t dst, uint32_t size, barrier b = barrier::eng);
    builder & lin_dma(symbol src, symbol dst, uint32_t size, barrier b = barrier::eng);
    // memset form of LIN_DMA (ctl memset bit, src 0): scal's warmupHbmTlb uses it
    // to commit/warm device-side TLB entries for pages the host wrote through the
    // BAR window (scal_init_gaudi2.cpp:414).
    builder & lin_dma_memset(uint64_t dst, uint32_t size, barrier b = barrier::eng);
    // THE launch: TPC fetches the program at src_addr and runs it
    builder & cp_dma(uint64_t src, uint32_t size, barrier b = barrier::eng_msg);
    // upper_cp is bit 5 of the CpDma ctl (specs/gaudi2/gaudi2_packets.h:353);
    // scal sets it on the CpDma that fetches a LoadFWDccm copy program
    builder & cp_dma(uint64_t src, uint32_t size, barrier b, bool upper_cp);
    builder & cp_dma(symbol src, uint32_t size, barrier b = barrier::eng_msg);
    // LOAD_AND_EXE (rung-2 primitive): the QMAN loads a mini-CB / predicate
    // map from src_addr and optionally executes it. cfg bits per the uapi:
    // load, exe, dst (1 = load into CB pointer slot), pmap (predicate map).
    builder & load_and_exe(uint64_t src, bool load, bool exe, bool dst = false, bool pmap = false,
                           barrier b = barrier::eng_msg);
    builder & load_and_exe(symbol src, bool load, bool exe, bool dst = false, bool pmap = false,
                           barrier b = barrier::eng_msg);

    // ---- full-address message writes ----
    // MSG_LONG: a 32-bit write to a full 64-bit address — the G1
    // addMonitorForNode shape (monitor config + SOB resets at absolute
    // sync-manager addresses; h3-oracle-notes.md §8)
    builder & msg_long(uint64_t addr, uint32_t value, barrier b = barrier::eng);
    builder & msg_long(symbol addr, uint32_t value, barrier b = barrier::eng);

    // ---- sync choreography ----
    // SOB write: msg_short with base=1 (sync-object base); addr_offset is
    // the byte offset into the SOB object array (sob_id * 4)
    builder & msg_short_sob(uint16_t addr_offset, uint16_t sync_value, sob_op op,
                            barrier b = barrier::eng);
    // raw msg_short value write at a base-relative offset (monitor payload
    // address/data registers — base 0 = monitor base)
    builder & msg_short_raw(uint8_t base, uint16_t addr_offset, uint32_t value, barrier b = barrier::eng);
    // monitor configuration word (MON_CONFIG + mon_id*4): long/short mode,
    // CQ targeting, write count. Short-mode single-write CQ monitors are the
    // completion-DB shape (tests/common/hlthunk_completion.c, MIT)
    builder & msg_short_mon_config(uint16_t addr_offset, uint8_t wr_num, uint8_t msb_sid, bool long_sob,
                                   bool cq_enable, bool lbw_enable, barrier b = barrier::eng);
    // arm a monitor: mode bit 1 = SOB_EQUAL; sync_group_id = sob_id/8 and
    // mask = ~(1 << (sob_id%8)) select the watched SOB (arm_monitor pkt)
    builder & msg_short_monitor_arm(uint16_t addr_offset, uint8_t sync_group_id, uint8_t mask,
                                    uint16_t sync_value, barrier b = barrier::eng);
    builder & fence(uint8_t fence_id, uint8_t dec_val, uint8_t target_val,
                    barrier b = barrier::eng);
    // WAIT: delay `cycles`, then add inc_val to fence counter `fence_id`. scal
    // always pairs Wait(32,1,0) with Fence(0,1,1) — the fence has nothing to
    // retire against unless the wait incremented the counter first.
    builder & wait(uint32_t cycles, uint8_t inc_val, uint8_t fence_id, barrier b = barrier::eng);

    // ---- stream housekeeping ----
    builder & nop();
    builder & align_to(size_t bytes);  // NOP-pad to a multiple of `bytes`
    // append a pre-built packet stream verbatim (no re-encoding): the
    // bring-up rungs splice captured and built programs into one payload
    builder & raw_bytes(const void * data, size_t size);

    // ---- output ----
    const std::vector<uint8_t> & bytes() const { return buf_; }
    const std::vector<patch_point> & patches() const { return patches_; }

    // rewrite a patched field in place (little-endian) — the H3 launch-time
    // operation; exercised by the golden-byte patch_replay test.
    void apply_patch(uint32_t id, uint64_t value);

  private:
    // every packet's ctl word shares the same top byte: opcode:5, eng_barrier,
    // (swtc), msg_barrier (vendor/gaudi2_packets.h)
    static uint32_t make_ctl(uint8_t opcode, barrier b);

    void append(const void * data, size_t size);
    void record_patch(symbol s, size_t offset, uint8_t width);
    void append_symbol_64(symbol s);  // append 8-byte sentinel + patch record

    std::vector<uint8_t>     buf_;
    std::vector<patch_point> patches_;
    uint32_t                 next_sym_ = 0;
};

// sentinel constants — fixed, so golden bytes never move
static constexpr uint32_t SYMBOL_SENTINEL32 = 0xC0DE0000u;
static constexpr uint64_t SYMBOL_SENTINEL64 = 0xC0DE0000C0DE0000ull;

// per-tensor register stride inside the descriptor block: G2 EML
// KERNEL_TENSOR sections are 0x50 apart (h3-oracle-notes.md §6);
// rung-3 corrects this alongside the word order if the windowed view differs
static constexpr uint32_t TCL_TENSOR_STRIDE = 0x50;

// a built per-op launch CB (§6.4 / G1 ExecuteProgram shape): fence → one
// tcl_descriptor per tensor (inputs then outputs) → CP_DMA(kernel device
// addr, size) → SOB inc → 64B alignment. Tensor base addresses and the
// kernel address are patch symbols, returned for launch-time patching.
struct launch_cb {
    std::vector<uint8_t>     bytes;
    std::vector<patch_point> patches;
    uint32_t                 tensor_addr[GAUDI_MAX_TENSORS] = {};  // symbol ids
    uint32_t                 n_tensors                       = 0;
    uint32_t                 kernel_addr                     = 0;  // symbol id
};

launch_cb build_launch_cb(const gaudi_launch_desc & d, uint32_t tcl_base_reg, uint32_t kernel_size);

}  // namespace ggml::gaudi::cb
