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

// gaudi-cb.cpp — packet emitters over vendor/gaudi2_packets.h (hl-thunk-open,
// MIT). Field layouts come straight from the vendored uapi structs; barrier
// bits land in the shared ctl top byte. Everything is explicit values or
// patch symbols — no addresses are derived from host state, so golden bytes
// (tests/cb_golden/) are stable across builds and machines.

#include "gaudi-cb.h"

#include <cstring>

// vendored HabanaLabs uapi layout (anonymous struct/union members, which ISO
// C++ forbids): the file stays byte-for-byte upstream, so silence -Wpedantic
// here at the include instead of editing it
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include "vendor/gaudi2_packets.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

// the descriptor layer reports payload offsets into those packets (see the
// static_asserts below); it includes gaudi-cb.h again, which is a no-op here
#include "gaudi-tpc-desc.h"

namespace ggml::gaudi::cb {

static_assert(sizeof(packet_wreg32)    == 8,  "uapi layout");
static_assert(sizeof(packet_lin_dma)   == 24, "uapi layout");
static_assert(sizeof(packet_cp_dma)    == 16, "uapi layout");
static_assert(sizeof(packet_msg_short) == 8,  "uapi layout");
static_assert(sizeof(packet_msg_long)  == 16, "uapi layout");
static_assert(sizeof(packet_fence)     == 8,  "uapi layout");
static_assert(sizeof(packet_nop)       == 8,  "uapi layout");
static_assert(sizeof(packet_load_and_exe) == 16, "uapi layout");

// the descriptor layer reports payload offsets into these packets so a launcher
// can build one program per op and re-point it per partition (gaudi-tpc-desc.h
// program_layout); a uapi change must not move them silently. gaudi-cb.h is
// already included above, so this is a one-way dependency at compile time —
// it must stay outside this namespace (it pulls in <string>).
static_assert(offsetof(packet_wreg32, value) == ggml::gaudi::tpc::cb_wreg32_value_off,
              "wreg32 value offset");
static_assert(offsetof(packet_wreg_bulk, values) == ggml::gaudi::tpc::cb_wreg_bulk_data_off,
              "wreg_bulk data offset");
static_assert(offsetof(packet_msg_long, addr) == ggml::gaudi::tpc::cb_msg_long_addr_off,
              "msg_long addr offset");

symbol builder::sym() {
    return symbol{next_sym_++};
}

uint32_t builder::make_ctl(uint8_t opcode, barrier b) {
    // shared ctl top byte across packet types (vendor/gaudi2_packets.h):
    // opcode:5 at bits 24-28, eng_barrier at 29, msg_barrier at 31
    uint32_t ctl = (uint32_t) opcode << 24;
    if ((uint8_t) b & (uint8_t) barrier::eng) {
        ctl |= 1u << 29;
    }
    if ((uint8_t) b & (uint8_t) barrier::msg) {
        ctl |= 1u << 31;
    }
    return ctl;
}

void builder::append(const void * data, size_t size) {
    // resize + memcpy rather than vector::insert(range): with insert, GCC 13's
    // inliner reports a bogus -Wstringop-overflow ("writing 8 bytes into a
    // region of size 0") on every packet emitter inlined into build_launch_cb
    const auto * p   = (const uint8_t *) data;
    const size_t old = buf_.size();
    buf_.resize(old + size);
    memcpy(buf_.data() + old, p, size);
}

void builder::record_patch(symbol s, size_t offset, uint8_t width) {
    patches_.push_back(patch_point{s.id, offset, width});
}

void builder::append_symbol_64(symbol s) {
    const uint64_t sentinel = SYMBOL_SENTINEL64 | s.id;
    record_patch(s, buf_.size(), 8);
    append(&sentinel, sizeof(sentinel));
}

builder & builder::wreg32(uint32_t reg_offset, uint32_t value, barrier b) {
    packet_wreg32 pkt = {};
    pkt.value      = value;
    pkt.ctl        = make_ctl(PACKET_WREG_32, b);
    pkt.reg_offset = reg_offset & 0xFFFF;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::wreg32(uint32_t reg_offset, symbol value, barrier b) {
    // same packet shape; the value word is the sentinel and gets a 4-byte patch
    record_patch(value, buf_.size(), 4);
    wreg32(reg_offset, SYMBOL_SENTINEL32 | value.id, b);
    return *this;
}

builder & builder::wreg_bulk(uint32_t reg_offset, const uint32_t * values, size_t count,
                             barrier b) {
    // uapi: size64 counts 64-bit words after the header — pad an odd count
    // with a zero word so callers never think about parity
    uint32_t pad = 0;
    if ((count & 1) != 0) {
        count = count + 1;
        pad   = 1;
    }
    packet_wreg_bulk pkt = {};
    pkt.size64     = (uint32_t) (count / 2);
    pkt.ctl        = make_ctl(PACKET_WREG_BULK, b);
    pkt.reg_offset = reg_offset & 0xFFFF;
    append(&pkt, sizeof(pkt));
    append(values, (count - pad) * sizeof(uint32_t));
    if (pad) {
        append(&pad, sizeof(uint32_t));  // zero pad word
    }
    return *this;
}

builder & builder::tcl_descriptor(uint32_t tcl_base_reg, const gaudi_tensor_view & t,
                                  symbol addr) {
    // G1 AddTclSeq shape (SynapseAI_Core program.cpp): WRegBulk of the
    // descriptor words (dims + element size) followed by the base-address
    // write. Word order below is our placeholder pending the H2/H3 readback —
    // golden vectors regenerate when it is corrected.
    uint32_t words[2 * GAUDI_MAX_DIMS + 2];
    size_t   n = 0;
    for (int i = 0; i < GAUDI_MAX_DIMS; i++) {
        words[n++] = t.dims[i];
    }
    words[n++] = t.element_size;
    words[n++] = 0;  // reserved
    wreg_bulk(tcl_base_reg, words, n);           // n = 7 words; wreg_bulk pads to 8
    wreg32(tcl_base_reg + (uint32_t) (n * 4), addr, barrier::eng);
    return *this;
}

builder & builder::lin_dma(uint64_t src, uint64_t dst, uint32_t size, barrier b) {
    packet_lin_dma pkt = {};
    pkt.tsize    = size;
    pkt.ctl      = make_ctl(PACKET_LIN_DMA, b);
    pkt.src_addr = src;
    pkt.dst_addr = dst;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::lin_dma(symbol src, symbol dst, uint32_t size, barrier b) {
    packet_lin_dma pkt = {};
    pkt.tsize = size;
    pkt.ctl   = make_ctl(PACKET_LIN_DMA, b);
    append(&pkt, offsetof(packet_lin_dma, src_addr));
    append_symbol_64(src);
    append_symbol_64(dst);
    return *this;
}

builder & builder::lin_dma_memset(uint64_t dst, uint32_t size, barrier b) {
    packet_lin_dma pkt = {};
    pkt.tsize    = size;
    pkt.ctl      = make_ctl(PACKET_LIN_DMA, b);
    pkt.memset   = 1;
    pkt.src_addr = 0;
    pkt.dst_addr = dst;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::cp_dma(uint64_t src, uint32_t size, barrier b) {
    return cp_dma(src, size, b, /*upper_cp=*/false);
}

builder & builder::cp_dma(uint64_t src, uint32_t size, barrier b, bool upper_cp) {
    packet_cp_dma pkt = {};
    pkt.tsize   = size;
    pkt.ctl     = make_ctl(PACKET_CP_DMA, b);
    if (upper_cp) {
        pkt.ctl |= 1u << 5;  // specs/gaudi2/gaudi2_packets.h:353
    }
    pkt.src_addr = src;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::cp_dma(symbol src, uint32_t size, barrier b) {
    packet_cp_dma pkt = {};
    pkt.tsize = size;
    pkt.ctl   = make_ctl(PACKET_CP_DMA, b);
    append(&pkt, offsetof(packet_cp_dma, src_addr));
    append_symbol_64(src);
    return *this;
}

builder & builder::load_and_exe(uint64_t src, bool load, bool exe, bool dst, bool pmap, barrier b) {
    packet_load_and_exe pkt = {};
    pkt.load    = load;
    pkt.exe     = exe;
    pkt.dst     = dst;
    pkt.pmap    = pmap;
    pkt.ctl     = make_ctl(PACKET_LOAD_AND_EXE, b);
    pkt.src_addr = src;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::load_and_exe(symbol src, bool load, bool exe, bool dst, bool pmap, barrier b) {
    packet_load_and_exe pkt = {};
    pkt.load = load;
    pkt.exe  = exe;
    pkt.dst  = dst;
    pkt.pmap = pmap;
    pkt.ctl  = make_ctl(PACKET_LOAD_AND_EXE, b);
    append(&pkt, offsetof(packet_load_and_exe, src_addr));
    append_symbol_64(src);
    return *this;
}

builder & builder::msg_long(uint64_t addr, uint32_t value, barrier b) {
    packet_msg_long pkt = {};
    pkt.value = value;
    pkt.ctl   = make_ctl(PACKET_MSG_LONG, b);
    pkt.addr  = addr;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::msg_long(symbol addr, uint32_t value, barrier b) {
    packet_msg_long pkt = {};
    pkt.value = value;
    pkt.ctl   = make_ctl(PACKET_MSG_LONG, b);
    append(&pkt, offsetof(packet_msg_long, addr));
    append_symbol_64(addr);
    return *this;
}

builder & builder::msg_short_sob(uint16_t addr_offset, uint16_t sync_value, sob_op op,
                                  barrier b) {
    packet_msg_short pkt = {};
    pkt.so_upd.sync_value = sync_value & 0x7FFF;
    pkt.so_upd.mode       = op == sob_op::inc ? 1 : 0;
    pkt.ctl               = make_ctl(PACKET_MSG_SHORT, b);
    pkt.base              = 1;  // sync-object base (add_write_to_sob_pkt)
    pkt.msg_addr_offset   = addr_offset & 0xFFFF;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::msg_short_raw(uint8_t base, uint16_t addr_offset, uint32_t value, barrier b) {
    packet_msg_short pkt = {};
    pkt.value           = value;
    pkt.ctl             = make_ctl(PACKET_MSG_SHORT, b);
    pkt.base            = base & 0x3;
    pkt.msg_addr_offset = addr_offset & 0xFFFF;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::msg_short_mon_config(uint16_t addr_offset, uint8_t wr_num, uint8_t msb_sid, bool long_sob,
                                        bool cq_enable, bool lbw_enable, barrier b) {
    packet_msg_short pkt = {};
    // mon_config_register word (vendor gaudi2_packets.h), as packed by
    // gaudi2_add_config_monitor_pkt; base stays 0 (monitor base)
    pkt.ctl                        = make_ctl(PACKET_MSG_SHORT, b);
    pkt.mon_config_register.wr_num = wr_num & 0x3;
    pkt.mon_config_register.msb_sid = msb_sid & 0xF;
    pkt.mon_config_register.long_sob = long_sob ? 1 : 0;
    pkt.mon_config_register.cq_en = cq_enable ? 1 : 0;
    pkt.mon_config_register.lbw_en = lbw_enable ? 1 : 0;
    pkt.msg_addr_offset = addr_offset & 0xFFFF;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::msg_short_monitor_arm(uint16_t addr_offset, uint8_t sync_group_id,
                                         uint8_t mask, uint16_t sync_value, barrier b) {
    packet_msg_short pkt = {};
    pkt.mon_arm_register.sync_group_id = sync_group_id;
    pkt.mon_arm_register.mask          = mask;
    pkt.mon_arm_register.mode          = 1;  // armed; threshold in sync_value
    pkt.mon_arm_register.sync_value    = sync_value & 0x7FFF;
    pkt.ctl             = make_ctl(PACKET_MSG_SHORT, b);
    pkt.msg_addr_offset = addr_offset & 0xFFFF;
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::fence(uint8_t fence_id, uint8_t dec_val, uint8_t target_val, barrier b) {
    // packet_fence.cfg: dec_val bits 0-3, target_val bits 16-23, id bits 30-31
    // (vendor/gaudi2_packets.h; specs/gaudi2/gaudi2_packets.h verbatim). The id
    // used to be shifted to bit 28, which lands in the reserved gap between
    // target_val and id, so every wait compared CP_FENCE0 whatever the caller
    // asked for. Harmless while every call site passed 0 — until S26 tried
    // fence 1 on 2026-11-04 and the CB hung waiting on fence 0.
    packet_fence pkt = {};
    pkt.cfg       = ((uint32_t) (dec_val & 0x0F)) | ((uint32_t) target_val << 16) |
                ((uint32_t) (fence_id & 0x3) << 30);
    pkt.ctl       = make_ctl(PACKET_FENCE, b);
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::wait(uint32_t cycles, uint8_t inc_val, uint8_t fence_id, barrier b) {
    packet_wait pkt        = {};
    pkt.num_cycles_to_wait = cycles & 0xFFFFFF;
    pkt.inc_val            = inc_val & 0xF;
    pkt.id                 = fence_id & 0x3;
    pkt.ctl                = make_ctl(PACKET_WAIT, b);
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::nop() {
    packet_nop pkt = {};
    pkt.ctl = make_ctl(PACKET_NOP, barrier::none);
    append(&pkt, sizeof(pkt));
    return *this;
}

builder & builder::align_to(size_t bytes) {
    while ((buf_.size() % bytes) != 0) {
        nop();
    }
    return *this;
}

builder & builder::raw_bytes(const void * data, size_t size) {
    append(data, size);
    return *this;
}

void builder::apply_patch(uint32_t id, uint64_t value) {
    for (const auto & p : patches_) {
        if (p.id != id) {
            continue;
        }
        if (p.offset + p.width > buf_.size()) {
            continue;
        }
        for (uint8_t i = 0; i < p.width; i++) {
            buf_[p.offset + i] = (uint8_t) (value >> (8 * i));  // little-endian
        }
    }
}

launch_cb build_launch_cb(const gaudi_launch_desc & d, uint32_t tcl_base_reg, uint32_t kernel_size) {
    builder   b;
    launch_cb out;

    b.fence(0, 1, 1);

    const uint32_t n = d.n_inputs + d.n_outputs;
    for (uint32_t i = 0; i < n && i < GAUDI_MAX_TENSORS; i++) {
        const uint32_t addr_sym = b.sym().id;
        out.tensor_addr[out.n_tensors++] = addr_sym;
        // per-tensor stride: G2 EML sections are TCL_TENSOR_STRIDE apart
        // (h3-oracle-notes.md §6); rung-3 corrects alongside word order
        b.tcl_descriptor(tcl_base_reg + i * TCL_TENSOR_STRIDE, d.tensors[i], symbol{addr_sym});
    }

    out.kernel_addr = b.sym().id;
    b.cp_dma(symbol{out.kernel_addr}, kernel_size);
    b.msg_short_sob(0x10, 1, sob_op::inc);
    b.align_to(64);

    out.bytes   = b.bytes();
    out.patches = b.patches();
    return out;
}

}  // namespace ggml::gaudi::cb
