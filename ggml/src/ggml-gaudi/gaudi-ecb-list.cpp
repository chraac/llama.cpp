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

// A trailing NOP that pads the rest of the 128-byte chunk: 4 bytes of header
// plus `pad_dwords` dwords of payload (eng_arc_cmd_nop_t.padding).
void put_pad_nop(uint8_t * p, uint32_t offset, uint32_t chunk_end) {
    const uint32_t remaining = chunk_end - offset;
    const uint32_t pad_dwords = (remaining - 4) / 4;
    put_u32(p, offset, ecb_nop_word(pad_dwords, /*switch_cq=*/false, /*dma_completion=*/0, /*yield=*/false));
}

}  // namespace

uint32_t build_static_ecb_list(uint8_t * out, uint32_t out_capacity, const static_desc * descs, uint32_t n_descs) {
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

uint32_t build_compute_launch(uint8_t * out, uint32_t out_capacity, const compute_launch & launch) {
    if (out == nullptr || out_capacity < LAUNCH_PROGRAM_SIZE) {
        return 0;
    }
    if (launch.recipe_base_index > 7 || launch.dynamic_list_bytes == 0 || launch.static_list_bytes == 0) {
        return 0;
    }
    if (launch.static_list_core_addr < launch.dynamic_list_core_addr) {
        return 0;
    }
    // both offsets must be whole 256-byte chunks (sched_pkts.cpp asserts)
    const uint32_t static_offset = launch.static_list_core_addr - launch.dynamic_list_core_addr;
    if (static_offset % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0 ||
        launch.dynamic_list_core_addr % DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE != 0) {
        return 0;
    }

    const uint64_t addrs[1]   = { launch.recipe_base };
    const uint8_t  indices[1] = { (uint8_t) launch.recipe_base_index };
    const uint8_t  groups[1]  = { (uint8_t) launch.engine_group };

    uint32_t written = sched_write_update_recipe_base(out, addrs, indices, 1, 1, groups);
    if (written == 0) {
        return 0;
    }
    written += sched_write_dispatch_ecb_list(
        out + written, launch.engine_group,
        /*single_static_chunk=*/launch.static_list_bytes <= STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
        /*single_dynamic_chunk=*/launch.dynamic_list_bytes <= DYNAMIC_COMPUTE_ECB_LIST_BUFF_SIZE,
        static_offset, /*static_list_eng_offset_bytes=*/0, launch.dynamic_list_core_addr);
    return written;
}

}  // namespace ggml::gaudi::ecb
