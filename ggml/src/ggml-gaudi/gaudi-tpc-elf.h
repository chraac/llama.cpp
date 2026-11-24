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
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// gaudi-tpc-elf.h — MIT-clean loader view of tpc-clang (v20) kernel ELFs.
//
// The v20 "TPC program header" is byte-for-byte the ELF's `.tpc_metadata`
// section — established empirically 2026-10-23 by feeding libTpcElfReader
// (1.24.2) an oversized zeroed buffer and diffing what it wrote against the
// raw section (h3-oracle-notes.md §7). This replaces the G1-era vendored
// tpc_elf_api.hpp struct in the loader path (that copy stays vendored for
// reference only): its layout disagrees with v20 (e.g. its mmioUse byte is 1
// in every sample, including pure-ALU kernels).
//
// Field semantics below are evidence-tagged:
//   [V] verified across the three in-tree kernel samples + the reader .so
//   [E] extrapolated from the G1 layout, unverified on v20 — the loader
//       safe-defaults these (never acts on them) until rung-3/4 corroborates

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ggml::gaudi {

struct tpc_program_header_v20 {
    static constexpr uint32_t expected_version = 20;
    static constexpr uint32_t march_gaudi2     = 4;

    // section observed at 262 bytes; the reader's struct nominal size is 264
    uint8_t raw[264] = {};

    uint32_t version() const { return rd32(0x00); }               // [V] == 20
    uint32_t march() const { return rd32(0x08); }                 // [V] == 4 on gaudi2
    bool     special_function_used() const { return raw[0x04]; }  // [V] 1 exactly in the reduce_add/SFU kernels
    bool     printf_used() const { return raw[0x05]; }            // [E] 0 in all samples
    bool     lock_unlock() const { return raw[0x06]; }            // [E] 0 in all samples
    // raw[0x07]: 1 in ALL samples incl. pure-ALU add_f32 — NOT mmioUse (that
    // is the G1 position); unidentified v20 flag, deliberately ignored
    bool     mmio_use() const { return false; }                   // safe-default: never honored yet
    uint16_t scalar_load() const { return rd16(0x1a); }           // [E] 0 in all samples
    uint16_t rmw_store() const { return rd16(0x1c); }             // [E] 0 in all samples

private:
    uint16_t rd16(size_t off) const {
        uint16_t v;
        memcpy(&v, raw + off, sizeof(v));
        return v;
    }
    uint32_t rd32(size_t off) const {
        uint32_t v;
        memcpy(&v, raw + off, sizeof(v));
        return v;
    }
};

// loaded kernel ELF — exactly the artifacts the H3 hlthunk loader consumes
struct tpc_elf {
    tpc_program_header_v20 header;

    // h888: KEEP as a pointer+size pair. A std::string_view would carry both
    // fields, but this is binary (ELF .text): every use would need a
    // reinterpret_cast<const char *> and the name would imply text semantics it
    // does not have. C++17 has no span, and the tree has no byte-view type.
    const uint8_t * tpc_binary      = nullptr;  // .text — uploaded to the device
    uint32_t        tpc_binary_size = 0;

    std::string kernel_name;                    // .KernelInfo "KernelName:[...]"

    bool valid() const { return tpc_binary != nullptr && tpc_binary_size > 0 && header.version() != 0; }
};

// Parses + validates a tpc-clang v20 ELF (little-endian ELF64). Returns false
// and fills `error` on any structural problem; `elf` is not copied.
bool load_tpc_elf(const void * elf, size_t size, tpc_elf & out, std::string & error);

} // namespace ggml::gaudi
