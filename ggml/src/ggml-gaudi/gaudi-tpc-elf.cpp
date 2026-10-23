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

// gaudi-tpc-elf.cpp — minimal ELF32 little-endian section walker for tpc-clang
// v20 kernel ELFs (tpc-clang emits ELF32/EM_386-labeled objects — observed
// 2026-10-23). No libelf, no proprietary headers: section table → names →
// .tpc_metadata / .text / .KernelInfo. Offsets follow the ELF32 spec.

#include "gaudi-tpc-elf.h"

#include <algorithm>
#include <cstring>

namespace ggml::gaudi {

namespace {

bool rd_ok(size_t off, size_t len, size_t size) {
    return off <= size && len <= size - off;
}

uint16_t rd16(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t rd32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

// ELF32 header fields we need (offsets per spec)
constexpr size_t EH_CLASS   = 4;    // 1 = ELF32
constexpr size_t EH_DATA    = 5;    // 1 = little-endian
constexpr size_t EH_SHOFF   = 0x20;
constexpr size_t EH_SHENT   = 0x2e;
constexpr size_t EH_SHNUM   = 0x30;
constexpr size_t EH_SHSTRND = 0x32;
constexpr size_t EH_MIN     = 0x34;

// ELF32 section header fields
constexpr size_t SH_NAME = 0x00;
constexpr size_t SH_OFF  = 0x10;
constexpr size_t SH_SIZE = 0x14;
constexpr size_t SHDR_LEN = 0x28;

struct section_view {
    std::string   name;
    uint32_t      type   = 0;
    uint32_t      offset = 0;
    uint32_t      size   = 0;
    const uint8_t * data = nullptr;  // null when out of bounds
};

} // namespace

bool load_tpc_elf(const void * elf, size_t size, tpc_elf & out, std::string & error) {
    const uint8_t * p = (const uint8_t *) elf;

    if (!rd_ok(0, EH_MIN, size)) {
        error = "too small for an ELF header";
        return false;
    }
    if (!(p[0] == 0x7F && p[1] == 'E' && p[2] == 'L' && p[3] == 'F')) {
        error = "not an ELF";
        return false;
    }
    if (p[EH_CLASS] != 1 || p[EH_DATA] != 1) {
        error = "not a little-endian ELF32";
        return false;
    }

    const uint32_t shoff = rd32(p + EH_SHOFF);
    const uint16_t shent = rd16(p + EH_SHENT);
    const uint16_t shnum = rd16(p + EH_SHNUM);
    const uint16_t shstr = rd16(p + EH_SHSTRND);

    if (shent < SHDR_LEN || !rd_ok(shoff, (size_t) shent * shnum, size)) {
        error = "bad section table";
        return false;
    }
    if (shstr >= shnum) {
        error = "bad section-name string table index";
        return false;
    }

    const uint8_t * shstr_hdr = p + shoff + (size_t) shstr * shent;
    const uint32_t strtab_off = rd32(shstr_hdr + SH_OFF);
    const uint32_t strtab_len = rd32(shstr_hdr + SH_SIZE);
    if (!rd_ok(strtab_off, strtab_len, size)) {
        error = "section-name string table out of bounds";
        return false;
    }
    const char * strtab = (const char *) (p + strtab_off);

    const section_view * meta  = nullptr;
    const section_view * text  = nullptr;
    const section_view * kinfo = nullptr;
    std::vector<section_view> sections;

    for (uint16_t i = 0; i < shnum; i++) {
        const uint8_t * sh = p + shoff + (size_t) i * shent;

        section_view s;
        s.type   = rd32(sh + 0x04);  // sh_type
        s.offset = rd32(sh + SH_OFF);
        s.size   = rd32(sh + SH_SIZE);
        if (rd_ok(s.offset, s.size, size)) {
            s.data = p + s.offset;
        }

        const uint32_t nameoff = rd32(sh + SH_NAME);
        if (nameoff < strtab_len) {
            const char * n = strtab + nameoff;
            s.name.assign(n, strnlen(n, strtab_len - nameoff));
        }

        sections.push_back(s);
    }

    for (const auto & s : sections) {
        if (!s.data) {
            continue;
        }
        if (s.name == ".tpc_metadata") {
            meta = &s;
        } else if (s.name == ".text") {
            text = &s;
        } else if (s.name == ".KernelInfo") {
            kinfo = &s;
        }
    }

    if (!meta) {
        error = "no .tpc_metadata section";
        return false;
    }
    if (!text) {
        error = "no .text section";
        return false;
    }

    // header: copy the section verbatim into the fixed-size view
    const size_t ncopy = meta->size < sizeof(out.header.raw) ? meta->size : sizeof(out.header.raw);
    memcpy(out.header.raw, meta->data, ncopy);

    out.tpc_binary      = text->data;
    out.tpc_binary_size = (uint32_t) text->size;

    if (kinfo) {
        // "KERNELINFOBEGIN KernelName:[<name>] #KERNELINFOEND"
        const char *        needle = "KernelName:[";
        const char *        b      = (const char *) kinfo->data;
        const unsigned char * hay  = kinfo->data;
        const auto *        first  = std::search(hay, hay + kinfo->size, (const unsigned char *) needle,
                                                (const unsigned char *) needle + strlen(needle));
        if (first != hay + kinfo->size) {
            const char * start = (const char *) first + strlen(needle);
            const char * close = (const char *) memchr(start, ']', kinfo->size - (first + strlen(needle) - hay));
            if (close) {
                out.kernel_name.assign(start, close - start);
            }
        }
    }

    const uint32_t version = out.header.version();
    if (version != tpc_program_header_v20::expected_version) {
        error = "unexpected tpc header version " + std::to_string(version) + " (want " +
                std::to_string(tpc_program_header_v20::expected_version) + ")";
        return false;
    }
    if (out.header.march() != tpc_program_header_v20::march_gaudi2) {
        error = "kernel not built for gaudi2 (march=" + std::to_string(out.header.march()) + ")";
        return false;
    }

    return true;
}

} // namespace ggml::gaudi
