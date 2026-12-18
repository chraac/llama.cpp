// kernels/tests/dequant_q4_0_f16_blk128_test.cpp — sim twin for
// dequant_q4_0_f16_blk128_gaudi2, the h1364 repacked-plane (blk128shuf q/d)
// -> f16 strip body.  The output is the MME `ab` B layout: {rows, K} with
// dim0 = rows fastest, element (r, k) at k*rows + r.
//
// The fixture fills original Q4_0 rows with deterministic pseudo-random blocks
// whose per-block f16 deltas cover positive, negative and subnormal scales and
// whose nibbles cover every value 0..15, repacks them exactly as
// q4_0_blk128_repack_host does, runs the kernel in the TPC simulator over the
// whole 1-D index space (full 128-lane vector stores only, so the h299
// partial-store overrun does not apply), and compares EVERY output element
// bit-for-bit against ggml's own dequantize_row_q4_0 + ggml_fp32_to_fp16.
//
// SIM_PLANT_REF=1 corrupts one reference element so the gate is proven to
// bite (the test then exits non-zero).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "sim_test.hpp"
#include "ggml.h"
#include "ggml-quants.h"

using namespace ggml::gaudi::simtest;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

std::vector<uint8_t> read_elf() {
    std::ifstream f(DEQUANT_Q4_0_F16_BLK128_ELF, std::ios::binary);
    if (!f) {
        fprintf(stderr, "dequant_q4_0_f16_blk128_test: cannot open %s\n", DEQUANT_Q4_0_F16_BLK128_ELF);
        return {};
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// q4_0_blk128_repack_host, verbatim layout: per (512-row item, block b,
// 128-row block bi, cc) a 256-B chunk: byte 2r = code(4cc) | code(4cc+1)<<4,
// byte 2r+1 = code(4cc+2) | code(4cc+3)<<4; d plane dst_d[b*rows + row].
void repack_blk128(const std::vector<uint8_t> & src, uint32_t k, uint32_t n,
                   std::vector<uint8_t> & dst_q, std::vector<uint16_t> & dst_d) {
    const uint32_t  nb  = k / 32;
    const uint32_t  np  = n;  // n is a 512-row multiple in this fixture
    dst_q.assign((size_t) (n / 512) * nb * 8192, 0);
    dst_d.assign((size_t) nb * np, 0);
    for (uint32_t row = 0; row < n; row++) {
        const uint32_t item = row / 512;
        const uint32_t loc  = row % 512;
        const uint32_t bi   = loc / 128;
        const uint32_t r    = loc % 128;
        const uint8_t * blk_src = src.data() + (size_t) row * nb * 18;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t * blk = blk_src + (size_t) b * 18;
            dst_d[(size_t) b * np + row] = (uint16_t) (blk[0] | (blk[1] << 8));
            const uint8_t * qs = blk + 2;
            const size_t base = (size_t) item * (nb * 8192) + (size_t) b * 8192 + (size_t) bi * 2048;
            for (uint32_t cc = 0; cc < 8; cc++) {
                const uint8_t * q  = (cc < 4) ? (qs + 4 * cc) : (qs + 4 * cc - 16);
                const int       sh = (cc < 4) ? 0 : 4;
                const uint8_t   c0 = (uint8_t) ((q[0] >> sh) & 0x0F);
                const uint8_t   c1 = (uint8_t) ((q[1] >> sh) & 0x0F);
                const uint8_t   c2 = (uint8_t) ((q[2] >> sh) & 0x0F);
                const uint8_t   c3 = (uint8_t) ((q[3] >> sh) & 0x0F);
                const size_t    off = base + (size_t) cc * 256 + 2 * r;
                dst_q[off]     = (uint8_t) (c0 | (c1 << 4));
                dst_q[off + 1] = (uint8_t) (c2 | (c3 << 4));
            }
        }
    }
}

// Run one shape (rows a 512-row multiple, K a 32 multiple); returns the
// mismatch count (plus clobbered slack words).
uint64_t run_shape(uint64_t rows, uint64_t K, const std::vector<uint8_t> & elf,
                   uint64_t & compared_out) {
    const uint64_t nb        = K / 32;
    const uint64_t row_bytes = nb * 18;
    const uint64_t B         = nb;

    std::vector<uint8_t> src((size_t) rows * row_bytes);
    static const uint16_t scales[] = {
        0x3C00, 0xBC00, 0x0001, 0x8001, 0x0400, 0x8400, 0x37FF, 0xB7FF,
        0x0003, 0x8002, 0x7BFF, 0xFBFF, 0x3555, 0xB555, 0x03FF, 0x83FF
    };
    uint32_t seed = 0x12345678u + (uint32_t) (rows * 131 + K);
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < B; b++) {
            uint8_t * blk = src.data() + r * row_bytes + b * 18;
            const uint16_t d = scales[(r * 7 + b * 3 + (lcg(seed) & 0xF)) % 16];
            blk[0] = (uint8_t) (d & 0xFF);
            blk[1] = (uint8_t) (d >> 8);
            for (int j = 0; j < 16; j++) {
                uint8_t lo, hi;
                if ((b + r) % 5 == 0) {
                    lo = (uint8_t) (j & 0xF);
                    hi = (uint8_t) ((15 - j) & 0xF);
                } else {
                    const uint32_t x = lcg(seed);
                    lo = (uint8_t) ((x >> 8) & 0xF);
                    hi = (uint8_t) ((x >> 16) & 0xF);
                }
                blk[2 + j] = (uint8_t) ((hi << 4) | lo);
            }
        }
    }

    std::vector<uint8_t>  qplane;
    std::vector<uint16_t> dplane;
    repack_blk128(src, (uint32_t) K, (uint32_t) rows, qplane, dplane);

    SimTensor wq({(uint64_t) qplane.size(), 1}, tpc_lib_api::DATA_U8);
    SimTensor wd({rows, nb}, tpc_lib_api::DATA_F16);
    SimTensor out({rows, K}, tpc_lib_api::DATA_F16);
    memcpy(wq.u8(), qplane.data(), qplane.size());
    memcpy(wd.f16(), dplane.data(), dplane.size() * 2);

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], wq);
    h.load_tensor(&h.in_defs.inputTensors[1], wd);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], out);

    h.out_defs.indexSpaceRank = 5;
    h.out_defs.indexSpaceGeometry[0] = (uint32_t) ((rows / 128) * nb);  // flat work items
    for (int d = 1; d < 5; d++) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    for (int t = 0; t < 3; t++) {
        auto & m = (t < 2) ? h.out_defs.inputTensorAccessPattern[t] : h.out_defs.outputTensorAccessPattern[0];
        const uint64_t last = (t == 0) ? (uint64_t) qplane.size() - 1
                                          : (t == 1) ? rows - 1 : K - 1;
        m.mapping[0].indexSpaceDim = 0; m.mapping[0].a = 0;
        m.mapping[0].start_b = 0; m.mapping[0].end_b = (float) last;
        m.mapping[1].indexSpaceDim = 0; m.mapping[1].a = 1;
        m.mapping[1].start_b = 0; m.mapping[1].end_b = 0;
    }
    if (elf.empty() || elf.size() > h.out_defs.kernel.elfSize) {
        return 1;
    }
    memcpy(h.out_defs.kernel.kernelElf, elf.data(), elf.size());
    h.out_defs.kernel.elfSize = (uint32_t) elf.size();

    std::vector<tpc_tests::TensorDesc2> descs = { wq.descriptor(), wd.descriptor(), out.descriptor() };
    h.run(descs);

    const bool plant = plant_ref();
    if (plant) {
        printf("SIM_PLANT_REF=1: reference is planted\n");
    }

    std::vector<block_q4_0> row_blocks(B);
    std::vector<float>      ref(K);
    uint64_t bad = 0, compared = 0;
    for (uint64_t r = 0; r < rows; r++) {
        memcpy(row_blocks.data(), src.data() + r * row_bytes, row_bytes);
        dequantize_row_q4_0(row_blocks.data(), ref.data(), (int64_t) K);
        for (uint64_t k = 0; k < K; k++) {
            uint16_t want = (uint16_t) ggml_fp32_to_fp16(ref[k]);
            if (plant && r == 0 && k == 0) {
                want ^= 1u;
            }
            const uint16_t got = out.f16()[k * rows + r];
            if (got != want) {
                if (bad < 8) {
                    printf("  shape %llux%llu row %llu k %llu: got 0x%04x want 0x%04x\n",
                           (unsigned long long) rows, (unsigned long long) K,
                           (unsigned long long) r, (unsigned long long) k, got, want);
                }
                bad++;
            }
            compared++;
        }
    }
    printf("[dequant_q4_0_f16_blk128 twin] shape %llu rows x %llu K: compared %llu elements "
           "over %llu rows, mismatches %llu\n",
           (unsigned long long) rows, (unsigned long long) K,
           (unsigned long long) compared, (unsigned long long) rows,
           (unsigned long long) bad);
    compared_out += compared;
    return bad;
}

}  // namespace

TEST(DequantQ4_0F16Blk128Gaudi2, MatchesCpuDequantizeRowQ4_0) {
    const std::vector<uint8_t> elf = read_elf();
    ASSERT_FALSE(elf.empty());

    uint64_t bad = 0, compared = 0;
    // (1024, 32): two 512-row items (rb crosses item 0 -> 1), nb = 1
    // (512, 64): one item, nb = 2 (both values of the b decode)
    bad += run_shape(1024, 32, elf, compared);
    bad += run_shape(512,  64, elf, compared);

    printf("[dequant_q4_0_f16_blk128 twin] TOTAL compared %llu elements, mismatches %llu\n",
           (unsigned long long) compared, (unsigned long long) bad);
    ASSERT_EQ(bad, 0u);
}
