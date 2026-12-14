// kernels/tests/dequant_q4_0_f16_test.cpp — sim twin for
// dequant_q4_0_f16_gaudi2, the h1363 original-GGUF-Q4_0 -> f16 strip body.
//
// The fixture fills small Q4_0 tensors with deterministic pseudo-random
// blocks whose per-block f16 deltas cover positive, negative and subnormal
// scales and whose nibbles cover every value 0..15.  The kernel runs in the
// TPC simulator (one index-space row per RunSimulation, the h299 partial-store
// workaround) and EVERY output element is compared bit-for-bit against ggml's
// own dequantize_row_q4_0 result converted with ggml_fp32_to_fp16.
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
    std::ifstream f(DEQUANT_Q4_0_F16_ELF, std::ios::binary);
    if (!f) {
        fprintf(stderr, "dequant_q4_0_f16_test: cannot open %s\n", DEQUANT_Q4_0_F16_ELF);
        return {};
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

uint32_t lcg(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

// Run one shape through the simulator; returns mismatched elements (plus
// clobbered slack words).
uint64_t run_shape(uint64_t rows, uint64_t K, const std::vector<uint8_t> & elf,
                   uint64_t & compared_out, uint64_t & rows_out) {
    const uint64_t row_bytes = (K / 32) * 18;
    const uint64_t B         = K / 32;
    SimTensor src({row_bytes, rows}, tpc_lib_api::DATA_U8);
    SimTensor dst({K, rows}, tpc_lib_api::DATA_F16, 256 * 2);

    // scale palette: positive, negative, subnormal and near-subnormal f16
    static const uint16_t scales[] = {
        0x3C00, 0xBC00, 0x0001, 0x8001, 0x0400, 0x8400, 0x37FF, 0xB7FF,
        0x0003, 0x8002, 0x7BFF, 0xFBFF, 0x3555, 0xB555, 0x03FF, 0x83FF
    };
    uint32_t seed = 0x12345678u + (uint32_t) (rows * 131 + K);
    for (uint64_t r = 0; r < rows; r++) {
        for (uint64_t b = 0; b < B; b++) {
            uint8_t * blk = src.u8() + r * row_bytes + b * 18;
            const uint16_t d = scales[(r * 7 + b * 3 + (lcg(seed) & 0xF)) % 16];
            memcpy(blk, &d, 2);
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
    std::fill(dst.f16(), dst.f16() + (size_t) rows * K + 256, (uint16_t) 0xA5A5);

    SimHarness h;
    h.in_defs.deviceId = tpc_lib_api::DEVICE_ID_GAUDI2;
    h.in_defs.inputTensorNr = 1;
    h.in_defs.inputTensors[0].geometry.maxSizes[0] = row_bytes;
    h.in_defs.inputTensors[0].geometry.maxSizes[1] = 1;
    h.in_defs.inputTensors[0].geometry.minSizes[0] = row_bytes;
    h.in_defs.inputTensors[0].geometry.minSizes[1] = 1;
    h.in_defs.inputTensors[0].geometry.dims = 2;
    h.in_defs.inputTensors[0].geometry.dataType = tpc_lib_api::DATA_U8;
    h.in_defs.outputTensorNr = 1;
    h.in_defs.outputTensors[0].geometry.maxSizes[0] = K;
    h.in_defs.outputTensors[0].geometry.maxSizes[1] = 1;
    h.in_defs.outputTensors[0].geometry.minSizes[0] = K;
    h.in_defs.outputTensors[0].geometry.minSizes[1] = 1;
    h.in_defs.outputTensors[0].geometry.dims = 2;
    h.in_defs.outputTensors[0].geometry.dataType = tpc_lib_api::DATA_F16;

    h.out_defs.indexSpaceRank = 5;
    h.out_defs.indexSpaceGeometry[0] = 1;  // one row per simulation (h299)
    for (int d = 1; d < 5; d++) {
        h.out_defs.indexSpaceGeometry[d] = 1;
    }
    {
        auto & m = h.out_defs.inputTensorAccessPattern[0];
        m.mapping[0].indexSpaceDim = 0; m.mapping[0].a = 0;
        m.mapping[0].start_b = 0; m.mapping[0].end_b = (float) (row_bytes - 1);
        m.mapping[1].indexSpaceDim = 0; m.mapping[1].a = 1;
        m.mapping[1].start_b = 0; m.mapping[1].end_b = 0;
    }
    {
        auto & m = h.out_defs.outputTensorAccessPattern[0];
        m.mapping[0].indexSpaceDim = 0; m.mapping[0].a = 0;
        m.mapping[0].start_b = 0; m.mapping[0].end_b = (float) (K - 1);
        m.mapping[1].indexSpaceDim = 0; m.mapping[1].a = 1;
        m.mapping[1].start_b = 0; m.mapping[1].end_b = 0;
    }
    if (elf.empty() || elf.size() > h.out_defs.kernel.elfSize) {
        return 1;
    }
    memcpy(h.out_defs.kernel.kernelElf, elf.data(), elf.size());
    h.out_defs.kernel.elfSize = (uint32_t) elf.size();

    const bool plant = plant_ref();
    if (plant) {
        printf("SIM_PLANT_REF=1: reference is planted\n");
    }

    std::vector<block_q4_0> row_blocks(B);
    std::vector<float>      ref(K);
    uint64_t bad = 0, compared = 0;
    for (uint64_t r = 0; r < rows; r++) {
        // descriptor for exactly this row, with the base shifted into the
        // full tensor (the per-index-space workaround; dim1 size is 1)
        tpc_tests::TensorDesc2 sd = {};
        sd.baseAddrUnion.baseAddr = (uint64_t) (src.data.data() + r * row_bytes);
        sd.paddingValue = 0;
        sd.configuration = (0u & 3u) | (0x3u << 8) | ((2u - 1u) << 16);
        sd.dimDescriptors[0].size   = (uint32_t) row_bytes;
        sd.dimDescriptors[0].stride = 1;
        sd.dimDescriptors[1].size   = 1;
        sd.dimDescriptors[1].stride = (uint32_t) row_bytes;
        tpc_tests::TensorDesc2 dd = {};
        dd.baseAddrUnion.baseAddr = (uint64_t) (dst.data.data() + r * K * 2);
        dd.paddingValue = 0;
        dd.configuration = (1u & 3u) | (0x3u << 8) | ((2u - 1u) << 16);
        dd.dimDescriptors[0].size   = (uint32_t) K;
        dd.dimDescriptors[0].stride = 1;
        dd.dimDescriptors[1].size   = 1;
        dd.dimDescriptors[1].stride = (uint32_t) K;

        std::vector<tpc_tests::TensorDesc2> descs(2);
        descs[0] = sd;
        descs[1] = dd;
        h.run(descs);

        // CPU reference: ggml's own dequantizer, then f32 -> f16
        memcpy(row_blocks.data(), src.u8() + r * row_bytes, row_bytes);
        dequantize_row_q4_0(row_blocks.data(), ref.data(), (int64_t) K);
        for (uint64_t k = 0; k < K; k++) {
            uint16_t want = (uint16_t) ggml_fp32_to_fp16(ref[k]);
            if (plant && r == 0 && k == 0) {
                want ^= 1u;
            }
            const uint16_t got = dst.f16()[r * K + k];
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
    // slack past the declared output must be untouched
    uint64_t slack_bad = 0;
    for (uint64_t i = rows * K; i < rows * K + 256; i++) {
        if (dst.f16()[i] != 0xA5A5) {
            slack_bad++;
        }
    }
    printf("[dequant_q4_0_f16 twin] shape %llu rows x %llu K: compared %llu elements "
           "over %llu rows (rows 0..%llu included), mismatches %llu, slack_bad %llu\n",
           (unsigned long long) rows, (unsigned long long) K,
           (unsigned long long) compared, (unsigned long long) rows,
           (unsigned long long) (rows - 1), (unsigned long long) bad,
           (unsigned long long) slack_bad);
    compared_out += compared;
    rows_out += rows;
    return bad + slack_bad;
}

}  // namespace

TEST(DequantQ4_0F16Gaudi2, MatchesCpuDequantizeRowQ4_0) {
    const std::vector<uint8_t> elf = read_elf();
    ASSERT_FALSE(elf.empty());

    uint64_t bad = 0;
    uint64_t compared = 0;
    uint64_t rows = 0;
    // shapes cover: prologue+main (5x512), prologue only (3x256), production
    // K (2x5120), tail pairs + single block (2x160), odd pair tail (2x96),
    // and a lone 32-element block (2x32); every shape has rows > 1.
    bad += run_shape(5,  512,  elf, compared, rows);
    bad += run_shape(3,  256,  elf, compared, rows);
    bad += run_shape(2, 5120,  elf, compared, rows);
    bad += run_shape(2,  160,  elf, compared, rows);
    bad += run_shape(2,   96,  elf, compared, rows);
    bad += run_shape(2,   32,  elf, compared, rows);

    printf("[dequant_q4_0_f16 twin] TOTAL compared %llu elements over %llu rows "
           "(rows other than the first included in every shape), mismatches %llu\n",
           (unsigned long long) compared, (unsigned long long) rows,
           (unsigned long long) bad);
    ASSERT_EQ(bad, 0u);
}
