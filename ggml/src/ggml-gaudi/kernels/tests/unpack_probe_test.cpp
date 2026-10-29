// kernels/tests/unpack_probe_test.cpp — what SW_UNPACK | SW_UNPCK_4_TO_8 does
// to a load (K17).
//
// One 256-lane int8 load, stored verbatim. The input is staged so the two
// nibbles of every source byte are distinguishable:
//
//   in[p] = (15 - (p & 0xF)) << 4 | (p & 0xF)     lo = p&0xF, hi = 15-(p&0xF)
//
// and the test prints which of the two plausible maps the hardware produced:
//
//   interleaved  out[2k] = lo(byte k), out[2k+1] = hi(byte k)
//   split        out[k]  = lo(byte k) for k < 128, out[128+k] = hi(byte k)
//
// Print-only, like the x2 probe: the numbers this prints are the spec a
// load-switch Q4_0/MXFP4 kernel and its repack would be written against. The
// only hard assertion is that the load produced *something*, so a broken blob
// or descriptor wiring fails instead of printing a wall of zeros.

#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_UNPACK_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

constexpr int IN_BYTES  = 512;
constexpr int OUT_BYTES = 256;

std::vector<int8_t> run_probe() {
    SimTensor in_t({ IN_BYTES }, tpc_lib_api::DATA_I8);
    SimTensor o_t({ OUT_BYTES }, tpc_lib_api::DATA_I8);

    for (int p = 0; p < IN_BYTES; p++) {
        const int lo = p & 0x0F;
        const int hi = 15 - (p & 0x0F);
        in_t.i8()[p] = (int8_t) ((hi << 4) | lo);
    }
    memset(o_t.i8(), 0xEE, OUT_BYTES);  // canary: an untouched out stays 0xEE

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], in_t);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_UNPACK_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { in_t.descriptor(), o_t.descriptor() };
    h.run(descs);

    return std::vector<int8_t>(o_t.i8(), o_t.i8() + OUT_BYTES);
}

}  // namespace

TEST(UnpackProbeGaudi2, WhatTheLoadProduces) {
    const std::vector<int8_t> o = run_probe();

    printf("[unpack] first 32 out bytes:");
    for (int i = 0; i < 32; i++) {
        printf(" %d", (int) (uint8_t) o[i]);
    }
    printf("\n");

    int canary = 0;
    for (int i = 0; i < OUT_BYTES; i++) {
        if ((uint8_t) o[i] == 0xEE) {
            canary++;
        }
    }
    printf("[unpack] untouched (0xEE) lanes: %d / %d\n", canary, OUT_BYTES);
    // A load that produced nothing means the blob/descriptor wiring is wrong,
    // not that the switch is a no-op (a no-op would copy the packed bytes).
    EXPECT_LT(canary, OUT_BYTES);

    // Which map did we get? Three candidates, measured 2026-10-29:
    //   plain interleaved : out[2k] = lo,             out[2k+1] = hi
    //   replicated        : out[2k] = lo * 0x11,      out[2k+1] = hi * 0x11
    //   split             : out[k] = lo, out[128+k] = hi
    // The card's tpc-clang emits the REPLICATED interleaved form: the low
    // nibble lands in both nibbles of lane 2k and the high nibble in both of
    // lane 2k+1, over 128 consumed source bytes. That is why a value can be
    // read back with a single `shr 4` or `and 0xF` instead of today's
    // and/shr/and/sub pair.
    int plain = 0, replicated = 0, split = 0;
    for (int k = 0; k < 128; k++) {
        const int lo = k & 0x0F;
        const int hi = 15 - (k & 0x0F);
        if ((uint8_t) o[2 * k] == (uint8_t) lo && (uint8_t) o[2 * k + 1] == (uint8_t) hi) {
            plain++;
        }
        if ((uint8_t) o[2 * k] == (uint8_t) (lo * 0x11) &&
            (uint8_t) o[2 * k + 1] == (uint8_t) (hi * 0x11)) {
            replicated++;
        }
        if ((uint8_t) o[k] == (uint8_t) lo && (uint8_t) o[128 + k] == (uint8_t) hi) {
            split++;
        }
    }
    printf("[unpack] plain %d/128, replicated %d/128, split %d/128\n", plain, replicated, split);

    const char * verdict = replicated > plain && replicated > split
                               ? "REPLICATED INTERLEAVED (out[2k]=lo*0x11, out[2k+1]=hi*0x11, 128 src bytes)"
                           : plain > split ? "PLAIN INTERLEAVED (out[2k]=lo, out[2k+1]=hi)"
                           : split > 0     ? "SPLIT (out[k]=lo, out[128+k]=hi)"
                                           : "NEITHER — inspect the dump above";
    printf("[unpack] verdict: %s\n", verdict);
}
