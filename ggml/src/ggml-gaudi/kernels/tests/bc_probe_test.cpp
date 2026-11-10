// kernels/tests/bc_probe_test.cpp — h155/W-A: what a global scalar load
// broadcasts when the descriptor's element size is 4 B, and whether one packed
// load can be minted into four per-group byte broadcasts (SHUFFLE).
//
// h19 (ld_probe) measured a byte broadcast for an i8-declared descriptor.
// The descriptor element size is a runtime field, so a kernel cannot express
// the difference; the test declares x32 DATA_I32 (64 elements) and the glue's
// instantiate_bc_probe accepts it. x32[0] = 0x8B0A0908: four distinct bytes,
// one >= 0x80 so sign/zero extension is visible. x8[i] = i is the h19 control.
//
// E0 classifier:
//   o32[0] == 0x8B0A0908            -> a 4-byte packed broadcast EXISTS
//   o32[0] == 0x08080808            -> one byte replicated; no packed load
//   o8c repeats [08 09 0A 8B]       -> (char256) is a bit reinterpretation
//   o8c all 0x08                    -> (char256) is a numeric conversion
// E1: if E0 is packed, m_j[l] must be b_j in all 256 lanes.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_BC_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

constexpr uint32_t kWord = 0x8B0A0908u;  // bytes LSB-first: 08 09 0A 8B

struct Out {
    std::vector<int32_t> o32;
    std::vector<int>     o8c, o8s1, o8s2, o8s3, o8ctl, m0, m1, m2, m3;
};

std::vector<int> bytes_of(SimTensor & t) {
    return std::vector<int>(t.i8(), t.i8() + 256);
}

Out run_probe() {
    SimTensor x32({64}, tpc_lib_api::DATA_I32);
    SimTensor x8({256}, tpc_lib_api::DATA_I8);
    x32.i32()[0] = (int32_t) kWord;
    for (int i = 1; i < 64; i++) {
        x32.i32()[i] = (int32_t) (kWord + (uint32_t) i);
    }
    for (int i = 0; i < 256; i++) {
        x8.i8()[i] = (int8_t) i;
    }

    SimTensor o32({64}, tpc_lib_api::DATA_I32);
    SimTensor o8c({256}, tpc_lib_api::DATA_I8);
    SimTensor o8s1({256}, tpc_lib_api::DATA_I8);
    SimTensor o8s2({256}, tpc_lib_api::DATA_I8);
    SimTensor o8s3({256}, tpc_lib_api::DATA_I8);
    SimTensor o8ctl({256}, tpc_lib_api::DATA_I8);
    SimTensor m0({256}, tpc_lib_api::DATA_I8);
    SimTensor m1({256}, tpc_lib_api::DATA_I8);
    SimTensor m2({256}, tpc_lib_api::DATA_I8);
    SimTensor m3({256}, tpc_lib_api::DATA_I8);

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x32);
    h.load_tensor(&h.in_defs.inputTensors[1], x8);

    h.in_defs.outputTensorNr = 10;
    h.load_tensor(&h.in_defs.outputTensors[0], o32);
    h.load_tensor(&h.in_defs.outputTensors[1], o8c);
    h.load_tensor(&h.in_defs.outputTensors[2], o8s1);
    h.load_tensor(&h.in_defs.outputTensors[3], o8s2);
    h.load_tensor(&h.in_defs.outputTensors[4], o8s3);
    h.load_tensor(&h.in_defs.outputTensors[5], o8ctl);
    h.load_tensor(&h.in_defs.outputTensors[6], m0);
    h.load_tensor(&h.in_defs.outputTensors[7], m1);
    h.load_tensor(&h.in_defs.outputTensors[8], m2);
    h.load_tensor(&h.in_defs.outputTensors[9], m3);

    EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_BC_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = {
        x32.descriptor(), x8.descriptor(),
        o32.descriptor(), o8c.descriptor(), o8s1.descriptor(), o8s2.descriptor(),
        o8s3.descriptor(), o8ctl.descriptor(), m0.descriptor(), m1.descriptor(),
        m2.descriptor(), m3.descriptor()};
    h.run(descs);

    Out o;
    o.o32.assign(o32.i32(), o32.i32() + 64);
    o.o8c  = bytes_of(o8c);
    o.o8s1 = bytes_of(o8s1);
    o.o8s2 = bytes_of(o8s2);
    o.o8s3 = bytes_of(o8s3);
    o.o8ctl = bytes_of(o8ctl);
    o.m0   = bytes_of(m0);
    o.m1   = bytes_of(m1);
    o.m2   = bytes_of(m2);
    o.m3   = bytes_of(m3);
    return o;
}

const char * pattern_name(const std::vector<int> & v) {
    bool rep = true;   // four-byte repeat [b0 b1 b2 b3]
    bool flat = true;  // one byte everywhere
    for (int i = 0; i < 256; i++) {
        if ((v[i] & 0xFF) != (v[i % 4] & 0xFF)) {
            rep = false;
        }
        if ((v[i] & 0xFF) != (v[0] & 0xFF)) {
            flat = false;
        }
    }
    if (flat) {
        return "uniform";
    }
    if (rep) {
        return "4-byte repeat (reinterpretation)";
    }
    return "other";
}

}  // namespace

TEST(BcProbeGaudi2, BroadcastConstruction) {
    const Out o = run_probe();

    printf("[bc] o32[0] = 0x%08x (want 0x%08x packed / 0x08080808 byte-only)\n",
           (unsigned) o.o32[0], (unsigned) kWord);
    const bool packed = (uint32_t) o.o32[0] == kWord;
    printf("[bc] E0 verdict: %s\n", packed ? "PACKED 4-byte broadcast EXISTS"
                                           : "byte-only broadcast (no packed load)");

    printf("[bc] o8c    :");
    for (int i = 0; i < 8; i++) printf(" %02x", o.o8c[i] & 0xFF);
    printf("   %s\n", pattern_name(o.o8c));
    printf("[bc] o8s1   :");
    for (int i = 0; i < 8; i++) printf(" %02x", o.o8s1[i] & 0xFF);
    printf("   %s\n", pattern_name(o.o8s1));
    printf("[bc] o8s2   :");
    for (int i = 0; i < 8; i++) printf(" %02x", o.o8s2[i] & 0xFF);
    printf("   %s\n", pattern_name(o.o8s2));
    printf("[bc] o8s3   :");
    for (int i = 0; i < 8; i++) printf(" %02x", o.o8s3[i] & 0xFF);
    printf("   %s\n", pattern_name(o.o8s3));
    printf("[bc] o8ctl  :");
    for (int i = 0; i < 8; i++) printf(" %02x", o.o8ctl[i] & 0xFF);
    printf("   (h19 control)\n");
    for (int j = 0; j < 4; j++) {
        const std::vector<int> & m = j == 0 ? o.m0 : j == 1 ? o.m1 : j == 2 ? o.m2 : o.m3;
        printf("[bc] m%d     :", j);
        for (int i = 0; i < 8; i++) printf(" %02x", m[i] & 0xFF);
        printf("   %s\n", pattern_name(m));
    }

    // the 8-bit broadcast every shipped GEMV already relies on (h19)
    for (int i = 0; i < 256; i++) {
        ASSERT_EQ(o.o8ctl[i], 8) << "byte " << i;
    }

    if (packed) {
        // E1 exact: the mint chain turned the packed word into four broadcasts
        const std::vector<int> * mints[4] = {&o.m0, &o.m1, &o.m2, &o.m3};
        for (int j = 0; j < 4; j++) {
            const int want = (int) ((kWord >> (8 * j)) & 0xFF);
            for (int l = 0; l < 256; l++) {
                ASSERT_EQ((*mints[j])[l] & 0xFF, want)
                    << "mint " << j << " lane " << l;
            }
        }
    }
}
