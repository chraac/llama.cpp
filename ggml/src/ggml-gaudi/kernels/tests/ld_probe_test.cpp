// kernels/tests/ld_probe_test.cpp — what a global scalar load broadcasts, and
// what a vector-type cast does (K28', h19).
//
// A split GEMV needs a 256-byte operand that repeats a 32-bit word (the x2
// MAC reads every operand at position 4*row + chunk). Two undocumented facts
// decide whether one load can build it: the granularity at which a global
// scalar load fills a VRF, and whether `(char256)` from a wider vector is a
// bit reinterpretation or a numeric conversion. x[i] = i so the bytes name
// their source offset.
//
// MEASURED 2026-10-31: i32 lanes read 0x08080808, i16 lanes 0x0808, i8 bytes 8
// — the load broadcasts one BYTE regardless of width, and the wide->byte cast
// is byte 8 again. No packed broadcast exists, so no single instruction can
// build a stride-4 operand. That is the falsification of K28'.

#include <cstdio>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_LD_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

struct Out {
    std::vector<int32_t> i32;
    std::vector<int16_t> i16;
    std::vector<int>     i8;
    std::vector<int>     i8_cast;
};

Out run_probe() {
    SimTensor x({256}, tpc_lib_api::DATA_I8);
    SimTensor o32({64}, tpc_lib_api::DATA_I32);
    SimTensor o16({128}, tpc_lib_api::DATA_I16);
    SimTensor o8({256}, tpc_lib_api::DATA_I8);
    SimTensor o32c({256}, tpc_lib_api::DATA_I8);
    for (int i = 0; i < 256; i++) {
        x.i8()[i] = (int8_t) i;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.in_defs.outputTensorNr = 4;
    h.load_tensor(&h.in_defs.outputTensors[0], o32);
    h.load_tensor(&h.in_defs.outputTensors[1], o16);
    h.load_tensor(&h.in_defs.outputTensors[2], o8);
    h.load_tensor(&h.in_defs.outputTensors[3], o32c);

    EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_LD_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), o32.descriptor(), o16.descriptor(),
                                                  o8.descriptor(), o32c.descriptor() };
    h.run(descs);

    Out o;
    o.i32.assign(o32.i32(), o32.i32() + 64);
    o.i16.assign((int16_t *) o16.data.data(), (int16_t *) o16.data.data() + 128);
    o.i8.assign(o8.i8(), o8.i8() + 256);
    o.i8_cast.assign(o32c.i8(), o32c.i8() + 256);
    return o;
}

}  // namespace

TEST(LdProbeGaudi2, BroadcastGranularity) {
    const Out o = run_probe();

    printf("[ld] i32 lanes:");
    for (int i = 0; i < 4; i++) {
        printf(" 0x%08x", (unsigned) o.i32[i]);
    }
    printf("\n[ld] i16 lanes:");
    for (int i = 0; i < 8; i++) {
        printf(" %d", (int) o.i16[i]);
    }
    printf("\n[ld] i8  bytes:");
    for (int i = 0; i < 12; i++) {
        printf(" %d", o.i8[i]);
    }
    printf("\n[ld] cast(bytes):");
    for (int i = 0; i < 12; i++) {
        printf(" %d", o.i8_cast[i]);
    }
    printf("\n");

    // the 8-bit broadcast every shipped GEMV already relies on
    for (int i = 0; i < 256; i++) {
        ASSERT_EQ(o.i8[i], 8) << "byte " << i;
    }
}
