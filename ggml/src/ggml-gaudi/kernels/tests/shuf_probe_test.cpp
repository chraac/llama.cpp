// kernels/tests/shuf_probe_test.cpp — print the f32 SHUFFLE direction mapping.
//
// Not a pass/fail test: it runs a handful of direction tables through the
// kernel and prints, for every output lane, which source lane came out. That
// single run pins the encoding (position stride, element bits, group bits),
// which the documented table gets wrong and the rope kernel would otherwise
// have to guess at.

#include <cstdio>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_SHUF_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void run_table(const char * name, uint8_t (*fn)(int), int (*want_lane)(int)) {
    SimTensor x({64}, tpc_lib_api::DATA_F32);
    SimTensor dir({256}, tpc_lib_api::DATA_U8);
    SimTensor o({64}, tpc_lib_api::DATA_F32);

    for (int i = 0; i < 64; i++) {
        x.f32()[i] = (float) i;  // out[l] = the source lane it read
    }
    for (int i = 0; i < 256; i++) {
        dir.u8()[i] = fn(i);
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], dir);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_SHUF_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x.descriptor(), dir.descriptor(), o.descriptor() };
    h.run(descs);

    for (int l = 0; l < 64; l++) {
        const float want = (float) want_lane(l);
        ASSERT_EQ(o.f32()[l], want) << name << ": lane " << l << " read lane " << o.f32()[l];
    }
}

}  // namespace

// The f32 SHUFFLE direction operand is NOT what the header documents (bits 0-4
// source element, bit 5 group): measured, a destination lane reads the byte at
// its BYTE offset (4*l) and the hardware resolves
//     source = (l & ~15) | (bit5(dir) ? 8 : 0) | (dir & 7)
// inside the destination lane's own 16-lane group, ignoring bits 3, 4 and 6.
// These two tables pin the rule; rope_f32_gaudi2.c depends on the second.
TEST(ShufProbeGaudi2, GroupRule) {
    // element = lane & 7 and no half bit: identity inside each 16-lane group
    run_table("element = lane & 7",
              [](int i) { return (uint8_t) (((i >> 2) & 7) | 0x80); },
              [](int l) { return (l & ~15) | (l & 7); });
}

TEST(ShufProbeGaudi2, PairExchange) {
    // the pair exchange rope uses: element = (lane & 7) ^ 1, half = lane & 8
    run_table("pair",
              [](int i) {
                  const int lane = i >> 2;
                  return (uint8_t) (((lane & 8) ? 0x20 : 0x00) | ((lane & 7) ^ 1) | 0x80);
              },
              [](int l) { return l ^ 1; });
}
