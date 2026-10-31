// kernels/tests/s4_probe_test.cpp — pins the three primitives a split-4
// ("64 rows per work item, four k-partitions in the MAC's lane groups") GEMV
// would rest on. It exists because the K28 shape is only viable if the
// per-group activation broadcast is cheap, and that depends entirely on the
// SHUFFLE's direction encoding — which is not documented and was only ever
// exercised through a 16-byte-replicated LUT (K18), where absolute and
// group-relative gathers are indistinguishable.
//
// Measured here (simulator, 2026-10-31):
//   1. read_lane_id_1b_b() IS the element index 0..255.
//   2. v_i8_shuffle_b with direction 0x80|idx gathers RELATIVE to the lane's
//      own 64-byte group: source = 64*(lane>>6) + idx. K18's "bit 7 selects
//      absolute gather" does not hold for the i8/u8 form — MXFP4 works only
//      because its table repeats every 16 bytes, so every group base lands on
//      an identical copy.
//   3. A constant direction (0x80) therefore gives each 64-lane group its own
//      window's byte 0 — the per-group broadcast costs one direction
//      *register*, no LANE_ID.
//
// The consequence is recorded in the session note: a per-group broadcast of
// four *consecutive* activation bytes is not one instruction, so the split-4
// shape needs a re-laid-out (replicated) activation plane on top of its
// per-item fixed cost.

#include <cstdio>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_S4_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

struct ProbeOut {
    std::vector<int8_t> def, lid, autod;
};

// x byte i = i, so a probe result names the source offset the lane read.
// `lane_dir_index(i)` is the direction index (low 7 bits) for element i.
template <typename F>
ProbeOut run_probe(F lane_dir_index) {
    SimTensor x_t({256}, tpc_lib_api::DATA_I8);
    SimTensor d_t({256}, tpc_lib_api::DATA_U8);
    SimTensor o_def({256}, tpc_lib_api::DATA_I8);
    SimTensor o_lid({256}, tpc_lib_api::DATA_I8);
    SimTensor o_auto({256}, tpc_lib_api::DATA_I8);

    for (int i = 0; i < 256; i++) {
        x_t.i8()[i] = (int8_t) i;
        d_t.u8()[i] = (uint8_t) (0x80 | lane_dir_index(i));
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x_t);
    h.load_tensor(&h.in_defs.inputTensors[1], d_t);
    h.in_defs.outputTensorNr = 3;
    h.load_tensor(&h.in_defs.outputTensors[0], o_def);
    h.load_tensor(&h.in_defs.outputTensors[1], o_lid);
    h.load_tensor(&h.in_defs.outputTensors[2], o_auto);

    EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_S4_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { x_t.descriptor(), d_t.descriptor(), o_def.descriptor(),
                                                  o_lid.descriptor(), o_auto.descriptor() };
    h.run(descs);

    ProbeOut out;
    out.def.assign(o_def.i8(), o_def.i8() + 256);
    out.lid.assign(o_lid.i8(), o_lid.i8() + 256);
    out.autod.assign(o_auto.i8(), o_auto.i8() + 256);
    return out;
}

}  // namespace

TEST(S4ProbeGaudi2, LaneIdIsTheElementIndex) {
    const ProbeOut o = run_probe([](int i) { return i >> 6; });
    for (int l = 0; l < 256; l++) {
        ASSERT_EQ((int) (uint8_t) o.lid[l], l) << "lane " << l;
    }
}

TEST(S4ProbeGaudi2, ShuffleIsGroupRelative) {
    // direction index i>>6 for element i: within its own group, so lane l reads
    // source 64*(l>>6) + (l>>6) = 65*(l>>6)
    const ProbeOut o = run_probe([](int i) { return i >> 6; });
    for (int l = 0; l < 256; l++) {
        ASSERT_EQ((int) (uint8_t) o.def[l], 65 * (l >> 6)) << "lane " << l;
    }
}

TEST(S4ProbeGaudi2, ConstantDirectionReadsEachGroupsOwnWindow) {
    // direction 0x80 everywhere: only the group base moves, so lane l reads
    // source 64*(l>>6) — the per-group broadcast a split-4 kernel would use
    const ProbeOut o = run_probe([](int) { return 0; });
    for (int l = 0; l < 256; l++) {
        ASSERT_EQ((int) (uint8_t) o.def[l], 64 * (l >> 6)) << "lane " << l;
    }
}

TEST(S4ProbeGaudi2, LaneIdBuiltDirectionMatchesTheHandBuiltOne) {
    const ProbeOut o = run_probe([](int i) { return i >> 6; });
    for (int l = 0; l < 256; l++) {
        ASSERT_EQ(o.autod[l], o.def[l]) << "lane " << l;
    }
}
