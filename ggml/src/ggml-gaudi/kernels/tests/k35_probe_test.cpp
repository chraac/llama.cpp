// kernels/tests/k35_probe_test.cpp — pin the primitives the vector activation
// quantizer (K35) needs:
//
//   * v_f32_reduce_add / v_f32_reduce_max scope — measured whole-64-lane with
//     the result broadcast to every lane;
//   * v_f32_sel_less_u32_b / v_f32_sel_eq_f32_b: the comparison-true lane takes
//     c, and a lane-masked select really cuts the lanes the reduce sees;
//   * convert_float256_to_char256(SW_LINEAR | SW_RHNE): lane order and .5-tie
//     rounding, which must match the scalar SW_RHNE path the shipped quantizer
//     uses or the determinism hash moves for no reason.
//
// MOV_DUAL_GROUP is printed but not asserted: the simulator does not model it
// (every form returns `income`), so that part runs only as a card oracle.

#include <cmath>
#include <cstdio>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_K35_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

void dump16(const char * name, SimTensor & t, int base = 0) {
    printf("%-8s", name);
    for (int g = 0; g < 4; g++) {
        const float * v = t.f32() + base + g * 16;
        printf(" | g%d: %5.1f %5.1f %5.1f %5.1f", g, v[0], v[1], v[14], v[15]);
    }
    printf("\n");
}

// ties to even: std::rint uses the default FE_TONEAREST mode = RHNE
float rhne(float v) {
    return std::rint(v);
}

}  // namespace

TEST(K35ProbeGaudi2, Primitives) {
    SimTensor x({64}, tpc_lib_api::DATA_F32);
    SimTensor t({256}, tpc_lib_api::DATA_F32);
    SimTensor o_red({128}, tpc_lib_api::DATA_F32);
    SimTensor o_dg({256}, tpc_lib_api::DATA_F32);
    SimTensor o_dgm({128}, tpc_lib_api::DATA_F32);
    SimTensor o_conv({256}, tpc_lib_api::DATA_I8);
    SimTensor o_sel({192}, tpc_lib_api::DATA_F32);

    for (int l = 0; l < 64; l++) {
        x.f32()[l] = (float) l;
    }
    // distinct values across the range, plus exact .5 ties in the first slots
    for (int i = 0; i < 256; i++) {
        t.f32()[i] = (float) i / 16.0f - 8.0f;
    }
    t.f32()[0] = 0.5f;
    t.f32()[1] = 1.5f;
    t.f32()[2] = 2.5f;
    t.f32()[3] = -0.5f;
    t.f32()[4] = -1.5f;
    t.f32()[5] = -2.5f;
    t.f32()[6] = 0.49999997f;  // just below a tie: rounds to 0 either way
    t.f32()[7] = -0.0f;

    SimHarness h;
    h.in_defs.inputTensorNr = 2;
    h.load_tensor(&h.in_defs.inputTensors[0], x);
    h.load_tensor(&h.in_defs.inputTensors[1], t);
    h.in_defs.outputTensorNr = 5;
    SimTensor * outs[5] = { &o_red, &o_dg, &o_dgm, &o_conv, &o_sel };
    for (int i = 0; i < 5; i++) {
        h.load_tensor(&h.in_defs.outputTensors[i], *outs[i]);
    }

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_K35_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs;
    descs.push_back(x.descriptor());
    descs.push_back(t.descriptor());
    for (SimTensor * o : outs) {
        descs.push_back(o->descriptor());
    }
    h.run(descs);

    // 1) reduce scope: whole 64 lanes, broadcast
    for (int l = 0; l < 64; l++) {
        EXPECT_EQ(o_red.f32()[l], 63.0f) << "reduce_max lane " << l;
        EXPECT_EQ(o_red.f32()[64 + l], 2016.0f) << "reduce_add lane " << l;
    }

    // 2) selects: the true lane takes the THIRD argument
    for (int l = 0; l < 64; l++) {
        EXPECT_EQ(o_sel.f32()[l], l < 32 ? 1.0f : 2.0f) << "sel_less lane " << l;
        EXPECT_EQ(o_sel.f32()[64 + l], l == 32 ? 7.0f : 9.0f) << "sel_eq lane " << l;
    }

    // 3) the masked reduce: lanes 32..63 cut, so the max is 31 not 63
    for (int l = 0; l < 64; l++) {
        EXPECT_EQ(o_sel.f32()[128 + l], 31.0f) << "masked reduce_max lane " << l;
    }

    // 4) convert: SW_LINEAR lane order + RHNE
    int mismatches = 0;
    for (int i = 0; i < 256; i++) {
        const int want = (int) rhne(t.f32()[i]);
        if ((int) o_conv.i8()[i] != want) {
            if (mismatches < 12) {
                printf("convert mismatch lane %d: got %d want %d (x=%g)\n", i, (int) o_conv.i8()[i],
                       want, (double) t.f32()[i]);
            }
            mismatches++;
        }
    }
    EXPECT_EQ(mismatches, 0) << "convert_float256_to_char256 != SW_RHNE / lane order moved";

    // 5) mov_dual_group: informational only (the simulator returns `income`)
    dump16("dg1->0", o_dg, 0);
    dump16("dg0->1", o_dg, 64);
    dump16("dg3->2", o_dg, 128);
    dump16("dg2->3", o_dg, 192);
    dump16("dgMlo", o_dgm, 0);
    dump16("dgMhi", o_dgm, 64);
}
