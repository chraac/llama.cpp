// kernels/tests/x2_probe_test.cpp — decode `v_i8_mac_x2_b`'s operand map (K12).
//
// The kernel runs exactly one integer MAC; this test stages one-hot and
// all-ones patterns and reads the int32 accumulator back as f32. Three
// questions, each answered by its own pattern set:
//
//   1. products per lane     a=b=1, c=d=0  ->  out[l] = #products from A/B
//                            a=b=0, c=d=1  ->  #products from C/D
//   2. which position feeds  one-hot a[p] (b=1)  ->  the lanes that light up
//      which lane           one-hot c[p] (d=1)  ->  the lanes that light up
//   3. is the pairing        a[i] = 2i+1 (odd) ->  out[l] = p0 + p1 + 2
//      adjacent positions?   distinguishes "one position per lane" from
//                            "two adjacent positions summed"
//
// Print-only: this is a probe, and the numbers it prints are the spec the
// k-pair kernel is written against.

#include <algorithm>
#include <cstdio>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_X2_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

struct Patterns {
    std::vector<int8_t> a, b, c, d;
    Patterns() : a(256, 0), b(256, 0), c(256, 0), d(256, 0) {}
};

std::vector<float> run_probe(const Patterns & p) {
    SimTensor at({256}, tpc_lib_api::DATA_I8);
    SimTensor bt({256}, tpc_lib_api::DATA_I8);
    SimTensor ct({256}, tpc_lib_api::DATA_I8);
    SimTensor dt({256}, tpc_lib_api::DATA_I8);
    SimTensor o_t({256}, tpc_lib_api::DATA_F32);

    memcpy(at.i8(), p.a.data(), 256);
    memcpy(bt.i8(), p.b.data(), 256);
    memcpy(ct.i8(), p.c.data(), 256);
    memcpy(dt.i8(), p.d.data(), 256);

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], at);
    h.load_tensor(&h.in_defs.inputTensors[1], bt);
    h.load_tensor(&h.in_defs.inputTensors[2], ct);
    h.load_tensor(&h.in_defs.inputTensors[3], dt);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], o_t);

    EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_X2_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { at.descriptor(), bt.descriptor(), ct.descriptor(),
                                                  dt.descriptor(), o_t.descriptor() };
    h.run(descs);

    return std::vector<float>(o_t.f32(), o_t.f32() + 256);
}

void print_lanes(const char * tag, const std::vector<float> & o) {
    printf("[x2] %-22s lanes:", tag);
    for (int l = 0; l < 256; l++) {
        if (o[l] != 0.0f) {
            printf(" %d:%g", l, (double) o[l]);
        }
    }
    printf("\n");
}

}  // namespace

TEST(X2ProbeGaudi2, ProductsPerLane) {
    Patterns ones;
    std::fill(ones.a.begin(), ones.a.end(), (int8_t) 1);
    std::fill(ones.b.begin(), ones.b.end(), (int8_t) 1);
    std::fill(ones.c.begin(), ones.c.end(), (int8_t) 1);
    std::fill(ones.d.begin(), ones.d.end(), (int8_t) 1);

    Patterns ab = ones;
    ab.c.assign(256, 0);
    ab.d.assign(256, 0);
    const std::vector<float> o_ab = run_probe(ab);
    print_lanes("a*b only (a=b=1)", o_ab);
    printf("[x2] a*b lanes nonzero: %d\n",
           (int) std::count_if(o_ab.begin(), o_ab.end(), [](float v) { return v != 0.0f; }));

    Patterns cd = ones;
    cd.a.assign(256, 0);
    cd.b.assign(256, 0);
    const std::vector<float> o_cd = run_probe(cd);
    print_lanes("c*d only (c=d=1)", o_cd);
    printf("[x2] c*d lanes nonzero: %d\n",
           (int) std::count_if(o_cd.begin(), o_cd.end(), [](float v) { return v != 0.0f; }));

    const std::vector<float> o_all = run_probe(ones);
    print_lanes("both (all ones)", o_all);
}

TEST(X2ProbeGaudi2, PositionMap) {
    // one-hot sweeps: which lanes a single A or C position feeds
    const int probes[] = { 0, 1, 2, 31, 32, 63, 64, 65, 126, 127, 128, 129, 130, 191, 192, 254, 255 };
    for (int p : probes) {
        Patterns pa;
        pa.a[p] = 1;
        std::fill(pa.b.begin(), pa.b.end(), (int8_t) 1);
        char tag[64];
        snprintf(tag, sizeof(tag), "a[%d]=1,b=1", p);
        print_lanes(tag, run_probe(pa));

        Patterns pc;
        pc.c[p] = 1;
        std::fill(pc.d.begin(), pc.d.end(), (int8_t) 1);
        snprintf(tag, sizeof(tag), "c[%d]=1,d=1", p);
        print_lanes(tag, run_probe(pc));
    }
}

TEST(X2ProbeGaudi2, AdjacentPairing) {
    // a[i] = odd values 2i+1 (>= 63 wraps; use (i&0x3f)*2+1 to stay in range):
    // out[l] = sum of the values at the positions lane l reads, so a lane that
    // reads positions p0 and p0+1 reports 2*(p0&0x3f)+1 + 2*((p0+1)&0x3f)+1.
    Patterns pc;
    for (int i = 0; i < 256; i++) {
        pc.a[i] = (int8_t) (((i & 0x3f) << 1) | 1);
    }
    std::fill(pc.b.begin(), pc.b.end(), (int8_t) 1);
    const std::vector<float> o = run_probe(pc);
    for (int l = 0; l < 8; l++) {
        printf("[x2] pair a[2(p&63)+1] lane %d: %g\n", l, (double) o[l]);
    }
    for (int l = 124; l < 136; l++) {
        printf("[x2] pair a[2(p&63)+1] lane %d: %g\n", l, (double) o[l]);
    }
    for (int l = 252; l < 256; l++) {
        printf("[x2] pair a[2(p&63)+1] lane %d: %g\n", l, (double) o[l]);
    }
    SUCCEED();
}
