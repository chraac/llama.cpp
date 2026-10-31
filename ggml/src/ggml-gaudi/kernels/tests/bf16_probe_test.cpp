// kernels/tests/bf16_probe_test.cpp — K29-M0: pin the 128-lane bf16 path.
//
// Four questions, one kernel (kernels/bf16_probe_gaudi2.c), one launch each
// because each wants a different operand pattern:
//
//   1. lane map        a[i] = (i%16)+1, b = 1  ->  independent products put
//                      (i%16)+1 in lane i; pair-summed ones double it
//   2. income          a = b = 1, c = 100      ->  101 (add) or 1 (overwrite)
//   3. rounding        a[i] = 1 + (i%8)/1024   ->  the bf16 the conversion
//                      leaves behind, compared against RNE computed here
//   4. load past dim0  a {64,2} f16 tensor read with one 128-lane load -> the
//                      second row (affine walk) or the pad value (clipping)
//
// Print-only, like x2_probe: the numbers are the spec. The one assertion the
// harness makes for every case is that the kernel published its completion word.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_BF16_PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

struct patterns {
    std::vector<float> a, b, c;  // 128 each, staged as f16 (exact values only)
    std::vector<float> kv;       // 128: row 0 then row 1 of a {64,2} tensor
    patterns() : a(128, 1.0f), b(128, 1.0f), c(128, 0.0f), kv(128, 0.0f) {}
};

struct probe_result {
    std::vector<float> prod, acc, rnd, rnd2, kv;
};

probe_result run_probe(const patterns & p) {
    SimTensor at({128}, tpc_lib_api::DATA_F16);
    SimTensor bt({128}, tpc_lib_api::DATA_F16);
    SimTensor ct({128}, tpc_lib_api::DATA_F16);
    SimTensor kt({64, 2}, tpc_lib_api::DATA_F16);
    SimTensor op_t({128}, tpc_lib_api::DATA_F32);
    SimTensor oa_t({128}, tpc_lib_api::DATA_F32);
    SimTensor or_t({128}, tpc_lib_api::DATA_F32);
    SimTensor o2_t({128}, tpc_lib_api::DATA_F32);
    SimTensor ok_t({128}, tpc_lib_api::DATA_F32);

    for (int i = 0; i < 128; i++) {
        at.f16()[i] = simtest::f32_to_f16_bits(p.a[i]);
        bt.f16()[i] = simtest::f32_to_f16_bits(p.b[i]);
        ct.f16()[i] = simtest::f32_to_f16_bits(p.c[i]);
        kt.f16()[i] = simtest::f32_to_f16_bits(p.kv[i]);
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 4;
    h.load_tensor(&h.in_defs.inputTensors[0], at);
    h.load_tensor(&h.in_defs.inputTensors[1], bt);
    h.load_tensor(&h.in_defs.inputTensors[2], ct);
    h.load_tensor(&h.in_defs.inputTensors[3], kt);
    h.in_defs.outputTensorNr = 5;
    h.load_tensor(&h.in_defs.outputTensors[0], op_t);
    h.load_tensor(&h.in_defs.outputTensors[1], oa_t);
    h.load_tensor(&h.in_defs.outputTensors[2], or_t);
    h.load_tensor(&h.in_defs.outputTensors[3], o2_t);
    h.load_tensor(&h.in_defs.outputTensors[4], ok_t);

    EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_BF16_PROBE), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { at.descriptor(),  bt.descriptor(),
                                                  ct.descriptor(),  kt.descriptor(),
                                                  op_t.descriptor(), oa_t.descriptor(),
                                                  or_t.descriptor(), o2_t.descriptor(),
                                                  ok_t.descriptor() };
    h.run(descs);

    return { std::vector<float>(op_t.f32(), op_t.f32() + 128),
             std::vector<float>(oa_t.f32(), oa_t.f32() + 128),
             std::vector<float>(or_t.f32(), or_t.f32() + 128),
             std::vector<float>(o2_t.f32(), o2_t.f32() + 128),
             std::vector<float>(ok_t.f32(), ok_t.f32() + 128) };
}

// f32 -> bf16, round to nearest even (what the conversion should do)
float bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float r;
    memcpy(&r, &u, sizeof(r));
    return r;
}

void print_vec(const char * tag, const std::vector<float> & v, int lo, int hi) {
    printf("[bf16] %-26s", tag);
    for (int l = lo; l < hi; l++) {
        printf(" %d:%g", l, (double) v[l]);
    }
    printf("\n");
}

}  // namespace

TEST(Bf16ProbeGaudi2, LaneMap) {
    patterns p;
    for (int i = 0; i < 128; i++) {
        p.a[i] = (float) (i % 16) + 1.0f;  // bf16-exact (integers 1..16)
    }
    const probe_result r = run_probe(p);

    print_vec("prod, a=(i%16)+1, b=1", r.prod, 0, 8);
    print_vec("prod (high half)", r.prod, 120, 128);

    int independent = 0, doubled = 0;
    for (int i = 0; i < 128; i++) {
        const float want = (float) (i % 16) + 1.0f;
        if (r.prod[i] == want) {
            independent++;
        }
        if (r.prod[i] == 2.0f * want && i < 64) {
            doubled++;
        }
    }
    printf("[bf16] independent lanes %d/128, pair-summed lanes %d/64\n", independent, doubled);
}

TEST(Bf16ProbeGaudi2, Income) {
    patterns p;
    std::fill(p.c.begin(), p.c.end(), 100.0f);
    const probe_result r = run_probe(p);

    print_vec("acc, a=b=1, c=100", r.acc, 0, 4);
    printf("[bf16] acc[0] = %g  (101 = accumulate, 1 = overwrite)\n", (double) r.acc[0]);
}

TEST(Bf16ProbeGaudi2, OperandRounding) {
    patterns p;
    for (int i = 0; i < 128; i++) {
        // f16-exact, not bf16-exact; alternating sign so the bias direction shows
        const float sign = (i % 2) ? -1.0f : 1.0f;
        p.a[i] = sign * (1.0f + (float) (i % 8) / 1024.0f);
    }
    const probe_result r = run_probe(p);

    int rne[2] = { 0, 0 }, trunc[2] = { 0, 0 };
    for (int i = 0; i < 128; i++) {
        const float want_rne   = bf16_rne(p.a[i]);
        const float want_trunc = (float) ((double) p.a[i] >= 0
                                              ? std::floor((double) p.a[i] * 128.0) / 128.0
                                              : std::ceil((double) p.a[i] * 128.0) / 128.0);
        if (r.rnd[i] == want_rne) {
            rne[0]++;
        }
        if (r.rnd2[i] == want_rne) {
            rne[1]++;
        }
        if (r.rnd[i] == want_trunc) {
            trunc[0]++;
        }
        if (r.rnd2[i] == want_trunc) {
            trunc[1]++;
        }
    }
    printf("[bf16] all_b : RNE %d/128, truncate-toward-zero %d/128\n", rne[0], trunc[0]);
    printf("[bf16] conv  : RNE %d/128, truncate-toward-zero %d/128\n", rne[1], trunc[1]);
    for (int i = 0; i < 8; i++) {
        printf("[bf16] a=%+.9g  all_b=%+.9g  conv=%+.9g  (RNE %+.9g)\n", (double) p.a[i],
               (double) r.rnd[i], (double) r.rnd2[i], (double) bf16_rne(p.a[i]));
    }
}

TEST(Bf16ProbeGaudi2, LoadPastDim0) {
    patterns p;
    for (int i = 0; i < 64; i++) {
        p.kv[i]      = 1000.0f + (float) i;  // row 0 (dims[0] = 64)
        p.kv[64 + i] = 2000.0f + (float) i;  // row 1 (dim1)
    }
    const probe_result r = run_probe(p);

    printf("[bf16] kv[0..2]=%g %g %g  kv[62..66]=%g %g %g %g %g\n", (double) r.kv[0], (double) r.kv[1],
           (double) r.kv[2], (double) r.kv[62], (double) r.kv[63], (double) r.kv[64], (double) r.kv[65],
           (double) r.kv[66]);
    printf("[bf16] verdict: lane 64 is %s\n",
           r.kv[64] >= 2000.0f ? "row 1 (affine walk into dim1)" : "the pad value (dim0 clipping)");
}
