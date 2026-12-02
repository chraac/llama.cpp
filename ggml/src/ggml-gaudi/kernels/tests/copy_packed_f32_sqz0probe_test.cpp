// kernels/tests/copy_packed_f32_sqz0probe_test.cpp — h1245 sim OUTPUT test for
// copy_packed_f32_sqz0probe_gaudi2 (h325 / h341: the dispatch default for the
// decode conv-state copy, named by GGML_GAUDI_CPY_PACKED_KERNEL).
//
// The shipped packed copy (copy_packed_f32, h299) with exactly three edits:
//   1. reset_sqz_cntr(0, 0) hoisted out of the item loop -- ONE reset per
//      invocation;
//   2. the store coordinate is the CONSTANT partition base {start[0]*48, i1,
//      i2} -- the squeeze counter advances the address by 48 per item;
//   3. the store passes squeeze-counter 0 (not 1).
//
//   src : the conv-input VIEW (base one element in), flat extent 4C-1
//   dst : the dense {3C, 1, S} cache row        conv_input[4c + 1 + k] -> dst[3c + k]
//
// Until h1245 this body had only the h1213 REGISTRATION bite (blob non-empty
// and byte-distinct); its OUTPUT had never been compared. Oracles:
//   1. the CPU reference, exact (injective source values, a -777 sentinel in
//      dst: an unwritten or doubled destination element is visible);
//   2. the shipped copy_packed_f32 body's output, BITWISE, in the one-point-
//      per-simulation decomposition (the h299/h306 vendor-partitioner
//      workaround -- see copy_packed_f32_test.cpp);
//   3. the production A/B control: the copy_f32 current-stride form.
// Plus the mechanism the workaround hides: TWO index-space points in ONE
// RunSimulation (the h299 boundary: 1 and 2 points are bit-exact), with
// UNshifted bases, so item 1's destination is reached only through the
// counter's advance (edits 1 + 2 as the hardware runs them).
//
// BITE HOOK (SIM_PLANT_REF=1): the reference reads each packed sub-row one
// element further in (conv_input[4c + 2 + k]); the comparator must FAIL,
// naming the sequence / channel / tap.

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_PACKED_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_PACKED_F32_SQZ0PROBE;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

// Bind the three S11/h29 ordering tensors exactly as SimHarness::run() does
// (the packed cases drive RunSimulation per point themselves).
void bind_sync(SimHarness & h, std::vector<tpc_tests::TensorDesc2> & descs) {
    h.sim_mailbox_.i32()[0] = 0;
    h.sim_dep_.i32()[0]     = 1;  // the pass sequence to publish
    h.sim_word_.i32()[0]    = 0;
    h.load_tensor(&h.in_defs.outputTensors[h.in_defs.outputTensorNr++], h.sim_mailbox_);
    h.load_tensor(&h.in_defs.outputTensors[h.in_defs.outputTensorNr++], h.sim_dep_);
    h.load_tensor(&h.in_defs.outputTensors[h.in_defs.outputTensorNr++], h.sim_word_);
    descs.push_back(h.sim_mailbox_.descriptor());
    descs.push_back(h.sim_dep_.descriptor());
    descs.push_back(h.sim_word_.descriptor());
}

// the decode layout: the concat plane is {4, C} per sequence, the view starts
// one element in; injective source values; a sentinel in dst
struct Packed {
    uint64_t c, s;
    uint64_t src_plane, src_flat, dst_flat, items;
    SimTensor src, dst;

    Packed(uint64_t c_, uint64_t s_)
        : c(c_), s(s_), src_plane(4 * c_), src_flat(src_plane - 1), dst_flat(3 * c_),
          items((src_flat + 63) / 64), src({src_plane, 1, s_}, tpc_lib_api::DATA_F32),
          dst({dst_flat, 1, s_}, tpc_lib_api::DATA_F32) {
        for (uint64_t i2 = 0; i2 < s; i2++) {
            for (uint64_t e = 0; e < src_plane; e++) {
                src.f32()[i2 * src_plane + e] = (float) (i2 * 100000 + e);
            }
        }
        for (size_t i = 0; i < dst.data.size() / sizeof(float); i++) {
            dst.f32()[i] = -777.0f;
        }
    }

    // instantiate `id` on the VIEW geometry and hand back the descriptors
    // (src: base one element in, flat {4C-1, 1, S}, sequence stride 4C)
    std::vector<tpc_tests::TensorDesc2> bind(SimHarness & h, uint32_t id) {
        h.in_defs.inputTensorNr = 1;
        h.load_tensor(&h.in_defs.inputTensors[0], src);
        h.in_defs.inputTensors[0].geometry.maxSizes[0] = src_flat;
        h.in_defs.inputTensors[0].geometry.maxSizes[1] = 1;
        h.in_defs.inputTensors[0].geometry.maxSizes[2] = s;
        h.in_defs.outputTensorNr = 1;
        h.load_tensor(&h.in_defs.outputTensors[0], dst);
        h.in_defs.outputTensors[0].geometry.maxSizes[0] = dst_flat;
        h.in_defs.outputTensors[0].geometry.maxSizes[1] = 1;
        h.in_defs.outputTensors[0].geometry.maxSizes[2] = s;
        EXPECT_EQ(h.instantiate(id), tpc_lib_api::GLUE_SUCCESS) << "instantiate id " << id;

        std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), dst.descriptor() };
        descs[0].baseAddrUnion.baseAddr += 4;
        descs[0].dimDescriptors[0].size   = (uint32_t) src_flat;
        descs[0].dimDescriptors[1].size   = 1;
        descs[0].dimDescriptors[2].size   = (uint32_t) s;
        descs[0].dimDescriptors[2].stride = (uint32_t) src_plane;
        bind_sync(h, descs);
        return descs;
    }

    // the reference element: conv_input[4c + 1 + k] through the one-element
    // view base (planted: one element further in). Non-const: SimTensor's
    // element accessors are.
    float want(uint64_t i2, uint64_t ch, uint64_t k) {
        uint64_t e = 4 * ch + 1 + k;
        if (plant_ref()) {
            e = std::min<uint64_t>(e + 1, src_plane - 1);
        }
        return src.f32()[i2 * src_plane + e];
    }

    void check(const char * who) {
        for (uint64_t i2 = 0; i2 < s; i2++) {
            for (uint64_t ch = 0; ch < c; ch++) {
                for (uint64_t k = 0; k < 3; k++) {
                    ASSERT_EQ(dst.f32()[i2 * dst_flat + 3 * ch + k], want(i2, ch, k))
                        << who << ": seq " << i2 << " channel " << ch << " tap " << k;
                }
            }
        }
    }
};

// run `id` ONE index-space point per RunSimulation, the bases advanced per
// item (copy_packed_f32_test.cpp's run_packed_case); the output lands in p.dst
void run_one_point(uint32_t id, Packed & p) {
    SimHarness h;
    std::vector<tpc_tests::TensorDesc2> descs = p.bind(h, id);
    tpc_lib_api::HabanaKernelInstantiation  sub   = h.out_defs;
    sub.indexSpaceGeometry[0] = 1;
    for (uint64_t it = 0; it < p.items; it++) {
        std::vector<tpc_tests::TensorDesc2> d = descs;
        d[0].baseAddrUnion.baseAddr += 64 * it * 4;
        d[0].dimDescriptors[0].size   = (uint32_t) std::min<uint64_t>(64, p.src_flat - 64 * it);
        d[1].baseAddrUnion.baseAddr += 48 * it * 4;
        d[1].dimDescriptors[0].size   = 48;
        VPEStats stats = {};
        tpc_tests::RunSimulation(h.in_defs, sub, d, stats, tpc_tests::e_accessPatternDefaultMode);
    }
    EXPECT_EQ(h.sim_word_.i32()[0], 1) << "sync_publish did not run";
}

// the counter-advance mechanism: TWO points in ONE RunSimulation, bases
// UNshifted within the call (item 0 -> counter 0, item 1 -> counter 48), the
// bases moved only between calls; the output lands in p.dst
void run_two_points(uint32_t id, Packed & p) {
    SimHarness h;
    std::vector<tpc_tests::TensorDesc2> descs = p.bind(h, id);
    tpc_lib_api::HabanaKernelInstantiation  sub   = h.out_defs;
    for (uint64_t it = 0; it < p.items; it += 2) {
        const uint64_t pts = std::min<uint64_t>(2, p.items - it);
        std::vector<tpc_tests::TensorDesc2> d = descs;
        d[0].baseAddrUnion.baseAddr += 64 * it * 4;
        d[0].dimDescriptors[0].size   = (uint32_t) std::min<uint64_t>(64 * pts, p.src_flat - 64 * it);
        d[1].baseAddrUnion.baseAddr += 48 * it * 4;
        d[1].dimDescriptors[0].size   = (uint32_t) (48 * pts);
        sub.indexSpaceGeometry[0]     = (uint32_t) pts;
        VPEStats stats = {};
        tpc_tests::RunSimulation(h.in_defs, sub, d, stats, tpc_tests::e_accessPatternDefaultMode);
    }
    EXPECT_EQ(h.sim_word_.i32()[0], 1) << "sync_publish did not run";
}

// the shipped current form exactly as gaudi-ops.cpp builds it (copy_f32,
// index space {ceil(K1/64), C, S}); the production A/B control, returned in
// the packed order (seq, channel, tap)
std::vector<float> run_current(uint64_t k1, Packed & p) {
    SimTensor src2({p.src_plane, 1, p.s}, tpc_lib_api::DATA_F32);
    SimTensor dst2({k1 * p.c, 1, p.s}, tpc_lib_api::DATA_F32);
    memcpy(src2.f32(), p.src.f32(), p.src.data.size());
    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], src2);
    h.in_defs.inputTensors[0].geometry.maxSizes[0] = k1;
    h.in_defs.inputTensors[0].geometry.maxSizes[1] = p.c;
    h.in_defs.inputTensors[0].geometry.maxSizes[2] = p.s;
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst2);
    h.in_defs.outputTensors[0].geometry.maxSizes[0] = k1;
    h.in_defs.outputTensors[0].geometry.maxSizes[1] = p.c;
    h.in_defs.outputTensors[0].geometry.maxSizes[2] = p.s;
    EXPECT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_COPY_F32), tpc_lib_api::GLUE_SUCCESS);
    std::vector<tpc_tests::TensorDesc2> descs = { src2.descriptor(), dst2.descriptor() };
    descs[0].baseAddrUnion.baseAddr += 4;
    descs[0].dimDescriptors[0].size   = (uint32_t) k1;
    descs[0].dimDescriptors[1].size   = (uint32_t) p.c;
    descs[0].dimDescriptors[1].stride = 4;
    descs[0].dimDescriptors[2].size   = (uint32_t) p.s;
    descs[0].dimDescriptors[2].stride = (uint32_t) p.src_plane;
    descs[1].dimDescriptors[0].size   = (uint32_t) k1;
    descs[1].dimDescriptors[1].size   = (uint32_t) p.c;
    descs[1].dimDescriptors[1].stride = (uint32_t) k1;
    descs[1].dimDescriptors[2].size   = (uint32_t) p.s;
    descs[1].dimDescriptors[2].stride = (uint32_t) (k1 * p.c);
    h.run(descs);
    std::vector<float> out;
    out.reserve((size_t) p.c * 3 * p.s);
    for (uint64_t i2 = 0; i2 < p.s; i2++) {
        for (uint64_t ch = 0; ch < p.c; ch++) {
            for (uint64_t k = 0; k < 3; k++) {
                out.push_back(dst2.f32()[i2 * k1 * p.c + k1 * ch + k]);
            }
        }
    }
    return out;
}

void expect_same(const std::vector<float> & a, const std::vector<float> & b, const char * what) {
    ASSERT_EQ(a.size(), b.size()) << what;
    ASSERT_EQ(memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << what;
}

void check_all(uint64_t c, uint64_t s) {
    Packed probe(c, s);
    run_one_point(GGML_GAUDI2_KERNEL_COPY_PACKED_F32_SQZ0PROBE, probe);
    const std::vector<float> got(probe.dst.f32(), probe.dst.f32() + (size_t) probe.dst_flat * probe.s);

    // 1) the CPU reference (planted: one element further in)
    probe.check("sqz0probe, one point per run");
    // 2) bitwise the shipped packed body on the same fixture
    Packed ship(c, s);
    run_one_point(GGML_GAUDI2_KERNEL_COPY_PACKED_F32, ship);
    expect_same(got, std::vector<float>(ship.dst.f32(), ship.dst.f32() + got.size()),
                "sqz0probe is not bitwise the shipped copy_packed_f32");
    // 3) bitwise the production control (copy_f32, current strides)
    expect_same(got, run_current(3, probe), "sqz0probe differs from the copy_f32 current-stride control");
    // 4) the counter advance: two points per call, bases unshifted within the
    //    call (skipped under the plant: the reference above carries the bite)
    if (!plant_ref()) {
        Packed two(c, s);
        run_two_points(GGML_GAUDI2_KERNEL_COPY_PACKED_F32_SQZ0PROBE, two);
        expect_same(got, std::vector<float>(two.dst.f32(), two.dst.f32() + got.size()),
                    "two points in one RunSimulation (the counter's advance) differs from the "
                    "one-point-per-run decomposition");
    }
}

}  // namespace

TEST(CopyPackedF32Sqz0ProbeGaudi2, OneItem16)   { check_all(16, 1); }
TEST(CopyPackedF32Sqz0ProbeGaudi2, TwoItems32)  { check_all(32, 1); }
// two sequences: both the 4C source and the 3C destination stride2 are walked
TEST(CopyPackedF32Sqz0ProbeGaudi2, TwoSeqs48)   { check_all(48, 2); }
TEST(CopyPackedF32Sqz0ProbeGaudi2, FourItems64) { check_all(64, 1); }
// an odd item count: the last call holds ONE point
TEST(CopyPackedF32Sqz0ProbeGaudi2, FiveItems80) { check_all(80, 1); }

// REGISTRATION (the h1213 bite, kept here so the twin stands alone): the
// probe's blob is non-empty and byte-distinct from the shipped body's
TEST(CopyPackedF32Sqz0ProbeGaudi2, BlobDistinctFromShipped) {
    Packed p(16, 1);
    std::vector<unsigned char> blobs[2];
    const uint32_t ids[2] = { GGML_GAUDI2_KERNEL_COPY_PACKED_F32_SQZ0PROBE, GGML_GAUDI2_KERNEL_COPY_PACKED_F32 };
    for (int i = 0; i < 2; i++) {
        SimHarness h;
        p.bind(h, ids[i]);
        const unsigned char * base = (const unsigned char *) h.out_defs.kernel.kernelElf;
        blobs[i].assign(base, base + h.out_defs.kernel.elfSize);
        ASSERT_FALSE(blobs[i].empty()) << "empty blob for id " << ids[i] << " (a refused instantiate)";
    }
    if (plant_ref()) {
        EXPECT_TRUE(blobs[0] == blobs[1]) << "PLANT: the probe and shipped blobs should be identical";
    } else {
        EXPECT_FALSE(blobs[0] == blobs[1]) << "the sqz0probe blob is the shipped body's (h79)";
    }
}
