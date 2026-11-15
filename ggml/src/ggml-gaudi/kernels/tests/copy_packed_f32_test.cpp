// kernels/tests/copy_packed_f32_test.cpp — sim golden-value test for
// copy_packed_f32_gaudi2 (h299).
//
// The packed conv-state copy consumes the VIEW source: the descriptor base is
// one element past the concat plane (conv_input + 4 B) and its flat extent is
// 4*C-1. One work item = one 64-lane contiguous load (16 channels x 4 taps)
// plus one squeeze store of the 48 kept lanes to 48 consecutive destination
// elements. It must reproduce dst[3c+k] = conv_input[4c+1+k] exactly.
//
// The destinations here are the claim-admitted delta-net-base form
// (delta-net-base.cpp build_conv_state): a dense {3*C, 1, S} row whose
// per-sequence stride is 3*C. (bailingmoe3's 3-D cache view has dim2 stride
// 3*3*C and is NOT admitted by the dispatch gate, so it never reaches this
// kernel.)
//
// The dropped source lane is (lane & 3) == 3, i.e. the next channel's x_proj
// row / the oldest tap of the next period. The mask and the view base are a
// pair: base-at-conv_input with (lane & 3) != 0 passed a synthetic sim once
// and corrupted the card (h293). This case pins the faithful pair.
//
// SIMULATOR NOTE (h299, measured): the 1.24.2 test core's chunked index-space
// partitioner overruns the destination buffer for this kernel when index-space
// dim0 has more than two points — ASAN reports StoreSlotGen4 writing the 192-B
// (48-lane) squeezed vector at coordinate 3C, i.e. one phantom work point past
// the end (C=48 and C=64 crash; C=16/32 pass). The kernel body is not at fault:
// run with ONE index-space point per simulation (the per-partition
// decomposition the runtime itself performs) it is bit-exact at every shape,
// and 1/2-point single-shot runs cost 80/160 cycles, exactly linear. So the
// packed cases below run one point per simulation and sum; the current-form
// control still runs the whole index space in one call.
//
// The last test is the h299 pre-card gate over the REAL decode shape
// (K1=3, C=10240, S=1): both forms' cycle counts are printed. PASS: packed
// >= 2x fewer cycles and the current form's count is consistent with the
// measured ~140 us/copy.

#include <algorithm>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_F32;
using ggml::gaudi::glue::GGML_GAUDI2_KERNEL_COPY_PACKED_F32;
using ggml::gaudi::simtest::SimHarness;
using ggml::gaudi::simtest::SimTensor;

namespace {

// Bind the three S11/h29 ordering tensors exactly as SimHarness::run() does,
// then run one index-space point per simulation.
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

// The packed body is only defined for the decode layout: the concat plane is
// {4, C} per sequence and the view starts one element in.
void run_packed_case(uint64_t c, uint64_t s, uint64_t & cycles) {
    const uint64_t src_plane = 4 * c;  // dense concat plane {4, C} per sequence
    const uint64_t src_flat  = src_plane - 1;  // the view's extent (one element in)
    const uint64_t dst_flat  = 3 * c;          // dense cache row per sequence
    const uint64_t items     = (src_flat + 63) / 64;  // C/16

    SimTensor src({src_plane, 1, s}, tpc_lib_api::DATA_F32);
    SimTensor dst({dst_flat, 1, s}, tpc_lib_api::DATA_F32);

    // Injective exact values so a swapped lane/stride is unambiguous.
    for (uint64_t i2 = 0; i2 < s; i2++) {
        for (uint64_t e = 0; e < src_plane; e++) {
            src.f32()[i2 * src_plane + e] = (float) (i2 * 100000 + e);
        }
    }
    for (size_t i = 0; i < dst.data.size() / sizeof(float); i++) {
        dst.f32()[i] = -777.0f;
    }

    SimHarness h;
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

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_COPY_PACKED_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), dst.descriptor() };
    // src: the VIEW base is one element past the plane start; flat {4C-1,1,S},
    // sequence stride 4C (the dense plane).
    descs[0].baseAddrUnion.baseAddr += 4;
    descs[0].dimDescriptors[0].size   = (uint32_t) src_flat;
    descs[0].dimDescriptors[1].size   = 1;
    descs[0].dimDescriptors[2].size   = (uint32_t) s;
    descs[0].dimDescriptors[2].stride = (uint32_t) src_plane;
    // dst: already dense {3C,1,S} with stride 3C from the SimTensor shape.
    bind_sync(h, descs);

    tpc_lib_api::HabanaKernelInstantiation sub = h.out_defs;
    sub.indexSpaceGeometry[0] = 1;

    cycles = 0;
    for (uint64_t it = 0; it < items; it++) {
        std::vector<tpc_tests::TensorDesc2> d = descs;
        d[0].baseAddrUnion.baseAddr += 64 * it * 4;
        d[0].dimDescriptors[0].size   = (uint32_t) std::min<uint64_t>(64, src_flat - 64 * it);
        d[1].baseAddrUnion.baseAddr += 48 * it * 4;
        d[1].dimDescriptors[0].size   = 48;
        VPEStats stats = {};
        cycles += tpc_tests::RunSimulation(h.in_defs, sub, d, stats,
                                           tpc_tests::e_accessPatternDefaultMode);
    }
    EXPECT_EQ(h.sim_word_.i32()[0], 1) << "sync_publish did not run";

    for (uint64_t i2 = 0; i2 < s; i2++) {
        for (uint64_t ch = 0; ch < c; ch++) {
            for (uint64_t k = 0; k < 3; k++) {
                // conv_input[4c + 1 + k], read through the one-element view base
                const float want = src.f32()[i2 * src_plane + 4 * ch + 1 + k];
                ASSERT_EQ(dst.f32()[i2 * dst_flat + 3 * ch + k], want)
                    << "seq " << i2 << " channel " << ch << " tap " << k;
            }
        }
    }
}

// h312: the negative half of the ASAN sim gate. The same faithful mapping as
// run_packed_case, but ONE whole-index-space RunSimulation — the shape the
// 1.24.2 test core mis-partitions and overruns (h299/h306). C=48 -> 3 points,
// dst 3C = 144 f32 = 576 B, so the expected trace is byte-identical to the
// h306 reproducer. DISABLED_ so the normal gtest loop never runs it: it must
// abort. The gate asks for it explicitly with --gtest_also_run_disabled_tests
// and requires AddressSanitizer + StoreSlotGen4 + WRITE of size 192 +
// 576-byte region; rc=0 here means the overrun no longer reproduces.
void run_whole_index_space_case(uint64_t c, uint64_t s) {
    const uint64_t src_plane = 4 * c;  // dense concat plane {4, C} per sequence
    const uint64_t src_flat  = src_plane - 1;  // the view's extent (one element in)
    const uint64_t dst_flat  = 3 * c;          // dense cache row per sequence
    const uint64_t items     = (src_flat + 63) / 64;  // C/16

    SimTensor src({src_plane, 1, s}, tpc_lib_api::DATA_F32);
    SimTensor dst({dst_flat, 1, s}, tpc_lib_api::DATA_F32);

    for (uint64_t i2 = 0; i2 < s; i2++) {
        for (uint64_t e = 0; e < src_plane; e++) {
            src.f32()[i2 * src_plane + e] = (float) (i2 * 100000 + e);
        }
    }
    for (size_t i = 0; i < dst.data.size() / sizeof(float); i++) {
        dst.f32()[i] = -777.0f;
    }

    SimHarness h;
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

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_COPY_PACKED_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), dst.descriptor() };
    descs[0].baseAddrUnion.baseAddr += 4;  // the VIEW base, one element in
    descs[0].dimDescriptors[0].size   = (uint32_t) src_flat;
    descs[0].dimDescriptors[1].size   = 1;
    descs[0].dimDescriptors[2].size   = (uint32_t) s;
    descs[0].dimDescriptors[2].stride = (uint32_t) src_plane;
    bind_sync(h, descs);

    tpc_lib_api::HabanaKernelInstantiation sub = h.out_defs;
    sub.indexSpaceGeometry[0] = items;  // the WHOLE index space in one call

    VPEStats stats = {};
    tpc_tests::RunSimulation(h.in_defs, sub, descs, stats,
                             tpc_tests::e_accessPatternDefaultMode);

    // only reachable if the vendor fixes the partitioner: the kept lanes must
    // then still be exact, and the gate treats rc=0 as "re-check the overrun".
    for (uint64_t ch = 0; ch < c; ch++) {
        for (uint64_t k = 0; k < 3; k++) {
            ASSERT_EQ(dst.f32()[3 * ch + k], src.f32()[4 * ch + 1 + k])
                << "channel " << ch << " tap " << k;
        }
    }
}

// The shipped current form exactly as gaudi-ops.cpp builds it for the conv
// state: copy_f32 with index space {ceil(K1/64), C, S}, src {K1, C, S} at the
// view base with row stride nb1/es, dst {K1, C, S} with row stride K1.
void run_current_case(uint64_t k1, uint64_t c, uint64_t s, uint64_t & cycles) {
    const uint64_t src_plane = 4 * c;
    const uint64_t dst_flat  = k1 * c;

    SimTensor src({src_plane, 1, s}, tpc_lib_api::DATA_F32);
    SimTensor dst({dst_flat, 1, s}, tpc_lib_api::DATA_F32);

    for (uint64_t i2 = 0; i2 < s; i2++) {
        for (uint64_t e = 0; e < src_plane; e++) {
            src.f32()[i2 * src_plane + e] = (float) (i2 * 100000 + e);
        }
    }
    for (size_t i = 0; i < dst.data.size() / sizeof(float); i++) {
        dst.f32()[i] = -777.0f;
    }

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], src);
    h.in_defs.inputTensors[0].geometry.maxSizes[0] = k1;
    h.in_defs.inputTensors[0].geometry.maxSizes[1] = c;
    h.in_defs.inputTensors[0].geometry.maxSizes[2] = s;
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);
    h.in_defs.outputTensors[0].geometry.maxSizes[0] = k1;
    h.in_defs.outputTensors[0].geometry.maxSizes[1] = c;
    h.in_defs.outputTensors[0].geometry.maxSizes[2] = s;

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_COPY_F32), tpc_lib_api::GLUE_SUCCESS);

    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), dst.descriptor() };
    // src: the view starts one element in; dim0 is K1, dim1 C (row stride 4),
    // dim2 S (sequence stride 4C).
    descs[0].baseAddrUnion.baseAddr += 4;
    descs[0].dimDescriptors[0].size   = (uint32_t) k1;
    descs[0].dimDescriptors[1].size   = (uint32_t) c;
    descs[0].dimDescriptors[1].stride = 4;
    descs[0].dimDescriptors[2].size   = (uint32_t) s;
    descs[0].dimDescriptors[2].stride = (uint32_t) src_plane;
    // dst: {K1, C, S} with row stride K1 and sequence stride K1*C.
    descs[1].dimDescriptors[0].size   = (uint32_t) k1;
    descs[1].dimDescriptors[1].size   = (uint32_t) c;
    descs[1].dimDescriptors[1].stride = (uint32_t) k1;
    descs[1].dimDescriptors[2].size   = (uint32_t) s;
    descs[1].dimDescriptors[2].stride = (uint32_t) dst_flat;
    cycles = h.run(descs);

    for (uint64_t i2 = 0; i2 < s; i2++) {
        for (uint64_t ch = 0; ch < c; ch++) {
            for (uint64_t k = 0; k < k1; k++) {
                const float want = src.f32()[i2 * src_plane + 4 * ch + 1 + k];
                ASSERT_EQ(dst.f32()[i2 * dst_flat + k1 * ch + k], want)
                    << "seq " << i2 << " channel " << ch << " tap " << k;
            }
        }
    }
}

}  // namespace

// one item: the 4C-1 = 63 extent clips the load's last lane (dropped anyway)
TEST(CopyPackedF32Gaudi2, OneItem16) {
    uint64_t cycles = 0;
    run_packed_case(16, 1, cycles);
    EXPECT_EQ(cycles, 80u);
}
TEST(CopyPackedF32Gaudi2, TwoItems32) {
    uint64_t cycles = 0;
    run_packed_case(32, 1, cycles);
    EXPECT_EQ(cycles, 160u);
}
// two sequences: both the 4C source and the 3C destination stride2 are walked
TEST(CopyPackedF32Gaudi2, TwoSeqs48) {
    uint64_t cycles = 0;
    run_packed_case(48, 2, cycles);
}
TEST(CopyPackedF32Gaudi2, FourItems64) {
    uint64_t cycles = 0;
    run_packed_case(64, 1, cycles);
}

// h312 negative gate case: DISABLED_ so CI's normal gtest loop skips it; the
// ASAN gate runs it explicitly and requires the h306 overrun trace. If this
// ever exits 0, the vendor partitioner changed — re-check the workaround.
TEST(CopyPackedF32Gaudi2, DISABLED_WholeIndexSpaceOverrun) {
    run_whole_index_space_case(48, 1);
}

// h299 pre-card gate over the REAL decode shape (K1=3, C=10240, S=1).
TEST(CopyPackedF32Gaudi2, RealShapePackedVsCurrent) {
    uint64_t packed  = 0;
    uint64_t current = 0;
    // packed first: it is the arm under test; the current form is the control
    run_packed_case(10240, 1, packed);
    run_current_case(3, 10240, 1, current);
    printf("[h299-sim] real shape K1=3 C=10240 S=1: packed %llu cycles, current %llu cycles, "
           "ratio %.2fx (packed is %.2fx fewer)\n",
           (unsigned long long) packed, (unsigned long long) current,
           (double) current / (double) packed, (double) current / (double) packed);
    // the gate: >= 2x fewer cycles for the packed form
    EXPECT_GE(current, 2u * packed)
        << "packed form is not >= 2x fewer cycles than the current form";
}
