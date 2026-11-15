// kernels/tests/sim_test.hpp — minimal TPC simulator test harness (H2).
//
// Adapted from github.com/HabanaAI/Habana_Custom_Kernel tests/test_base.{hpp,cpp}
// and tests/tensor.h (Apache-2.0): the allocation/access-pattern/RunSimulation
// contract and the TensorDesc2 data plumbing are theirs; the tensor helper is
// trimmed to the 1-D/2-D f32/bf16 cases our kernels need.
//
// The same test binary runs in the simulator by default and on real silicon
// with TPC_RUNNER=1 (design-notes §9.4) — only the execution backend changes.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <vector>

// proprietary-marked vendor headers — never edit them; the anonymous-struct
// pedantic noise they emit under -Wpedantic is suppressed at the include site
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <gc_interface.h>
#include <tpc_test_core_api.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include "../glue/entry_points.hpp"

namespace ggml::gaudi::simtest {

// ---- bf16 helpers (round-to-nearest-even, matching the TPC convert) ----

inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1;
    u += 0x7FFF + lsb;  // round to nearest even
    return (uint16_t) (u >> 16);
}

// ---- f16 helpers (round to nearest even), for F16 tensor operands ----

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t        expo = (int32_t) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = u & 0x7FFFFFu;
    if (expo <= 0) {
        if (expo < -10) {
            return (uint16_t) sign;
        }
        mant |= 0x800000u;
        const int      shift = 14 - expo;
        uint32_t       m     = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        const uint32_t half  = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) {
            m++;
        }
        return (uint16_t) (sign | m);
    }
    if (expo >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    uint32_t       m   = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) {
            m    = 0;
            expo++;
            if (expo >= 31) {
                return (uint16_t) (sign | 0x7C00u);
            }
        }
    }
    return (uint16_t) (sign | ((uint32_t) expo << 10) | m);
}

inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;
    uint32_t       bits;
    if (expo == 0) {
        if (mant == 0) {
            bits = sign;
        } else {  // subnormal
            int e = -1;
            do {
                mant <<= 1;
                e++;
            } while ((mant & 0x400u) == 0);
            bits = sign | ((uint32_t) (127 - 15 - e) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (expo == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((expo - 15u + 127u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

inline float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float    v;
    memcpy(&v, &u, 4);
    return v;
}

// h315: opt-in activation-only slack. The quantized GEMV and wide-token GEMM
// bodies end their scalar activation access with a full 256-B raw global
// vector load (v_i8_ld_g / v_f16_ld_g) starting at coordinate K-1, so the
// load reads up to 255 B past an exactly-sized activation. On the device that
// over-read lands inside page-padded allocations; the simulator's exactly
// sized SimTensor exposes it under ASAN. This slack models the device's
// padding and is OFF (0) by default. Never apply it to a non-activation
// tensor: the h306 negative case (DISABLED_WholeIndexSpaceOverrun) needs its
// destination to stay exactly 576 B or the gate goes vacuous.
inline size_t sim_act_slack_bytes() {
    const char * v = getenv("SIM_ACT_SLACK");
    return v != nullptr ? (size_t) strtoul(v, nullptr, 0) : 0;
}

// ---- minimal tensor: dims FCD-first, row-contiguous host buffer ----

struct SimTensor {
    uint64_t              sizes[gcapi::MAX_TENSOR_DIM] = {0};
    tpc_lib_api::TensorDataType dtype = tpc_lib_api::DATA_F32;
    size_t                element_size = 4;
    std::vector<uint8_t>  data;

    SimTensor(std::initializer_list<uint64_t> dims, tpc_lib_api::TensorDataType dt, size_t slack = 0) {
        size_t i = 0;
        for (uint64_t d : dims) {
            sizes[i++] = d;
        }
        dtype = dt;
        // 1 B (i8/u8), 2 B (bf16/f16) or 4 B (f32/i32/u32)
        element_size = (dt == tpc_lib_api::DATA_F32 || dt == tpc_lib_api::DATA_I32 ||
                        dt == tpc_lib_api::DATA_U32)
                           ? 4
                       : (dt == tpc_lib_api::DATA_I8 || dt == tpc_lib_api::DATA_U8) ? 1
                                                                                    : 2;
        size_t n = 1;
        for (uint64_t d : dims) {
            n *= d;
        }
        data.assign(n * element_size + slack, 0);
    }

    size_t element_count() const {
        size_t n = 1;
        for (uint64_t d : sizes) {
            n *= d == 0 ? 1 : d;
        }
        return n;
    }

    float * f32() { return (float *) data.data(); }

    int32_t * i32() { return (int32_t *) data.data(); }

    uint8_t * u8() { return data.data(); }

    uint16_t * f16() { return (uint16_t *) data.data(); }

    uint16_t * bf16() { return (uint16_t *) data.data(); }

    int8_t * i8() { return (int8_t *) data.data(); }

    tpc_tests::TensorDesc2 descriptor() const {
        tpc_tests::TensorDesc2 d = {};
        d.baseAddrUnion.baseAddr = (uint64_t) data.data();
        d.paddingValue           = 0;  // pad lanes read/write as zero

        uint32_t validDimMask = 0;
        int      rank         = 0;
        for (uint32_t i = 0; i < gcapi::MAX_TENSOR_DIM; i++) {
            const uint64_t size = sizes[i] == 0 ? 1 : sizes[i];
            if (sizes[i] != 0) {
                validDimMask |= (1u << i);
                rank = i + 1;
            }
            d.dimDescriptors[i].size = (uint32_t) size;
        }
        // FCD-first strides over the *dense* (declared) dims only: the
        // trailing implicit dims are size 1 / stride 1, mirroring how the
        // runtime lays out a rank-R tensor
        uint64_t stride = 1;
        for (uint32_t i = 0; i < gcapi::MAX_TENSOR_DIM; i++) {
            d.dimDescriptors[i].stride = (uint32_t) stride;
            stride *= d.dimDescriptors[i].size;
        }

        // configuration word (HCK tensor.h TENSOR_DESCRIPTOR_CONFIGURATION):
        // elementSizeType | validDimMask << 8 | lastDim << 16 — f32 = 2,
        // bf16 = 1 (element size type codes: 1B=0, 2B=1, 4B=2)
        const uint32_t element_size_type =
            (element_size == 4) ? 2u : (element_size == 2 ? 1u : 0u);
        d.configuration =
            (element_size_type & 0x3) | ((validDimMask & 0x1Fu) << 8) | (((uint32_t) (rank - 1) & 0x7) << 16);
        return d;
    }
};

// ---- harness: parameter-block allocation + RunSimulation (TestBase shape) ----

class SimHarness {
  public:
    static constexpr size_t MAX_TENSORS  = 16;  // gdn_block: 12 operands + 3 ordering
    static constexpr size_t ISA_BUF_SIZE = 1024 * 1024;

    tpc_lib_api::HabanaKernelParams      in_defs  = {};
    // the three S11 ordering tensors every kernel takes last (kernels/sync_gaudi2.h);
    // bound by run() so a case never mentions them
    SimTensor sim_mailbox_ = SimTensor({1}, tpc_lib_api::DATA_I32);
    SimTensor sim_dep_     = SimTensor({1}, tpc_lib_api::DATA_I32);
    SimTensor sim_word_    = SimTensor({1}, tpc_lib_api::DATA_I32);    tpc_lib_api::HabanaKernelInstantiation out_defs = {};

    SimHarness() {
        in_defs.inputTensors  = (tpc_lib_api::Tensor *) calloc(MAX_TENSORS, sizeof(tpc_lib_api::Tensor));
        in_defs.outputTensors = (tpc_lib_api::Tensor *) calloc(MAX_TENSORS, sizeof(tpc_lib_api::Tensor));
        out_defs.inputTensorAccessPattern =
            (tpc_lib_api::TensorAccessPattern *) calloc(MAX_TENSORS, sizeof(tpc_lib_api::TensorAccessPattern));
        out_defs.outputTensorAccessPattern =
            (tpc_lib_api::TensorAccessPattern *) calloc(MAX_TENSORS, sizeof(tpc_lib_api::TensorAccessPattern));
        out_defs.auxiliaryTensors = (tpc_lib_api::AuxTensor *) calloc(MAX_TENSORS, sizeof(tpc_lib_api::AuxTensor));
        out_defs.kernel.elfSize   = ISA_BUF_SIZE;
        out_defs.kernel.kernelElf = malloc(ISA_BUF_SIZE);
    }

    ~SimHarness() {
        free(in_defs.inputTensors);
        free(in_defs.outputTensors);
        free(out_defs.inputTensorAccessPattern);
        free(out_defs.outputTensorAccessPattern);
        free(out_defs.auxiliaryTensors);
        free(out_defs.kernel.kernelElf);
    }

    void load_tensor(tpc_lib_api::Tensor * t, const SimTensor & s) {
        t->geometry.dims = 0;
        for (uint32_t i = 0; i < gcapi::MAX_TENSOR_DIM; i++) {
            if (s.sizes[i] != 0) {
                t->geometry.dims = i + 1;
            }
            t->geometry.maxSizes[i] = s.sizes[i] == 0 ? 1 : s.sizes[i];
            t->geometry.minSizes[i] = t->geometry.maxSizes[i];
        }
        t->geometry.dataType = s.dtype;
    }

    // index-space mapping fuzz mode (design-notes §9.4): re-runs the kernel
    // with the index space sliced the way the runtime might partition it.
    //
    // SIMULATOR OVERRUN (h299, measured; read before writing a test that feeds
    // the WHOLE index space in one call):
    //
    //   1.24.2 test core's chunked index-space partitioner overruns the
    //   destination for COPIED/PACKED (partial-vector) stores once index-space
    //   dim0 has more than two points. Evidence, copy_packed_f32 (48-lane
    //   squeezed store): one whole-index-space RunSimulation is bit-exact at
    //   C=16/32 (1/2 points, 80/160 cycles, exactly linear) and ASAN reports
    //   StoreSlotGen4 writing the 192-B squeezed vector at coordinate 3C — one
    //   phantom work point past the end of the 576-B dst — at C=48/64 (3/4
    //   points). The kernel body is not at fault.
    //
    //   WORKAROUND (do not modify the vendored simulator): drive ONE
    //   index-space point per RunSimulation and sum the cycles, i.e. the
    //   per-partition decomposition the runtime itself performs. See
    //   copy_packed_f32_test.cpp run_packed_case(), which pins
    //   sub.indexSpaceGeometry[0] = 1 and loops. A single-shot whole-index-space
    //   call is safe only for kernels whose body stores a full vector per point.
    //
    //   No assert is added here: this harness boundary cannot distinguish the
    //   hazardous cases, and a blanket "refuse >2 points in one call" rule
    //   would break existing green tests that legitimately exceed it (add_f32
    //   Large1000 = ceil(1000/64) = 16 points on dim0; mul_f32 257x3 = 3, one
    //   work point per row — dim0 = rows, and K is the 64-lane loop inside a
    //   point). The hazard is a partial-vector store, not the point count alone.
    //
    //   VENDOR HAND-OFF (h306/h312) — Intel TPC simulator 1.24.2
    //   (libtpcsim_shared.so BuildId 69f38619f0456bfc06dcc071c1ce732ec4ed51da;
    //   g++ 13.3.0, ubuntu 24.04 builder image). A single RunSimulation whose
    //   index-space dim0 has > 2 points overruns a partial-vector (copied/
    //   packed) store by exactly one work point:
    //     ERROR: AddressSanitizer: heap-buffer-overflow
    //     WRITE of size 192 ... StoreSlotGen4::performOperation
    //     0 bytes after 576-byte region
    //   Boundary: 1 and 2 points are bit-exact and exactly linear (62/124
    //   cycles); 3 points (48 lanes, 576-B dst) overruns.
    //   Workaround: one index-space point per RunSimulation, sum the cycles
    //   (copy_packed_f32_test.cpp run_packed_case: sub.indexSpaceGeometry[0]=1).
    //   Reproducer (durable: agent-plans/llama.cpp/gaudi/tools/
    //   h306_sqz_overrun_repro.cpp):
    //     g++ -std=c++17 -O1 -g -fsanitize=address -fno-omit-frame-pointer
    //       -I/usr/lib/habanatools/include h306_sqz_overrun_repro.cpp -o /tmp/h306/repro
    //       -L/usr/lib/habanatools -ltpc_tests_core_ext -ltpcsim_shared -lpthread
    //     ASAN_OPTIONS=detect_leaks=0 /tmp/h306/repro <build>/kernels/copy_packed_f32_gaudi2.o
    //   rc=0 with value_mismatches=0 at 1/2 points; rc=1 with the trace at 3.
    //   CI gate (h312): docker-gaudi/build_in_container.sh --asan-sims runs the
    //   sim subset under both sanitizer options, then requires
    //   CopyPackedF32Gaudi2.DISABLED_WholeIndexSpaceOverrun to abort with the
    //   trace above (a filter that matches nothing exits 0 and is rejected).
    unsigned int run(std::vector<tpc_tests::TensorDesc2> &            descriptors,
                     tpc_tests::IndexSpaceMappingTest_t               mode =
                         tpc_tests::e_accessPatternDefaultMode) {
        // Every kernel takes the three S11/h29 ordering tensors last (mailbox,
        // dep_idx, word). Bind them here so the individual cases stay unaware:
        // h29 turned dep_idx into the publish VALUE (the pass sequence) and
        // `word` into the previous chunk's completion word, so the kernel
        // copies 1 into `word` — asserted below, which makes every sim case a
        // gate for publish-on-behalf.
        sim_mailbox_.i32()[0] = 0;
        sim_dep_.i32()[0]     = 1;  // the pass sequence to publish
        sim_word_.i32()[0]    = 0;
        const uint32_t saved_out = in_defs.outputTensorNr;
        load_tensor(&in_defs.outputTensors[in_defs.outputTensorNr++], sim_mailbox_);
        load_tensor(&in_defs.outputTensors[in_defs.outputTensorNr++], sim_dep_);
        load_tensor(&in_defs.outputTensors[in_defs.outputTensorNr++], sim_word_);
        descriptors.push_back(sim_mailbox_.descriptor());
        descriptors.push_back(sim_dep_.descriptor());
        descriptors.push_back(sim_word_.descriptor());

        VPEStats stats = {};
        const unsigned int cycles =
            tpc_tests::RunSimulation(in_defs, out_defs, descriptors, stats, mode);
        in_defs.outputTensorNr = saved_out;  // a case may run() more than once
        EXPECT_EQ(sim_word_.i32()[0], 1) << "sync_publish did not run";
        if (getenv("TPC_RUNNER") != nullptr && strcmp(getenv("TPC_RUNNER"), "1") == 0) {
            printf("executed on device\n");
        } else {
            printf("executed in %u cycles (simulation)\n", cycles);
        }
        return cycles;
    }

    // full loop: resolve guid, instantiate, simulate
    tpc_lib_api::GlueCodeReturn instantiate(uint32_t kernel_index) {
        using namespace tpc_lib_api;
        in_defs.deviceId = DEVICE_ID_GAUDI2;

        // caller sets *num_kernels to buffer capacity (the 1Cat glue contract)
        uint32_t count = glue::GGML_GAUDI2_KERNEL_COUNT;
        GuidInfo  guids[glue::GGML_GAUDI2_KERNEL_COUNT] = {};
        EXPECT_EQ(GetKernelGuids(DEVICE_ID_GAUDI2, &count, guids), GLUE_SUCCESS);
        EXPECT_EQ(count, glue::GGML_GAUDI2_KERNEL_COUNT);
        strcpy(in_defs.guid.name, guids[kernel_index].name);

        return InstantiateTpcKernel(&in_defs, &out_defs);
    }
};

// ---- deterministic input (fixed LCG — golden runs are reproducible) ----

inline float lcg_f32(uint32_t & seed) {
    seed = seed * 1664525u + 1013904223u;
    return ((float) (seed >> 8) / (float) (1 << 24) - 0.5f) * 2.0f;  // [-1, 1)
}

}  // namespace ggml::gaudi::simtest
