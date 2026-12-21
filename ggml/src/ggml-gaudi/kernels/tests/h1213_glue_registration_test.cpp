// kernels/tests/h1213_glue_registration_test.cpp — prove the 10 newly glued
// op-bitten shipped kernels are REGISTERED, not hard-coded (the h79 lesson).
//
// Each case drives the real glue path -- SimHarness::instantiate() resolves the
// GUID by enum id and calls InstantiateTpcKernel, which validates the operand
// contract and copies the embedded ELF -- then checks the resulting blob is
// NON-EMPTY and BYTE-DISTINCT from the ELF it was derived from (the base body).
// A sim that "passes" by hard-coding the shipped blob would have identical
// bytes: that is NOT registration (h79). So the non-plant arm asserts the blobs
// DIFFER; `SIM_PLANT_REF=1` inverts the assertion (must be identical) so the
// comparator FAILs, naming the kernel -- the bite is provable in ONE build.
//
// The three launcher sync primitives (signal / wait_idx / wait_so) are NOT here:
// their `main` takes only their own operands (no trailing op+3 records), their
// descriptors are built raw by the launcher (gaudi-launch-hlthunk.cpp), and the
// enum-only SimHarness cannot express their arity. They stay card-only by
// design (see elf_manifest.cmake's exclusion note).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sim_test.hpp"

using namespace ggml::gaudi;
using namespace ggml::gaudi::glue;
using namespace ggml::gaudi::simtest;
using namespace tpc_lib_api;

namespace {

bool plant_ref() {
    const char * p = getenv("SIM_PLANT_REF");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0;
}

// Load a tensor's geometry/type into the harness (baseAddr is not needed:
// instantiate only reads the geometry).
void put(SimHarness & h, tpc_lib_api::Tensor * t, const SimTensor & s) {
    h.load_tensor(t, s);
}

// ---- per-family descriptor builders (operand geometry only) ----------------

void setup_cast_f32_bf16(SimHarness & h) {
    SimTensor src({256, 1}, DATA_F32);
    SimTensor dst({256, 1}, DATA_BF16);
    h.in_defs.inputTensorNr = 1;
    put(h, &h.in_defs.inputTensors[0], src);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], dst);
}

void setup_cast_f32_f16(SimHarness & h) {
    SimTensor src({256, 1}, DATA_F32);
    SimTensor dst({256, 1}, DATA_F16);
    h.in_defs.inputTensorNr = 1;
    put(h, &h.in_defs.inputTensors[0], src);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], dst);
}

void setup_cast_f16_f32(SimHarness & h) {
    SimTensor src({64, 4, 1}, DATA_F16);
    SimTensor dst({64, 4, 1}, DATA_F32);
    h.in_defs.inputTensorNr = 1;
    put(h, &h.in_defs.inputTensors[0], src);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], dst);
}

// mul_f32 and add_bcast_f32 share this geometry (the same source, -DMUL_OP_ADD).
void setup_mul(SimHarness & h) {
    SimTensor a({64, 2}, DATA_F32);
    SimTensor b({64}, DATA_F32);
    SimTensor o({64, 2}, DATA_F32);
    h.in_defs.inputTensorNr = 2;
    put(h, &h.in_defs.inputTensors[0], a);
    put(h, &h.in_defs.inputTensors[1], b);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], o);
}

// copy_packed_f32 and its sqz0probe share this geometry (C = 64 -> 4C-1 = 255).
void setup_copy_packed(SimHarness & h) {
    SimTensor src({255, 1, 1}, DATA_F32);
    SimTensor dst({192, 1, 1}, DATA_F32);
    h.in_defs.inputTensorNr = 1;
    put(h, &h.in_defs.inputTensors[0], src);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], dst);
}

// MXFP4 (untiled + tok4): 5 in / 1 out.
void setup_mxfp4(SimHarness & h) {
    SimTensor xq({32, 1}, DATA_I8);
    SimTensor xd({1, 1}, DATA_F32);
    SimTensor wq({4096}, DATA_I8);
    SimTensor wd({256, 1}, DATA_F32);
    SimTensor lut({256}, DATA_I8);
    SimTensor o({256, 1}, DATA_F32);
    h.in_defs.inputTensorNr = 5;
    put(h, &h.in_defs.inputTensors[0], xq);
    put(h, &h.in_defs.inputTensors[1], xd);
    put(h, &h.in_defs.inputTensors[2], wq);
    put(h, &h.in_defs.inputTensors[3], wd);
    put(h, &h.in_defs.inputTensors[4], lut);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], o);
}

// Q4_0 quant GEMV (untiled + both tok4 tiles): 4 in / 1 out, K/2 packed plane.
void setup_q4(SimHarness & h) {
    SimTensor xq({64, 1}, DATA_I8);
    SimTensor xd({2, 1}, DATA_F32);
    SimTensor wq({8192}, DATA_I8);
    SimTensor wd({256, 2}, DATA_F16);
    SimTensor o({256, 1}, DATA_F32);
    h.in_defs.inputTensorNr = 4;
    put(h, &h.in_defs.inputTensors[0], xq);
    put(h, &h.in_defs.inputTensors[1], xd);
    put(h, &h.in_defs.inputTensors[2], wq);
    put(h, &h.in_defs.inputTensors[3], wd);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], o);
}

// Q8_0 quant GEMV: 4 in / 1 out, K-byte packed plane.
void setup_q8(SimHarness & h) {
    SimTensor xq({64, 1}, DATA_I8);
    SimTensor xd({2, 1}, DATA_F32);
    SimTensor wq({16384}, DATA_I8);
    SimTensor wd({256, 2}, DATA_F16);
    SimTensor o({256, 1}, DATA_F32);
    h.in_defs.inputTensorNr = 4;
    put(h, &h.in_defs.inputTensors[0], xq);
    put(h, &h.in_defs.inputTensors[1], xd);
    put(h, &h.in_defs.inputTensors[2], wq);
    put(h, &h.in_defs.inputTensors[3], wd);
    h.in_defs.outputTensorNr = 1;
    put(h, &h.in_defs.outputTensors[0], o);
}

// Q4_K/Q5_K-style gate/up pair geometry, Q4_0 variant: 6 in / 2 out, K/2 plane.
void setup_gu_q4(SimHarness & h) {
    SimTensor xq({64, 1}, DATA_I8);
    SimTensor xd({2, 1}, DATA_F32);
    SimTensor wqa({8192}, DATA_I8);
    SimTensor wda({256, 2}, DATA_F16);
    SimTensor wqb({8192}, DATA_I8);
    SimTensor wdb({256, 2}, DATA_F16);
    SimTensor oa({256, 1}, DATA_F32);
    SimTensor ob({256, 1}, DATA_F32);
    h.in_defs.inputTensorNr = 6;
    put(h, &h.in_defs.inputTensors[0], xq);
    put(h, &h.in_defs.inputTensors[1], xd);
    put(h, &h.in_defs.inputTensors[2], wqa);
    put(h, &h.in_defs.inputTensors[3], wda);
    put(h, &h.in_defs.inputTensors[4], wqb);
    put(h, &h.in_defs.inputTensors[5], wdb);
    h.in_defs.outputTensorNr = 2;
    put(h, &h.in_defs.outputTensors[0], oa);
    put(h, &h.in_defs.outputTensors[1], ob);
}

// Q8_0 gate/up pair: 6 in / 2 out, K-byte plane.
void setup_gu_q8(SimHarness & h) {
    SimTensor xq({64, 1}, DATA_I8);
    SimTensor xd({2, 1}, DATA_F32);
    SimTensor wqa({16384}, DATA_I8);
    SimTensor wda({256, 2}, DATA_F16);
    SimTensor wqb({16384}, DATA_I8);
    SimTensor wdb({256, 2}, DATA_F16);
    SimTensor oa({256, 1}, DATA_F32);
    SimTensor ob({256, 1}, DATA_F32);
    h.in_defs.inputTensorNr = 6;
    put(h, &h.in_defs.inputTensors[0], xq);
    put(h, &h.in_defs.inputTensors[1], xd);
    put(h, &h.in_defs.inputTensors[2], wqa);
    put(h, &h.in_defs.inputTensors[3], wda);
    put(h, &h.in_defs.inputTensors[4], wqb);
    put(h, &h.in_defs.inputTensors[5], wdb);
    h.in_defs.outputTensorNr = 2;
    put(h, &h.in_defs.outputTensors[0], oa);
    put(h, &h.in_defs.outputTensors[1], ob);
}

using setup_fn = void (*)(SimHarness &);

// instantiate `id` after `setup`, return the embedded ELF bytes (or false on
// a failed instantiation).
void get_blob(uint32_t id, setup_fn setup, std::vector<unsigned char> & out) {
    SimHarness h;
    setup(h);
    ASSERT_EQ(h.instantiate(id), GLUE_SUCCESS) << "instantiate failed for id " << id;
    const unsigned char * base = (const unsigned char *) h.out_defs.kernel.kernelElf;
    out.assign(base, base + h.out_defs.kernel.elfSize);
}

// The non-vacuity check: the new ELF and its base ELF must be byte-distinct.
void expect_distinct(const char * name, uint32_t id, setup_fn setup,
                     uint32_t ref_id, setup_fn ref_setup) {
    std::vector<unsigned char> blob;
    std::vector<unsigned char> ref;
    get_blob(id, setup, blob);
    get_blob(ref_id, ref_setup, ref);
    ASSERT_FALSE(blob.empty()) << name << ": empty embedded ELF";
    ASSERT_FALSE(ref.empty()) << name << ": empty reference ELF";
    const bool same = (blob == ref);
    if (plant_ref()) {
        // The bite: a planted reference is "the shipped blob" -- the check MUST
        // fail because the two blobs genuinely differ.
        EXPECT_TRUE(same) << "PLANT " << name << ": blobs should be identical (bite)";
    } else {
        EXPECT_FALSE(same) << name << ": embedded blob is identical to the base "
                              "ELF -- the sim is not running the registered blob (h79)";
        EXPECT_GT(blob.size(), 64u) << name << ": implausibly small embedded ELF";
    }
}

// h1391 Item 2: execute the registered ggml_cast_f16_to_f32 body as the
// strip-store contract. The widen reads/writes through EACH operand's own
// descriptor, so no new ELF is needed for an MME strip's C -> full-N f32 dst:
//   src {64, nb, n_tok} f16, strides {1, 64, strip_n}  (strip C, token stride strip_n)
//   dst {64, nb, n_tok} f32, strides {1, 64, N}, base = dst + row0 floats
// Element (r, tok) must land at dst[tok*N + row0 + r] bit-exact (the exact
// f16 -> f32 widening) and no element outside the strip's rows may be written.
// SIM_PLANT_REF=1 flips one expected bit: the test must then fail.
void run_strip_store_case(uint32_t strip_n, uint32_t row0, uint32_t N, uint32_t n_tok) {
    const uint32_t nb           = strip_n / 64u;
    const size_t   dense_floats = (size_t) strip_n * n_tok;
    const size_t   total_floats = (size_t) N * n_tok + 64;  // + trailing guard
    const size_t   slack_bytes  = (total_floats - dense_floats) * sizeof(float);
    const uint32_t sentinel     = 0xA5A5A5A5u;  // no f16->f32 bit pattern ends thus

    SimTensor src({64, nb, n_tok}, DATA_F16, 256);  // slack: a discarded 128-lane line over-read
    SimTensor dst({64, nb, n_tok}, DATA_F32, slack_bytes);

    static const uint16_t edge[16] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400,
        0x3C00, 0xBC00, 0x3555, 0xB555, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00
    };
    const uint32_t seed = 0x53545250u ^ strip_n ^ (row0 << 8) ^ n_tok;
    for (size_t i = 0; i < dense_floats; i++) {
        const uint32_t x = (uint32_t) (i + 1) * 2654435761u ^ (seed + 1u) * 2246822519u;
        uint16_t       h = 0;
        if ((x & 7u) == 0u) {
            h = edge[(x >> 3) & 15u];
        } else {
            const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
            const uint16_t expo = (uint16_t) ((x >> 10) % 31u);
            h                   = (uint16_t) (sign | (expo << 10) | (x & 0x3FFu));
        }
        src.f16()[i] = h;
    }
    memset(dst.data.data(), 0xA5, dst.data.size());

    SimHarness h;
    h.in_defs.inputTensorNr = 1;
    h.load_tensor(&h.in_defs.inputTensors[0], src);
    h.in_defs.outputTensorNr = 1;
    h.load_tensor(&h.in_defs.outputTensors[0], dst);

    ASSERT_EQ(h.instantiate(GGML_GAUDI2_KERNEL_CAST_F16_TO_F32), GLUE_SUCCESS)
        << "instantiate failed for cast_f16_to_f32";

    std::vector<tpc_tests::TensorDesc2> descs = { src.descriptor(), dst.descriptor() };
    descs[0].dimDescriptors[0].size   = 64;
    descs[0].dimDescriptors[0].stride = 1;
    descs[0].dimDescriptors[1].size   = nb;
    descs[0].dimDescriptors[1].stride = 64;
    descs[0].dimDescriptors[2].size   = n_tok;
    descs[0].dimDescriptors[2].stride = strip_n;
    descs[1].baseAddrUnion.baseAddr   = (uint64_t) (dst.f32() + row0);
    descs[1].dimDescriptors[0].size   = 64;
    descs[1].dimDescriptors[0].stride = 1;
    descs[1].dimDescriptors[1].size   = nb;
    descs[1].dimDescriptors[1].stride = 64;
    descs[1].dimDescriptors[2].size   = n_tok;
    descs[1].dimDescriptors[2].stride = N;
    h.run(descs);

    const bool plant = plant_ref();
    if (plant) {
        printf("SIM_PLANT_REF=1: reference is planted\n");
    }
    auto count_mismatches = [&](bool flip, uint64_t & bad, uint64_t & outside_bad) {
        bad         = 0;
        outside_bad = 0;
        for (uint32_t tok = 0; tok < n_tok; tok++) {
            for (uint32_t r = 0; r < N; r++) {
                const size_t idx = (size_t) tok * N + r;
                uint32_t     got = 0;
                memcpy(&got, &dst.f32()[idx], sizeof(got));
                if (r >= row0 && r < row0 + strip_n) {
                    const uint16_t hv   = src.f16()[(size_t) tok * strip_n + (r - row0)];
                    const float    wf   = f16_bits_to_f32(hv);
                    uint32_t       want = 0;
                    memcpy(&want, &wf, sizeof(want));
                    if (flip && tok == 0 && r == row0) {
                        want ^= 1u;
                    }
                    if (got != want) {
                        if (bad < 8 && !flip) {
                            printf("  strip_n=%u row0=%u N=%u n_tok=%u tok=%u r=%u: got 0x%08x want 0x%08x\n",
                                   strip_n, row0, N, n_tok, tok, r, got, want);
                        }
                        bad++;
                    }
                } else if (got != sentinel) {
                    outside_bad++;
                }
            }
        }
        for (size_t i = (size_t) N * n_tok; i < total_floats; i++) {
            uint32_t got = 0;
            memcpy(&got, &dst.f32()[i], sizeof(got));
            if (got != sentinel) {
                outside_bad++;
            }
        }
    };
    uint64_t bad = 0, outside_bad = 0;
    count_mismatches(plant, bad, outside_bad);
    uint64_t bite_bad = 0, bite_outside = 0;
    count_mismatches(true, bite_bad, bite_outside);  // the comparator must bite
    printf("[cast_f16_to_f32 strip twin] strip_n=%u row0=%u N=%u n_tok=%u: compared %llu elements, "
           "mismatches %llu, outside_bad %llu\n",
           strip_n, row0, N, n_tok, (unsigned long long) dense_floats,
           (unsigned long long) bad, (unsigned long long) outside_bad);
    EXPECT_GT(bite_bad, 0u) << "the comparator does not bite on a flipped expected bit";
    EXPECT_EQ(bite_outside, 0u);
    ASSERT_EQ(bad, 0u);
    ASSERT_EQ(outside_bad, 0u);
}

}  // namespace

TEST(H1213GlueRegistration, CastsAreRegistered) {
    expect_distinct("cast_f32_to_bf16", GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16,
                    setup_cast_f32_bf16, GGML_GAUDI2_KERNEL_CAST_F32_TO_F16, setup_cast_f32_f16);
    expect_distinct("cast_f32_to_f16", GGML_GAUDI2_KERNEL_CAST_F32_TO_F16,
                    setup_cast_f32_f16, GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16, setup_cast_f32_bf16);
    expect_distinct("cast_f16_to_f32", GGML_GAUDI2_KERNEL_CAST_F16_TO_F32,
                    setup_cast_f16_f32, GGML_GAUDI2_KERNEL_CAST_F32_TO_F16, setup_cast_f32_f16);
    // h1422 Job 2: the unrolled cast bodies are their own registered ELFs.
    expect_distinct("cast_f32_to_bf16_u2", GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16_U2,
                    setup_cast_f32_bf16, GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16, setup_cast_f32_bf16);
    expect_distinct("cast_f16_to_f32_u4", GGML_GAUDI2_KERNEL_CAST_F16_TO_F32_U4,
                    setup_cast_f16_f32, GGML_GAUDI2_KERNEL_CAST_F16_TO_F32, setup_cast_f16_f32);
}

TEST(H1213GlueRegistration, AddBcastIsRegistered) {
    expect_distinct("add_bcast_f32", GGML_GAUDI2_KERNEL_ADD_BCAST_F32,
                    setup_mul, GGML_GAUDI2_KERNEL_MUL_F32, setup_mul);
}

TEST(H1213GlueRegistration, CopyPackedProbeIsRegistered) {
    expect_distinct("copy_packed_f32_sqz0probe", GGML_GAUDI2_KERNEL_COPY_PACKED_F32_SQZ0PROBE,
                    setup_copy_packed, GGML_GAUDI2_KERNEL_COPY_PACKED_F32, setup_copy_packed);
}

TEST(H1213GlueRegistration, Mxfp4Tok4IsRegistered) {
    expect_distinct("gemv_mxfp4_lanes_tok4", GGML_GAUDI2_KERNEL_GEMV_MXFP4_LANES_TOK4,
                    setup_mxfp4, GGML_GAUDI2_KERNEL_GEMV_MXFP4, setup_mxfp4);
}

TEST(H1213GlueRegistration, Q4TilesAreRegistered) {
    expect_distinct("gemv_q4_0_lanes_tok4", GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_TOK4,
                    setup_q4, GGML_GAUDI2_KERNEL_GEMV_Q4_0, setup_q4);
    expect_distinct("gemv_q4_0_lanes_tok_zw4", GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_TOK_ZW4,
                    setup_q4, GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_TOK4, setup_q4);
}

TEST(H1213GlueRegistration, GuPairsAreRegistered) {
    expect_distinct("gemv_q4_0_lanes_gu", GGML_GAUDI2_KERNEL_GEMV_Q4_0_LANES_GU,
                    setup_gu_q4, GGML_GAUDI2_KERNEL_GEMV_Q4_0, setup_q4);
    expect_distinct("gemv_q8_0_lanes_gu", GGML_GAUDI2_KERNEL_GEMV_Q8_0_LANES_GU,
                    setup_gu_q8, GGML_GAUDI2_KERNEL_GEMV_Q8_0, setup_q8);
}

// h1391 Item 2: the strip-store descriptor contract (see run_strip_store_case).
TEST(H1213GlueRegistration, CastF16ToF32StridedStripStore) {
    // the 27B down-projection shape at n_tok = 2: first, a middle and the tail strip
    run_strip_store_case(4096, 0, 17408, 2);
    run_strip_store_case(4096, 4096, 17408, 2);
    run_strip_store_case(1024, 16384, 17408, 2);
    // an odd N (not a 64/nb multiple) and a 3-token batch: proves the token
    // stride is the descriptor's N, not a dense product
    run_strip_store_case(256, 64, 1000, 3);
}
