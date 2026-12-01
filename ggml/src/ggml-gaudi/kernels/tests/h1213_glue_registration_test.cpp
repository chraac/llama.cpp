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

}  // namespace

TEST(H1213GlueRegistration, CastsAreRegistered) {
    expect_distinct("cast_f32_to_bf16", GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16,
                    setup_cast_f32_bf16, GGML_GAUDI2_KERNEL_CAST_F32_TO_F16, setup_cast_f32_f16);
    expect_distinct("cast_f32_to_f16", GGML_GAUDI2_KERNEL_CAST_F32_TO_F16,
                    setup_cast_f32_f16, GGML_GAUDI2_KERNEL_CAST_F32_TO_BF16, setup_cast_f32_bf16);
    expect_distinct("cast_f16_to_f32", GGML_GAUDI2_KERNEL_CAST_F16_TO_F32,
                    setup_cast_f16_f32, GGML_GAUDI2_KERNEL_CAST_F32_TO_F16, setup_cast_f32_f16);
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
