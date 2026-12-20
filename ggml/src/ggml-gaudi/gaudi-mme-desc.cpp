/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

// gaudi-mme-desc.cpp — drive the vendored Gaudi2 descriptor generator.
//
// This is a transcription of the h556 oracle's call sequence (the same one
// §11.117.2 proved source-portable): fill default Gaudi2 params for fp16
// A[K,M] x B[N,K] -> C[N,M], ask the brain for a geometry, generate
// activations, copy activation 0's engine descriptor. The 182-dword copy is
// the contract; test-gaudi-mme-desc pins it against the 24 goldens.

#include "gaudi-mme-desc.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <unordered_map>

#include "gaudi-ecb-list.h"  // ecb::md5_hex (RFC 1321, header-only, device-free)

// The vendored Intel MME headers are third-party source we do not edit. With
// the project's -Wall -Wextra -Wpedantic they emit ~55 diagnostics per TU
// (anonymous structs in specs/gaudi2/mme.h, unused parameters and ignored
// qualifiers in mme_descriptor_generator_base.h, sign-compare in mme.h,
// missing field initializers in mme_brain.h). Silence exactly those classes
// around the include block only: our own code below keeps its warnings.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif

#include "mme_common/mme_common_enum.h"
#include "mme_common/mme_brain.h"
#include "mme_common/mme_descriptor_generator_base.h"
#include "gaudi2/mme_descriptor_generator.h"
#include "mme_common/mme_params_factory.h"
#include "gaudi2/mme.h"

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

using namespace MmeCommon;

namespace ggml {
namespace gaudi {
namespace mme {

namespace {

static_assert(sizeof(Gaudi2::Mme::Desc) == desc_bytes,
              "the Gaudi2 MME descriptor is no longer the 182-dword contract");

// 5D view, fcd first, strides in elements — exactly the h556 harness's mkView.
MmeTensorView mk_view(const uint32_t * dims, size_t dim_nr, EMmeDataType dt) {
    MmeTensorView v;
    v.elementType = dt;
    unsigned acc = 1;
    size_t i = 0;
    for (; i < dim_nr && i < MME_MAX_TENSOR_DIMS; ++i) {
        v.sizes[i]   = dims[i];
        v.strides[i] = acc;
        acc *= dims[i];
    }
    for (; i < MME_MAX_TENSOR_DIMS; ++i) {
        v.sizes[i]   = 1;
        v.strides[i] = acc;
    }
    return v;
}

const char * desc_dtype_name(desc_dtype dt) {
    switch (dt) {
        case desc_dtype::fp16:          return "fp16";
        case desc_dtype::bf16:          return "bf16";
        case desc_dtype::fp8_143:       return "fp8_143";
        case desc_dtype::fp8_143_c_bf16: return "fp8_143_c_bf16";
        case desc_dtype::fp8_143_c_fp32: return "fp8_143_c_fp32";
        case desc_dtype::bf16_c_bf16:    return "bf16_c_bf16";
    }
    return "unknown";
}

MmeLayerParams build_params(const desc_shape & shape, EMmeOpType op, bool w_transposed, desc_dtype dt) {
    MmeLayerParams p = getMmeLayerParams(e_mme_Gaudi2);
    p.opType   = op;
    p.nodeName = "ggml-gaudi-mme";

    // h737: operand A (activation) and B (weight) carry the per-call dtype; the
    // C view stays fp16 so dataTypeOut is unchanged (the fp16 C store + the
    // device widen are the shipped epilogue). fp16 => e_type_fp16 for all three,
    // byte-identical to the pre-h737 descriptor.
    // h1401: fp8_143 puts both operands on e_type_fp8_143 (the generator
    // requires A and B element types to match and derives dataTypeIn from A);
    // C stays fp16 for the default arm and opts into bf16/fp32 only through the
    // explicit _c_bf16/_c_fp32 test arms.
    const bool is_fp8 = dt == desc_dtype::fp8_143 || dt == desc_dtype::fp8_143_c_bf16 ||
                        dt == desc_dtype::fp8_143_c_fp32;
    const EMmeDataType vdt = is_fp8 ? e_type_fp8_143
                           : (dt == desc_dtype::bf16 || dt == desc_dtype::bf16_c_bf16 ? e_type_bf16 : e_type_fp16);
    const EMmeDataType ydt = dt == desc_dtype::fp8_143_c_bf16 || dt == desc_dtype::bf16_c_bf16 ? e_type_bf16
                           : dt == desc_dtype::fp8_143_c_fp32 ? e_type_fp32
                                                              : e_type_fp16;

    // MME storage convention: the fcd (dim 0) is the contraction dim for A,
    // the output dim for C, and N for B in the "nk" layout.
    //   `ab`  : x = A : {K, M}   w = B : {N, K}   y = C : {N, M}
    //   `abt` : x = A : {K, M}   w = B : {K, N}   y = C : {N, M}
    // Only B's view moves between the two senses; A and C are identical.
    const uint32_t x_dims[2] = {shape.k, shape.m};
    const uint32_t w_dims[2] = {w_transposed ? shape.k : shape.n, w_transposed ? shape.n : shape.k};
    const uint32_t y_dims[2] = {shape.n, shape.m};
    p.x = mk_view(x_dims, 2, vdt);
    p.w = mk_view(w_dims, 2, vdt);
    p.y = mk_view(y_dims, 2, ydt);  // fp16 for fp16/bf16/fp8_143 (the shipped store + widen)

    p.spBase = 0;
    p.spSize = 1;
    for (unsigned d = 1; d < MME_MAX_TENSOR_DIMS; ++d) {
        p.spSize *= p.y.sizes[d];
    }

    p.strategy.pattern       = e_mme_sp_reduction_fck;
    p.strategy.pipelineLevel = 1;
    p.strategy.loweringEn    = true;
    p.strategy.flattenEn     = true;
    p.strategy.sbReuse       = false;

    p.controls.signalingMode = e_mme_signaling_once;
    p.controls.squashIORois  = true;

    // h1401: fp8_143 inputs carry the Gaudi2 / OCP bias 7 on both A and B.
    // The generator requires fp8BiasIn/in2 in {3,7,11,15} and writes
    // desc->fp8Bias.{a,b,out} unconditionally (setDescFp8Bias); its mask keeps
    // the field set while either data type is fp8 and zeroes it otherwise, so
    // the fp8BiasOut value is inert when C is fp16/bf16/fp32. Pin it to 7 too
    // (the struct default) so the emitted word is explicit. Non-fp8 dtypes
    // leave the controls untouched, keeping the goldens byte-identical.
    if (is_fp8) {
        p.controls.fp8BiasIn  = EXPONENT_BIAS_FP8_143_7;
        p.controls.fp8BiasIn2 = EXPONENT_BIAS_FP8_143_7;
        p.controls.fp8BiasOut = EXPONENT_BIAS_FP8_143_7;
    }

    p.useDescCache = false;  // a descriptor is a pure function of the shape here
    return p;
}

} // namespace

namespace {

// Drive the vendored generator for one (op, B-sense, engine) and copy the
// 182-dword descriptor out. The emit path is identical for `ab` and `abt`; the
// only difference is the params `build_params` produced.
bool emit_desc(const desc_shape & shape, EMmeOpType op, bool w_transposed, uint32_t engine,
               uint32_t * out_words, std::string * error, desc_dtype dt) {
    if (out_words == nullptr || engine >= engine_nr) {
        return false;
    }

    try {
        MmeLayerParams p = build_params(shape, op, w_transposed, dt);

        // The brain picks the geometry from its perf model; only the geometry
        // is carried into the generator (as the oracle does). getGeometries()
        // is constant on Gaudi2 and is called only for oracle parity.
        MmeBrain brain(e_mme_Gaudi2);
        brain.getGeometries(p);
        MmeLayerParams recommended = p;
        brain.getRecommendedStrategy(recommended);
        p.strategy.geometry = recommended.strategy.geometry;

        auto gen = Gaudi2::MmeDescriptorGenerator::createMmeDescGenerator();
        if (!gen) {
            if (error != nullptr) {
                *error = "createMmeDescGenerator() returned null";
            }
            return false;
        }
        gen->setParams(p);
        gen->mmeGenerateActivations();

        const auto & activations = gen->getMmeActivations();
        if (activations.empty()) {
            if (error != nullptr) {
                *error = "the generator emitted no activations";
            }
            return false;
        }
        // h680: the port carries exactly ONE activation. A shape that splits
        // into more would have its later activations' descriptors silently
        // dropped: emit_desc would return the first activation's engine
        // descriptor as success while only part of C is written -- a silent
        // wrong answer, not an error. Reject instead. A real split shape
        // needs a per-activation loop in plan_fp16_abt_pair; until then this
        // guard is the only cheap protection (h674).
        if (activations.size() != 1) {
            if (error != nullptr) {
                *error = "the generator emitted " + std::to_string(activations.size()) +
                         " activations; the port carries exactly one (a split shape needs a per-activation loop)";
            }
            return false;
        }
        const auto & act = activations[0];
        if (engine >= act.descriptors.size()) {
            if (error != nullptr) {
                *error = "engine index past the activation's descriptor list";
            }
            return false;
        }

        const Gaudi2::Mme::Desc & desc = act.getDesc(engine);
        std::memcpy(out_words, &desc, desc_bytes);
        return true;
    } catch (const std::exception & e) {
        if (error != nullptr) {
            *error = e.what();
        }
        return false;
    }
}

} // namespace

namespace {

// h1363 — the one-activation predicate's cache. A standard-library map inside
// a function-local static object: one entry per distinct (m, n, k, dtype).
// No environment read, no file-scope global, no custom container.
struct activation_cache_key {
    uint32_t   m;
    uint32_t   n;
    uint32_t   k;
    desc_dtype dtype;
    bool       w_transposed;

    bool operator==(const activation_cache_key & other) const {
        return m == other.m && n == other.n && k == other.k && dtype == other.dtype &&
               w_transposed == other.w_transposed;
    }
};

struct activation_cache_key_hash {
    size_t operator()(const activation_cache_key & x) const {
        uint64_t h = (uint64_t) x.m * 0x9e3779b97f4a7c15ull;
        h ^= (uint64_t) x.n + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (uint64_t) x.k + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (uint64_t) (uint32_t) x.dtype + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= (uint64_t) x.w_transposed + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return (size_t) h;
    }
};

struct activation_cache {
    std::unordered_map<activation_cache_key, bool, activation_cache_key_hash> entries;
};

activation_cache & activation_cache_instance() {
    static activation_cache cache;
    return cache;
}

}  // namespace

bool fits_one_activation(const desc_shape & shape, desc_dtype dtype, bool w_transposed) {
    activation_cache & cache = activation_cache_instance();
    const activation_cache_key key{shape.m, shape.n, shape.k, dtype, w_transposed};
    const auto it = cache.entries.find(key);
    if (it != cache.entries.end()) {
        return it->second;
    }

    bool fits = false;
    try {
        uint32_t    words[desc_dwords] = {};
        std::string error;
        // The plan's own `abt` emitter, engine 0: success means the generator
        // emitted exactly ONE activation (emit_desc refuses any other count),
        // and its activation carries a descriptor for each engine master
        // (MME_CORE_MASTERS_NR = 2). Any refusal -- a split, no activation, or
        // a thrown vendored MME_ASSERT on an invalid shape -- stores false.
        fits = w_transposed ? generate_fp16_abt(shape, /*engine=*/0, words, &error, dtype)
                            : generate_fp16_ab(shape, /*engine=*/0, words, &error, dtype);
    } catch (const std::exception &) {
        fits = false;
    } catch (...) {
        fits = false;
    }
    cache.entries.emplace(key, fits);
    return fits;
}

std::size_t activation_cache_entries() {
    return activation_cache_instance().entries.size();
}

bool generate_fp16_ab(const desc_shape & shape, uint32_t engine, uint32_t * out_words,
                      std::string * error, desc_dtype dt) {
    return emit_desc(shape, e_mme_ab, /*w_transposed=*/false, engine, out_words, error, dt);
}

bool generate_fp16_abt(const desc_shape & shape, uint32_t engine, uint32_t * out_words,
                       std::string * error, desc_dtype dt) {
    return emit_desc(shape, e_mme_abt, /*w_transposed=*/true, engine, out_words, error, dt);
}

desc_layout get_desc_layout() {
    using D = Gaudi2::Mme::Desc;
    static_assert(offsetof(D, header) % 4 == 0, "header not dword-aligned");
    static_assert(offsetof(D, fp8Bias) % 4 == 0, "fp8Bias not dword-aligned");
    desc_layout l{};
    l.len                = desc_dwords;
    l.header0            = static_cast<uint32_t>(offsetof(D, header) / 4);
    l.baseCOut1_0        = static_cast<uint32_t>(offsetof(D, baseAddrCOut1) / 4);
    l.baseA0             = static_cast<uint32_t>(offsetof(D, baseAddrA) / 4);
    l.tensorA0           = static_cast<uint32_t>(offsetof(D, tensorA) / 4);
    l.tensorB0           = static_cast<uint32_t>(offsetof(D, tensorB) / 4);
    l.tensorCOut0        = static_cast<uint32_t>(offsetof(D, tensorCOut) / 4);
    l.tensor_dwords      = static_cast<uint32_t>(sizeof(((D *) 0)->tensorA) / 4);
    l.sp_sizeA           = static_cast<uint32_t>(offsetof(D, spatialSizeMinus1A) / 4);
    l.sp_sizeB           = static_cast<uint32_t>(offsetof(D, spatialSizeMinus1B) / 4);
    l.sp_sizeCout        = static_cast<uint32_t>(offsetof(D, spatialSizeMinus1Cout) / 4);
    l.agu_in0            = static_cast<uint32_t>(offsetof(D, aguIn) / 4);
    l.agu_in_dwords      = static_cast<uint32_t>(sizeof(((D *) 0)->aguIn) / 4);
    l.agu_out0           = static_cast<uint32_t>(offsetof(D, aguOut) / 4);
    l.agu_out_dwords     = static_cast<uint32_t>(sizeof(((D *) 0)->aguOut) / 4);
    // MmeConvDesc = MmeKernelSize kernelSizeMinus1 (1 dword) then associatedDims.
    l.conv_assoc0        = static_cast<uint32_t>(offsetof(D, conv) / 4 + 1);
    // h1401: the MmeFP8Bias word (a bits 0..3, b bits 4..7, out bits 8..12).
    l.fp8_bias0          = static_cast<uint32_t>(offsetof(D, fp8Bias) / 4);
    return l;
}

// The shared plan body: `w_transposed` picks the B sense (`abt` for true,
// `ab` for false); every other field, the trace format included, is the same.
static uint32_t engine_nr_stride() { return seam_engine_stride; }

static bool plan_fp16_pair_impl(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                                uint8_t * cb_buffer, size_t cb_buffer_bytes, seam_plan * out,
                                std::string * error, desc_dtype dt, bool w_transposed, bool trace) {
    if (out == nullptr) {
        return false;
    }
    // value-initialise rather than memset: seam_plan holds desc_shape, whose
    // NSDMIs make it non-trivial (-Wclass-memaccess).
    *out = seam_plan{};
    out->shape              = shape;
    out->dtype              = dt;
    out->cb_bytes           = desc_bytes;
    out->recipe_base_offset = recipe_base_offset;
    out->static_chunks      = engine_nr;  // 2: one static chunk per engine
    out->static_ecb_list_eng_offset_chunks = 1;
    out->single_static_chunk = 1;         // h505: completion retires on ssc = 1

    // Publish the two chunks exactly seam_engine_stride apart.
    const uint32_t stride = seam_engine_stride;
    if (cb_buffer != nullptr) {
        const size_t need = (size_t) recipe_base_offset + stride + desc_bytes;
        if (cb_buffer_bytes < need) {
            if (error != nullptr) {
                *error = "CB buffer too small for the two-chunk pair";
            }
            return false;
        }
    }

    for (uint32_t e = 0; e < engine_nr; ++e) {
        const bool emitted = w_transposed
                                 ? generate_fp16_abt(shape, e, out->desc[e], error, dt)
                                 : generate_fp16_ab(shape, e, out->desc[e], error, dt);
        if (!emitted) {
            return false;
        }
        out->cb_va[e] = cb_base_va + recipe_base_offset + (uint64_t) e * stride;
        if (trace) {
            ecb::md5_hex(reinterpret_cast<const uint8_t *>(out->desc[e]), desc_bytes, out->md5[e]);
        }
        if (cb_buffer != nullptr) {
            std::memcpy(cb_buffer + recipe_base_offset + (size_t) e * stride, out->desc[e], desc_bytes);
        }
    }

    if (trace) {
        std::snprintf(out->trace, sizeof(out->trace),
                      "ggml-gaudi: mme-mulmat seam ENGAGED M=%u N=%u K=%u dt=%s "
                      "cb0=0x%016llx md5_0=%s cb1=0x%016llx md5_1=%s "
                      "static_chunks=%u eng_offset=%u ssc=%u",
                      shape.m, shape.n, shape.k, desc_dtype_name(dt),
                      (unsigned long long) out->cb_va[0], out->md5[0],
                      (unsigned long long) out->cb_va[1], out->md5[1], out->static_chunks,
                      out->static_ecb_list_eng_offset_chunks, out->single_static_chunk);
    }
    return true;
}

// h1410: batched-MoE descriptor plan cache. The generated descriptor words
// depend only on (m,n,k,dtype,w_transposed); the CB VAs and recipe base are
// re-derived per call and operand addresses are bound afterwards.
bool plan_fp16_pair_cached(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                           seam_plan * out, std::string * error, desc_dtype dt, bool w_transposed,
                           bool trace) {
    struct key {
        uint32_t m, n, k;
        int      dt;
        bool     wt;
        bool operator==(const key & o) const {
            return m == o.m && n == o.n && k == o.k && dt == o.dt && wt == o.wt;
        }
    };
    struct key_hash {
        size_t operator()(const key & x) const {
            uint64_t h = (uint64_t) x.m * 0x9e3779b97f4a7c15ull;
            h ^= (uint64_t) x.n + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (uint64_t) x.k + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (uint64_t) (uint32_t) x.dt + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= (uint64_t) x.wt + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return (size_t) h;
        }
    };
    static std::mutex                                   mu;
    static std::unordered_map<key, seam_plan, key_hash> cache;
    const key                                kk{ shape.m, shape.n, shape.k, (int) dt, w_transposed };
    std::lock_guard<std::mutex>              lock(mu);
    auto                                     it = cache.find(kk);
    seam_plan                                tmpl{};
    if (it == cache.end()) {
        std::string e;
        // h1414: the stored template never carries trace work (md5/trace stay
        // empty); the trace-on call computes them below from the template's
        // descriptors, so a trace-off call cannot poison a later trace-on one.
        if (!plan_fp16_pair_impl(shape, cb_base_va, recipe_base_offset, nullptr, 0, &tmpl, &e, dt, w_transposed,
                                 /*trace=*/false)) {
            if (error != nullptr) {
                *error = e;
            }
            return false;
        }
        cache.emplace(kk, tmpl);
    } else {
        tmpl = it->second;
    }
    *out                   = tmpl;
    out->cb_va[0]          = cb_base_va + recipe_base_offset;
    out->cb_va[1]          = out->cb_va[0] + (uint64_t) engine_nr_stride();
    out->recipe_base_offset = recipe_base_offset;
    if (trace) {
        for (uint32_t e = 0; e < engine_nr; ++e) {
            ecb::md5_hex(reinterpret_cast<const uint8_t *>(out->desc[e]), desc_bytes, out->md5[e]);
        }
        std::snprintf(out->trace, sizeof(out->trace),
                      "ggml-gaudi: mme-mulmat seam ENGAGED M=%u N=%u K=%u dt=%s "
                      "cb0=0x%016llx md5_0=%s cb1=0x%016llx md5_1=%s "
                      "static_chunks=%u eng_offset=%u ssc=%u",
                      shape.m, shape.n, shape.k, desc_dtype_name(dt), (unsigned long long) out->cb_va[0],
                      out->md5[0], (unsigned long long) out->cb_va[1], out->md5[1], out->static_chunks,
                      out->static_ecb_list_eng_offset_chunks, out->single_static_chunk);
    }
    return true;
}

bool plan_fp16_ab_pair(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                       uint8_t * cb_buffer, size_t cb_buffer_bytes, seam_plan * out,
                       std::string * error, desc_dtype dt, bool trace) {
    return plan_fp16_pair_impl(shape, cb_base_va, recipe_base_offset, cb_buffer, cb_buffer_bytes, out, error, dt,
                               /*w_transposed=*/false, trace);
}

bool plan_fp16_abt_pair(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                        uint8_t * cb_buffer, size_t cb_buffer_bytes, seam_plan * out,
                        std::string * error, desc_dtype dt, bool trace) {
    return plan_fp16_pair_impl(shape, cb_base_va, recipe_base_offset, cb_buffer, cb_buffer_bytes, out, error, dt,
                               /*w_transposed=*/true, trace);
}

// h597 — bind the operand bases. The offsets come from offsetof on the vendored
// struct (never re-declared), so a layout drift is a compile-time failure.
static void bind_seam_operands_impl(seam_plan * plan, const seam_operands & ops, bool trace) {
    using D = Gaudi2::Mme::Desc;
    const uint32_t dw_cout1 = static_cast<uint32_t>(offsetof(D, baseAddrCOut1) / 4);
    const uint32_t dw_cout0 = static_cast<uint32_t>(offsetof(D, baseAddrCOut0) / 4);
    const uint32_t dw_a     = static_cast<uint32_t>(offsetof(D, baseAddrA) / 4);
    const uint32_t dw_b     = static_cast<uint32_t>(offsetof(D, baseAddrB) / 4);
    const uint32_t dw_sob   = static_cast<uint32_t>((offsetof(D, syncObject) +
                                                  offsetof(Gaudi2::Mme::MmeSyncObject, so0Addr)) / 4);
    static_assert(offsetof(D, baseAddrCOut1) == 0x000, "baseAddrCOut1 is no longer dword 0");
    static_assert(offsetof(D, baseAddrCOut0) == 0x008, "baseAddrCOut0 is no longer dword 2");
    static_assert(offsetof(D, baseAddrA) == 0x010, "baseAddrA is no longer dword 4");
    static_assert(offsetof(D, baseAddrB) == 0x018, "baseAddrB is no longer dword 6");
    static_assert(offsetof(D, syncObject) == 0x140, "the sync object is no longer at 0x140");

    // COut1 is the odd-row phase: one output row past the base (§11.106 §11.107,
    // the same value the h402/h571 probe patches). Every other base is exact.
    // h1401: one C row is N elements of the plan's C arm — 4 B for
    // fp8_143_c_fp32, 2 B for fp16/bf16/fp8_143 (the fp16/bf16 strides stay
    // byte-identical: 2*N).
    const size_t   c_elem_bytes = (plan->dtype == desc_dtype::fp8_143_c_fp32) ? 4u : 2u;
    const uint64_t cout1        = ops.c + static_cast<uint64_t>(c_elem_bytes) * plan->shape.n;
    for (uint32_t e = 0; e < engine_nr; ++e) {
        uint32_t * d = plan->desc[e];
        std::memcpy(&d[dw_cout1], &cout1, 8);
        std::memcpy(&d[dw_cout0], &ops.c, 8);
        std::memcpy(&d[dw_a], &ops.a, 8);
        std::memcpy(&d[dw_b], &ops.b, 8);
        if (ops.bind_sob) {
            std::memcpy(&d[dw_sob], &ops.sob32, 4);
        }
        if (trace) {
            ecb::md5_hex(reinterpret_cast<const uint8_t *>(d), desc_bytes, plan->md5[e]);
        }
    }
    if (trace) {
        std::snprintf(plan->trace, sizeof(plan->trace),
                      "ggml-gaudi: mme-mulmat seam BOUND M=%u N=%u K=%u A=0x%llx B=0x%llx C=0x%llx C1=0x%llx "
                      "sob=0x%08x cb0=0x%016llx md5_0=%s cb1=0x%016llx md5_1=%s ssc=%u",
                      plan->shape.m, plan->shape.n, plan->shape.k, (unsigned long long) ops.a,
                      (unsigned long long) ops.b, (unsigned long long) ops.c, (unsigned long long) cout1,
                      ops.sob32, (unsigned long long) plan->cb_va[0], plan->md5[0],
                      (unsigned long long) plan->cb_va[1], plan->md5[1], plan->single_static_chunk);
    } else {
        // h1414: deterministic "no trace computed" state, so a plan bound with
        // the trace off never exposes a stale md5/trace from an earlier bind.
        plan->md5[0][0] = '\0';
        plan->md5[1][0] = '\0';
        plan->trace[0]  = '\0';
    }
}

bool bind_seam_operands(seam_plan * plan, const seam_operands & ops, std::string * error, bool trace) {
    if (plan == nullptr) {
        return false;
    }
    if (ops.a == 0 || ops.b == 0 || ops.c == 0) {
        if (error != nullptr) {
            *error = "an operand base is 0 (would fault the MME at VA 0)";
        }
        return false;
    }
    if ((ops.a & 3u) != 0 || (ops.b & 3u) != 0 || (ops.c & 3u) != 0) {
        if (error != nullptr) {
            *error = "an operand base is not 4-byte aligned";
        }
        return false;
    }
    bind_seam_operands_impl(plan, ops, trace);
    return true;
}

uint32_t build_mme_cb(uint8_t * out, size_t out_bytes, const uint32_t * desc_words) {
    // packet_wreg_bulk: { dword count / 2, ctl } then the payload; ctl's low
    // byte is the 16-bit CB-relative register, the opcode sits in bits 24-28.
    // Then packet_wreg32: { value, ctl }. The h289 emitter pads with 2-dword
    // NOP packets ({0, opcode 0xA << 24}) up to the 64-B command alignment.
    const uint32_t bulk_dw = 2u + desc_dwords;
    const uint32_t total   = bulk_dw + 2u;
    const uint32_t padded  = (total + 15u) & ~15u;  // pad to 64 B with 2-dword NOPs
    if (out == nullptr || desc_words == nullptr || out_bytes < (size_t) padded * 4u) {
        return 0;
    }
    uint32_t * w = reinterpret_cast<uint32_t *>(out);
    w[0] = desc_dwords / 2u;
    w[1] = (2u << 24) | ((mme_desc_reg & 0xFFFFu) << 8);
    std::memcpy(&w[2], desc_words, desc_bytes);
    w[bulk_dw]     = mme_cmd_val;
    w[bulk_dw + 1] = (1u << 24) | ((mme_cmd_reg & 0xFFFFu) << 8);
    for (uint32_t i = total; i < padded; i += 2) {
        w[i]     = 0u;
        w[i + 1] = 0x0A000000u;
    }
    const uint32_t bytes = padded * 4u;
    if ((bytes % 64u) != 0u) {
        return 0;  // the engine's command alignment
    }
    return bytes;
}


} // namespace mme
} // namespace gaudi
} // namespace ggml
