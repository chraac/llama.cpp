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

// gaudi-mme-desc.h — the backend-facing face of the vendored SynapseAI MME
// descriptor generator (h576).
//
// The generator itself lives verbatim under vendor/mme/ (Intel_Gaudi3_Software,
// MIT): the Gaudi2 recipe/AGU machine plus the Gaudi1/Gaudi3 halves its factories
// pull in. Nothing here talks to a card and nothing carries per-chip runtime
// state: the brain's geometry model and the HAL constants are compile-time
// source, so a descriptor is a pure function of (M, N, K, engine).
//
// Emission is the same call sequence the h556 goldens oracle uses
// (docker-gaudi/h556_mme_goldens/goldens.cpp): default Gaudi2 params, fp16
// x/w/y views, the brain's recommended geometry, then the generator's
// activation 0 and its per-engine descriptor, copied as 182 dwords.
//
// The vendored closure is compiled WITHOUT SWTOOLS_DEP — the tree's own
// logging-free configuration (mme/include/defs.h then makes LOG_* no-ops).
// That is not a behaviour change on the emit path; test-gaudi-mme-desc pins
// all 24 h556 goldens byte for byte against it.

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

// the card half (below) needs the launcher contract, the h2d copy and the
// engine constants; none of them depend on this header
#include "gaudi-hlthunk-session.h"
#include "gaudi-launch.h"
#include "gaudi-scal-stream.h"  // h772: gaudi_mme_stream_enabled / gaudi_dispatch_ecb_raw_stream
#include "vendor/scal/gaudi2_stream_pkts.h"

namespace ggml {
namespace gaudi {
namespace mme {
// Gaudi2 MME descriptor: 182 dwords = 728 B, as the h565/h571 records carry it.
constexpr uint32_t desc_dwords = 182;
constexpr uint32_t desc_bytes  = desc_dwords * 4;

// The descriptor pair the MME's two engines (dcore0/dcore1) each consume.
constexpr uint32_t engine_nr = 2;

// h737 — desc_dtype and desc_shape (and the h1363 fits_one_activation
// predicate, including activation_cache_entries()) are declared in
// gaudi-launch.h, included above, so a translation unit without the vendored
// headers can still ask whether a shape is one MME activation. desc_dtype is
// the operand element type the generator presents to its views: the engine is
// bf16-native (gaudi2_utils.cpp:14/16/39); the header's dataTypeIn is derived
// from operand A's elementType (mme_descriptor_generator.cpp:509) and
// dataTypeOut from C's (:510). fp16 is the shipped default and is byte-for-byte
// unchanged: both types are 2 B, so a same-shape fp16/bf16 plan differs only in
// the type field the generator sets.
//
// h1401: fp8_143 (and its C-dtype test arms fp8_143_c_bf16 / fp8_143_c_fp32)
// presents A and B both as e_type_fp8_143 with fp8BiasIn/in2 = 7; C stays fp16
// for the default fp8_143 arm. Nothing in the shipped claim selects these
// values yet (h1401 is the offline gate).

// Emit the descriptor for an fp16 A[m x k] * fp16 B[n x k]^T -> fp16 C[m x n]
// GEMM (op `ab`, B in "nk" layout) on `engine` (0 or 1), at the geometry the
// vendor brain recommends. Writes exactly desc_dwords words into out_words.
//
// Returns false if the generator rejects the shape; `error`, when non-null,
// receives the vendor diagnostic. No per-chip state is read or cached.
bool generate_fp16_ab(const desc_shape & shape, uint32_t engine, uint32_t * out_words,
                      std::string * error = nullptr, desc_dtype dt = desc_dtype::fp16);

// h596 — the `abt` sense: the same A[m x k] fp16 and C[m x n] fp16 operands, but
// B presented as {K, N} (fcd = K) instead of `ab`'s {N, K}. This is the form the
// Gaudi2 MME needs for a ggml MUL_MAT's {K, N} weight (h571): header byte0 bit1
// (transB) sets, tensorB.validElements[0] becomes K, every A and C dword is
// unchanged from `ab` at the same shape. `ab` above stays the byte-exact golden
// control; this is a separate function on purpose.
bool generate_fp16_abt(const desc_shape & shape, uint32_t engine, uint32_t * out_words,
                       std::string * error = nullptr, desc_dtype dt = desc_dtype::fp16);

// Dword (4-byte) offsets into the 182-word Gaudi2::Mme::Desc layout, derived from
// offsetof so the card-free precheck never re-declares the vendored struct. All
// values are word indices; ranges are half-open [start, start + dwords).
struct desc_layout {
    uint32_t len;             // == desc_dwords (sanity)
    uint32_t header0;         // MmeHeader.dw[0] (transA bit0 / transB bit1)
    uint32_t baseCOut1_0;     // baseAddrCOut1 (64-bit; +0,+1)
    uint32_t baseA0;          // baseAddrA (64-bit; +0,+1)
    uint32_t tensorA0;        // MmeTensorDesc tensorA
    uint32_t tensorB0;        // MmeTensorDesc tensorB (validElements[0] at +0)
    uint32_t tensorCOut0;     // MmeTensorDesc tensorCOut
    uint32_t tensor_dwords;   // dwords per MmeTensorDesc
    uint32_t sp_sizeA;        // spatialSizeMinus1A
    uint32_t sp_sizeB;        // spatialSizeMinus1B
    uint32_t sp_sizeCout;     // spatialSizeMinus1Cout
    uint32_t agu_in0;         // aguIn[c_mme_sb_nr][MME_CORE_PAIR_SIZE]
    uint32_t agu_in_dwords;
    uint32_t agu_out0;        // aguOut[c_mme_wb_nr][MME_CORE_PAIR_SIZE]
    uint32_t agu_out_dwords;
    uint32_t conv_assoc0;     // MmeConvDesc.associatedDims[0] (dimA/dimB/dimOut per loop)
    uint32_t fp8_bias0;       // h1401: MmeFP8Bias word (a[3:0] b[7:4] out[12:8])
};
desc_layout get_desc_layout();

// h596 — the claim seam's card-free plan. One fp16 MUL_MAT -> the two engine
// descriptors in the `abt` sense, published as two CBs (chunk 0 at
// cb_base_va + recipe_base_offset, chunk 1 exactly 0x400 later), plus the
// carrier fields the raw dispatch takes (static_chunks = 2, engine offset 1,
// single_static_chunk = 1) and an engagement trace line naming the seam, both
// CB VAs and both descriptor md5s. The submit (gaudi_dispatch_ecb_raw) is the
// caller's; this is the whole device-free half.
constexpr uint32_t seam_engine_stride = 0x400;  // the vendor pair's chunk spacing

struct seam_plan {
    desc_shape shape;
    desc_dtype dtype = desc_dtype::fp16;      // h737: operand A/B element type (C stays fp16)
    uint32_t   desc[engine_nr][desc_dwords];  // engine 0/1 descriptor blobs
    uint64_t   cb_va[engine_nr];              // chunk0 / chunk1 CB VAs
    char       md5[engine_nr][33];            // md5 over each blob
    uint32_t   cb_bytes;                      // descriptor blob size (= desc_bytes)
    uint32_t   recipe_base_offset;            // chunk0's offset within the CB
    uint32_t   static_chunks;                 // == engine_nr (2)
    uint32_t   static_ecb_list_eng_offset_chunks;  // 1
    uint32_t   single_static_chunk;           // 1
    char       trace[512];
};

// Build the plan. When cb_buffer is non-null it also "publishes": writes desc[e]
// to cb_buffer + recipe_base_offset + e*seam_engine_stride, requiring
// cb_buffer_bytes to cover recipe_base_offset + seam_engine_stride + desc_bytes.
// Pass cb_buffer == nullptr for a pure plan (no writes). Returns false on a
// generator rejection or a too-small buffer; `error` receives the diagnostic.
//
// h1414: `trace` gates the optional work behind the engagement trace line:
// the per-engine md5s and the formatted `plan.trace` string are computed only
// when it is true (`false` leaves `trace` and both md5 strings empty). The
// numeric plan (descriptors, VAs, carrier fields) is identical either way.
// The hot claim paths pass their one cached trace flag (GGML_GAUDI_CLAIM_TRACE
// read once per op) so a trace-off run skips the md5 and the snprintf.
bool plan_fp16_ab_pair(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                       uint8_t * cb_buffer, size_t cb_buffer_bytes, seam_plan * out,
                       std::string * error = nullptr, desc_dtype dt = desc_dtype::fp16,
                       bool trace = true);

bool plan_fp16_abt_pair(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                        uint8_t * cb_buffer, size_t cb_buffer_bytes, seam_plan * out,
                        std::string * error = nullptr, desc_dtype dt = desc_dtype::fp16,
                        bool trace = true);

// h1410: descriptor-plan cache (shape/dtype keyed); the descriptor words
// depend only on (m,n,k,dtype,w_transposed) and the operand addresses are
// bound afterwards. h1414: `trace` gates the per-call md5 + trace formatting;
// the cached template itself never carries trace work. Device-free,
// mutex-guarded. Declared here so the h1455 resident builder (below) can use
// it on a miss.
bool plan_fp16_pair_cached(const desc_shape & shape, uint64_t cb_base_va, uint32_t recipe_base_offset,
                           seam_plan * out, std::string * error, desc_dtype dt, bool w_transposed,
                           bool trace = true);

// ---------------------------------------------------------------------------
// h597 — the submit half's device-free pieces.
//
// The h596 plan leaves the four operand bases and the sync-object address at 0
// (the generator does not know them). Binding them is a pure data change, so it
// lives here and is pinned by tests.
//
// The engine executes a *QMAN command buffer*, not the descriptor blob: the CB
// is WREG_BULK(0xB008, 182 dwords) + WREG_32(0xB004, 0x3FF) + NOP pad to 64 B,
// 768 B total — the h289/h402/h108 form (mme-code-research §11.30/§11.108).
// ---------------------------------------------------------------------------

// the MME register aperture inside the engine's 64 KB CB window (low 16 bits)
constexpr uint32_t mme_desc_reg = 0xB008;  // MmeDescWrapper.desc  (CMD is +0xB004)
constexpr uint32_t mme_cmd_reg  = 0xB004;  // MmeDescWrapper.cmd
constexpr uint32_t mme_cmd_val  = 0x3FF;   // descSel=0 | aguIn|eu|ap|aguOut status bits
constexpr uint32_t mme_cb_bytes = 768;

// Where the two engines' operand addresses go, in the descriptor's own dwords:
//   0x000 baseAddrCOut1  (C + one output row — the odd-row phase, §11.106/107)
//   0x008 baseAddrCOut0  (C base)
//   0x010 baseAddrA      (fp16 A, [M][K], K contiguous)
//   0x018 baseAddrB      (fp16 B, [N][K], K contiguous)
//   0x144 syncObject.so0Addr (low 32 bits of the SOB the engine signals)
struct seam_operands {
    uint64_t a     = 0;  // fp16 A: M x K, K contiguous
    uint64_t b     = 0;  // fp16 B: N x K, K contiguous
    uint64_t c     = 0;  // fp16 C: M x N, N contiguous
    uint32_t sob32 = 0;  // so0Addr, e.g. smsync::sob_addr(dcore, 0x400) & 0xFFFFFFFF
    bool     bind_sob = true;
};

// Patch the operand bases and the SOB address into both engine descriptors and
// (h1414: only when `trace` is true) recompute their md5s and the trace line, so
// the printed identity is the bytes that are actually dispatched. With
// `trace == false` the descriptors are patched identically and the md5/trace
// strings are left empty. A zero operand base, or any of them not 4-byte
// aligned, is refused (the MME would fault at a VA the host cannot see).
bool bind_seam_operands(seam_plan * plan, const seam_operands & ops, std::string * error = nullptr,
                        bool trace = true);

// h1338: the weight-size gate. At one token the claim is worth its host cost
// only where the weight stream dominates: the 2026-12-11 sweep on the merged
// path (rev 4c54ad2947, one op per pass, same binary, `m1sweep` / `m1sweepc` /
// `m1sweepc24`) measured per run, m = 4096 unless noted:
//
//   weights   MME      TPC (default / 24 parts)
//   33.55 MB  156.96   151.06 / 159.18     <- the only shape the MME loses
//   50.33 MB  157.61   177.63 / 173.30
//   58.72 MB  157.80   185.36 / 165.58     (m = 2048)
//   100.66 MB 172.32   287.78 / 261.29
//   117.44 MB 178.90   323.10 / 277.21
//   234.88 MB 231.17   597.93 / 495.20     (m = 8192)
//
// The MME wall is a flat host-bound ~157 us at the small end (device wait
// 30-52 us); the TPC wall is its device wait and grows with the bytes. The
// lines cross at about 37 MB against the default fan-out, and the 24-part TPC
// passes the default at about 44.5 MB. The threshold is the smallest measured
// win (m = 4096, k = 6144), which keeps a margin over both crossovers. Above
// one token the TPC has no f16 GEMM, so those stay engaged at any weight size.
constexpr size_t mme_min_weight_bytes = (size_t) 48 << 20;

constexpr bool mme_weight_worth_it(uint32_t n, uint32_t k, uint32_t n_tok) {
    return n_tok > 1 || (size_t) n * k * 2u >= mme_min_weight_bytes;
}

// Emit the 768-B QMAN CB carrying one descriptor blob. Returns the byte count
// written, or 0 when out_bytes is too small.
uint32_t build_mme_cb(uint8_t * out, size_t out_bytes, const uint32_t * desc_words);

// h1337 Item 3: the same CB with packet_fence{id 3, target 1, dec 1} at its head
// (8 B: cfg 0xC0010001, ctl 0x88000000) — the engine waits for its monitor's
// credit (the cast completing) before executing the descriptor. Returns 776 B
// (768 + 8), or 0. Pure and card-free (pinned by test-gaudi-mme-desc).
constexpr uint32_t mme_fence_bytes   = 8;
constexpr uint32_t mme_fenced_cb_bytes = mme_cb_bytes + mme_fence_bytes;  // 776
constexpr uint32_t mme_fence_cfg     = 0xC0010001u;  // dec 1 | target 1 << 16 | id 3 << 30

// h1391 gap A: the launcher's slot-3 CB scratch is one fixed 4 KiB window.
// A prepare's CB pair occupies recipe_base_offset .. + seam_engine_stride +
// cb_bytes (record 0 at 0x820..0xF28, a second record at 0x100..0x808), so two
// prepares on one launcher share the same slot-3 allocation and recipe base
// without overwriting each other. A fixed allocation size keeps
// scratch_slot(3, mme_cb_slot3_bytes) keyed to the same base for every offset.
// The offset is refused when the pair's extent does not fit the window.
constexpr uint32_t mme_cb_slot3_bytes = 0x1000;
constexpr bool     mme_cb_slot3_fits(uint32_t recipe_base_offset, uint32_t cb_bytes) {
    return (uint64_t) recipe_base_offset + seam_engine_stride + cb_bytes <= mme_cb_slot3_bytes;
}
constexpr uint32_t mme_fence_ctl     = 0x88000000u;  // PACKET_FENCE(8) << 24 | msg_barrier

inline uint32_t build_mme_cb_fenced(uint8_t * out, size_t out_bytes, const uint32_t * desc_words) {
    if (out == nullptr || out_bytes < mme_fenced_cb_bytes) {
        return 0;
    }
    uint32_t * hdr = reinterpret_cast<uint32_t *>(out);
    hdr[0]         = mme_fence_cfg;
    hdr[1]         = mme_fence_ctl;
    const uint32_t n = build_mme_cb(out + mme_fence_bytes, out_bytes - mme_fence_bytes, desc_words);
    return n == 0 ? 0u : n + mme_fence_bytes;
}

// h1455: the dense claim's resident command-block key. It carries everything
// that can change either the two CB images or the pass program naming them:
// shape/dtype/sense/fence, the bound operands and SOB, the recipe offset and
// the static-carrier fields the raw dispatch fills. `pinned_base` is 0 for
// the eligible dense path.
inline mme_cb_resident_key mme_resident_key_for(const desc_shape & shape, const seam_operands & ops,
                                                desc_dtype dt, bool fenced, bool w_transposed,
                                                uint32_t recipe_base_offset, uint64_t pinned_base = 0) {
    mme_cb_resident_key k;
    k.m                                 = shape.m;
    k.n                                 = shape.n;
    k.k                                 = shape.k;
    k.dtype                             = (uint32_t) dt;
    k.w_transposed                      = w_transposed;
    k.bind_sob                          = ops.bind_sob;
    k.fenced                            = fenced;
    k.cb_bytes                          = mme_cb_bytes + (fenced ? mme_fence_bytes : 0u);
    k.a_va                              = ops.a;
    k.b_va                              = ops.b;
    k.c_va                              = ops.c;
    k.sob32                             = ops.sob32;
    k.recipe_base_offset                = recipe_base_offset;
    k.recipe_base_index                 = RECIPE_IDX_PATCHING;
    k.static_chunks                     = engine_nr;
    k.static_ecb_list_eng_offset_chunks = 1;
    k.single_static_chunk               = 1;
    k.engine_group                      = SCHED_GROUP_MME_COMPUTE;
    k.qid                               = GAUDI2_QID_DCORE0_MME_0_0;
    k.target_value                      = 5;
    k.cmpt_group_index                  = 0;
    k.cpu_index                         = 0xFE;
    k.pinned_base                       = pinned_base;
    return k;
}

// h1455: the resident table's builder for the dense claim. It plans the pair
// at the page base the table just allocated (the cached planner: the
// descriptor words are a pure function of the key's shape/dtype/sense), binds
// the key's operands and emits the two QMAN CB images with the same
// build_mme_cb[_fenced] the shared slot-3 path uses, so the bytes uploaded to
// the resident page are byte-identical. A hit never calls it.
struct mme_resident_cb_builder : mme_cb_resident_builder {
    bool        trace = false;
    std::string trace_line;  // the BOUND line, printed by prepare after a miss

    bool build(const mme_cb_resident_key & key, uint64_t base_va, uint8_t * cb0, uint8_t * cb1,
               std::string * error) override {
        const desc_shape    shape = { key.m, key.n, key.k };
        const seam_operands ops   = { key.a_va, key.b_va, key.c_va, key.sob32, key.bind_sob };
        const desc_dtype    dt    = static_cast<desc_dtype>(key.dtype);
        seam_plan           plan;
        if (!plan_fp16_pair_cached(shape, base_va, key.recipe_base_offset, &plan, error, dt, key.w_transposed,
                                   trace)) {
            return false;
        }
        if (!bind_seam_operands(&plan, ops, error, trace)) {
            return false;
        }
        for (uint32_t e = 0; e < engine_nr; ++e) {
            uint8_t *      image = e == 0 ? cb0 : cb1;
            const uint32_t n     = key.fenced ? build_mme_cb_fenced(image, key.cb_bytes, plan.desc[e])
                                              : build_mme_cb(image, key.cb_bytes, plan.desc[e]);
            if (n != key.cb_bytes) {
                if (error != nullptr) {
                    *error = "CB build failed";
                }
                return false;
            }
        }
        if (trace) {
            trace_line = plan.trace;
        }
        return true;
    }
};

// h1477: strip-claim host instrumentation (the Q8 strip prepare). The claim
// loop times its mme_prepare_fp16_ab call with one steady_clock pair and
// records the residency acquire outcome; one summary line prints at process
// teardown. A namespace-scope inline variable so the line emits even in a
// process that made zero calls (the ops_on battery). No environment reads.
struct mme_strip_prepare_stats {
    uint64_t calls           = 0;
    uint64_t total_ns        = 0;
    uint64_t hits            = 0;
    uint64_t inserted        = 0;
    uint64_t table_full      = 0;
    uint64_t allocate_failed = 0;
    uint64_t upload_failed   = 0;
    uint64_t build_failed    = 0;
    uint64_t skipped         = 0;  // resident branch not entered (knob off / not eligible)

    ~mme_strip_prepare_stats() {
        const uint64_t fallbacks = table_full + allocate_failed + upload_failed;
        const double   total_us  = (double) total_ns / 1000.0;
        const double   mean_us   = calls != 0 ? total_us / (double) calls : 0.0;
        std::fprintf(stderr,
                     "strip mme prepare: %llu calls, %.1f us total, %.3f us/call mean, hits=%llu, inserted=%llu, "
                     "fallbacks=%llu, table_full=%llu, allocate_failed=%llu, upload_failed=%llu, build_failed=%llu, "
                     "skipped=%llu\n",
                     (unsigned long long) calls, total_us, mean_us, (unsigned long long) hits,
                     (unsigned long long) inserted, (unsigned long long) fallbacks,
                     (unsigned long long) table_full, (unsigned long long) allocate_failed,
                     (unsigned long long) upload_failed, (unsigned long long) build_failed,
                     (unsigned long long) skipped);
    }
};

inline mme_strip_prepare_stats g_strip_prepare_stats;

// Outcome of one strip prepare's residency branch: attempted == false when
// the resident path was not entered (knob off / launcher not eligible).
struct mme_strip_prepare_result {
    bool                   attempted = false;
    mme_cb_resident_status status    = mme_cb_resident_status::table_full;
};

inline void mme_strip_prepare_note(uint64_t elapsed_ns, const mme_strip_prepare_result & r) noexcept {
    mme_strip_prepare_stats & s = g_strip_prepare_stats;
    s.calls++;
    s.total_ns += elapsed_ns;
    if (!r.attempted) {
        s.skipped++;
        return;
    }
    switch (r.status) {
        case mme_cb_resident_status::hit: s.hits++; break;
        case mme_cb_resident_status::inserted: s.inserted++; break;
        case mme_cb_resident_status::table_full: s.table_full++; break;
        case mme_cb_resident_status::allocate_failed: s.allocate_failed++; break;
        case mme_cb_resident_status::build_failed: s.build_failed++; break;
        case mme_cb_resident_status::upload_failed: s.upload_failed++; break;
    }
}

// The card half (defined below, inline): bind -> build/publish both CBs into
// the launcher's scratch -> gaudi_dispatch_ecb_raw (static_chunks = 2, engine
// offset 1, ssc = 1) -> wait for the engine's sync object to move. `wall_us`
// receives submit -> signal in microseconds. Returns false on any planning/
// copy/dispatch failure or a completion timeout.
//
// Why inline: the h597 card rung lives in gaudi-bringup, which links the
// launcher/transport sources but not gaudi-ops.cpp (its CMake target is not
// ours to edit this lane). One definition, no link order to get wrong.
// `trace` (last argument) gates the per-claim identity lines (BOUND / RETIRED /
// DISPATCHED); the backend claim passes GGML_GAUDI_CLAIM_TRACE from its
// ops-knobs constructor, while the card rungs keep the default (on). Errors
// and failures print regardless.

} // namespace mme

class launcher;

inline bool mme_submit_fp16_abt(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                                uint64_t * wall_us = nullptr, std::string * error = nullptr,
                                mme::desc_dtype dtype = mme::desc_dtype::fp16, bool skip_sob_wait = false,
                                bool trace = true, bool enter_arc_debug = true);
inline bool mme_submit_fp16_ab(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                               uint64_t * wall_us = nullptr, std::string * error = nullptr,
                               mme::desc_dtype dtype = mme::desc_dtype::fp16, bool skip_sob_wait = false,
                               bool trace = true, bool enter_arc_debug = true);

namespace detail {

// the engine's completion sign: it increments the descriptor's sync object
// (so0Addr, dword 0x144) once per list. There is no CS on the raw ECB
// carrier, so this read is the witness (the h495 probes' `rd()` path).
inline bool mme_sob_read(int fd, uint32_t sob32, uint32_t * out, bool enter_arc_debug = true) {
    // h1466: entering ARC debug mode is behind GGML_GAUDI_ARC_DEBUG (strict
    // opt-in, default OFF). Production callers pass
    // session_knobs::instance().arc_debug(); the default true keeps the
    // bring-up probe rungs (whose callers already hold the mode) unchanged.
    // With it false no SET_MODE is issued (the READBLOCK still runs, and
    // succeeds only if another holder already has the device in debug mode;
    // otherwise the caller's existing failure path reports it).
    if (enter_arc_debug) {
        hl_debug_args mode{};
        mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
        mode.enable = 1;
        hlthunk_debug(fd, &mode);
    }
    hl_debug_params_read_block rb{};
    // so0Addr is the low 32 bits of an SM object address; dcore0's block is
    // 0x1000007FFC100000, so the full address is that OR the low bits.
    rb.cfg_address = 0x1000007FFC000000ull | (uint64_t) (sob32 & 0x0FFFFFFFu);
    rb.user_address = (uint64_t) (uintptr_t) out;
    rb.size         = 4;
    hl_debug_args d{};
    d.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
    d.input_ptr  = (uint64_t) (uintptr_t) &rb;
    d.input_size = sizeof(rb);
    return hlthunk_debug(fd, &d) == 0;
}

}  // namespace detail

inline bool mme_submit_fp16_sense(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                                  uint64_t * wall_us, std::string * error, mme::desc_dtype dtype, bool skip_sob_wait,
                                  bool trace, bool w_transposed, bool enter_arc_debug) {
    const int fd = l.device_fd();
    auto fail = [&](const char * what) {
        if (error != nullptr) {
            *error = what;
        }
        std::fprintf(stderr, "ggml-gaudi: mme-mulmat seam: %s\n", what);
        return false;
    };
    if (fd < 0) {
        return fail("no device fd");
    }
    if (shape.m == 0 || shape.n == 0 || shape.k == 0) {
        return fail("empty shape");
    }

    using namespace mme;
    const uint32_t recipe_base_offset = 0x820;
    const size_t   cb_span   = (size_t) recipe_base_offset + seam_engine_stride + mme_cb_bytes;
    const uint64_t cb_base   = l.scratch_slot(3, cb_span);  // slot, not size: C may share a size
    if (cb_base == 0) {
        return fail("no CB scratch");
    }

    seam_plan plan;
    {
        const bool planned = w_transposed
                                 ? plan_fp16_abt_pair(shape, cb_base, recipe_base_offset, /*cb_buffer=*/nullptr, 0, &plan,
                                                      error, dtype, trace)
                                 : plan_fp16_ab_pair(shape, cb_base, recipe_base_offset, /*cb_buffer=*/nullptr, 0, &plan,
                                                     error, dtype, trace);
        if (!planned) {
            return fail("descriptor plan failed");
        }
    }
    if (!bind_seam_operands(&plan, ops, error, trace)) {
        return fail("operand binding refused");
    }
    // h597 — the both-engines control (§11.108). GGML_GAUDI_MME_ENG1=0
    // publishes engine 0's descriptor to BOTH chunks, so the control must cover
    // exactly half the output; same binary, same operands.
    {
        const char * e1 = knob_getenv("GGML_GAUDI_MME_ENG1");
        if (e1 != nullptr && e1[0] == '0' && e1[1] == '\0') {
            std::memcpy(plan.desc[1], plan.desc[0], desc_bytes);
            if (trace) {
                std::fprintf(stderr, "ggml-gaudi: mme-mulmat seam: ENGINE-1 CONTROL (descriptor 0 in both chunks)\n");
            }
        }
    }
    // The engine's input is a QMAN command buffer per engine, 768 B each.
    uint8_t cb[mme_cb_bytes];
    for (uint32_t e = 0; e < engine_nr; ++e) {
        const uint32_t n = build_mme_cb(cb, sizeof(cb), plan.desc[e]);
        if (n != mme_cb_bytes) {
            return fail("CB build failed");
        }
        if (!gaudi_session_copy_h2d(fd, plan.cb_va[e], cb, n)) {
            return fail("CB publish failed");
        }
    }
    if (trace) {
        std::fprintf(stderr, "%s\n", plan.trace);
    }

    // h766 — GGML_GAUDI_MME_CG (arm A/B): the caller owns the completion. The
    // descriptor's own SOB (dword 0x144) does not move under scal_init (h756),
    // but the same 48-B launch publishes into scal's completion group through
    // the ALLOC_BARRIER_V2. Skipping both SOB debug reads and the poll keeps
    // the whole completion on that group. skip_sob_wait == false (the default,
    // every shipped call site) is today's path, byte for byte: the same two
    // reads and the same 2 s poll, in the same order.
    uint32_t sob_before = 0;
    if (!skip_sob_wait) {
        if (!detail::mme_sob_read(fd, ops.sob32, &sob_before, enter_arc_debug)) {
            return fail("SOB read before dispatch failed");
        }
    }

    gaudi_raw_dispatch raw = {};
    raw.present            = 1;
    raw.cb_bytes           = mme_cb_bytes;  // the QMAN CB, not the descriptor
    raw.cb_dev_va          = plan.cb_va[0];
    raw.engine_group       = SCHED_GROUP_MME_COMPUTE;
    raw.qid                = GAUDI2_QID_DCORE0_MME_0_0;
    raw.target_value       = 5;
    raw.cmpt_group_index   = 0;
    raw.recipe_base_index  = RECIPE_IDX_PATCHING;
    raw.recipe_base_offset = plan.recipe_base_offset;
    raw.cpu_index          = 0xFE;  // CPU_INDEX_ALL; the static chunks carry the engine tags
    raw.static_chunks                     = plan.static_chunks;
    raw.static_ecb_list_eng_offset_chunks = plan.static_ecb_list_eng_offset_chunks;
    raw.single_static_chunk               = plan.single_static_chunk;

    const auto t0 = std::chrono::steady_clock::now();
    // h772 — the transport. GGML_GAUDI_MME_STREAM_SUBMIT unset/empty/"0" (the
    // shipped default): gaudi_dispatch_ecb_raw exactly as before, byte for
    // byte, touching no compute0 symbol. Set: the SAME program on scal's own
    // compute0 stream (gaudi_dispatch_ecb_raw_stream, the h627 carrier route);
    // the completion is still gaudi-ops's seed/wait on compute_completion_queue0
    // (GGML_GAUDI_MME_CG), because the ALLOC_BARRIER's comp_group_index is
    // unchanged.
    const bool mme_stream  = gaudi_mme_stream_enabled();
    const bool dispatched  = mme_stream ? gaudi_dispatch_ecb_raw_stream(fd, raw) : gaudi_dispatch_ecb_raw(fd, raw);
    if (!dispatched) {
        return fail(mme_stream ? "compute0 dispatch failed" : "raw dispatch failed");
    }

    if (skip_sob_wait) {
        const auto t1 = std::chrono::steady_clock::now();
        if (wall_us != nullptr) {
            *wall_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        }
        if (trace) {
            std::fprintf(stderr,
                         "ggml-gaudi: mme-mulmat seam DISPATCHED M=%u N=%u K=%u (completion on scal "
                         "compute_completion_queue0, target %u)\n",
                         shape.m, shape.n, shape.k, raw.target_value);
        }
        return true;
    }

    // Bounded wait on the engine's own signal (the default path; the CG arm
    // returned above). A stall here IS the plan's Item-2 falsifier.
    const auto deadline = t0 + std::chrono::seconds(2);
    uint32_t   sob_now  = sob_before;
    while (sob_now == sob_before && std::chrono::steady_clock::now() < deadline) {
        if (!detail::mme_sob_read(fd, ops.sob32, &sob_now, enter_arc_debug)) {
            return fail("SOB read during the wait failed");
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (wall_us != nullptr) {
        *wall_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    }
    if (sob_now == sob_before) {
        // h780: name the sync object and the pool boundary on the stall path.
        // One ioctl (hlthunk_get_sync_manager_info) -- NOT a device read:
        // h627.26 showed one extra device read can reset the card after a clean
        // verdict. `first_available_sync_object` is the driver's reserved floor;
        // the claim binds id 0x400 (1024), so a floor above 1024 means the
        // binding is stale. A missing increment is a statement about execution,
        // not about the address.
        struct hlthunk_sync_manager_info smq{};
        const int smq_rc = hlthunk_get_sync_manager_info(fd, 0, &smq);
        std::fprintf(stderr,
                     "ggml-gaudi: mme-mulmat seam STALL sob32=0x%08x sob_before=%u sob_now=%u "
                     "first_available_sob=%u (smq rc=%d)\n",
                     ops.sob32, sob_before, sob_now,
                     smq_rc == 0 ? smq.first_available_sync_object : 0u, smq_rc);
        return fail("completion STALLED: the SOB did not move in 2 s");
    }
    if (trace) {
        std::fprintf(stderr, "ggml-gaudi: mme-mulmat seam RETIRED M=%u N=%u K=%u sob %u->%u wall=%llu us\n",
                     shape.m, shape.n, shape.k, sob_before, sob_now,
                     (unsigned long long) (wall_us != nullptr ? *wall_us : 0));
    }
    return true;
}

inline bool mme_submit_fp16_abt(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                                uint64_t * wall_us, std::string * error, mme::desc_dtype dtype, bool skip_sob_wait,
                                bool trace, bool enter_arc_debug) {
    return mme_submit_fp16_sense(l, shape, ops, wall_us, error, dtype, skip_sob_wait, trace,
                                 /*w_transposed=*/true, enter_arc_debug);
}

inline bool mme_submit_fp16_ab(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                               uint64_t * wall_us, std::string * error, mme::desc_dtype dtype, bool skip_sob_wait,
                               bool trace, bool enter_arc_debug) {
    return mme_submit_fp16_sense(l, shape, ops, wall_us, error, dtype, skip_sob_wait, trace,
                                 /*w_transposed=*/false, enter_arc_debug);
}

// h1337 Item 1 — the pass-program transport. The claim's MME dispatch can ride
// the SAME scheduler program as the pass's TPC lists (its cast and widen)
// instead of being submitted on its own transport. `mme_prepare_fp16_abt` is
// the device-free half of `mme_submit_fp16_abt` WITHOUT the dispatch: it plans
// and binds the two descriptors, builds and publishes both QMAN CBs into the
// launcher's scratch, fills `raw` with the carrier fields the pass builder
// needs, and (h1357) hands the two published images to the launcher for the
// pass record. `gaudi_launcher_queue_mme` records that carrier into the
// launcher's pending pass list at the current TPC-chunk anchor; repeated calls
// append more records (h1391: a pass may carry K MME dispatches). The
// submission happens when the pass flushes. Both launcher bridges are no-ops
// (false) for the mock and for a launcher with no scal session, so the claim
// falls back to the shipped path.
//
// h1391 gap A: `recipe_base_offset` (default 0x820) places the CB pair within
// the fixed 4 KiB slot-3 allocation (mme_cb_slot3_bytes), so a second prepare
// on the same launcher can sit at e.g. 0x100 in the SAME allocation/recipe base
// (record 0 0x820..0xF28, record 1 0x100..0x808); an offset whose pair extent
// exceeds the window is refused by name.
//
// h1357: declared before the inline prepare below because its body calls it.
// Defined in gaudi-launch-hlthunk.cpp beside the other launcher bridges.
bool gaudi_launcher_mme_images(launcher & l, const uint8_t * cb0, uint32_t cb0_bytes,
                               const uint8_t * cb1, uint32_t cb1_bytes);

inline bool mme_prepare_fp16_sense(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                                   gaudi_raw_dispatch * raw, mme::desc_dtype dtype, std::string * error,
                                   bool fence, bool trace, bool w_transposed,
                                   uint32_t recipe_base_offset = 0x820, uint64_t cb_override_va = 0,
                                   uint32_t cb_override_bytes = 0, bool fast_moe = false,
                                   bool allow_resident = false,
                                   mme::mme_strip_prepare_result * strip_result = nullptr) {
    const int fd = l.device_fd();
    auto fail = [&](const char * what) {
        if (error != nullptr) {
            *error = what;
        }
        std::fprintf(stderr, "ggml-gaudi: mme-mulmat seam: %s\n", what);
        return false;
    };
    if (fd < 0 || raw == nullptr) {
        return fail("no device fd");
    }
    if (shape.m == 0 || shape.n == 0 || shape.k == 0) {
        return fail("empty shape");
    }
    using namespace mme;
    // h1337 Item 3: each MME QMAN CB begins with packet_fence{id 3, target 1,
    // dec 1} (8 B), so the engine waits for its monitor credit (the cast
    // finishing) before executing the descriptor. The CB span grows by the 8-B
    // head so chunk 1 (at +0x400 past the offset, a 0x300-B slot) still holds
    // 776 B. `fence` false is the DIAG bit-2 control: the plain 768-B CB, no
    // head packet. h1391 gap A: the offset is a parameter (default 0x820); the
    // pair's extent must fit the fixed slot-3 window and is refused by name.
    const uint32_t fence_bytes = fence ? mme_fence_bytes : 0u;
    const uint32_t cb_bytes    = mme_cb_bytes + fence_bytes;
    const uint32_t slot_bytes  = cb_override_va != 0 ? cb_override_bytes : mme_cb_slot3_bytes;
    if ((uint64_t) recipe_base_offset + seam_engine_stride + cb_bytes > slot_bytes) {
        return fail("CB pair is out of bounds for the slot-3 CB allocation");
    }
    // h1455: dense claim command-block residency (GGML_GAUDI_MME_CB_RESIDENT,
    // default ON; "0" opts out, parsed once by the launcher). Eligible calls only: the
    // dense claim asked for it, the pair is not batched-MoE and has no pinned
    // base, and the launcher carries the scal-backed merged in-pass residency
    // table. A hit returns the stored page base and token with no generator,
    // bind, build or upload; a miss plans, binds, builds, uploads both images
    // once into a fresh immutable 4 KiB page and returns its token. Table full
    // / allocation failure / upload failure falls through to the shared slot-3
    // path below with token 0, byte for byte.
    if (allow_resident && !fast_moe && cb_override_va == 0 && gaudi_launcher_mme_cb_resident_enabled(l)) {
        const mme_cb_resident_key key =
            mme_resident_key_for(shape, ops, dtype, fence, w_transposed, recipe_base_offset, /*pinned_base=*/0);
        mme_resident_cb_builder builder;
        builder.trace = trace;
        const mme_cb_resident_result res = gaudi_launcher_mme_cb_resident_acquire(l, key, builder);
        if (strip_result != nullptr) {
            strip_result->attempted = true;
            strip_result->status    = res.status;
        }
        if (res.status == mme_cb_resident_status::hit || res.status == mme_cb_resident_status::inserted) {
            if (!gaudi_launcher_mme_resident_pending(l, res.token, res.digest)) {
                return fail("CB image stash failed");
            }
            if (trace && !builder.trace_line.empty()) {
                std::fprintf(stderr, "%s\n", builder.trace_line.c_str());
            }
            gaudi_raw_dispatch out = {};
            out.present                           = 1;
            out.cb_bytes                          = key.cb_bytes;
            out.cb_dev_va                         = res.base_va + (uint64_t) key.recipe_base_offset;
            out.engine_group                      = key.engine_group;
            out.qid                               = key.qid;
            out.target_value                      = key.target_value;
            out.cmpt_group_index                  = key.cmpt_group_index;
            out.recipe_base_index                 = key.recipe_base_index;
            out.recipe_base_offset                = key.recipe_base_offset;
            out.cpu_index                         = key.cpu_index;
            out.static_chunks                     = key.static_chunks;
            out.static_ecb_list_eng_offset_chunks = key.static_ecb_list_eng_offset_chunks;
            out.single_static_chunk               = key.single_static_chunk;
            *raw                                  = out;
            return true;
        }
        if (res.status == mme_cb_resident_status::build_failed) {
            return fail(res.error.empty() ? "descriptor plan failed" : res.error.c_str());
        }
        // table_full / allocate_failed / upload_failed: legacy shared slot-3.
    }
    const uint64_t cb_base = cb_override_va != 0 ? cb_override_va : l.scratch_slot(3, mme_cb_slot3_bytes);
    if (cb_base == 0) {
        return fail("no CB scratch");
    }
    seam_plan plan;
    {
        bool planned = false;
        if (fast_moe) {
            planned = mme::plan_fp16_pair_cached(shape, cb_base, recipe_base_offset, &plan, error, dtype,
                                                 w_transposed, trace);
        } else {
            planned = w_transposed
                          ? plan_fp16_abt_pair(shape, cb_base, recipe_base_offset, /*cb_buffer=*/nullptr, 0, &plan,
                                               error, dtype, trace)
                          : plan_fp16_ab_pair(shape, cb_base, recipe_base_offset, /*cb_buffer=*/nullptr, 0, &plan,
                                              error, dtype, trace);
        }
        if (!planned) {
            return fail("descriptor plan failed");
        }
    }
    if (!bind_seam_operands(&plan, ops, error, trace)) {
        return fail("operand binding refused");
    }
    uint8_t cb0[mme_fenced_cb_bytes];
    uint8_t cb1[mme_fenced_cb_bytes];
    for (uint32_t e = 0; e < engine_nr; ++e) {
        uint8_t *      image = e == 0 ? cb0 : cb1;
        const uint32_t n     = fence ? build_mme_cb_fenced(image, sizeof(cb0), plan.desc[e])
                                     : build_mme_cb(image, sizeof(cb0), plan.desc[e]);
        if (n != cb_bytes) {
            return fail("CB build failed");
        }
        if (!fast_moe && !gaudi_session_copy_h2d(fd, plan.cb_va[e], image, n)) {
            return fail("CB publish failed");
        }
    }
    // h1410: in fast_moe mode the images are stashed above and published by
    // the launcher in ONE h2d copy for all records of the pass at flush.
    // h1357: hand the exact published images to the launcher so the pass record
    // can store them; a replay re-publishes these bytes instead of rebuilding a
    // descriptor. The queue that follows takes them for the pending pass.
    if (!gaudi_launcher_mme_images(l, cb0, cb_bytes, cb1, cb_bytes)) {
        return fail("CB image stash failed");
    }
    if (trace) {
        std::fprintf(stderr, "%s\n", plan.trace);
    }
    gaudi_raw_dispatch out = {};
    out.present                           = 1;
    out.cb_bytes                          = cb_bytes;
    out.cb_dev_va                         = plan.cb_va[0];
    out.engine_group                      = SCHED_GROUP_MME_COMPUTE;
    out.qid                               = GAUDI2_QID_DCORE0_MME_0_0;
    out.target_value                      = 5;
    out.cmpt_group_index                  = 0;
    out.recipe_base_index                 = RECIPE_IDX_PATCHING;
    out.recipe_base_offset                = plan.recipe_base_offset;
    out.cpu_index                         = 0xFE;  // CPU_INDEX_ALL; the static chunks carry the engine tags
    out.static_chunks                     = plan.static_chunks;
    out.static_ecb_list_eng_offset_chunks = plan.static_ecb_list_eng_offset_chunks;
    out.single_static_chunk               = plan.single_static_chunk;
    *raw = out;
    return true;
}

inline bool mme_prepare_fp16_abt(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                                 gaudi_raw_dispatch * raw, mme::desc_dtype dtype, std::string * error,
                                 bool fence = true, bool trace = true, uint32_t recipe_base_offset = 0x820,
                                 uint64_t cb_override_va = 0, uint32_t cb_override_bytes = 0, bool fast_moe = false,
                                 bool allow_resident = false,
                                 mme::mme_strip_prepare_result * strip_result = nullptr) {
    return mme_prepare_fp16_sense(l, shape, ops, raw, dtype, error, fence, trace, /*w_transposed=*/true,
                                  recipe_base_offset, cb_override_va, cb_override_bytes, fast_moe, allow_resident,
                                  strip_result);
}

inline bool mme_prepare_fp16_ab(launcher & l, const mme::desc_shape & shape, const mme::seam_operands & ops,
                                gaudi_raw_dispatch * raw, mme::desc_dtype dtype, std::string * error,
                                bool fence = true, bool trace = true, uint32_t recipe_base_offset = 0x820,
                                uint64_t cb_override_va = 0, uint32_t cb_override_bytes = 0, bool fast_moe = false,
                                bool allow_resident = false,
                                mme::mme_strip_prepare_result * strip_result = nullptr) {
    return mme_prepare_fp16_sense(l, shape, ops, raw, dtype, error, fence, trace, /*w_transposed=*/false,
                                  recipe_base_offset, cb_override_va, cb_override_bytes, fast_moe, allow_resident,
                                  strip_result);
}

bool gaudi_launcher_mme_in_pass_ready(launcher & l);
bool gaudi_launcher_queue_mme(launcher & l, const gaudi_raw_dispatch & raw);
// h1410: MoE one-pass batching bridges (no-ops / false for non-hlthunk
// launchers, so the shipped per-chunk path is unchanged there).
bool     gaudi_launcher_moe_batch_begin(launcher & l);
void     gaudi_launcher_moe_batch_end(launcher & l);
bool     gaudi_launcher_moe_batch_active(const launcher & l);
void     gaudi_launcher_moe_chunk_begin(launcher & l);
void     gaudi_launcher_moe_chunk_place(launcher & l, uint32_t tpc_offset, uint32_t parts_cap);
// h1410: a TPC-only batched MoE op (no MME record in the pass) tracks all its
// intra-op edges by range, so the conservative previous-op dependency chain
// is dropped for it; MME-bearing passes keep it.
void     gaudi_launcher_moe_batch_set_drop_prevdep(launcher & l, bool drop);
uint32_t gaudi_launcher_pass_chunks_left(const launcher & l);
// The claim's chain slot for the record it is about to queue: in a batched
// MoE op returns true with the record's own SOB ids (0x400+2ri / 0x401+2ri)
// and its own 4 KiB CB scratch page; false keeps the legacy 0x400/0x401 and
// the shared slot-3 scratch.
struct mme_claim_slot {
    uint32_t mme_sob_id    = 0x400;
    uint32_t cast_sob_id   = 0x401;
    uint64_t cb_va         = 0;
    uint32_t cb_slot_bytes = 0;
    // h1410: the batched chunk placement: every TPC stage of this chunk runs
    // with parts_hint = parts_cap (1) on TPC tpc_offset, so all its stages share
    // one queue (FIFO ordering, no wait chunks) and different chunks occupy
    // disjoint TPCs. 0 keeps the shipped per-descriptor hints.
    uint32_t tpc_offset    = 0;
    uint32_t parts_cap     = 0;
};
bool gaudi_launcher_mme_claim_slot(launcher & l, mme_claim_slot * slot);
// h1410: per-record claim scratch inside a batched MoE op. Outside a batch it
// is the shipped scratch_slot(tag, bytes); inside one, the op reserves a
// region once (moe_scratch_reserve) and each record index (the count of MME
// records already queued) gets its own disjoint sub-range per tag, so the
// chained programs of one pass can never race on a shared scratch slot.
bool     gaudi_launcher_moe_scratch_reserve(launcher & l, size_t bytes);
uint64_t gaudi_launcher_claim_scratch(launcher & l, uint32_t tag, size_t bytes);
// h1410: at a mid-op group boundary (after flush_pass) restart the per-pass
// record/chunk scratch numbering so the next pass reuses the same sub-ranges
// (depth-1 flush waits the previous pass before the next one is submitted).
void     gaudi_launcher_moe_group_reset(launcher & l);
// h1357: drop a queued MME after a claim failure so it is not folded into a
// later pass. A launcher that is not the hlthunk one has nothing queued.
void gaudi_launcher_clear_pending_mme(launcher & l);
// h1337 Item 3: the claim's one-shot dependency signals. `gaudi_launcher_mme_cast_signal`
// makes the next launch's descriptors add 1 into `sob32` (the cast object);
// `gaudi_launcher_mme_fence_widen` makes the next launch's per-partition CBs
// head with the engine fence packet the MME monitors credit (id 3, target 1).
bool gaudi_launcher_mme_cast_signal(launcher & l, uint32_t sob32);
// h1412: make the NEXT launch's CB head with packet_fence{id 2, target 1,
// dec 1} (the cast-chain credit a monitor writes into this TPC's fence 2 when
// the previous record's cast completes) and mark the next queued MME record
// GAUDI_MME_REQ_CAST_CHAIN. Only valid inside a batched MoE op.
bool gaudi_launcher_mme_cast_chain_fence(launcher & l);
// h1417 (FP8 #1): mark the next queued MME record GAUDI_MME_REQ_CAST_SHARED --
// its cast monitors watch the one shared cast SOB 0x401 at the partition
// count of the batched MoE op's single cast launch (the shared-cast pass is
// the hoisted F8 MoE path). Only valid inside a batched MoE op.
bool gaudi_launcher_mme_cast_shared(launcher & l);
bool gaudi_launcher_mme_fence_widen(launcher & l);
// h1403 (W8): the fan-out widen. The next launch's per-partition CBs head
// with the same engine fence packet, and the pass's MME record credits one
// fence register per ACTIVE partition's TPC (up to 4 payload writes per
// armed monitor) instead of TPC0 alone, so an N-partition epilogue is ordered.
bool gaudi_launcher_mme_fence_widen_fanout(launcher & l);
// h1394: select the cumulative-SOB chain (shared cast SOB 0x401 / MME SOB
// 0x400, cumulative monitor targets; see gaudi-launch.h) for the MME records
// queued into the next pass. Only K=2 records are supported; the flag attaches
// to every record queued while it is set and clears at the next flush (or
// clear), so a following K=1 pass keeps the disjoint chain. `plant`, TEST
// ONLY, forces record 1's cast monitor target to 1 (the negative control).
bool gaudi_launcher_mme_cumulative(launcher & l, bool on, bool plant = false);
// h1337 DIAG bit 2: true = fence the MME CBs (default); false = the unfenced control.
bool gaudi_launcher_mme_buffers_fenced(launcher & l);

} // namespace gaudi
} // namespace ggml
