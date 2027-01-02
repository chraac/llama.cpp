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
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// gaudi-ops.cpp — translate a ggml op node into a gaudi_launch_desc (design-
// notes §1/§4) and hand it to the launcher. The launcher decides what
// "executing" means: the mock records and (optionally) CPU-computes; the H3
// hlthunk loader turns the same descriptor into TCL writes + a CP_DMA launch.

#include "gaudi-ops.h"

#include "gaudi-d4-kernel-name.h"
#include "gaudi-ecb-list.h"   // h596: SCHED_GROUP_MME_COMPUTE / RECIPE_IDX_PATCHING
#include "gaudi-env.h"        // h1327: the environment as a self-checking hash table
#include "gaudi-f16-copy.h"   // h1363: the resident f16 copy (claim + load hook)
#include "gaudi-fp8.h"        // h1403: native FP8 E4M3 claim (contract + mapping)
#include "gaudi-host-map.h"
#include "gaudi-kxn-strip.h"  // h1392: the Q4_0 KxN strip decomposition + guard order
#include "gaudi-mme-desc.h"   // h596: the `abt` emitter + the claim seam's plan
#include "gaudi-moe-id.h"     // h1407: MoE grouping / scale descriptors / chunk planner
#include "gaudi-moe-slot-gate.h"  // h1450 route C: the shared slot-path predicate
#include "gaudi-ops-knobs.h"  // h1327: every knob read once, in one constructor
#include "gaudi-backend-knobs.h"  // h1409: GGML_GAUDI_FP8_TPC_PLANE (lazy expert plane)
#include "gaudi-router-claim.h"  // h1451: the MoE router chain's decode form predicates
#include "gaudi-conv-update-claims.h"  // h1479 L3: the decode conv-update claim forms
#include "gaudi-conv-update-dirs.h"    // h1479 L3: the f32 shuffle direction table (1536 B)
#include "gaudi-conv-silu-dirs.h"      // fused conv+SiLU direction table (2560 B)
#include "gaudi-router-chain.h"  // h1451 Stage B: the fused router chain plan + armed helper
#include "gaudi-q6-kernel-name.h"
#include "gaudi-q8-kernel-name.h"
#include "gaudi-q8-xp-gate.h"  // h1462: GGML_GAUDI_Q8_XP decode predicate + names
#include "gaudi-qids.h"           // h597: gaudi2_qid_dcore for the MME sync-object address
#include "gaudi-repack.h"
#include "gaudi-scal-stream.h"    // h766: scal_cg_{seed,wait}_compute (GGML_GAUDI_MME_CG)
#include "gaudi-scal-sync.h"      // h597: smsync::sob_addr (the seam's completion witness)
#include "gaudi-session-knobs.h"  // h31 item 0: the alloc-probe knob, read once in its constructor
#include "gaudi-timing.h"
#include "ggml-backend.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>

// h1256: the knob registry (see gaudi-ops.h). Parsers resolve through
// knob_getenv() instead of getenv() directly, so the ONE `[gaudi-knobs]` line
// names every state the backend read. The recorded value pointer is the
// environment's; getenv storage is stable for the process lifetime. Once the
// line has been emitted the hot path is a relaxed load + the lookup (no lock).
//
// h1327: the lookup is no longer libc getenv (a linear scan of the whole
// environment) but env_snapshot, a hash table that is rebuilt whenever the
// `environ` array changes. A read is still live: a knob set after the first
// read is seen, exactly as getenv saw it.
namespace {
struct knob_registry {
    std::mutex                                         mu;
    std::atomic<bool>                                  emitted{ false };
    std::vector<std::pair<const char *, const char *>> entries;
};

knob_registry & knobs() {
    static knob_registry r;
    return r;
}
}  // namespace

namespace ggml::gaudi {

const char * knob_getenv(const char * name) {
    const char * v = env_snapshot::instance().find(name);
    if (!knobs().emitted.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> lock(knobs().mu);
        if (!knobs().emitted.load(std::memory_order_relaxed)) {
            auto & e    = knobs().entries;
            bool   seen = false;
            for (const auto & k : e) {
                if (std::strcmp(k.first, name) == 0) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                e.emplace_back(name, v);
            }
        }
    }
    return v;
}

void knob_emit() {
    knob_registry &             r = knobs();
    std::lock_guard<std::mutex> lock(r.mu);
    if (r.emitted.exchange(true)) {
        return;
    }
    fprintf(stderr, "[gaudi-knobs] %zu resolved:", r.entries.size());
    for (const auto & k : r.entries) {
        const char * v = k.second;
        fprintf(stderr, " %s=%s", k.first, v == nullptr ? "(unset)" : v[0] != '\0' ? v : "(empty)");
    }
    fprintf(stderr, "\n");
}

}  // namespace ggml::gaudi

// h1327: every GGML_GAUDI_* knob in this file is read ONCE, in
// ops_knobs::load() (gaudi-ops-knobs.h); the accessors below are plain member
// reads. Debug knobs arrive through docker compose, which forwards unset
// variables as EMPTY STRINGS, so each knob's family predicate (on / exactly
// "0" / on-unless-"0" / set-and-not-"0") is fixed in the table.
using ggml::gaudi::ops_knobs;
using ggml::gaudi::q4_xd_in_plane_t;

// h1327: the OP_TRACE flag for the builders that sit above op_trace_on()'s
// definition.
static bool op_trace_flag_on() {
    return ops_knobs::instance().op_trace();
}

// h1312 Round 2 — the graph's token count for the decode-only wait fold.
//
// `gaudi_launch_desc::n_tok` is the number of tokens (columns) a launch
// processes; the launcher folds a partition's wait into its op chunk only when
// it is exactly 1, so prefill (T > 1) keeps the product chunk list. Most ops
// reveal T from their own operands and update this value; a handful (the
// recurrent-state GET_ROWS/CPY, whose plane is {N, 1} at every token count)
// cannot, and carry the current value. A process-global is exact because the
// token count is constant for a whole graph and the first node of both shipped
// models is a norm whose shape reveals it (RMS_NORM norm-0).
uint32_t g_graph_n_tok = 0;

// The token count of `a` when its shape reveals it. Head-wise planes are
// {S, H, T[, B]} and carry T in dim2; a plain activation is {S, T[, B]} and
// carries it in dim1. At decode T == 1 collapses {S, H, 1} onto {S, H}, so a
// small inner dim marks the head-wise form (the two shipped models' head dims
// are 64..256, their embedding dims 2048/5120); a head-wise prefill plane
// already has dim2 > 1 and never takes that branch. Returns 0 for an empty
// tensor; every caller either writes it or keeps the carried count.
static uint32_t token_hint(const ggml_tensor * a) {
    if (a == nullptr) {
        return 0;
    }
    if (a->ne[2] > 1) {
        return (uint32_t) a->ne[2];  // head-wise prefill/multi-token
    }
    if (a->ne[3] > 1) {
        return (uint32_t) a->ne[3];
    }
    if (a->ne[0] > 512) {
        return (uint32_t) a->ne[1];  // plain {K, T}: T is dim1 at any count
    }
    if (a->ne[1] <= 1) {
        return (uint32_t) a->ne[1];
    }
    return 1;  // head-wise {S, H, 1}: decode
}

// Weight repack cache + host-side byte permutations live in gaudi-repack.cpp
// (its device-free host half is unit-tested there). The non-repack helpers
// (scalar_f32 / rope tables) stay below.
#if defined(__GNUC__) || defined(__clang__)
#    include "gaudi-hlthunk-session.h"
#    include "gaudi-hlthunk-shim.h"
#    include "gaudi-prof.h"
#    include "gaudi-scal-operands.h"  // h738: release_fd_arena frees seam-on chunks

#    include <algorithm>
#    include <atomic>
#    include <mutex>
#    include <vector>

namespace {

// D17: the plane/arena types are public (gaudi-ops.h) — the buffer impl owns
// the per-tensor extras and the device object owns the arena.
using ggml::gaudi::gaudi_arena;
using ggml::gaudi::gaudi_tensor_extra;
using ggml::gaudi::repack_alloc;
using ggml::gaudi::repack_arena;
using ggml::gaudi::repack_entry;

// 4-byte immutable scalars keyed by value (eps is the only user today, with
// one or two distinct values per model). Uploaded into the same arena as the
// repacks so it costs one 256-byte slot, not a driver allocation.
//
// D10: the cache itself lives in the owning backend's gaudi_dispatch_state
// (gaudi-ops.h) and dies with it; the lock stays file-scope because the
// upload sub-allocates from the device arena, which the repack cache still guards.
uint64_t scalar_f32_ensure(int fd, float v, ggml::gaudi::gaudi_dispatch_state & state) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    auto & per_fd = state.scalar_f32[fd];
    if (auto it = per_fd.find(bits); it != per_fd.end()) {
        return it->second;
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(float));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, &v, sizeof(v))) {
        GGML_LOG_ERROR("ggml-gaudi: scalar upload failed\n");
        return 0;
    }
    per_fd[bits] = a.va;
    return a.va;
}

// P1b: the rope frequency factors live in a (usually device-resident) model
// tensor, but the table that folds them into inv_freq is built on the host.
// Read them back on every dispatch rather than caching by tensor pointer: the
// tests reuse addresses for tensors with different contents, and a stale hit
// there is silent (the upload itself is still deduped by content hash, so the
// only cost is one small D2H read per rope op — and none at all for a model
// without rope_freqs, like Llama-3.2).
bool rope_factors_read(int fd, const ggml_tensor * f, int n_dims, std::vector<float> & out) {
    if (f == nullptr) {
        return true;
    }
    out.assign((size_t) n_dims / 2, 1.0f);
    const size_t bytes = std::min<size_t>(out.size() * sizeof(float), ggml_nbytes(f));
    if (f->buffer != nullptr && ggml_backend_buffer_is_host(f->buffer)) {
        memcpy(out.data(), f->data, bytes);
        return true;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_d2h(out.data(), (uint64_t) f->data, bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: rope factors read-back failed\n");
        return false;
    }
    return true;
}

// P1b: the pair-exchange shuffle direction table. The direction operand is
// indexed by each element's BYTE offset (f32 lane l reads byte 4l) and the
// hardware resolves source = (l & ~15) | (bit5 ? 8 : 0) | (dir & 7) inside the
// destination lane's own 16-lane group (measured with sim-shuf_probe). Bits 3,
// 4 and 6 are ignored; 0x80 enables the shuffle. Constant for every rope op, so
// it is uploaded once per fd like the MXFP4 LUT.
uint64_t rope_dir_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    if (auto it = state.rope_dirs.find(fd); it != state.rope_dirs.end()) {
        return it->second;
    }
    uint8_t dir[256];
    for (int i = 0; i < 256; i++) {
        const int lane = i >> 2;  // 4 bytes per f32 element
        dir[i]         = (uint8_t) (((lane & 8) ? 0x20 : 0x00) | ((lane & 7) ^ 1) | 0x80);
    }
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(dir));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, dir, sizeof(dir))) {
        GGML_LOG_ERROR("ggml-gaudi: rope direction upload failed\n");
        return 0;
    }
    state.rope_dirs[fd] = a.va;
    return a.va;
}

// P1b: the RoPE tables the device kernel consumes, built once per distinct
// (freq params, factors) and cached by content hash — they are immutable.
//
//   tab[0 .. n_dims)   inv_freq, PAIR-DUPLICATED (entry 2p == entry 2p+1), so
//                      theta = pos * tab[l] is already the per-lane angle
//   tab[n_dims .. 2n)  lane sign: -1 on even lanes, +1 on odd
//                      (y = x*cos + partner*sin*sign)
//
// inv_freq[p] folds freq_base, freq_scale and the per-layer rope_freqs factors:
// ggml's theta for pair p is pos * freq_scale * freq_base^(-2p/n_rot) /
// factors[p], so nothing transcendental has to run on the device. Built in
// double here; the CPU oracle's own float iterative multiply differs by ~1e-5
// rad at ctx-length angles, far below the 5e-4 NMSE gate.
uint64_t rope_table_ensure(ggml::gaudi::gaudi_dispatch_state & state,
                           int                                 fd,
                           int                                 n_dims,
                           float                               freq_base,
                           float                               freq_scale,
                           const float *                       factors) {
    std::vector<float> tab((size_t) 2 * n_dims, 0.0f);
    for (int p = 0; p < n_dims / 2; p++) {
        const double ff  = factors != nullptr ? (double) factors[p] : 1.0;
        const double inv = std::pow((double) freq_base, -2.0 * (double) p / (double) n_dims) * (double) freq_scale / ff;
        tab[2 * p]       = (float) inv;
        tab[2 * p + 1]   = (float) inv;
        tab[n_dims + 2 * p]     = -1.0f;  // even lane: x*cos - partner*sin
        tab[n_dims + 2 * p + 1] = 1.0f;   // odd lane:  x*cos + partner*sin
    }

    // FNV-1a over the table: the key IS the content, so a changed freq_base,
    // freq_scale or factor set can never hit a stale upload
    uint64_t h = 1469598103934665603ull;
    for (float v : tab) {
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        h = (h ^ bits) * 1099511628211ull;
    }

    if (state.arena == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    const auto key = std::make_pair(fd, h);
    if (auto it = state.rope_tabs.find(key); it != state.rope_tabs.end()) {
        return it->second;
    }
    repack_alloc a = repack_alloc_device(ar, fd, tab.size() * sizeof(float));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, tab.data(), tab.size() * sizeof(float))) {
        GGML_LOG_ERROR("ggml-gaudi: rope table upload failed\n");
        return 0;
    }
    state.rope_tabs[key] = a.va;
    return a.va;
}

// h1201: the scalar-fold constant plane — a {K} f32 vector whose every lane is
// the SCALE factor s. The fused rms_norm_scale_f32 body reads w[k] in its
// epilogue; handing it an all-equal-s weight makes `y * w[k]` the same f32
// multiply `ggml_scale` performs on the norm output, so scale(norm(x), s) folds
// into the norm launch with no added launch. Built on the host and cached by
// content (K, bits(s)): one value (K=128, s=1/sqrt(128)) for the whole model, so
// one 512-B arena slot — not a per-node allocation. The VA lives until the fd
// closes, like the rope table and scalar_f32 caches.
uint64_t rms_scale_const_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd, uint32_t k, float s) {
    if (state.arena == nullptr || k == 0) {
        return 0;
    }
    uint32_t bits;
    memcpy(&bits, &s, sizeof(bits));
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;

    const auto key = std::make_tuple(fd, k, bits);
    if (auto it = state.rms_scale_consts.find(key); it != state.rms_scale_consts.end()) {
        return it->second;
    }
    std::vector<float> w((size_t) k, s);
    repack_alloc       a = repack_alloc_device(ar, fd, w.size() * sizeof(float));
    if (a.va == 0) {
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, w.data(), w.size() * sizeof(float))) {
        GGML_LOG_ERROR("ggml-gaudi: rms scale constant upload failed\n");
        return 0;
    }
    state.rms_scale_consts[key] = a.va;
    return a.va;
}

// h1479 L3: the decode conv-update weight plane. The decode-only SSM_CONV
// claim makes the loader's 512-token placement probe refuse the weight, so
// blk.N.ssm_conv1d.weight is a CPU_Mapped host buffer (a device-placed weight
// is read back instead). One device copy in the kernel's flat {4*ch} layout
// is uploaded into the arena and cached by (fd, byte size, tensor data
// pointer) — 163,840 B per delta layer, 7.5 MiB for the 27B — so the update
// kernel reads the weight from device memory rather than over PCIe.
// Content-immutable like the rope tables; the plane persists on the context
// and the creation stamps the repack generation (L10 prepared-pass guard).
uint64_t conv_weight_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd, const ggml_tensor * w) {
    if (state.arena == nullptr || w == nullptr || fd < 0) {
        return 0;
    }
    if (w->ne[0] != 4 || w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1) {
        return 0;
    }
    const size_t count = (size_t) 4 * (size_t) w->ne[1];
    const size_t bytes = count * sizeof(float);
    const auto   key   = std::make_tuple(fd, bytes, (uint64_t) w->data);

    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;
    if (auto it = state.conv_weights.find(key); it != state.conv_weights.end()) {
        return it->second;
    }

    std::vector<float> src(count);
    const bool         host = w->buffer == nullptr || ggml_backend_buffer_is_host(w->buffer);
    if (host) {
        if (w->data == nullptr) {
            return 0;
        }
        memcpy(src.data(), w->data, bytes);
    } else if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_d2h(src.data(), (uint64_t) w->data, bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: conv weight read-back failed (%zu B)\n", bytes);
        return 0;
    }

    repack_alloc a = repack_alloc_device(ar, fd, bytes);
    if (a.va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: conv weight plane allocation failed (%zu B)\n", bytes);
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, src.data(), bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: conv weight plane upload failed (%zu B)\n", bytes);
        return 0;
    }
    ggml::gaudi::gaudi_repack_note_plane();  // L10: a new plane VA exists
    state.conv_weights[key] = a.va;
    return a.va;
}

// h1479 L3: the decode conv-update f32 shuffle direction table (six 256-byte
// vectors: r1, r2, cA, cB, snA, snB = 1536 B; gaudi-conv-update-dirs.h). The
// card's f32 shuffle takes its half-select bit from a second lane's direction
// byte, so the compaction [0,4,8,12] and the state gather are TWO disjoint-lane
// shuffles each, summed by the kernel. Content-constant, uploaded once per fd
// into the arena like the rope direction vector; the creation stamps the
// repack generation (L10 prepared-pass guard).
uint64_t conv_dir_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    if (state.arena == nullptr || fd < 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;
    if (auto it = state.conv_dirs.find(fd); it != state.conv_dirs.end()) {
        return it->second;
    }

    uint8_t dirs[1536];
    ggml::gaudi::conv_update_dir_table(dirs);

    repack_alloc a = repack_alloc_device(ar, fd, sizeof(dirs));
    if (a.va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: conv direction table allocation failed (%zu B)\n", sizeof(dirs));
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, dirs, sizeof(dirs))) {
        GGML_LOG_ERROR("ggml-gaudi: conv direction table upload failed (%zu B)\n", sizeof(dirs));
        return 0;
    }
    ggml::gaudi::gaudi_repack_note_plane();  // L10: a new plane VA exists
    state.conv_dirs[fd] = a.va;
    return a.va;
}

// Fused conv+SiLU+state direction table (10 x 256 B = 2560 B; gaudi-conv-silu-dirs.h).
uint64_t conv_silu_dir_ensure(ggml::gaudi::gaudi_dispatch_state & state, int fd) {
    if (state.arena == nullptr || fd < 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(state.arena->mu);
    gaudi_arena &               ar = *state.arena;
    if (auto it = state.conv_silu_dirs.find(fd); it != state.conv_silu_dirs.end()) {
        return it->second;
    }
    uint8_t dirs[2560];
    ggml::gaudi::conv_silu_dir_table(dirs);
    repack_alloc a = repack_alloc_device(ar, fd, sizeof(dirs));
    if (a.va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: conv-silu direction table alloc failed (%zu B)\n", sizeof(dirs));
        return 0;
    }
    if (!ggml::gaudi::gaudi_session_for_fd(fd).copy_h2d(a.va, dirs, sizeof(dirs))) {
        GGML_LOG_ERROR("ggml-gaudi: conv-silu direction table upload failed (%zu B)\n", sizeof(dirs));
        return 0;
    }
    ggml::gaudi::gaudi_repack_note_plane();
    state.conv_silu_dirs[fd] = a.va;
    return a.va;
}

// GGML_GAUDI_CONV_FUSED (default ON, =0 opts out): hold CPY -> hold SSM_CONV -> launch one
// fused kernel at SILU (ssm_conv_silu_state_f32) writing SILU dst and cpy_dst once.
// Plain fallback re-dispatches held nodes recursively with csu_in_flush set.
struct conv_csu_hold_state {
    int stage = 0;  // 0 none, 1 CPY held, 2 CPY+SSM_CONV held
    ggml::gaudi::gaudi_dispatch_state * state_ptr = nullptr;
    ggml_tensor * cpy_node = nullptr;
    ggml_tensor * ssm_node = nullptr;
    const ggml_tensor * expected_ssm = nullptr;
    const ggml_tensor * expected_silu = nullptr;
};
conv_csu_hold_state csu_hold;
bool csu_in_flush = false;

bool conv_csu_flush(ggml::gaudi::launcher & l) {
    if (csu_hold.stage == 0) {
        return true;
    }
    auto * st_ptr = csu_hold.state_ptr;
    ggml_tensor * cpy_node = csu_hold.cpy_node;
    ggml_tensor * ssm_node = csu_hold.ssm_node;
    const int saved_stage = csu_hold.stage;
    csu_hold = {};
    if (st_ptr == nullptr || cpy_node == nullptr) {
        return false;
    }
    csu_in_flush = true;
    const bool ok1 = ggml_gaudi_compute_forward(l, cpy_node, *st_ptr);
    bool ok2 = true;
    if (ok1 && saved_stage == 2) {
        ok2 = ssm_node != nullptr && ggml_gaudi_compute_forward(l, ssm_node, *st_ptr);
    }
    csu_in_flush = false;
    return ok1 && ok2;
}

bool conv_csu_will_pair(const ggml_tensor * dst) {
    if (csu_hold.stage == 1) {
        return dst != nullptr && dst == csu_hold.expected_ssm;
    }
    if (csu_hold.stage == 2) {
        return dst != nullptr && dst == csu_hold.expected_silu;
    }
    return true;
}

}  // namespace

namespace ggml::gaudi {

uint64_t gaudi_scalar_f32(ggml::gaudi::gaudi_dispatch_state & state, int fd, float v) {
    return scalar_f32_ensure(fd, v, state);
}

// h272/D17: test-only arena touch for the recreate driver. Allocates one
// 256-byte table in the device's arena through a throwaway dispatch state, so
// the driver can exercise release_fd_arena without loading a model. No op path
// calls this.
uint64_t gaudi_arena_touch(gaudi_arena & ar, int fd) {
    gaudi_dispatch_state tmp;
    tmp.arena = &ar;
    return gaudi_mxfp4_lut(tmp, fd);
}
}  // namespace ggml::gaudi

// h272: bind/unbind a backend context to the device arena. The arena is shared
// by every context on the device, so it cannot be freed while any other context
// still holds VAs into it.
void gaudi_context_acquire(ggml::gaudi::gaudi_arena & ar) {
    std::lock_guard<std::mutex> lock(ar.mu);
    ar.arena.live_contexts++;
}

void gaudi_context_release(ggml::gaudi::gaudi_arena & ar) {
    std::lock_guard<std::mutex> lock(ar.mu);
    if (ar.arena.live_contexts > 0) {
        --ar.arena.live_contexts;
    }
}

// h272/D17: release the device's repack arena once it is no longer referenced.
// Two preconditions, both counted, not documented promises: (1) no context is
// still bound to the device — its dispatch-state VAs are live but invisible to
// the arena — and (2) no live weight repack entry survives (live_entries), since
// a weight's planes are arena sub-allocations. Both a live context and a live
// entry are normal and silent: the model's buffers are usually freed after the
// backend context, and free_buffer re-runs this check when the last entry goes.
// The per-context caches that also hold arena VAs (scalar_f32, blk128_act and the
// four table caches) live on gaudi_dispatch_state and die with the context, so
// they need no clearing here.
//
// The gaudi_session_for_fd map is deliberately process-lifetime: the device impl
// opens the fd once and never closes it (ggml-gaudi.cpp), so the number is not
// recycled within a process, and the session caches only the copy CB / scheduler
// state — never an arena VA. Erasing it here would race another context on the
// same device for no benefit.
bool release_fd_arena(ggml::gaudi::gaudi_arena & ar, int fd) {
    std::lock_guard<std::mutex> lock(ar.mu);

    if (ar.arena.chunks.empty()) {
        return true;  // nothing is allocated for this device
    }
    if (ar.arena.live_contexts != 0) {
        return false;  // another context on this device still owns the arena
    }
    if (ar.arena.live_entries != 0) {
        return false;  // a weight's planes still point into the arena
    }

    for (const repack_alloc & c : ar.arena.chunks) {
        // h738: a seam-on chunk is a scal global_hbm buffer, freed through scal
        // (its handle is 0); a seam-off chunk takes the old unmap/free.
        if (c.scal_buff != nullptr) {
            ggml::gaudi::hlthunk_session * sess = ggml::gaudi::gaudi_session_peek(fd);
            ggml::gaudi::scal_operands *   scal = sess != nullptr ? sess->scal() : nullptr;
            if (scal != nullptr) {
                scal->free(c.scal_buff);
            }
            continue;
        }
        if (c.va != 0) {
            hlthunk_memory_unmap(fd, c.va);
        }
        if (c.handle != 0) {
            hlthunk_device_memory_free(fd, c.handle);
        }
    }
    const bool     place_on       = ar.arena.place_weights;
    const uint64_t placed_chunks  = ar.arena.placed_chunks;
    const uint64_t place_fallbacks = ar.arena.place_fallbacks;
    ar.arena.chunks.clear();
    ar.arena.used = 0;
    ar.arena.placed_chunks = 0;
    ar.arena.place_fallbacks = 0;
    if (place_on) {
        // h1335 Item 3: the arena-release half of the placement evidence.
        fprintf(stderr, "repack placement: %llu chunks placed, %llu fallbacks\n",
                (unsigned long long) placed_chunks, (unsigned long long) place_fallbacks);
    }
    return true;
}

#else
// non-GNU toolchains never reach the hlthunk launcher, so nothing to drop
bool release_fd_arena(ggml::gaudi::gaudi_arena & ar, int fd) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    return false;  // nothing was ever allocated without the launcher stack
}

void gaudi_context_acquire(ggml::gaudi::gaudi_arena & ar) {
    GGML_UNUSED(ar);
}

void gaudi_context_release(ggml::gaudi::gaudi_arena & ar) {
    GGML_UNUSED(ar);
}

namespace ggml::gaudi {

uint64_t gaudi_arena_touch(ggml::gaudi::gaudi_arena & ar, int fd) {
    GGML_UNUSED(ar);
    GGML_UNUSED(fd);
    return 0;
}
}  // namespace ggml::gaudi
#endif

// host-side permutation, straight from the row-contiguous ggml blocks:
//   src:   row r, block b -> { fp16 d; int8 qs[32] } at (r*nb + b)*34
//   dst_q: byte k*n + blk*256 + p  holds row blk*256 + (p>>1) + 128*(p&1)
//   dst_d: element b*n + r        holds row r's block-b scale (fp16, verbatim)
// The row interleave is the inverse of the measured `mac.i8` lane map
// (lane = 128*(p&1) + (p>>1), h4-oracle-notes §11); w_d is NOT interleaved.
// Defined in gaudi-repack.cpp (device-free, so its unit test links it
// without the whole launcher stack).

// P1a: the address a descriptor must carry. Device-buffer tensors are already
// VAs; host tensors (our host buft or, with -nkvo 1, the CPU buft that holds
// the KV cache) are pinned into the device MMU once and translated by offset.
// `tensor->data` itself must stay the host pointer. Returns 0 when a host
// tensor cannot be mapped — the caller must not launch.
static uint64_t gaudi_tensor_addr(const ggml_tensor * t, int fd) {
    const uint64_t raw = (uint64_t) t->data;
    if (t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer) || fd < 0) {
        return raw;
    }
    // The buffer is the mapping's identity and the tensor's extent is what
    // the descriptor reads: a host address that was reused by a new, larger
    // buffer must not inherit the old (shorter) mapping.
    const void * owner = t->buffer;
    if (const uint64_t va = ggml::gaudi::gaudi_host_va(t->data, (size_t) ggml_nbytes(t), owner); va != 0) {
        return va;
    }
    const void *   base = ggml_backend_buffer_get_base(t->buffer);
    const size_t   size = ggml_backend_buffer_get_size(t->buffer);
    const uint64_t va   = ggml::gaudi::gaudi_host_map(fd, base, size, owner);
    if (va == 0) {
        return 0;
    }
    return va + (raw - (uint64_t) base);
}

// The tensor's data pointer IS its buffer's device VA (under the CI stub that
// VA is a host mmap pointer, which is what makes the whole path testable).
static ggml::gaudi::gaudi_tensor_view gaudi_tensor_view(const ggml_tensor * t, int fd) {
    ggml::gaudi::gaudi_tensor_view v = {};

    v.device_addr  = gaudi_tensor_addr(t, fd);
    v.element_size = (uint32_t) ggml_type_size(t->type);
    for (int i = 0; i < GGML_MAX_DIMS && i < GAUDI_MAX_DIMS; i++) {
        v.dims[i] = (uint32_t) t->ne[i];  // ggml ne[] is already FCD-first
    }

    // Trim trailing degenerate dims: the descriptor's valid-dim mask / last_dim
    // must describe the tensor's *logical rank*, like the test core's TensorDesc2
    // and the simulator (a {K,N} weight goes out 2-D — mask 0b11). The rank is
    // the highest dim with extent > 1; dim0 always stays declared (a {1} tensor
    // is 1-D size-1, not 0-D); dims of 1 *inside* the rank are real (broadcast).
    // Card evidence (§27.1): the old "trailing == 1" walk broke at ggml's unset
    // dims[4] (0), so {K,N,1,1} went out as a 4-D descriptor (cfg 0x00030f02)
    // and GEMV computed garbage — ADD survived only because its flat view sets
    // dims[0] and zeroes the rest.
    {
        int rank = 1;
        for (int i = 1; i < GAUDI_MAX_DIMS; i++) {
            if (v.dims[i] > 1) {
                rank = i + 1;
            }
        }
        for (int i = rank; i < GAUDI_MAX_DIMS; i++) {
            v.dims[i] = 0;
        }
    }

    return v;
}

// Elementwise kernels index their operands as flat 1-D arrays: the glue's
// index space is dim0 = ceil(N/64) work items of 64 lanes, and the tensor
// descriptors the device gets must use the same flattened extent.
static ggml::gaudi::gaudi_tensor_view gaudi_tensor_view_flat(const ggml_tensor * t, int fd) {
    ggml::gaudi::gaudi_tensor_view v = gaudi_tensor_view(t, fd);
    const uint64_t                 n = (uint64_t) ggml_nelements(t);
    memset(v.dims, 0, sizeof(v.dims));
    v.dims[0] = (uint32_t) n;
    return v;
}

// A strided operand view: the tensor's own extents with its byte strides
// divided by `es`, the element size the *kernel* reads (not necessarily
// t->type's — an f32 tensor can be presented at another width). Unlike
// gaudi_tensor_view(), the dims are not rank-trimmed: every dim stays declared
// and the stride carries the padding, which is what a kernel walking a padded
// row needs (CONCAT's interleave, the delta tower's conv-state views). The
// dims-override form the GDN block needs is gdn_blk_strided().
static ggml::gaudi::gaudi_tensor_view gaudi_tensor_view_strided(const ggml_tensor * t, int fd, uint32_t es) {
    ggml::gaudi::gaudi_tensor_view v = {};
    v.device_addr                    = gaudi_tensor_addr(t, fd);
    v.element_size                   = es;
    v.dims[0]                        = (uint32_t) t->ne[0];
    for (int i = 1; i < GAUDI_MAX_DIMS; i++) {
        v.dims[i] = (i < GGML_MAX_DIMS && t->ne[i] > 1) ? (uint32_t) t->ne[i] : 0;
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        v.strides[i] = (uint32_t) (t->nb[i] / es);
    }
    // h1293: a degenerate dim0 is never stepped; pin a NON-dense one's stride
    // to 0 so the 64-lane load cannot walk nb[0] (decode's transposed qkv).
    if (t->ne[0] == 1 && t->nb[0] != es) {
        v.strides[0] = 0;
    }
    return v;
}

// h224: the three resolver hooks gaudi-launch.h declares (Section B). The
// header is ggml-header-free, so the descriptor semantics that depend on a
// ggml_tensor stay here, in exactly one place: these are thin forwarders, not
// a second implementation. The `::` qualification is load-bearing — inside
// namespace ggml::gaudi the unqualified name `gaudi_tensor_view` resolves to
// the view *struct*, which would hide the file-static factory above.
namespace ggml::gaudi {
gaudi_tensor_view gaudi_desc_view(const ggml_tensor * t, int fd) {
    return ::gaudi_tensor_view(t, fd);
}

gaudi_tensor_view gaudi_desc_view_flat(const ggml_tensor * t, int fd) {
    return ::gaudi_tensor_view_flat(t, fd);
}

uint64_t gaudi_desc_addr(const ggml_tensor * t, int fd) {
    return ::gaudi_tensor_addr(t, fd);
}
}  // namespace ggml::gaudi

// ---------------------------------------------------------------------------
// D6 — one quantize per distinct activation
//
// A decoder layer runs 7 GEMVs on 4 distinct activations: llama-graph.cpp
// builds q/k/v with build_lora_mm(layer.wq/wk/wv, cur) on one `cur`, and
// build_ffn hands gate/up the same input. Each GEMV re-quantizes the
// activation to int8 first, so a layer emits 7 quantizer launches where 4
// would do — 112 instead of 64 per token on a 16-layer model.
//
// Soundness: a ggml graph_compute evaluates every tensor node once, so inside
// one graph_compute the value of a tensor is a function of the node, not of
// its device address (the graph allocator does reuse addresses between dead
// tensors — keying on the address would alias two activations; keying on the
// tensor *object* cannot). The shipped form therefore keeps one entry and
// drops it at graph_compute entry (gaudi_quant_cache_graph_entry), keying on
// nothing else.
//
// h1359 Item 0(b): the 27B decode is 257 alternating CPU/GAUDI splits per
// token = 257 backend graph_compute calls, so the per-graph_compute reset makes
// a reader in a later split re-quantize an activation an earlier split already
// quantized (64 xp + 48 natural quantizer launches/token: Vcur after Qcur, z-0
// after node_, node_46 after node_19). With GGML_GAUDI_D6_ACROSS_SPLITS=1 the
// records (on the context's gaudi_dispatch_state, see gaudi-ops.h) persist
// across the splits of one token and freshness is per activation: the producer
// op's dispatch erases the records for its dst, a prepared-pass replay hit
// clears the whole map, and get_tensor_async (the one per-decode boundary the
// backend observes) clears the whole map. A quantizer is deterministic in the
// activation's f32 bytes, so every reuse is bit-identical.
//
// The planes ride scratch()'s low half (see quant_cache_slot's note below).
//
// D17: the cache itself lives on the owning context's gaudi_dispatch_state
// (gaudi-ops.h); nothing here is file-scope mutable state any more.
namespace {

using ggml::gaudi::quant_cache_entry;

bool quant_cache_on() {
    // default ON; "0" is the same-binary A/B (env_on would treat "0" as on).
    // h1327: a plain member read (the value is loaded once with the other
    // knobs); this sits on the per-MUL_MAT path.
    return ops_knobs::instance().d6();
}

// h31 item 0: h30's hanging form, as a probe. GGML_GAUDI_D6_SLOT=1 gives the
// cached planes their own launcher allocation (the exact code that hung under
// -nkvo 1) instead of scratch()'s low half; =2 keys that allocation by the
// exact plane size, so the hidden and ffn activation shapes get distinct
// buffers (h31: the shared 1 MiB slot aliases them and the dependency tracker
// then serializes the two shapes' quantizers against each other's GEMVs).
bool quant_cache_slot_on() {
    return ops_knobs::instance().d6_slot();
}

bool quant_cache_slot_per_shape() {
    return ops_knobs::instance().d6_slot_per_shape();
}

// h1327: once per process, not per MUL_MAT (see quant_cache_slot_on).
static bool batch_drain_on() {
    return ops_knobs::instance().batch_drain();
}

static bool dump_gemv_on() {
    return ops_knobs::instance().dump_gemv();
}

static bool dump_gemv_hex_on() {
    return ops_knobs::instance().dump_gemv_hex();
}

static bool dump_gemv_hash_on() {
    return ops_knobs::instance().dump_gemv_hash();
}

// The slot: [x_q | x_d | x_s] with 64 B aligned planes, rounded up to 1 MiB so
// a model's two activation shapes share one driver allocation instead of
// minting a 768 MiB page each (the repack arena's lesson, M3).
uint64_t quant_cache_slot(ggml::gaudi::launcher & l, size_t xq_bytes, size_t xd_bytes, bool affine) {
    const size_t   xd_off = (xq_bytes + 63) & ~(size_t) 63;
    const size_t   exact  = xd_off + xd_bytes + (affine ? xd_bytes : 0);
    const size_t   need   = (exact + 0xFFFFF) & ~(size_t) 0xFFFFF;
    // per-shape: the slot tag carries the exact size, so each shape gets its
    // own driver allocation
    const uint32_t tag    = quant_cache_slot_per_shape() ? (uint32_t) (0xD60000u + ((exact >> 6) & 0xFFFu)) : 0xD6u;
    const uint64_t slot   = l.scratch_slot(tag, need);
    if (slot == 0) {
        return 0;
    }
    return slot;
}

// h1359: store a fresh D6 record. The planes are range-snapshotted (including
// the packed blk128 plane), the activation snapshot is taken inside the cache,
// and the launcher scratch-handout generation of each plane is recorded so a
// later non-D6 scratch user cannot silently reuse a cached plane range.
void quant_cache_store(ggml::gaudi::gaudi_dispatch_state & state,
                       ggml::gaudi::launcher &               l,
                       const ggml_tensor *                   x,
                       uint32_t                              k,
                       uint32_t                              n_tok,
                       bool                                  affine,
                       uint64_t                              x_q,
                       uint64_t                              x_d,
                       uint64_t                              x_s,
                       uint64_t                              x_q_blk,
                       uint64_t                              x_dev_addr,
                       uint64_t                              x_dev_bytes) {
    const size_t        nb       = (size_t) k / 32;
    const size_t        xq_bytes = (size_t) k * n_tok;
    const size_t        xd_bytes = nb * n_tok * sizeof(float);
    const size_t        xb_bytes = nb * 1024 * n_tok;
    quant_cache_entry   fresh;
    fresh.x_q     = ggml::gaudi::quant_make_plane(x_q, xq_bytes, &l);
    fresh.x_d     = ggml::gaudi::quant_make_plane(x_d, xd_bytes, &l);
    fresh.x_s     = x_s != 0 ? ggml::gaudi::quant_make_plane(x_s, xd_bytes, &l) : ggml::gaudi::quant_plane{};
    fresh.x_q_blk = x_q_blk != 0 ? ggml::gaudi::quant_make_arena_plane(x_q_blk, xb_bytes) :
                                   ggml::gaudi::quant_plane{};
    state.quant_cache.store(x, k, n_tok, affine, fresh, x_dev_addr, x_dev_bytes,
                            ops_knobs::instance().d6_across_splits());
}

// h1421: store a fresh 16-bit cast plane in the D6 state (plane kind cast16).
void quant_cast_cache_store(ggml::gaudi::gaudi_dispatch_state & state,
                            ggml::gaudi::launcher &               l,
                            const ggml_tensor *                   x,
                            uint32_t                              k,
                            uint32_t                              n_tok,
                            uint64_t                              x16,
                            uint64_t                              x_dev_addr,
                            uint64_t                              x_dev_bytes) {
    const size_t        x16_bytes = (size_t) k * n_tok * 2u;
    quant_cache_entry   fresh;
    fresh.x16 = ggml::gaudi::quant_make_plane(x16, x16_bytes, &l);
    state.quant_cache.store(x, k, n_tok, false, fresh, x_dev_addr, x_dev_bytes,
                            ops_knobs::instance().d6_across_splits(),
                            ggml::gaudi::quant_plane_kind::cast16);
}

// The planes ride the quantizer's existing size-keyed scratch() buffer, low
// half.
//
// They must not ride the rotation (use_hi): the cache outlives the op, and the
// other half is where the next same-size quantizer writes. batch_war_ already
// orders a later same-size writer behind the GEMV reading this half in batch
// mode, and the non-batch path is synchronous.
//
// Why not a dedicated allocation (h30 measured, do not retry blind): a separate
// `scratch_slot` buffer for the planes -- 1 MiB, 64 KiB, or split per plane --
// hangs the device on a CS timeout under `-nkvo 1` (1B Q8_0 tg16 and 27B Q4_0
// both, first decode graph), while the identical code on the size-keyed
// scratch buffers runs. The extra 768 MiB allocation is the only difference.
// h31 should find out why before reintroducing one.

}  // namespace

void gaudi_quant_cache_graph_entry(ggml::gaudi::gaudi_dispatch_state & state) {
    // Knob off: the shipped per-graph reset (clear + epoch bump). Knob on:
    // keep same-epoch records across splits, prune stale epochs. fuse_seen is
    // per-graph in both modes (the h1359 early return left a stale record).
    state.quant_cache.graph_entry(ops_knobs::instance().d6_across_splits());
}

void gaudi_quant_cache_clear(ggml::gaudi::gaudi_dispatch_state & state) {
    // The buffers a record names are the launcher's / the activation plane's
    // and survive; only the host-side records are dropped. The epoch bump
    // invalidates anything already holding a snapshot.
    state.quant_cache.clear_and_bump();
}

void gaudi_quant_cache_invalidate(ggml::gaudi::gaudi_dispatch_state & state, const ggml_tensor * dst) {
    if (dst == nullptr) {
        return;
    }
    // This op wrote `dst` (its producer dispatched): erase every record based
    // on dst's root or whose activation/plane byte ranges overlap the written
    // range. Generic over every claimed op's dst, so a producer that is not a
    // GEMV (RMS_NORM, MUL, ...) is covered without a per-op list; views and
    // base tensors alias through the root/range test.
    ggml::gaudi::quant_write_event ev;
    ev.tensor = dst;
    const ggml_tensor * root = ggml::gaudi::quant_root_tensor(dst);
    ev.buffer                = root != nullptr ? root->buffer : dst->buffer;
    const uint64_t raw       = (uint64_t) (uintptr_t) dst->data;
    const size_t   nbytes    = ggml_nbytes(dst);
    if (raw != 0 && nbytes != 0) {
        ev.raw = ggml::gaudi::quant_byte_range{ raw, raw + (uint64_t) nbytes };
        const bool host_buf = ev.buffer != nullptr && ggml_backend_buffer_is_host(ev.buffer);
        if (!host_buf) {
            ev.dev = ev.raw;
        }
    }
    state.quant_cache.invalidate_write(ev);
}

// D6 invalidation hub: the device object owns one and every Gaudi context on
// the device attaches its dispatch state. Buffer vtable writes/frees fan out
// to every attached state through the state's own quant_cache lock.
namespace ggml::gaudi {
void gaudi_dispatch_hub::attach(gaudi_dispatch_state & state) {
    std::lock_guard<std::mutex> lock(mu);
    states.push_back(&state);
}

void gaudi_dispatch_hub::detach(gaudi_dispatch_state & state) {
    std::lock_guard<std::mutex> lock(mu);
    states.erase(std::remove(states.begin(), states.end(), &state), states.end());
}

void gaudi_dispatch_hub::notify_write(const quant_write_event & ev) {
    std::lock_guard<std::mutex> lock(mu);
    for (gaudi_dispatch_state * s : states) {
        if (s != nullptr) {
            s->quant_cache.invalidate_write(ev);
        }
    }
}

void gaudi_dispatch_hub::notify_clear(const struct ggml_backend_buffer * buffer, uint64_t raw_begin,
                                      uint64_t raw_end, uint64_t dev_begin, uint64_t dev_end) {
    quant_byte_range raw;
    quant_byte_range dev;
    if (raw_begin != 0 && raw_end > raw_begin) {
        raw = quant_byte_range{ raw_begin, raw_end };
    }
    if (dev_begin != 0 && dev_end > dev_begin) {
        dev = quant_byte_range{ dev_begin, dev_end };
    }
    std::lock_guard<std::mutex> lock(mu);
    for (gaudi_dispatch_state * s : states) {
        if (s != nullptr) {
            s->quant_cache.invalidate_buffer(buffer, raw, dev, /*free_epoch*/ false);
        }
    }
}

void gaudi_dispatch_hub::notify_free(const struct ggml_backend_buffer * buffer, uint64_t raw_begin,
                                     uint64_t raw_end, uint64_t dev_begin, uint64_t dev_end) {
    quant_byte_range raw;
    quant_byte_range dev;
    if (raw_begin != 0 && raw_end > raw_begin) {
        raw = quant_byte_range{ raw_begin, raw_end };
    }
    if (dev_begin != 0 && dev_end > dev_begin) {
        dev = quant_byte_range{ dev_begin, dev_end };
    }
    std::lock_guard<std::mutex> lock(mu);
    for (gaudi_dispatch_state * s : states) {
        if (s != nullptr) {
            s->quant_cache.invalidate_buffer(buffer, raw, dev, /*free_epoch*/ true);
        }
    }
}
}  // namespace ggml::gaudi

// ---------------------------------------------------------------------------
// D4 — gate and up as one GEMV launch
//
// build_ffn hands ffn_up and ffn_gate the same activation, in that order
// (llama-graph.cpp: build_lora_mm(up, cur), then build_lora_mm(gate, cur)), so
// after D6 they already share one quantize — but they are still two launches
// on the same work-item axis: two descriptor builds, two cross-queue fan-outs
// and two dependency edges per layer. One launch over 2 * nrb work items
// (index-space dim0: [0, nrb) is up, [nrb, 2*nrb) is gate) removes one of
// each. The kernel is kernels/gemv_q8_0_lanes_gu_gaudi2.c, its own ELF.
//
// The pairing defers exactly one dispatch: the up GEMV is held, and the very
// next node either fuses (it is the gate) or flushes the held launch first, so
// no op can consume the up output in between. gaudi_d4_flush() covers the
// graph boundary; the graph never ends with a held op.
//
// Opt-in (GGML_GAUDI_D4=1) until it is measured: the mock launcher has no CPU
// implementation for the fused kernel, so the stub's text reference must not
// take this path.
namespace {

struct d4_pending {
    bool                           armed = false;
    int                            half  = 0;   // 1 = up, 2 = gate
    ggml::gaudi::gaudi_launch_desc d     = {};  // the held projection launch
    const ggml_tensor *            x     = nullptr;
    const ggml_tensor *            w     = nullptr;
    const ggml_tensor *            dst   = nullptr;  // the held output (h33 dump oracle)
    uint32_t                       n = 0, k = 0, n_tok = 0;
};

d4_pending d4_state;

// ---------------------------------------------------------------------------
// h481 — the bias epilogue (MUL_MAT -> ADD as one launch)
//
// The h435 tg16 census found 48 delta-tower splits that are exactly
// `MUL_MAT(m=48, k=5120) -> ADD(48x1x1)`: alpha = W.x, then alpha + ssm_dt.bias.
// The ADD is a bias epilogue, so a GEMV body reads the bias after the block
// loop and writes the ADD's destination; one launch and one enqueue replace
// two. The hold rule is D4's: the GEMV launch is held for exactly one node and
// the dispatch entry releases it unless the next node is the paired ADD
// (`bias_pairs`). The pairing shape is the census's (m=48, k=5120, one
// column), so the logits GEMV -- the only MUL_MAT that can end a llama.cpp
// graph -- is never held.
//
// OPT-IN: GGML_GAUDI_GEMV_BIAS, default OFF. An empty/unset value keeps the
// shipped two-launch chain; env_on reads "0" as ON, so the off arm is the
// EMPTY value. Pre-registered price (h481, for the later card lane): 48 ADD
// launches and their enqueues removed = 0.8-1.1 ms/token, 0.7-1.0 % of the
// 112.23 ms 27B decode.
struct bias_pending {
    // h971: the chain is GEMV -> ADD(bias) -> SOFTPLUS -> MUL(scale). `stage`
    // names how far the hold has advanced: `gemv` is the shipped h933 hold,
    // `add` waits for the softplus, `sp` waits for the scale. Every stage has a
    // replay in bias_flush(), so a pattern break costs a launch, never output.
    enum stage_t { none = 0, gemv, add, sp };

    stage_t                        stage   = none;
    ggml::gaudi::gaudi_launch_desc d       = {};       // the held GEMV launch
    const ggml_tensor *            dst     = nullptr;  // its output (the ADD's src0)
    const ggml_tensor *            add_dst = nullptr;  // the ADD's output
    const ggml_tensor *            sp_dst  = nullptr;  // the SOFTPLUS' output
    uint32_t                       n = 0, k = 0;
    // h1005: the held GEMV read the blk128 plane (a residual-family pair), so
    // the fused launch must take the blk128bias body and NOT the natural-plane
    // h481 body. The softplus x scale chain (h971) is natural-plane only, so a
    // blk128 hold never advances past the ADD stage (see bias_pairs' caller).
    bool                           blk128 = false;
};

bias_pending bias_state;

// h1005: the fused kernel name for whatever plane the held GEMV used.
// h1239: on the blk128 plane the reader-only body is the shipped fused
// residual body (bitwise the old per-block x_d scalar load, card-proven
// model-free). h1253: the old fused body (ggml_gemv_q4_0_blk128bias) was
// RETIRED with the plain/rot bodies; GGML_GAUDI_Q4_XD_IN_PLANE_BIAS now
// REFUSES every non-empty value (D3) and the reader-only body is unconditional.
// The selection is tied to bias_state.blk128, which is set only for the
// residual family hold (n == 5120 && k in {6144, 17408} && n_tok == 1 -- see
// blk128_bias_shape), so no n_tok != 1 launch ever reaches the xr name; the
// natural-plane h481 shape keeps gemv_q4_0_bias. Both fused-launch sites
// (bias_flush and the ADD dispatch) go through this one function.
// decode-optimization-phase4 item A: the 256-row unrolled (c0x2) form of the
// fused blk128 residual body. The 27B ffn_out launch (n == 5120, k == 17408)
// takes it by default (GGML_GAUDI_GEMV_FFN_OUT_R256; exactly "0" opts out);
// the k == 6144 out-projection launches (linear_attn_out, attn_output; n ==
// 5120) take it only by opt-in (GGML_GAUDI_GEMV_K6144_R256, default OFF).
// Both knobs are read once in ops_knobs. Only n_tok == 1 fused blk128
// residual launches reach here: bias_state.blk128 is set only from the
// n_tok == 1 blk128 hold, and the shape test narrows it to those two k. Its
// index space is N/256 = 2 x the shipped 512-row item count. The held
// descriptor keeps its shipped name and item count so the non-paired replay
// (bias_flush stage gemv) is byte-identical to the shipped path.
bool bias_fused_r256() {
    if (!bias_state.blk128 || bias_state.n != 5120) {
        return false;
    }
    if (bias_state.k == 17408) {
        return ops_knobs::instance().gemv_ffn_out_r256();
    }
    if (bias_state.k == 6144) {
        return ops_knobs::instance().gemv_k6144_r256();
    }
    return false;
}

const char * bias_fused_kernel() {
    if (!bias_state.blk128) {
        return "ggml_gemv_q4_0_bias";
    }
    if (bias_fused_r256()) {
        return "ggml_gemv_q4_0_blk128bias_xr_r256_c0x2";
    }
    return "ggml_gemv_q4_0_blk128bias_xr";
}

// h1353: one self-contained trace line per q4 GEMV launch (GGML_GAUDI_Q8_TRACE),
// so a census can count launches per (kernel, k, n, items) from a log alone --
// including the launches a hold releases one dispatch later, whose dispatch
// line and launch line are not adjacent.
void trace_q4_launch(const char * kernel, uint32_t k, uint32_t n, uint32_t n_tok, uint32_t items) {
    if (ops_knobs::instance().q8_trace()) {
        fprintf(stderr, "ggml-gaudi: q4 trace: LAUNCH kernel %s k %u n %u n_tok %u items %u\n", kernel, k, n, n_tok,
                items);
    }
}

bool bias_armed() {
    return bias_state.stage != bias_pending::none;
}

// h1216: SHIPPED DEFAULT ON. The softplus x scale epilogue is the exact log1p
// body ggml_gemv_q4_0_bias_splp (h992/h1210: exact to <=1e-6 on the anchor
// rung, spill-free 29 VR / 0) fused into the delta-net gate GEMV. Measured on
// the 27B -nkvo decode at 21fab865e4 (h1216): the 64-token greedy text is
// bit-identical to the shipped chain (clean sha c10a6377b6b9698e both arms, the
// [gaudi-pass-cache] lines stripped) and the run issues 6048 fewer device ops /
// 3264 fewer graphs (ON 91844 vs OFF 97892 over 64 decode tokens) -- the h971
// "48 SOFTPLUS islands + 48 MUL launches per token" mechanism -- at generation
// 14.6 vs 14.2 t/s. The A/B ran same-binary; this only flips the default. The
// OFF arm remains the literal "0" (the gemv_bias_on convention); unset, empty
// and every other value keep it ON. h971's old +2.4 % was on the inexact
// gemv_q4_0_bias_sp body, retired by h981; the default name is the exact body.
bool gemv_sp_on() {
    return ops_knobs::instance().gemv_sp();
}

bool gemv_bias_on() {
    // read once: this sits on every quantized GEMV dispatch.
    //
    // h933: SHIPPED DEFAULT-ON. The pair is now found (the ADD's src0 is a
    // reshape of the held GEMV's dst, not the dst pointer) and the graph-end
    // backstop stops a hold crossing a segment, so the measured price is
    // +1.87 % on the 27B (ops 198,789 -> 192,597 = -48/token, holds refused
    // 6,192 -> 0, the fused body bitwise-exact on K=5120/N=48, battery
    // 1057/1057, h933 at c6dbbd735).
    //
    // The off arm is the literal "0" -- NOT env_on, whose "0" means ON. This
    // is the L8 (GGML_GAUDI_RMS_NORM_SCALE) convention: there, absent, empty and
    // "0" are the three off arms; here the default is on, so the only disable is
    // the literal "0". Every other value (absent, empty, any non-zero string)
    // keeps the shipped behaviour, so an A/B must set "0" to get the old path.
    return ops_knobs::instance().gemv_bias();
}

// h1005: the residual-ADD fusion onto the shipped blk128 decode plane.
// SHIPPED DEFAULT ON since h1005 (measured +3.62 % tg128, 27B -nkvo 1,
// 143c93b41 -> this commit; texts bit-identical and the census falls by
// 127.3 ops/token). Opt OUT with a literal "0" (the GEMV_SP convention) --
// empty and unset are both ON. When on, the residual family (n == 5120 with
// k in {6144, 17408}; h923: 64 attn + 64 ffn ADDs/token, all src0 = GEMV)
// arms the bias hold with the blk128bias body instead of being excluded by
// gemv_bias_shape's n == 48 / k == 5120 shape, and q4_blk128 stays true for
// those shapes so the +8.41 % plane is preserved.
bool gemv_bias_blk128_on() {
    return ops_knobs::instance().gemv_bias_blk128();
}

// h1250: the WIDENED fused-residual gate. The h1250 ship flip made the DEFAULT
// wide: unset/empty (compose forwards empty) and the literal "all" lift the
// 27B's shape allow-list to every Q4_0 model's residual pairs at n >= 512 (the
// 1B's 15 attn_out 2048x2048 -- the 16th is a GET_ROWS break -- + 16 ffn_out
// 2048x8192). The fused body is generic over (n, k) -- 512-row items, the block
// loop over k/32 -- so only the allow-list blocked those pairs; the hold/flush
// state machine replays the plain single launch on a pattern break. The old
// 27B-only list stays reachable as the control via the literal "1"; "0" is still
// gemv_bias_blk128_on()'s off arm. A/B at fd17540b94: 1B +4.23 / +4.41 % tg64,
// 27B 17.67 (+0.23 %), text identical, battery 1237/1237.
bool gemv_bias_blk128_all() {
    return ops_knobs::instance().gemv_bias_blk128_all();
}

// h1234: the x_d-in-plane decode body. DEFAULT ON (flipped after the gate:
// card, clean build of 102644a76b -- 27B tg64 14.79 -> 16.36 / 16.30 reversed
// = +10.62 / +10.21 %, pp512 neutral, greedy text identical, full battery
// 1237/1237 on both arms). The state is TWO-STATE since h1253 (xp | xr):
// unset/empty and any value but the literal "xr" select the xp pair (compose
// forwards unset as EMPTY). When xp, the decode blk128 GEMV (n_tok == 1 only --
// q4_blk128 is set only there) launches ggml_gemv_q4_0_blk128shuf_xp and its
// producer launches ggml_quantize_q8_1_pack_xp, whose plane carries the block
// scale in the dead bytes. Every n_tok > 1 / prefill launch never reaches
// either name: the producer is inside `quant_pack = q4_blk128 && ...` and
// q4_blk128 comes from q4_blk128_selected(), whose first term is n_tok == 1.
// h1237 item 4: the literal "xr" selects the reader-only body
// ggml_gemv_q4_0_blk128shuf_xr (the shipped body with the per-block x_d scalar
// load replaced by one 64-lane x_d tensor read per 64 blocks; card-proven
// bit-exact and equal-priced, h1237 s4/s5) with the SHIPPED producer
// ggml_quantize_q8_1_pack (the plain x_d + plain plane). h1253 REMOVED the
// former third state, the literal "0" (the plain ggml_gemv_q4_0_blk128shuf
// body and the GGML_GAUDI_Q4_ROT rotated-load body): "0" now REFUSES loudly
// at the first decode dispatch (D3) instead of silently defaulting.
// The env is read once (in the knob table) and the state is logged once per
// process, there.

q4_xd_in_plane_t q4_xd_in_plane_state() {
    return ops_knobs::instance().q4_xd_in_plane();
}

// h1237: the reader-only state (the literal "xr")
bool q4_xd_in_plane_reader_only() {
    return q4_xd_in_plane_state() == q4_xd_in_plane_t::xr;
}

// h1253/D3: the plain, rot and old-fused bodies were REMOVED. A script that
// still sets one of the three control knobs must not silently compare the
// default with itself: log ONE ERROR naming the removal rev and exit non-zero
// at the first decode dispatch. Empty/unset is compose's "unset".
void q4_removed_knob_refuse() {
    const ops_knobs & k = ops_knobs::instance();
    if (!k.q4_removed()) {
        return;
    }
    const char * xd  = k.q4_xd();
    const char * bi  = k.q4_xd_bias();
    const char * rot = k.q4_rot();
    GGML_LOG_ERROR(
        "ggml-gaudi: a REMOVED Q4 blk128 control knob is set (h1253: the plain "
        "gemv_q4_0_blk128shuf, the rot _blk128shuf_rot and the old fused "
        "gemv_q4_0_blk128bias bodies were retired): GGML_GAUDI_Q4_XD_IN_PLANE=%s, "
        "GGML_GAUDI_Q4_XD_IN_PLANE_BIAS=%s, GGML_GAUDI_Q4_ROT=%s -- A/B it across two "
        "builds instead; exiting\n",
        xd == nullptr ? "(unset)" :
        xd[0] == '\0' ? "(empty)" :
                        xd,
        bi == nullptr ? "(unset)" :
        bi[0] == '\0' ? "(empty)" :
                        bi,
        rot == nullptr ? "(unset)" :
        rot[0] == '\0' ? "(empty)" :
                         rot);
    std::fflush(stderr);
    std::exit(EXIT_FAILURE);
}

// h1238: a GEMV-only decode fan-out hint. The blanket
// GGML_GAUDI_DECODE_PARTS=24 is a 2 % LOSS on the 27B because it widens every
// decode kernel (+5,481 chunks/step). Widening ONLY the Q4_0 blk128 decode
// GEMV wins per launch (h1235/h1238: gate/up 12x3 86.0 -> 17x2 74.1 us). On
// the token h1238 read it NEUTRAL (24: -0.67 / +1.43 %, 18: +0.28 / -0.03 %,
// 27B tg64, reversed A/Bs), because every CB in a pass is a counted chunk and
// an added partition brings its wait/publish CBs too; with the prepared pass a
// hit builds nothing and h1288 read -0.883 ms/token (one arm, pass cache on).
// h1303: 24 is the DEFAULT. Unset or empty means 24; an explicit 0 restores
// the per-graph policy; any other value is used as given. Read once (magic
// static), logged once at first use. Applied only on the q4_blk128 descriptor
// (n_tok == 1); the launcher's S13 min-items rule exempts ggml_gemv, so the
// hint survives to the chunk plan. The q6_K LM head never takes this hint.
// Gate (h1300, kept by the user 2026-12-06): 27B tg64 +1.62 % (95 % CI -0.53/+3.77 %, four processes per arm), 1B tg64 -1.37 %: the interval spans zero; the user kept 24 anyway.
// h1323 census, per 27B decode token, gemv_q4_0_blk128shuf_xp: 17 parts (x128), 20 (x48), 24 (x16), 12 (x48), 2 (x32), 10 (x1): the item cap, not the hint, decides for most ops.
uint32_t q4_decode_parts_hint() {
    // the value and its one-time INFO line are in the knob table
    return ops_knobs::instance().q4_decode_parts();
}

// h1304 Part C: the optional Q6_K decode fan-out hint. Unset (or exactly 0)
// keeps the launcher's per-graph policy -- the Q6 LM head has never taken a
// hint, so an unset knob must change nothing. Any other value is used as
// given and applied only where q6k && n_tok == 1 (the head's one launch per
// token, 970 items). Read once in the knob table, logged once at first use.
uint32_t q6_decode_parts_hint() {
    // the value and its one-time INFO line are in the knob table
    return ops_knobs::instance().q6_decode_parts();
}

//
// llama.cpp builds `alpha = reshape(MUL_MAT(ssm_alpha, x), 48, 1, 1)` and then
// `ADD(alpha, ssm_dt.bias)`, so the ADD's src0 is a RESHAPE of the held GEMV's
// dst -- a distinct ggml_tensor whose view_src chain roots at the dst and whose
// data pointer aliases it. Plain pointer equality on the dst therefore never
// matched (h912 fused 0 of 48). Accept the view only when it is provably the
// held output's bytes in the held order: the view chain roots at the held dst,
// the data pointer is identical (offset 0), the tensor is contiguous, it holds
// exactly the held output's elements, and it is 1-D of the held width. Anything
// else falls back to the shipped two-launch chain (bias_flush).
bool bias_src0_is_held(const ggml_tensor * a) {
    if (a == nullptr) {
        return false;
    }
    if (a == bias_state.dst) {
        return true;
    }
    const ggml_tensor * root = a;
    while (root->view_src != nullptr) {
        root = root->view_src;
    }
    return root == bias_state.dst && a->data == bias_state.dst->data && ggml_is_contiguous(a) &&
           ggml_nelements(a) == ggml_nelements(bias_state.dst) && (uint32_t) a->ne[0] == bias_state.n &&
           a->ne[1] == 1 && a->ne[2] == 1 && a->ne[3] == 1;
}

// is `dst` the ADD that consumes the held GEMV's output (or a 1-D view of it) as
// its first operand, with a contiguous f32 1-D bias of the held shape as the
// second? The output must hold exactly the held width, so the fused epilogue's
// n-element store is the whole destination.
bool bias_pairs(const ggml_tensor * dst) {
    if (bias_state.stage != bias_pending::gemv || dst->op != GGML_OP_ADD || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    return bias_src0_is_held(a) && b != nullptr && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) &&
           (uint32_t) b->ne[0] == bias_state.n && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
           ggml_nelements(dst) == bias_state.n;
}

// h1353: the pairing test as a pure function of (the held GEMV's output, its
// width, the candidate ADD), mirroring bias_src0_is_held + bias_pairs. The
// fused quantizer + GEMV route asks it about the NEXT node before it takes a
// launch; bias_pairs stays the stateful test the hold itself runs, so the
// shipped path is untouched.
bool bias_pair_shape(const ggml_tensor * held, uint32_t held_n, const ggml_tensor * add) {
    if (held == nullptr || add == nullptr || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    if (a == nullptr || b == nullptr) {
        return false;
    }
    bool a_is_held = a == held;
    if (!a_is_held) {
        const ggml_tensor * root = a;
        while (root->view_src != nullptr) {
            root = root->view_src;
        }
        a_is_held = root == held && a->data == held->data && ggml_is_contiguous(a) &&
                    ggml_nelements(a) == ggml_nelements(held) && (uint32_t) a->ne[0] == held_n && a->ne[1] == 1;
    }
    return a_is_held && b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && (uint32_t) b->ne[0] == held_n &&
           b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 && ggml_nelements(add) == held_n;
}

// release whatever the hold owns, in chain order (the one-node rule, and the
// fallback whenever the pairing is not exact). Stage `gemv` is the shipped
// single launch; `add` substitutes the h933 bias body for the GEMV+ADD;
// `sp` adds the ordinary unary launch after it.
bool bias_flush(ggml::gaudi::launcher & l) {
    const bias_pending::stage_t stage = bias_state.stage;
    if (stage == bias_pending::none) {
        return true;
    }
    bias_state.stage = bias_pending::none;
    if (stage == bias_pending::gemv) {
        trace_q4_launch(bias_state.d.kernel_name, bias_state.k, bias_state.n, 1, bias_state.d.index_space[0]);
        return l.launch(bias_state.d) == 0;
    }
    {
        ggml::gaudi::gaudi_launch_desc f = bias_state.d;
        f.kernel_name                    = bias_fused_kernel();  // h1005: natural h481 or blk128bias
        if (bias_fused_r256()) {
            f.index_space[0] *= 2;  // phase4 item A: 256-row items, N/256
        }
        f.tensors[4]                     = gaudi_tensor_view(bias_state.add_dst->src[1], l.device_fd());
        f.tensors[5]                     = gaudi_tensor_view(bias_state.add_dst, l.device_fd());
        f.n_inputs                       = 5;
        f.n_outputs                      = 1;
        trace_q4_launch(f.kernel_name, bias_state.k, bias_state.n, 1, f.index_space[0]);
        if (l.launch(f) != 0) {
            return false;
        }
    }
    if (stage == bias_pending::sp) {
        const uint64_t n  = (uint64_t) ggml_nelements(bias_state.sp_dst);
        const auto     d2 = ggml::gaudi::gaudi_build(l, "ggml_unary_softplus", { (uint32_t) ((n + 63) / 64) },
                                                     ggml::gaudi::in(ggml::gaudi::flat(bias_state.add_dst)),
                                                     ggml::gaudi::out(ggml::gaudi::flat(bias_state.sp_dst)));
        if (l.launch(d2) != 0) {
            return false;
        }
    }
    return true;
}

// h971: is `dst` the SOFTPLUS that consumes the held ADD's output?
bool bias_sp_pairs(const ggml_tensor * dst) {
    if (bias_state.stage != bias_pending::add || dst->op != GGML_OP_UNARY || dst->type != GGML_TYPE_F32 ||
        ggml_get_unary_op(dst) != GGML_UNARY_OP_SOFTPLUS) {
        return false;
    }
    const ggml_tensor * a = dst->src[0];
    if (a == nullptr || bias_state.add_dst == nullptr) {
        return false;
    }
    if (a != bias_state.add_dst && !(a->data == bias_state.add_dst->data && ggml_is_contiguous(a) &&
                                     ggml_nelements(a) == ggml_nelements(bias_state.add_dst))) {
        return false;
    }
    return ggml_nelements(dst) == bias_state.n;
}

// h971: is `dst` the MUL(sp, scale) that closes the chain? Its destination is
// the fused body's real output; the ADD's and the softplus' are never written
// (llama.cpp's delta-net gate has exactly one consumer each).
bool bias_mul_pairs(const ggml_tensor * dst) {
    if (bias_state.stage != bias_pending::sp || dst->op != GGML_OP_MUL || dst->type != GGML_TYPE_F32 ||
        bias_state.sp_dst == nullptr) {
        return false;
    }
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    if (a == nullptr || b == nullptr || a->data != bias_state.sp_dst->data || !ggml_is_contiguous(a) ||
        ggml_nelements(a) != ggml_nelements(bias_state.sp_dst)) {
        return false;
    }
    return b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && (uint32_t) b->ne[0] == bias_state.n && b->ne[1] == 1 &&
           b->ne[2] == 1 && b->ne[3] == 1 && ggml_nelements(dst) == bias_state.n;
}

// ---------------------------------------------------------------------------
// h981 — argmax-flip instrumentation (card-free edit; the default path is
// byte-identical). Everything here is inert unless GGML_GAUDI_CHAIN_DUMP is
// non-empty, and the empty/unset value returns before touching the launcher.
//
//   GGML_GAUDI_CHAIN_DUMP=1
//       d2h the 48 f32 words of every delta-gate MUL and print one line:
//         CHAIN <ordinal> <name> <48 hex words>
//       The shipped arm writes that dst from the generic MUL launch; the fused
//       arm (GGML_GAUDI_GEMV_SP) writes it from ggml_gemv_q4_0_bias_sp. Both
//       arms dump the SAME graph node, so the two runs pair line for line.
//
//   GGML_GAUDI_GEMV_BIAS_PERTURB=<layer>:<elem>:<ulps>
//       chaos control: bump one bias element by <ulps> raw f32 ulps before the
//       fused submit and restore it after the dump's d2h has forced completion.
//       Acts ONLY when the chain dump is on, only on the bias_sp path, and (for
//       layer >= 0) only on the bias whose name carries "blk.<layer>.".
// ---------------------------------------------------------------------------

bool chain_dump_on() {
    // plain non-empty check (the GGML_GAUDI_Q8_TRACE convention): a dump hook
    // is on iff the variable carries any text, so "0" is ON here.
    return ops_knobs::instance().chain_dump();
}

// The delta-gate MUL, y = softplus(alpha + bias) * scale at the model's own
// width. Read from the graph node only (never from the hold state), so the
// fused and the generic launch paths recognise the same node.
bool chain_gate_mul(const ggml_tensor * dst) {
    if (dst == nullptr || dst->op != GGML_OP_MUL || dst->type != GGML_TYPE_F32 || ggml_nelements(dst) != 48) {
        return false;
    }
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];
    if (a == nullptr || b == nullptr || a->op != GGML_OP_UNARY || ggml_get_unary_op(a) != GGML_UNARY_OP_SOFTPLUS ||
        ggml_nelements(a) != 48) {
        return false;
    }
    return b->type == GGML_TYPE_F32 && ggml_is_contiguous(b) && b->ne[0] == 48 && b->ne[1] == 1 && b->ne[2] == 1 &&
           b->ne[3] == 1;
}

// d2h the 48 words and print them. Reuses the GGML_GAUDI_DUMP_GEMV helpers
// verbatim: synchronize() the pass, then ggml_backend_tensor_get(). The static
// ordinal advances once per dumped gate MUL; both arms visit the same nodes in
// the same graph order, so ordinal N is the same node in both runs.
void chain_dump_48(ggml::gaudi::launcher & l, const ggml_tensor * dst) {
    if (!chain_dump_on() || !chain_gate_mul(dst)) {
        return;
    }
    static uint64_t ordinal = 0;  // single-threaded dispatch; no atomic needed
    const uint64_t  ord     = ordinal++;

    float words[48];
    l.synchronize();
    ggml_backend_tensor_get(dst, words, 0, sizeof(words));

    char   hex[48 * 9];
    char * p = hex;
    for (int i = 0; i < 48; i++) {
        uint32_t bits;
        memcpy(&bits, &words[i], sizeof(bits));
        p += snprintf(p, 9, "%08x", bits);
        if (i != 47) {
            *p++ = ' ';
        }
    }
    *p = '\0';
    fprintf(stderr, "CHAIN %llu %s %s\n", (unsigned long long) ord, dst->name, hex);
}

// ITEM 1 state: what bias_perturb_begin changed, so bias_perturb_end can undo it.
struct bias_perturb {
    ggml_tensor * t      = nullptr;
    uint32_t      elem   = 0;
    uint32_t      orig   = 0;  // the original f32 as raw bits
    bool          active = false;
};

bias_perturb bias_perturb_begin(const ggml_tensor * dst, const ggml_tensor * t) {
    bias_perturb p;
    if (!chain_dump_on() || !chain_gate_mul(dst) || t == nullptr || t->type != GGML_TYPE_F32) {
        return p;  // never runs without the chain dump (the enforced coupling)
    }
    const char * v = ops_knobs::instance().gemv_bias_perturb();
    if (v == nullptr || v[0] == '\0') {
        return p;
    }
    long layer = -1, elem = -1, ulps = 0;
    if (sscanf(v, "%ld:%ld:%ld", &layer, &elem, &ulps) != 3) {
        return p;
    }
    if (layer >= 0) {
        char tag[32];
        snprintf(tag, sizeof(tag), "blk.%ld.", layer);
        if (strstr(t->name, tag) == nullptr) {
            return p;  // a different layer's bias
        }
    }
    if (elem < 0 || elem >= ggml_nelements(t)) {
        return p;
    }

    float f = 0.0f;
    ggml_backend_tensor_get(t, &f, (size_t) elem * sizeof(float), sizeof(float));
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));

    p.t      = const_cast<ggml_tensor *>(t);
    p.elem   = (uint32_t) elem;
    p.orig   = bits;
    p.active = true;

    // one ulp == one integer step of the f32 bit pattern (magnitude-monotone
    // for the sign-magnitude neighbourhood of a normal value).
    bits = (uint32_t) ((int64_t) bits + ulps);
    float nf;
    memcpy(&nf, &bits, sizeof(nf));
    ggml_backend_tensor_set(p.t, &nf, (size_t) elem * sizeof(float), sizeof(float));
    fprintf(stderr, "PERTURB %s elem %ld %+ld ulp (0x%08x -> 0x%08x)\n", t->name, elem, ulps, p.orig, bits);
    return p;
}

void bias_perturb_end(ggml::gaudi::launcher & l, const bias_perturb & p) {
    if (!p.active) {
        return;
    }
    // The fused launch must have read the perturbed word before we put the
    // original back; the dump already synchronised, this is the backstop.
    l.synchronize();
    float f;
    memcpy(&f, &p.orig, sizeof(f));
    ggml_backend_tensor_set(p.t, &f, (size_t) p.elem * sizeof(float), sizeof(float));
}

// ---------------------------------------------------------------------------
// L8 (h889) — rms_norm × weight mul as one kernel
//
// llama.cpp's build_norm emits `ggml_mul(ggml_rms_norm(x, eps), w)`, so 201 of
// the 289 rms_norm dispatches per 27B token are immediately followed by the
// rank-1 broadcast MUL. The fused body
// (kernels/rms_norm_scale_f32_gaudi2.c) IS the shipped rms_norm body plus one
// per-channel load and multiply in the epilogue, and produces the MUL's bytes
// for the same f32 roundings (see the exactness note at the kernel).
//
// One-node hold (the D4/bias rule): a qualifying RMS_NORM is held, and the very
// next dispatch either fuses (it is the matching rank-1 MUL) or releases the
// held plain norm launch first. A norm that ends its graph is released by the
// graph-end backstop (gaudi_gdn_block_flush, the only graph-end-only hook
// ggml-gaudi.cpp calls -- this lane may not edit that file).
//
// OPT-IN: GGML_GAUDI_RMS_NORM_SCALE, default OFF. The spec's off arms are
// absent, empty, and the literal "0" (unlike env_on, "0" here is OFF).
// real_device() is required: the mock/stub has no CPU implementation for the
// fused kernel, so the CPU text reference keeps the two-launch chain.
struct rms_scale_pending {
    bool                           armed  = false;
    ggml::gaudi::gaudi_launch_desc d      = {};       // the held plain rms_norm launch
    const ggml_tensor *            x      = nullptr;  // the norm's input
    const ggml_tensor *            dst    = nullptr;  // the norm's output (the MUL's src0)
    uint64_t                       eps_va = 0;
    uint32_t                       k = 0, rows = 0;
    // h1312 Round 2: the norm's token count, captured at the RMS_NORM dispatch
    // (the fused body is built at the MUL/SCALE node) so the fold stays
    // decode-only for a head-wise {S,H,T} norm too.
    uint32_t                       n_tok = 0;
};

rms_scale_pending rms_scale_state;

bool rms_norm_scale_on() {
    // read once: this sits on every RMS_NORM dispatch.
    //
    // h892: DEFAULT ON, in quant_cache_on()'s form -- absent, empty or any value
    // other than the literal "0" is on, and "0" is the same-binary A/B. compose
    // forwards an unset knob as an EMPTY string, so the old env_on shape would
    // have made the shipped default OFF.
    //
    // The flip is gated on h890's rung, not on construction: test-gaudi-exact-device
    // records the two-launch chain and verifies the fused path, and reads n_diff 0
    // of 40,960 with the chunk census (2 op chunks -> 1) proving the fusion ran.
    return ops_knobs::instance().rms_norm_scale();
}

// h1201/h1203: the scalar l2-norm SCALE fold (DEFAULT ON). "0" is the
// same-binary OFF A/B arm; unset, empty and anything-but-"0" are ON. Read once:
// it sits on every dispatch while a norm is held. The fold also needs
// rms_norm_scale_on() (the hold that arms it, default ON); with that knob off
// the fold never fires.
bool rms_norm_scale_s_on() {
    return ops_knobs::instance().rms_norm_scale_s();
}

// Is `dst` the consumer of the held norm's output that the L8 fused body can
// write instead of a two-launch chain? Two forms:
//   * GGML_OP_MUL  — a static contiguous f32 {K} weight broadcast over rows
//     (the model-norm weight; h889).
//   * GGML_OP_SCALE — a scalar `ggml_scale` (the GDN l2-norm ×1/sqrt(n); h1201).
//     The fused body reads a {K} weight, so a {K} all-equal-s constant makes its
//     epilogue `y * s` — bitwise the `ggml_scale` multiply. Only under the fold
//     knob, so the OFF arm never folds a SCALE claimed by another route.
// The dispatch entry releases the held norm unless this is true; the MUL / SCALE
// arm then fuses.
bool rms_scale_pairs(const ggml_tensor * dst) {
    if (!rms_scale_state.armed || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // h1201: scale(norm(x), s). The SCALE has no rank-1 weight; the fold hands
    // the body an all-equal-s constant. Guard: fold knob on, the same norm
    // output, no bias (ggml_scale_bias has an add the body cannot reproduce),
    // contiguous in/out (the contiguous one-axis body), and the shape preserved.
    if (dst->op == GGML_OP_SCALE) {
        if (!rms_norm_scale_s_on()) {
            return false;
        }
        const ggml_tensor * a = dst->src[0];
        if (a != rms_scale_state.dst || !ggml_is_contiguous(a) || !ggml_is_contiguous(dst)) {
            return false;
        }
        float bias = 0.0f;
        memcpy(&bias, dst->op_params + 1, sizeof(bias));  // op_params is int32[]: index, not bytes
        if (bias != 0.0f) {
            return false;
        }
        return dst->ne[0] == a->ne[0] && dst->ne[1] == a->ne[1] && dst->ne[2] == a->ne[2] && dst->ne[3] == a->ne[3];
    }
    if (dst->op != GGML_OP_MUL) {
        return false;
    }
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    if (a != rms_scale_state.dst || w == nullptr || w->type != GGML_TYPE_F32) {
        return false;
    }
    // rank-1 {K} weight, contiguous (the fused body reads one row of it)
    if (!ggml_is_contiguous(w) || (uint32_t) w->ne[0] != rms_scale_state.k || w->ne[1] != 1 || w->ne[2] != 1 ||
        w->ne[3] != 1) {
        return false;
    }
    // the MUL output is the norm output's shape (the broadcast form)
    return dst->ne[0] == rms_scale_state.dst->ne[0] && dst->ne[1] == rms_scale_state.dst->ne[1] &&
           dst->ne[2] == rms_scale_state.dst->ne[2] && dst->ne[3] == rms_scale_state.dst->ne[3];
}

// release the held plain norm launch (the one-node fallback)
bool gaudi_rms_scale_flush(ggml::gaudi::launcher & l) {
    if (!rms_scale_state.armed) {
        return true;
    }
    rms_scale_state.armed = false;
    return l.launch(rms_scale_state.d) == 0;
}

bool d4_on() {
    // read once: this runs for every quantized GEMV dispatch, and a per-dispatch
    // getenv measured ~1 % on prefill (3584 dispatches per pp32 iteration).
    // Shipped ON (h31: 1B Q8_0 tg16 86.8 -> 89.1, prefill +0.5 %, bit-exact);
    // "0" is the same-binary A/B.
    return ops_knobs::instance().d4();
}

// h33: the Q4_0 half of D4 (the 27B's ffn gate+up pair). Same pairing, same
// hold, kernel gemv_q4_0_lanes_gu (the K26 zero-point body).
//
// **DEFAULT OFF since h1088 (2026-11-29). GGML_GAUDI_D4_Q4=1 opts in; unset,
// empty and "0" are all OFF** (the convention CHANGED: an empty value used to
// mean ON -- any old A/B that set `GGML_GAUDI_D4_Q4=` now needs `=1`).
//
// Why: the pair's worth inverted when blk128 became the default decode body
// (h307). The fused kernel is stuck on the NATURAL plane and its body is
// 96 cw/8192 weights with 32 scalar `ld_g` + int5 addressing per 32-k block;
// the unfused halves each get the 51-cw blk128 body and the launcher already
// keeps ~2 launches in flight, so the two streams overlap. h1088 measured, one
// container, same binary, A/A/B/B on rev 2a7e4aa23:
//
//   27B tg64   12.82 / 12.80  ->  13.52 / 13.51 t/s   (+5.48 %; A/A 0.16 %)
//   1B  tg16  112.16          -> 117.23 t/s           (+4.52 %)
//   27B pp32   68.68          ->  68.39              (-0.42 %, inside noise)
//   1B  pp32  917.65          -> 919.33              (inside noise)
//   27B greedy 64 tokens: byte-identical text (sha 5329eb62...), battery
//   1057/1057, 2/2 backends.
//
// The old (h39) evidence is superseded, not contradicted: h39 measured on a
// tree where the unfused halves had no blk128 plane, and it read +2.5 % pp32 /
// +1.2 % tg16. The cost of the flip is memory: with the Q4 pair off the
// `q4_blk128_eligible` D4-half guard falls away, so the two ffn planes are
// built -- +100.2 MB per layer-pair, ~+6.4 GB on the 27B (on top of the
// +13.9 GB accepted at h275), ~+1.2 s of host repack at model load, 0 device
// launches.
//
// Exactness is by construction: the Q4 pair's own reference IS the single
// path, and the path is now taken (d4chk 0/129 stays meaningful for the Q8
// pair, which this knob does not touch).
// "GGML_GAUDI_D4_Q4=1" is the same-binary A/B back to the fused pair.
bool d4_q4_on() {
    return ops_knobs::instance().d4_q4();
}

// h104 item 2: the affine Q4_K gate/up pair (gemv_q4_k_lanes_gu). Q4_K is the
// first affine type with a decode GEMV pair; Q5_K's pair is h112's
// (gemv_q5_k_lanes_gu) and the >= 4-column prefill tile stays two-launch.
//
// Shipped ON (h104's card A/B, dev build 79a6b5eb2): 1B Q4_K_M tg16
// 83.10 -> 84.69 (+1.91 %), repeated +1.29 % and, in the reversed arm order,
// +1.64 % — the prefill cells are flat once the arm order is reversed
// (pp32 +2.75 % with shipped-first collapses to +0.63 % with pair-first, so
// prefill was an order artifact, and the mechanism excludes it anyway: only
// n_tok < 4 fuses). The pair is bit-identical to two launches: determinism 8/8
// with the same hash on both arms, sim 15/15 including five pair cases.
// "GGML_GAUDI_D4_Q4K=0" is the same-binary A/B. Read once — this sits on the
// per-dispatch path.
bool d4_q4k_on() {
    return ops_knobs::instance().d4_q4k();
}

// h112: the affine Q5_K gate/up pair (gemv_q5_k_lanes_gu).
//
// Shipped ON (h112's card A/B, dev build b78104d81): 1B Q5_K_M -nkvo 0
// tg16 81.18 -> 83.11 t/s (+2.38 %) and, in the reversed arm order,
// 81.52 -> 83.11 (+1.95 %); pp32 +0.52 % / +0.43 % (flat within the known
// ~2 % prefill arm-order bias). Engagement: 290 ggml_gemv_q5_k_lanes_gu
// launches under GGML_GAUDI_Q8_TRACE. Text bit-identical to two launches,
// MUL_MAT 532/532, determinism 8/8 re-baselined in session.
// "GGML_GAUDI_D4_Q5K=0" is the same-binary A/B. Read once — this sits on the
// per-dispatch path.
bool d4_q5k_on() {
    return ops_knobs::instance().d4_q5k();
}

// h35 item 0: which ELF the Q4_0 pair launches. The shipped kernel is the
// precomputed-offset body; h1390 retired the walk A/B variant and the other
// superseded Q4_0 pair variants (the seam now refuses them). Read once: this
// is on the per-dispatch path, and an env read here measured ~1 % of prefill.
// h440: the name is validated against the pair plane before it is launched.
// The fused descriptor is 6-in/2-out over the NATURAL plane (slot 6 = up,
// slot 7 = gate); a single-slot body named here would write only "up" and
// leave "gate" stale. Legal set: the `gu` family (gaudi-d4-kernel-name.h).
const char * d4_q4_kernel_name() {
    // resolved once in the knob table (the refusal warning prints there too)
    return ops_knobs::instance().d4_q4_kernel();
}

// h161: which ELF the Q8_0 pair (V+K and up+gate) launches. The shipped kernel
// rebuilds the activation coordinate every j step; the hoist variant
// (gemv_q8_0_lanes_gu_hoist) walks it, 38 -> 30 cycle-words on the same binder.
// Read once, for the same reason as the q4 knob above.
// h440: same validation for the q8 pair and the V+K pair (both use this name
// and both build the 6-in/2-out descriptor).
const char * d4_q8_kernel_name() {
    // resolved once in the knob table (the refusal warning prints there too)
    return ops_knobs::instance().d4_q8_kernel();
}

bool d4_named(const ggml_tensor * t, const char * name) {
    return t != nullptr && t->name[0] != '\0' && strstr(t->name, name) != nullptr;
}

// Which half of the pair is this? 0 = neither. `ffn_out` must not match.
int d4_half(const ggml_tensor * t) {
    if (d4_named(t, "ffn_up")) {
        return 1;
    }
    if (d4_named(t, "ffn_gate")) {
        return 2;
    }
    return 0;
}

// Is dst the other half of the held projection, on the same activation? Cheap
// on purpose: it runs for every dispatch while an op is held. The cgraph order
// is gate-before-up (the DFS reaches silu(gate) before up through SWIGLU's
// src0/src1), but the pair is recognised in either order.
bool d4_pairs(const ggml_tensor * dst) {
    if (!d4_state.armed || dst->op != GGML_OP_MUL_MAT || dst->src[0] == nullptr || dst->src[1] == nullptr) {
        return false;
    }
    const int half = d4_half(dst);
    return half != 0 && half != d4_state.half && dst->src[1] == d4_state.x && dst->src[0]->type == d4_state.w->type &&
           (uint32_t) dst->src[0]->ne[0] == d4_state.k && (uint32_t) dst->src[0]->ne[1] == d4_state.n &&
           (uint32_t) dst->src[1]->ne[1] == d4_state.n_tok;
}

// h89: V and K are the same GEMV on the same activation and they are ADJACENT
// in the graph (Q, ROPE(Q), V, K, ROPE(K)). The three-output q/k/v form from
// the h89 plan is NOT expressible with a one-node hold: ROPE(Q) consumes Q's
// own output between Q and V, so a held Q would have to survive a consumer.
// V+K is the form that fits, and the shipped D4 pair kernel is already generic
// over "two projections of one activation" (proj = rb >= nrb, one row0, one
// b-loop), so the pair reuses ggml_gemv_q8_0_lanes_gu with NO new ELF: slot a
// = V, slot b = K. Its VLM is the shipped, bit-exact one (h34 49/49), so no
// new gate is needed.
//
// Shipped default ON since h149 (h145 measured 1B Q8_0 tg16 +3.19-3.70 % at
// BATCH=0, +1.20-2.42 % on the batch carrier). The h89 gate (1B Q8_0 tg16
// >= 92) is what the opt-in form was waiting on; h149's record is the current
// one. "=0" is the same-binary A/B.
d4_pending vk_state;

bool vk_on() {
    // h149: default ON on the q8_0 carrier (h145: 1B Q8_0 tg16
    // +3.19-3.70 % with BATCH=0, +1.20-2.42 % on the shipped batch
    // carrier; pp32 flat, text identical, 112 fused trace lines vs 0).
    // The off arm is "=0". An EMPTY assignment is ON too: docker-compose
    // always sets the variable (${GGML_GAUDI_D4_VK:-}), so "unset" is
    // unreachable inside the container and an empty value is the default.
    // This matches the shipped default-on precedent (d4_q5k_on).
    return ops_knobs::instance().d4_vk();
}

int vk_half(const ggml_tensor * t) {
    if (d4_named(t, "Vcur")) {
        return 1;
    }
    if (d4_named(t, "Kcur")) {
        return 2;
    }
    return 0;
}

bool vk_pairs(const ggml_tensor * dst) {
    if (!vk_state.armed || dst->op != GGML_OP_MUL_MAT || dst->src[0] == nullptr || dst->src[1] == nullptr) {
        return false;
    }
    const int half = vk_half(dst);
    return half != 0 && half != vk_state.half && dst->src[1] == vk_state.x && dst->src[0]->type == vk_state.w->type &&
           (uint32_t) dst->src[0]->ne[0] == vk_state.k && (uint32_t) dst->src[0]->ne[1] == vk_state.n &&
           (uint32_t) dst->src[1]->ne[1] == vk_state.n_tok;
}

// h266: is this Q4_0 MUL_MAT dispatch on the block-128 body/plane
// (gemv_q4_0_blk128shuf)? That body consumes a 512-row-item weight permutation
// and a 32x packed activation plane; the >= 4-column prefill tile and the D4
// gate/up pair consume the natural plane. Two readers of one tensor is the
// shared-w_q conflict the second plane map resolves.
//
// Decode-only: the body has no per-column packed-activation stride, so n_tok
// must be 1 (the prefill tile owns >= 4; 2..3 columns keep the natural body).
// The mock/stub CPU-compiles a fixed kernel set and has no blk128 arithmetic,
// so real_device() is required.
//
// OPT-IN until h307; the DEFAULT since. The promotion evidence is in the
// handover: one binary at 4d56d64ef, 1B bench tg16 109.32 -> 111.02 (+1.56 %),
// 27B bench tg8 8.56 -> 9.28 (+8.41 %), 1B CLI 107.6 -> 110.5 t/s (+2.7 %),
// 27B CLI 7.2 -> 7.4 t/s (+2.8 %), both models' text byte-identical, MUL_MAT
// 532/532 on both arms, q4x spot-check 0/8. The cost is a SECOND weight plane
// (+13.9 GB on the 27B), accepted in writing at h275.
//
// The opt-out keeps every existing A/B script's meaning: only an UNSET
// variable means "default". `GGML_GAUDI_Q4_KERNEL=` (empty) or any other body
// name still selects the shipped gemv_q4_0_zp path.
//
// h275: the token-count term is split off so graph entry can ask the same
// question without a token count (`q4_blk128_eligible`, below); this wrapper
// keeps the lazy dispatch bit-identical.
bool q4_blk128_selected(uint32_t n_tok, const ggml_tensor * dst, bool real_device) {
    return n_tok == 1 && ggml::gaudi::q4_blk128_eligible(dst, real_device);
}

}  // namespace

namespace ggml::gaudi {

// h275: the seam half of q4_blk128_selected — everything except `n_tok == 1`.
// The body is decode-only, but the *weight plane* it reads is the same for
// every token count, so the graph-entry prewarm can build it for a prefill node
// without changing what that dispatch launches.
bool q4_blk128_eligible(const ggml_tensor * dst, bool real_device) {
    if (!real_device) {
        return false;
    }
    // the D4 pair launches its own natural-plane kernel over the held ffn
    // halves, so an ffn_up/ffn_gate dispatch that D4 will hold or fuse must
    // never build the blk128 plane (the fused descriptor takes both halves'
    // w_q from the dispatch that selected the plane)
    if (d4_on() && d4_q4_on() && d4_half(dst) != 0) {
        return false;
    }
    const char * seam = ops_knobs::instance().q4_kernel();
    // h307: DEFAULT ON. Unset means the blk128 body; any value is an explicit
    // choice, so `GGML_GAUDI_Q4_KERNEL=` (empty) or another body's name keeps
    // the shipped path and every existing A/B script keeps its meaning.
    if (seam == nullptr) {
        return true;
    }
    // h1249: the original body and its two fixed readers (_xp, _xr) are gate
    // selectors in BOTH spellings (bare and `ggml_`-prefixed). Empty and every
    // other name keep the shipped path. ONE list, shared with q4kern_blk
    // (gaudi-d4-kernel-name.h), so the two cannot drift.
    return blk128_gate_body_ok(seam);
}

}  // namespace ggml::gaudi

bool gaudi_vk_flush(ggml::gaudi::launcher & l) {
    if (!vk_state.armed) {
        return true;
    }
    vk_state.armed = false;
    return l.launch(vk_state.d) == 0;
}

bool gaudi_d4_flush(ggml::gaudi::launcher & l) {
    if (!d4_state.armed) {
        return true;
    }
    d4_state.armed = false;
    return l.launch(d4_state.d) == 0;
}

namespace {

// h33 diagnostic: the same first words as DUMP_GEMV, as raw bits, so a
// fused-vs-two-launch A/B can see a 1-ulp difference (%.6f cannot).
void dump_gemv_hex(const ggml_tensor * out, const float * v, const float * xv) {
    uint32_t b[8] = {}, xb[4] = {};
    memcpy(b, v, sizeof(b));
    memcpy(xb, xv, sizeof(xb));
    GGML_LOG_INFO(
        "ggml-gaudi: DUMP_GEMV_HEX %s x %08x %08x %08x %08x | "
        "out %08x %08x %08x %08x %08x %08x %08x %08x\n",
        out->name, xb[0], xb[1], xb[2], xb[3], b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]);
}

// h33 diagnostic: a full-tensor FNV-1a hash of an op's output, so a
// fused-vs-two-launch A/B can locate the FIRST differing op bit-exactly.
const char * dump_gemv_hash(const ggml_tensor * out) {
    static thread_local std::vector<uint8_t> buf;
    const size_t                             n = ggml_nbytes(out);
    buf.resize(n);
    ggml_backend_tensor_get(out, buf.data(), 0, n);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h = (h ^ buf[i]) * 1099511628211ull;
    }
    static thread_local char line[160];
    snprintf(line, sizeof(line), "ggml-gaudi: DUMP_GEMV_HASH %s %016llx\n", out->name, (unsigned long long) h);
    return line;
}

// The fused descriptor: the gate dispatch's activation planes (identical bytes
// to the held up dispatch's — same tensor, same quantizer) + the held op's repack
// of the up weight + this op's repack of the gate weight + both output views.
// h33: `wq_n` is the weight plane's element count (n_pad*k for Q8_0,
// n_pad*k/2 for Q4_0) and `kernel_name` selects the matching gu ELF.
bool d4_launch_fused(ggml::gaudi::launcher & l,
                     const d4_pending &      held_state,
                     const ggml_tensor *     cur_dst,
                     int                     cur_half,
                     uint64_t                x_q,
                     uint64_t                x_d,
                     uint64_t                cur_q,
                     uint64_t                cur_d,
                     uint32_t                k,
                     uint32_t                n_tok,
                     uint32_t                nb,
                     uint32_t                n_pad,
                     uint32_t                nrb,
                     uint32_t                wq_n,
                     const char *            kernel_name,
                     const char *            tag) {
    // the held descriptor is the plain GEMV: { x_q, x_d, w_q, w_d, out }
    const ggml::gaudi::gaudi_launch_desc & held = held_state.d;
    if (held.n_inputs != 4 || held.n_outputs != 1) {
        return false;
    }
    // the kernel slots are a = up, b = gate; `held` and `cur` fill them in
    // whichever order the graph visited them
    const bool                           cur_is_up = cur_half == 1;
    const ggml::gaudi::gaudi_tensor_view cur_wq    = {
        cur_q, { wq_n, 0, 0, 0, 0 },
         1, {}
    };
    const ggml::gaudi::gaudi_tensor_view cur_wd = {
        cur_d, { n_pad, nb, 0, 0, 0 },
         2, {}
    };
    const ggml::gaudi::gaudi_tensor_view cur_out = gaudi_tensor_view(cur_dst, l.device_fd());
    ggml::gaudi::gaudi_launch_desc       f       = {};
    f.kernel_name                                = kernel_name;
    f.index_space[0]                             = 2 * nrb;  // [0, nrb) = up, [nrb, 2*nrb) = gate
    f.index_space[1]                             = n_tok;
    f.n_tok                                      = n_tok;    // h1312 Round 2: carry the GEMV's token count
    f.tensors[0]                                 = {
        x_q, { k, n_tok, 0, 0, 0 },
         1, {}
    };
    f.tensors[1] = {
        x_d, { nb, n_tok, 0, 0, 0 },
         4, {}
    };
    f.tensors[2] = cur_is_up ? cur_wq : held.tensors[2];   // w_q, up
    f.tensors[3] = cur_is_up ? cur_wd : held.tensors[3];   // w_d, up
    f.tensors[4] = cur_is_up ? held.tensors[2] : cur_wq;   // w_q, gate
    f.tensors[5] = cur_is_up ? held.tensors[3] : cur_wd;   // w_d, gate
    f.tensors[6] = cur_is_up ? cur_out : held.tensors[4];  // out, up
    f.tensors[7] = cur_is_up ? held.tensors[4] : cur_out;  // out, gate
    f.n_inputs   = 6;
    f.n_outputs  = 2;
    if (op_trace_flag_on()) {
        fprintf(stderr, "[gaudi-d4] fused %s K %u n_tok %u nrb %u x_q 0x%llx\n", tag, k, n_tok, nrb,
                (unsigned long long) x_q);
    }
    // h35 item 0: GGML_GAUDI_D4_Q4_CHECK=2 drains everything launched so far
    // BEFORE the fused launch. This check always runs the fused kernel first
    // and the two single references after it, so an ordering edge missing on
    // the fused launch's activation would make the fused op read stale bytes
    // while the references read the final ones -- indistinguishable, from
    // inside the check, from "the fused kernel is wrong". Drained first, both
    // read the same bytes by construction.
    const bool d4_check_sync = ops_knobs::instance().d4_check_sync();
    if (d4_check_sync) {
        l.synchronize();
    }
    const bool ok          = l.launch(f) == 0;
    // h34 item 0: the only alignment-free way to ask "is the fused kernel the
    // same arithmetic as the two shipped kernels?" -- run all three on this
    // dispatch's operands, into separate buffers, and compare bitwise. The
    // log-order oracles cannot answer it: the two arms schedule different
    // graph splits, so dump occurrence k is not the same graph in both.
    //
    // h35 adds the two controls h34 lacked, in the same dispatch and inside
    // the same pass (one scratch allocation, five slices):
    //   ctl  the single kernel run TWICE into different buffers -- it must be
    //        bit-identical, else the comparator or the scratch slices are the
    //        variable;
    //   frun the FUSED kernel run again, later in the pass, into fresh
    //        buffers -- if this differs from the real fused output, the first
    //        fused launch read data not yet written (a carrier edge, not a
    //        kernel defect), because the second one is ordered after
    //        everything the first could have missed.
    const bool d4_check_on = ops_knobs::instance().d4_check_on();
    // h37 item 0 is its own arm: an 8-record descriptor for the single kernel
    // leaves its mail parameters unbound, so the kernel cannot publish and a
    // batch pass waiting on that op's word would time out. CHECK=3 runs it and
    // is expected to be paired with GGML_GAUDI_BATCH=0; the default check
    // (CHECK=1) does not issue it at all.
    const bool d4_check_s8 = ops_knobs::instance().d4_check_s8();
    if (ok && d4_check_on && held_state.dst != nullptr) {
        const ggml_tensor * up_t   = cur_is_up ? cur_dst : held_state.dst;
        const ggml_tensor * gate_t = cur_is_up ? held_state.dst : cur_dst;
        const size_t        bytes  = (size_t) ggml_nbytes(up_t);
        if (bytes != 0 && ggml_nbytes(gate_t) == bytes) {
            const uint64_t pool = l.scratch((d4_check_s8 ? 12 : 11) * bytes + 0x10000);
            if (pool != 0) {
                // [0] single up ref   [1] single gate ref   [2] single up again
                // [3] fused re-run up [4] fused re-run gate  [5] proj-0 + up data
                // [6] proj-0 + gate data                     [7] proj-1 + up data
                // [8] proj-0 + up data written by the p1u probe (ignored)
                // [9] dup operands out_a  [10] dup operands out_b (h36 control)
                // [11] the single kernel under an 8-record descriptor (h37)
                const uint64_t va       = pool;
                const uint64_t vb       = pool + bytes;
                const uint64_t vc       = pool + 2 * bytes;
                const uint64_t vd       = pool + 3 * bytes;
                const uint64_t ve       = pool + 4 * bytes;
                const uint64_t f0       = pool + 5 * bytes;
                const uint64_t f1       = pool + 6 * bytes;
                const uint64_t f2       = pool + 7 * bytes;
                const uint64_t f3       = pool + 8 * bytes;
                const uint64_t da       = pool + 9 * bytes;
                const uint64_t db       = pool + 10 * bytes;
                const uint64_t s8a      = pool + 11 * bytes;
                const bool     q4       = strstr(kernel_name, "q4_0") != nullptr;
                auto           out_view = [](const ggml_tensor * t, uint64_t addr) {
                    return ggml::gaudi::gaudi_tensor_view{
                        addr, { (uint32_t) t->ne[0], (uint32_t) t->ne[1], 0, 0, 0 },
                         4, {}
                    };
                };
                auto single = [&](const ggml_tensor * t, uint32_t wq_i, uint32_t wd_i, uint64_t addr) {
                    ggml::gaudi::gaudi_launch_desc s = {};
                    s.kernel_name                    = q4 ? "ggml_gemv_q4_0_zp" : "ggml_gemv_q8_0_lanes";
                    s.index_space[0]                 = nrb;
                    s.index_space[1]                 = n_tok;
                    s.n_tok                          = n_tok;  // h1312 Round 2
                    s.tensors[0]                     = f.tensors[0];
                    s.tensors[1]                     = f.tensors[1];
                    s.tensors[2]                     = f.tensors[wq_i];
                    s.tensors[3]                     = f.tensors[wd_i];
                    s.tensors[4]                     = out_view(t, addr);
                    s.n_inputs                       = 4;
                    s.n_outputs                      = 1;
                    return s;
                };
                const ggml::gaudi::gaudi_launch_desc a  = single(up_t, 2, 3, va);
                const ggml::gaudi::gaudi_launch_desc b  = single(gate_t, 4, 5, vb);
                const ggml::gaudi::gaudi_launch_desc a2 = single(up_t, 2, 3, vc);
                // the fused re-run: slot 6 is "up", slot 7 is "gate"
                ggml::gaudi::gaudi_launch_desc       fr = f;
                fr.tensors[6]                           = out_view(up_t, vd);
                fr.tensors[7]                           = out_view(gate_t, ve);
                // projection 0 alone, up data (index space [0, nrb))
                ggml::gaudi::gaudi_launch_desc p0u      = f;
                p0u.index_space[0]                      = nrb;
                p0u.tensors[6]                          = out_view(up_t, f0);
                // projection 0 alone, GATE data in the proj-0 slots
                ggml::gaudi::gaudi_launch_desc p0g      = p0u;
                p0g.tensors[2]                          = f.tensors[4];
                p0g.tensors[3]                          = f.tensors[5];
                p0g.tensors[6]                          = out_view(gate_t, f1);
                // projection 1 alone: UP data in the proj-1 slots. Projection
                // 0 still runs (it owns the low half of the index space) and
                // writes into an ignored slice.
                ggml::gaudi::gaudi_launch_desc p1u      = f;
                p1u.tensors[4]                          = f.tensors[2];
                p1u.tensors[5]                          = f.tensors[3];
                p1u.tensors[6]                          = out_view(up_t, f3);
                p1u.tensors[7]                          = out_view(up_t, f2);
                // h36 item 0 step 0: the duplicate-operand control. Both
                // projections point at the SAME (up) weight plane and both
                // write scratch, so a correct launch returns two bit-identical
                // outputs. The single kernel never exercises the second-half
                // binding, so a nonzero `dup bad` names the launcher's pair
                // slot mapping rather than the kernel's arithmetic. Its first
                // half is also compared against the single up reference: with
                // both halves on the up plane the pair must reproduce it.
                ggml::gaudi::gaudi_launch_desc dup      = f;
                dup.tensors[4]                          = f.tensors[2];
                dup.tensors[5]                          = f.tensors[3];
                dup.tensors[6]                          = out_view(up_t, da);
                dup.tensors[7]                          = out_view(up_t, db);
                // h37 item 0: the single kernel under an 8-record descriptor.
                // Its ELF has 8 tensor parameters -- the 5 data records plus
                // three mail/publish records at 5-7 -- while the launcher
                // normally binds only the 5 data records. Declaring 7 inputs +
                // 1 output makes the launch form carry eight records, the same
                // total the pair's 6+2 has, with the same operand records in
                // 0-4. The trailing records are empty: in per-op mode that is
                // exactly what the single's own mail parameters hold, so this
                // arm is run with GGML_GAUDI_BATCH=0 (a bound mailbox would
                // make the single kernel publish from the pair's layout).
                ggml::gaudi::gaudi_launch_desc s8       = a;
                s8.tensors[4]                           = out_view(up_t, s8a);
                s8.tensors[5]                           = {};
                s8.tensors[6]                           = {};
                s8.tensors[7]                           = {};
                s8.n_inputs                             = 7;
                s8.n_outputs                            = 1;
                const bool ok_s8                        = !d4_check_s8 || l.launch(s8) == 0;
                if (l.launch(a) == 0 && l.launch(b) == 0 && l.launch(a2) == 0 && l.launch(fr) == 0 &&
                    l.launch(p0u) == 0 && l.launch(p0g) == 0 && l.launch(p1u) == 0 && l.launch(dup) == 0 && ok_s8 &&
                    l.synchronize() == 0) {
                    const size_t       nf = bytes / sizeof(float);
                    std::vector<float> vf(nf), vg(nf);
                    std::vector<float> ra(nf), rb(nf), rc(nf), rd(nf), re(nf), r0(nf), r1(nf), r2(nf);
                    std::vector<float> rda(nf), rdb(nf);
                    ggml_backend_tensor_get(up_t, vf.data(), 0, bytes);
                    ggml_backend_tensor_get(gate_t, vg.data(), 0, bytes);
                    l.read_bytes(va, ra.data(), bytes);
                    l.read_bytes(vb, rb.data(), bytes);
                    l.read_bytes(vc, rc.data(), bytes);
                    l.read_bytes(vd, rd.data(), bytes);
                    l.read_bytes(ve, re.data(), bytes);
                    l.read_bytes(f0, r0.data(), bytes);
                    l.read_bytes(f1, r1.data(), bytes);
                    l.read_bytes(f2, r2.data(), bytes);
                    l.read_bytes(da, rda.data(), bytes);
                    l.read_bytes(db, rdb.data(), bytes);
                    std::vector<float> r8(nf);
                    if (d4_check_s8) {
                        l.read_bytes(s8a, r8.data(), bytes);
                    }
                    auto cmp = [nf](const std::vector<float> & x, const std::vector<float> & y, size_t & bad,
                                    float & mx) {
                        bad = 0;
                        mx  = 0.0f;
                        for (size_t i = 0; i < nf; i++) {
                            if (memcmp(&x[i], &y[i], sizeof(float)) != 0) {
                                bad++;
                                const float d = fabsf(x[i] - y[i]);
                                if (d > mx) {
                                    mx = d;
                                }
                            }
                        }
                    };
                    size_t bu = 0, bg = 0, bc = 0, br = 0, bs = 0;
                    float  mu = 0.0f, mg = 0.0f, mc = 0.0f;
                    cmp(vf, ra, bu, mu);  // fused up   vs single up
                    cmp(vg, rb, bg, mg);  // fused gate vs single gate
                    cmp(ra, rc, bc, mc);  // single up  vs single up again (control)
                    size_t bu2 = 0, bg2 = 0, br2 = 0, bs2 = 0;
                    float  mu2 = 0.0f, mg2 = 0.0f;
                    cmp(vf, rd, bu2, mu2);              // fused re-run vs the real fused (up)
                    cmp(vg, re, bg2, mg2);              // ... gate
                    br = bu2 > bg2 ? bu2 : bg2;
                    cmp(vf, rb, bs2, mu2);              // fused up vs the GATE ref (slot swap?)
                    cmp(vg, ra, br2, mg2);              // fused gate vs the UP ref
                    bs        = bs2 < br2 ? bs2 : br2;  // both halves swapped
                    size_t b0 = 0, b1 = 0, b2 = 0;
                    cmp(r0, ra, b0, mu2);               // proj-0 code, up data   vs single up
                    cmp(r1, rb, b1, mg2);               // proj-0 code, gate data vs single gate
                    cmp(r2, ra, b2, mu2);               // proj-1 code, up data   vs single up
                    size_t bdup = 0, bdupr = 0;
                    float  mdup = 0.0f;
                    cmp(rda, rdb, bdup, mdup);  // the two halves on the same plane
                    cmp(rda, ra, bdupr, mdup);  // dup half vs the single reference
                    size_t b8 = 0;
                    float  m8 = 0.0f;
                    if (d4_check_s8) {
                        cmp(r8, ra, b8, m8);  // h37: single under 8 records vs its 5-record ref
                    }
                    // h35: ONE host search, for the first failing pair of the
                    // process. It recomputes the kernel's exact arithmetic on
                    // every row of both weight planes from the ORIGINAL Q4_0
                    // tensors and the quantized activation, then reports which
                    // row of which plane produced the fused output's first
                    // element. The 4-row reference already proved the single
                    // kernel right and the fused one wrong; this says what the
                    // fused kernel actually read.
                    // h35: the descriptor the launcher was handed, slot by
                    // slot, beside the single reference's. Three structurally
                    // different pair ELFs compute the SAME wrong output, and
                    // the single kernel is bit-exact on the very operands the
                    // pair carries, so the question is now what the pair's
                    // 8-tensor descriptor encodes. Printed once, for the first
                    // failing pair.
                    static bool d4_desc_done = false;
                    if (bu != 0 && !d4_desc_done) {
                        d4_desc_done = true;
                        fprintf(stderr,
                                "[gaudi-d4desc] fused %u+%u: "
                                "0 %llx {%u,%u,%u} e%u | 1 %llx {%u,%u,%u} e%u | "
                                "2 %llx {%u,%u,%u} e%u | 3 %llx {%u,%u,%u} e%u | "
                                "4 %llx {%u,%u,%u} e%u | 5 %llx {%u,%u,%u} e%u | "
                                "6 %llx {%u,%u,%u} e%u | 7 %llx {%u,%u,%u} e%u\n",
                                f.n_inputs, f.n_outputs, (unsigned long long) f.tensors[0].device_addr,
                                f.tensors[0].dims[0], f.tensors[0].dims[1], f.tensors[0].dims[2],
                                f.tensors[0].element_size, (unsigned long long) f.tensors[1].device_addr,
                                f.tensors[1].dims[0], f.tensors[1].dims[1], f.tensors[1].dims[2],
                                f.tensors[1].element_size, (unsigned long long) f.tensors[2].device_addr,
                                f.tensors[2].dims[0], f.tensors[2].dims[1], f.tensors[2].dims[2],
                                f.tensors[2].element_size, (unsigned long long) f.tensors[3].device_addr,
                                f.tensors[3].dims[0], f.tensors[3].dims[1], f.tensors[3].dims[2],
                                f.tensors[3].element_size, (unsigned long long) f.tensors[4].device_addr,
                                f.tensors[4].dims[0], f.tensors[4].dims[1], f.tensors[4].dims[2],
                                f.tensors[4].element_size, (unsigned long long) f.tensors[5].device_addr,
                                f.tensors[5].dims[0], f.tensors[5].dims[1], f.tensors[5].dims[2],
                                f.tensors[5].element_size, (unsigned long long) f.tensors[6].device_addr,
                                f.tensors[6].dims[0], f.tensors[6].dims[1], f.tensors[6].dims[2],
                                f.tensors[6].element_size, (unsigned long long) f.tensors[7].device_addr,
                                f.tensors[7].dims[0], f.tensors[7].dims[1], f.tensors[7].dims[2],
                                f.tensors[7].element_size);
                        fprintf(stderr,
                                "[gaudi-d4desc] single 4+1: "
                                "0 %llx {%u,%u,%u} e%u | 1 %llx {%u,%u,%u} e%u | "
                                "2 %llx {%u,%u,%u} e%u | 3 %llx {%u,%u,%u} e%u | "
                                "4 %llx {%u,%u,%u} e%u\n",
                                (unsigned long long) a.tensors[0].device_addr, a.tensors[0].dims[0],
                                a.tensors[0].dims[1], a.tensors[0].dims[2], a.tensors[0].element_size,
                                (unsigned long long) a.tensors[1].device_addr, a.tensors[1].dims[0],
                                a.tensors[1].dims[1], a.tensors[1].dims[2], a.tensors[1].element_size,
                                (unsigned long long) a.tensors[2].device_addr, a.tensors[2].dims[0],
                                a.tensors[2].dims[1], a.tensors[2].dims[2], a.tensors[2].element_size,
                                (unsigned long long) a.tensors[3].device_addr, a.tensors[3].dims[0],
                                a.tensors[3].dims[1], a.tensors[3].dims[2], a.tensors[3].element_size,
                                (unsigned long long) a.tensors[4].device_addr, a.tensors[4].dims[0],
                                a.tensors[4].dims[1], a.tensors[4].dims[2], a.tensors[4].element_size);
                    }
                    static bool d4_ref_done = false;
                    if (bu != 0 && !d4_ref_done && up_t->src[0] != nullptr && gate_t->src[0] != nullptr &&
                        up_t->src[0]->type == GGML_TYPE_Q4_0 && gate_t->src[0]->type == GGML_TYPE_Q4_0) {
                        d4_ref_done   = true;
                        const int kk  = (int) up_t->src[0]->ne[0];
                        const int nbb = kk / 32;
                        if (kk == (int) k && nbb > 0) {
                            std::vector<int8_t> xq((size_t) kk * n_tok);
                            std::vector<float>  xd((size_t) nbb * n_tok);
                            const bool          okx =
                                l.read_bytes(f.tensors[0].device_addr, xq.data(), xq.size()) &&
                                l.read_bytes(f.tensors[1].device_addr, xd.data(), xd.size() * sizeof(float));
                            if (okx) {
                                const ggml_tensor * wp[2]                          = { up_t->src[0], gate_t->src[0] };
                                const float         tgt[2] __attribute__((unused)) = { vf[0], vg[0] };
                                for (int pi = 0; pi < 2; pi++) {
                                    const int            nn = (int) wp[pi]->ne[1];
                                    std::vector<uint8_t> plane((size_t) ggml_nbytes(wp[pi]));
                                    ggml_backend_tensor_get(wp[pi], plane.data(), 0, plane.size());
                                    std::vector<float> acc((size_t) nn);
                                    for (int r = 0; r < nn; r++) {
                                        double a = 0;
                                        for (int b = 0; b < nbb; b++) {
                                            const uint8_t * blk = &plane[((size_t) r * nbb + b) * 18];
                                            const float     dw  = ggml_fp16_to_fp32(*(const ggml_fp16_t *) blk);
                                            int             bs  = 0;
                                            for (int j = 0; j < 16; j++) {
                                                const uint8_t q = blk[2 + j];
                                                bs += ((int) (q & 0x0F) - 8) * (int) xq[b * 32 + j];
                                                bs += ((int) (q >> 4) - 8) * (int) xq[b * 32 + j + 16];
                                            }
                                            a += ((double) bs * (double) dw) * (double) xd[b];
                                        }
                                        acc[r] = (float) a;
                                    }
                                    // which row is closest to each arm's first element?
                                    size_t best_u = 0, best_g = 0;
                                    float  du_min = 1e30f, dg_min = 1e30f;
                                    for (int r = 0; r < nn; r++) {
                                        const float du = fabsf(acc[r] - vf[0]);
                                        const float dg = fabsf(acc[r] - vg[0]);
                                        if (du < du_min) {
                                            du_min = du;
                                            best_u = (size_t) r;
                                        }
                                        if (dg < dg_min) {
                                            dg_min = dg;
                                            best_g = (size_t) r;
                                        }
                                    }
                                    // a row shift is only real if the NEXT elements follow it
                                    const size_t nu = best_u + 2 < (size_t) nn ? best_u : 0;
                                    const size_t ng = best_g + 2 < (size_t) nn ? best_g : 0;
                                    fprintf(stderr,
                                            "[gaudi-d4ref] %s plane%d: up %.6g -> row %zu "
                                            "(d %.3g, next %.3g %.3g | wrong-row %.3g) | gate %.6g -> row %zu "
                                            "(d %.3g, next %.3g %.3g | wrong-row %.3g)\n",
                                            up_t->name, pi, (double) vf[0], best_u, (double) du_min,
                                            (double) fabsf(acc[nu + 1] - vf[1]), (double) fabsf(acc[nu + 2] - vf[2]),
                                            (double) fabsf(acc[1] - vf[1]), (double) vg[0], best_g, (double) dg_min,
                                            (double) fabsf(acc[ng + 1] - vg[1]), (double) fabsf(acc[ng + 2] - vg[2]),
                                            (double) fabsf(acc[1] - vg[1]));
                                }
                            }
                        }
                    }
                    // the first mismatching element of each pair, as raw bits:
                    // a 1-ulp difference, a scale factor and a stale buffer all
                    // read differently here, and %.3g cannot tell them apart.
                    size_t iu = nf, ig = nf;
                    for (size_t i = 0; i < nf && (iu == nf || ig == nf); i++) {
                        if (iu == nf && memcmp(&vf[i], &ra[i], sizeof(float)) != 0) {
                            iu = i;
                        }
                        if (ig == nf && memcmp(&vg[i], &rb[i], sizeof(float)) != 0) {
                            ig = i;
                        }
                    }
                    uint32_t ub = 0, ur = 0, gb = 0, gr = 0;
                    if (iu < nf) {
                        memcpy(&ub, &vf[iu], sizeof(float));
                        memcpy(&ur, &ra[iu], sizeof(float));
                    }
                    if (ig < nf) {
                        memcpy(&gb, &vg[ig], sizeof(float));
                        memcpy(&gr, &rb[ig], sizeof(float));
                    }
                    fprintf(
                        stderr,
                        "[gaudi-d4chk] %s/%s n %u nt %u: up bad %zu/%zu max %.3g | "
                        "gate bad %zu max %.3g | ctl bad %zu | frun bad %zu | "
                        "swap %zu | p0u %zu | p0g %zu | p1u %zu | dup bad %zu ref %zu | "
                        "s8 bad %zu | "
                        "up0 %08x/%08x | gate0 %08x/%08x | xq %llx wq %llx/%llx out %llx\n",
                        up_t->name, gate_t->name, (uint32_t) up_t->ne[0], n_tok, bu, nf, (double) mu, bg, (double) mg,
                        bc, br, bs, b0, b1, b2, bdup, bdupr, b8, ub, ur, gb, gr,
                        (unsigned long long) f.tensors[0].device_addr, (unsigned long long) f.tensors[2].device_addr,
                        (unsigned long long) f.tensors[4].device_addr, (unsigned long long) f.tensors[6].device_addr);
                }
            }
        }
    }
    if (ok && dump_gemv_on() && held_state.dst != nullptr) {
        // h33 diagnostic: read the same first-8-float oracle the single-op
        // path prints, for BOTH projections, so a fused-vs-two-launch diff
        // separates a kernel arithmetic change from a downstream one.
        l.synchronize();
        float va[8] = {}, vb[8] = {}, xv[4] = {};
        ggml_backend_tensor_get(cur_dst, va, 0, sizeof(va));
        ggml_backend_tensor_get(held_state.dst, vb, 0, sizeof(vb));
        ggml_backend_tensor_get(cur_dst->src[1], xv, 0, sizeof(xv));
        const ggml_tensor * up_t   = cur_is_up ? cur_dst : held_state.dst;
        const ggml_tensor * gate_t = cur_is_up ? held_state.dst : cur_dst;
        const float *       up_v   = cur_is_up ? va : vb;
        const float *       gate_v = cur_is_up ? vb : va;
        GGML_LOG_INFO(
            "ggml-gaudi: DUMP_GEMV %s [%u x %u, k %u] x: %.6f %.6f %.6f %.6f "
            "| out: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
            up_t->name, n_pad, n_tok, k, xv[0], xv[1], xv[2], xv[3], up_v[0], up_v[1], up_v[2], up_v[3], up_v[4],
            up_v[5], up_v[6], up_v[7]);
        GGML_LOG_INFO(
            "ggml-gaudi: DUMP_GEMV %s [%u x %u, k %u] x: %.6f %.6f %.6f %.6f "
            "| out: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
            gate_t->name, n_pad, n_tok, k, xv[0], xv[1], xv[2], xv[3], gate_v[0], gate_v[1], gate_v[2], gate_v[3],
            gate_v[4], gate_v[5], gate_v[6], gate_v[7]);
        if (dump_gemv_hex_on()) {
            dump_gemv_hex(up_t, up_v, xv);
            dump_gemv_hex(gate_t, gate_v, xv);
        }
        if (dump_gemv_hash_on()) {
            GGML_LOG_INFO("%s", dump_gemv_hash(up_t));
            GGML_LOG_INFO("%s", dump_gemv_hash(gate_t));
        }
    }
    return ok;
}

// h104 item 2 / h112: the AFFINE gate/up pair. d4_launch_fused() hard-requires
// the non-affine held form (4 inputs / 1 output), so the affine pair needs its
// own launcher: the held affine descriptor carries SIX inputs (x_q, x_d, x_s,
// w_q, w_d, w_m) and the pair kernel takes three weight planes per half.
// `q5k` selects the type-specific ELF and the w_q plane extent: Q4_K packs two
// nibbles per byte (n_pad*k/2), Q5_K is one byte per element (n_pad*k).
//
// Operand order (positional, fixed by gemv_q4_k_lanes_gu_gaudi2.c and
// gemv_q5_k_lanes_gu_gaudi2.c):
//   [0] x_q  [1] x_d  [2] x_s
//   [3..5] up   w_q/w_d/w_m      [6..8] gate w_q/w_d/w_m
//   [9] out up                   [10] out gate
// 11 records total; GAUDI_MAX_TENSORS is 12 and gaudi-cb.cpp clamps SILENTLY,
// so the count is asserted here rather than trusted.
bool d4_launch_fused_q4k(ggml::gaudi::launcher & l,
                         const d4_pending &      held_state,
                         const ggml_tensor *     cur_dst,
                         int                     cur_half,
                         uint64_t                x_q,
                         uint64_t                x_d,
                         uint64_t                x_s,
                         uint64_t                cur_q,
                         uint64_t                cur_d,
                         uint64_t                cur_m,
                         uint32_t                k,
                         uint32_t                n_tok,
                         uint32_t                nb,
                         uint32_t                n_pad,
                         uint32_t                nrb,
                         bool                    q5k,
                         const char *            tag) {
    const ggml::gaudi::gaudi_launch_desc & held = held_state.d;
    if (held.n_inputs != 6 || held.n_outputs != 1) {
        return false;
    }
    // the kernel slots are a = up, b = gate; `held` and `cur` fill them in
    // whichever order the graph visited them
    const bool                           cur_is_up = cur_half == 1;
    const ggml::gaudi::gaudi_tensor_view cur_wq    = {
        cur_q, { n_pad * (q5k ? k : k / 2), 0, 0, 0, 0 },
         1, {}
    };
    const ggml::gaudi::gaudi_tensor_view cur_wd = {
        cur_d, { n_pad, nb, 0, 0, 0 },
         2, {}
    };
    const ggml::gaudi::gaudi_tensor_view cur_wm = {
        cur_m, { n_pad, nb, 0, 0, 0 },
         2, {}
    };
    const ggml::gaudi::gaudi_tensor_view cur_out = gaudi_tensor_view(cur_dst, l.device_fd());
    ggml::gaudi::gaudi_launch_desc       f       = {};
    f.kernel_name                                = q5k ? "ggml_gemv_q5_k_lanes_gu" : "ggml_gemv_q4_k_lanes_gu";
    f.index_space[0]                             = 2 * nrb;  // [0, nrb) = up, [nrb, 2*nrb) = gate
    f.index_space[1]                             = n_tok;
    f.n_tok                                      = n_tok;    // h1312 Round 2: carry the GEMV's token count
    f.tensors[0]                                 = {
        x_q, { k, n_tok, 0, 0, 0 },
         1, {}
    };
    f.tensors[1] = {
        x_d, { nb, n_tok, 0, 0, 0 },
         4, {}
    };
    f.tensors[2] = {
        x_s, { nb, n_tok, 0, 0, 0 },
         4, {}
    };
    f.tensors[3]  = cur_is_up ? cur_wq : held.tensors[3];   // w_q, up
    f.tensors[4]  = cur_is_up ? cur_wd : held.tensors[4];   // w_d, up
    f.tensors[5]  = cur_is_up ? cur_wm : held.tensors[5];   // w_m, up
    f.tensors[6]  = cur_is_up ? held.tensors[3] : cur_wq;   // w_q, gate
    f.tensors[7]  = cur_is_up ? held.tensors[4] : cur_wd;   // w_d, gate
    f.tensors[8]  = cur_is_up ? held.tensors[5] : cur_wm;   // w_m, gate
    f.tensors[9]  = cur_is_up ? cur_out : held.tensors[6];  // out, up
    f.tensors[10] = cur_is_up ? held.tensors[6] : cur_out;  // out, gate
    f.n_inputs    = 9;
    f.n_outputs   = 2;
    GGML_ASSERT(f.n_inputs + f.n_outputs == 11);
    GGML_ASSERT(f.n_inputs + f.n_outputs <= GAUDI_MAX_TENSORS);
    if (op_trace_flag_on()) {
        fprintf(stderr, "[gaudi-d4] fused q4k %s K %u n_tok %u nrb %u x_q 0x%llx\n", tag, k, n_tok, nrb,
                (unsigned long long) x_q);
    }
    return l.launch(f) == 0;
}

}  // namespace

namespace {

// The two traces the dispatch path asks about on every node. Same rationale as
// quant_cache_on(): a process-lifetime knob read once, not ~440 times a token.
bool op_trace_on() {
    return ops_knobs::instance().op_trace();
}

bool q8_trace_on() {
    return ops_knobs::instance().q8_trace();
}

}  // namespace

// ---------------------------------------------------------------------------
// h36 item 1 — the qwen3.5 delta-net block: hold the tower, fire one launch
//
// The per-SSM-layer device chain is a run of small ops on the same
// {S_v, H, T} planes: the two gates, the two L2 norms, the recurrence and the
// state write-back. Each is a descriptor build, a cross-queue fan-out and a
// dependency edge (~10 launches per layer), and half of them are unclaimed by
// default, so they also split the graph into host segments.
//
// This is the D4 hold generalized. The backend claims the tower's ops narrowly
// (UNARY/SIGMOID/SOFTPLUS and SCALE join the claim set while the block is on),
// records their launch descriptors instead of launching them, and at the state
// CPY fires ONE kernel that owns the whole block from the raw projections:
// conv-output views + the beta/alpha projections + dt/a + the state. The held
// launches and the CPY are then skipped.
//
// Operand resolution is by tensor identity (SSA inside one graph), and
// fallback is unconditional: any unexpected node that consumes a held output
// replays the held launches in order and the graph continues on the shipped
// path. Correctness never depends on the pattern being found.
// ---------------------------------------------------------------------------
namespace {

bool gdn_block_on() {
    // opt-in until validated on the card (the h34 rule: no fused op ships on
    // a plausibility argument). "1" enables.
    return ops_knobs::instance().gdn_block();
}

int gdn_block_check() {
    // 0 = fused launch only; 1 = also run the unfused chain and compare
    // in-run; 2 = like 1 but drain before the fused launch (the h35 staleness
    // control).
    return ops_knobs::instance().gdn_block_check();
}

// h401: the registered 4-row fused GDN body (the h392 form) is selected by
// GGML_GAUDI_GDN_KERNEL through the BLOCK's descriptor -- the fused body and
// gdn_block_f32 share the operand order (q,k,v,beta,gate,s_in,invn,attn,s_out)
// and the same liveness contract (GGML_GAUDI_GDN_BLOCK attaches src[6]/[7]).
// The name alone is not enough: nothing else may dispatch a body with this
// operand order, so the ordinary GDN launch keeps the shipped body even when
// the name is set, and the block must be on for the fusion to fire.
bool gdn_fused_body() {
    return ops_knobs::instance().gdn_fused();
}

struct gdn_blk_state {
    bool                           armed       = false;
    // resolved raw operands. q_pre/k_pre are the RMS-normed tensors (the L2
    // SCALEs' srcs): the RMS_NORM itself stays on the CPU for a strided conv
    // view, so the block applies only the SCALE factor (the kernel's eps_n < 0
    // form) -- bit-identical to the unfused chain's single multiply.
    //
    // h39: beta/gate are the tower's OWN gate outputs (the GDN's src[4]/src[3]),
    // i.e. the already-launched SIGMOID and MUL(SOFTPLUS(ADD(alpha,dt)), a).
    // The block used to compute them in-kernel, which made it request one more
    // TPC LUT table than the cache holds (sigmoid+exp+log+rsqrt) and returned
    // garbage on the card without failing the sim. The gates stay on the device
    // as their own small launches; the block owns the two norms, the recurrence
    // and the state write.
    const ggml_tensor *            q_pre       = nullptr;
    const ggml_tensor *            k_pre       = nullptr;
    const ggml_tensor *            v           = nullptr;
    const ggml_tensor *            beta        = nullptr;
    const ggml_tensor *            gate        = nullptr;
    const ggml_tensor *            s_in        = nullptr;
    float                          inv_n       = 0.0f;
    bool                           got_norm[2] = { false, false };
    // held launches in order (replayed on abort)
    ggml::gaudi::gaudi_launch_desc held[8];
    const ggml_tensor *            held_out[8];
    int                            n_held = 0;
};

gdn_blk_state gdn_blk;

const char * gdn_name(const ggml_tensor * t) {
    return t != nullptr ? t->name : "";
}

bool gdn_blk_trace_on() {
    return ops_knobs::instance().gdn_trace();
}

#define GDN_BLK_TRACE(...)                                  \
    do {                                                    \
        if (gdn_blk_trace_on()) {                           \
            fprintf(stderr, "[gaudi-gdnblk] " __VA_ARGS__); \
        }                                                   \
    } while (0)

bool gdn_blk_view_of(const ggml_tensor * t, const ggml_tensor * base) {
    for (const ggml_tensor * b = t; b != nullptr; b = b->view_src) {
        if (b == base) {
            return true;
        }
    }
    return false;
}

// does this node read anything the block held?
bool gdn_blk_reads_held(const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    for (int i = 0; i < gdn_blk.n_held; i++) {
        if (gdn_blk_view_of(t, gdn_blk.held_out[i])) {
            return true;
        }
    }
    return false;
}

bool gdn_blk_hold(const ggml_tensor * out, const ggml::gaudi::gaudi_launch_desc & d) {
    if (gdn_blk.n_held >= (int) (sizeof(gdn_blk.held) / sizeof(gdn_blk.held[0]))) {
        return false;
    }
    GDN_BLK_TRACE("HOLD %s <%s>\n", d.kernel_name, gdn_name(out));
    gdn_blk.held[gdn_blk.n_held]     = d;
    gdn_blk.held_out[gdn_blk.n_held] = out;
    gdn_blk.n_held++;
    return true;
}

// launch everything the block deferred, in graph order, and forget the block
void gdn_blk_replay(ggml::gaudi::launcher & l) {
    GDN_BLK_TRACE("REPLAY %d held\n", gdn_blk.n_held);
    for (int i = 0; i < gdn_blk.n_held; i++) {
        l.launch(gdn_blk.held[i]);
    }
    gdn_blk = gdn_blk_state{};
}

// Could this node be held by the block (so a held input is expected)? The
// abort rule must not fire on the hold set itself; it is for everything else.
// h39: only the GDN and the two q/k SCALEs are held -- the gates are ordinary
// device launches now, so they are not candidates.
bool gdn_blk_candidate(const ggml_tensor * dst) {
    if (!gdn_blk.armed) {
        return false;
    }
    if (dst->op == GGML_OP_GATED_DELTA_NET) {
        return true;
    }
    if (dst->op == GGML_OP_SCALE) {
        return gdn_name(dst)[0] != '\0' &&
               (strstr(gdn_name(dst), "q_conv") != nullptr || strstr(gdn_name(dst), "k_conv") != nullptr);
    }
    return false;
}

// the per-op hook: called from each tower op's case AFTER its descriptor is
// built. Returns true when the launch was held instead of issued.
bool gdn_blk_try_hold(ggml::gaudi::launcher & l, const ggml_tensor * dst, const ggml::gaudi::gaudi_launch_desc & d) {
    (void) l;
    if (!gdn_block_on() || dst->op != GGML_OP_SCALE || dst->src[0] == nullptr) {
        return false;
    }
    // The q SCALE is the ARM: it is the first tower op in graph order, and
    // cb() names its dst q_conv_predelta, so the identity is the name, not the
    // src chain. The k SCALE joins the held set; both are the norm's final
    // multiply and the block applies the same factor itself.
    for (int i = 0; i < 2; i++) {
        const char *        tag = i == 0 ? "q_conv" : "k_conv";
        const ggml_tensor * pre = dst->src[0];
        if (pre == nullptr || strstr(gdn_name(dst), tag) == nullptr) {
            continue;
        }
        if (!gdn_blk.armed) {
            if (i != 0) {
                return false;  // a k scale without a q arm: not a tower
            }
            gdn_blk       = gdn_blk_state{};
            gdn_blk.armed = true;
            GDN_BLK_TRACE("ARM %s\n", gdn_name(dst));
        } else if (gdn_blk.got_norm[i]) {
            return false;
        }
        float s = 0.0f;
        memcpy(&s, dst->op_params, sizeof(s));
        (i == 0 ? gdn_blk.q_pre : gdn_blk.k_pre) = pre;
        gdn_blk.inv_n                            = s;
        gdn_blk.got_norm[i]                      = true;
        return gdn_blk_hold(dst, d);
    }
    return false;
}

// ---------------------------------------------------------------------------
// h224 / D12: the per-op wrappers (Section C1). Every uniform dispatch site
// below calls exactly one of these; the operand order is the ABI and the
// compiler cannot see a swap, which is why the op body never calls the core
// itself. `raw()`/`raw_va()` reproduce the hand-built { addr, dims, 4, {} }
// records byte for byte; `in()`/`out()` on a bare tensor keep
// gaudi_tensor_view()'s rank trim; `flat()` is gaudi_tensor_view_flat().
//
// Sites that run code between building and launching do it here: the five
// gdn_blk_try_hold() seams (only SCALE can hold today; the others keep the
// call so a future hold predicate needs no call-site change) and the q8
// split-K trace, which reads index_space[0] before the launch.
// ---------------------------------------------------------------------------

// h36 item 1: the rank-1 broadcast alpha gate (delta tower). Hold-eligible.
bool desc_add_bcast(ggml::gaudi::launcher & l,
                    const ggml_tensor *     a,
                    const ggml_tensor *     b,
                    const ggml_tensor *     dst,
                    uint32_t                k,
                    uint32_t                rows) {
    auto d =
        ggml::gaudi::gaudi_build(l, "ggml_add_bcast_f32", { rows }, ggml::gaudi::raw(a, { k, rows, 0, 0, 0 }),
                                 ggml::gaudi::raw(b, { k, 0, 0, 0, 0 }), ggml::gaudi::out(dst, { k, rows, 0, 0, 0 }));
    // h1312 Round 2: the delta alpha gate is {H, T}; rows is T at every count.
    d.n_tok = rows;
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// h115/D16: the flat elementwise ADD (tail body selected by the caller).
bool desc_add_flat(ggml::gaudi::launcher & l,
                   const char *            kernel,
                   const ggml_tensor *     a,
                   const ggml_tensor *     b,
                   const ggml_tensor *     dst,
                   uint64_t                n) {
    auto d  = ggml::gaudi::gaudi_build(l, kernel, { (uint32_t) ((n + 63) / 64) }, ggml::gaudi::in(ggml::gaudi::flat(a)),
                                       ggml::gaudi::in(ggml::gaudi::flat(b)), ggml::gaudi::out(ggml::gaudi::flat(dst)));
    // h1312 Round 2: residual ADDs are {K, T}; the token axis is dim1.
    d.n_tok = token_hint(dst);
    return l.launch(d) == 0;
}

// D7: a * b over rows, b optionally a rank-1 {K} broadcast. Hold-eligible.
bool desc_mul(ggml::gaudi::launcher & l,
              const ggml_tensor *     a,
              const ggml_tensor *     b,
              const ggml_tensor *     dst,
              uint32_t                k,
              uint32_t                rows,
              bool                    bc) {
    auto d  = ggml::gaudi::gaudi_build(l, "ggml_mul_f32", { rows }, ggml::gaudi::raw(a, { k, rows, 0, 0, 0 }),
                                       ggml::gaudi::raw(b, { k, bc ? 0u : rows, 0, 0, 0 }),
                                       ggml::gaudi::out(dst, { k, rows, 0, 0, 0 }));
    // h1312 Round 2: a 2-D {H, T} MUL's rows are its tokens; a head-wise
    // {S, H, T} MUL gives rows = H*T (> 1 at every count) and never folds.
    d.n_tok = rows;
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// h1441: a * b[0] over a flattened {N}, b a {1} scalar tensor (the
// shared-expert / PLE gate's multiply). One work item per 64-lane vector
// (scale_f32's geometry); dispatch selects this body by shape, never by a
// knob, so supports_op's gate is the only admission. d.n_tok carries the
// graph's token count: a {2048, hc, 1} operand (the PLE gate) cannot reveal
// the token axis from its own shape, and g_graph_n_tok is exact per graph
// (the same carried count desc_copy_flat uses; 0 = unknown, never folds).
bool desc_mul_scalar(ggml::gaudi::launcher & l,
                     const ggml_tensor *     a,
                     const ggml_tensor *     b,
                     const ggml_tensor *     dst,
                     uint32_t                n) {
    if (n == 0) {
        return true;
    }
    auto d = ggml::gaudi::gaudi_build(l, "ggml_mul_f32_scalar_bcast", { (uint32_t) ((n + 63) / 64) },
                                      ggml::gaudi::in(ggml::gaudi::flat(a)), ggml::gaudi::in(b),
                                      ggml::gaudi::out(ggml::gaudi::flat(dst)));
    d.n_tok = g_graph_n_tok;
    return l.launch(d) == 0;
}

// h1443: dst[i,j] = a[i,j] * b[0,j] over a dense {n, k} f32 and a dense
// {1, k} f32 (the MoE weighted combine's expert-combine multiply: a is the
// {2048, 8, 1} down-projection output, b the {1, 8, 1} router weights).
// Index space {ceil(n/64), k, 1}; each work item is a 64-lane block of one
// column j, whose scalar b[0, j] is loaded once and replicated across the
// lanes. Dispatch selects this body by shape, never by a knob; supports_op's
// gate is the only admission.
bool desc_mul_dim0(ggml::gaudi::launcher & l,
                   const ggml_tensor *     a,
                   const ggml_tensor *     b,
                   const ggml_tensor *     dst,
                   uint32_t                n,
                   uint32_t                k) {
    if (n == 0 || k == 0) {
        return true;
    }
    auto d = ggml::gaudi::gaudi_build(l, "ggml_mul_f32_dim0_bcast", { (uint32_t) ((n + 63) / 64), k, 1 },
                                      ggml::gaudi::in(a), ggml::gaudi::in(b), ggml::gaudi::out(dst));
    d.n_tok = g_graph_n_tok;
    return l.launch(d) == 0;
}

// D7: silu(gate) * up in one launch.
bool desc_swiglu(ggml::gaudi::launcher & l,
                 const ggml_tensor *     gate,
                 const ggml_tensor *     up,
                 const ggml_tensor *     dst,
                 uint32_t                k,
                 uint32_t                rows) {
    auto d  = ggml::gaudi::gaudi_build(l, "ggml_swiglu_f32", { rows }, ggml::gaudi::raw(gate, { k, rows, 0, 0, 0 }),
                                       ggml::gaudi::raw(up, { k, rows, 0, 0, 0 }),
                                       ggml::gaudi::out(dst, { k, rows, 0, 0, 0 }));
    // h1312 Round 2: the FFN swiglu is {ff, T}; rows is T.
    d.n_tok = rows;
    return l.launch(d) == 0;
}

// D7: the contiguous one-axis RMS_NORM. Returns the descriptor because the
// strided twin in the same case shares the hold/launch tail.
ggml::gaudi::gaudi_launch_desc desc_rms_norm(ggml::gaudi::launcher & l,
                                             const ggml_tensor *     a,
                                             const ggml_tensor *     dst,
                                             uint64_t                eps_va,
                                             uint32_t                k,
                                             uint32_t                rows) {
    auto d  = ggml::gaudi::gaudi_build(l, "ggml_rms_norm_f32", { rows }, ggml::gaudi::raw(a, { k, rows, 0, 0, 0 }),
                                       ggml::gaudi::in(ggml::gaudi::raw_va(eps_va, { 1, 0, 0, 0, 0 }, 4)),
                                       ggml::gaudi::out(dst, { k, rows, 0, 0, 0 }));
    // h1312 Round 2: the input carries the token axis (dim1 plain, dim2 head-wise).
    d.n_tok = token_hint(a);
    return d;
}

// qwen3.5 hybrid ladder: dst = src * s over a flattened {N}. Hold-eligible.
// h1443: `kernel` selects the shipped f32-multiply body (ggml::gaudi::
// "ggml_scale_f32", scale_f32_gaudi2.c) or the bit-exact u32-bit body
// ("ggml_scale_f32_exact", scale_f32_exact_gaudi2.c) under the decode knob;
// the descriptor geometry is identical.
bool desc_scale(ggml::gaudi::launcher & l,
                const char *            kernel,
                const ggml_tensor *     dst,
                const ggml_tensor *     a,
                uint64_t                s_va,
                uint64_t                n) {
    auto d = ggml::gaudi::gaudi_build(
        l, kernel, { (uint32_t) ((n + 63) / 64) }, ggml::gaudi::in(ggml::gaudi::flat(a)),
        ggml::gaudi::in(ggml::gaudi::raw_va(s_va, { 1, 0, 0, 0, 0 }, 4)), ggml::gaudi::out(ggml::gaudi::flat(dst)));
    // h1312 Round 2: the delta l2-norm SCALE is head-wise {S, H, T}.
    d.n_tok = token_hint(a);
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// qwen3.5 hybrid ladder: SILU / SIGMOID / SOFTPLUS (one ELF per op). Hold-eligible.
bool desc_unary(ggml::gaudi::launcher & l,
                const char *            kernel,
                const ggml_tensor *     a,
                const ggml_tensor *     dst,
                uint64_t                n) {
    auto d  = ggml::gaudi::gaudi_build(l, kernel, { (uint32_t) ((n + 63) / 64) }, ggml::gaudi::in(ggml::gaudi::flat(a)),
                                       ggml::gaudi::out(ggml::gaudi::flat(dst)));
    // h1312 Round 2: the claimed unaries are the delta tower's; the input
    // carries the token axis (dim1 plain, dim2 head-wise).
    d.n_tok = token_hint(a);
    if (gdn_blk_try_hold(l, dst, d)) {
        return true;
    }
    return l.launch(d) == 0;
}

// P1b: NORMAL-mode f32 rope with the device-side cos/sin table.
bool desc_rope(ggml::gaudi::launcher & l,
               const ggml_tensor *     a,
               const ggml_tensor *     b,
               const ggml_tensor *     dst,
               uint64_t                tab_va,
               uint64_t                af_va,
               uint64_t                dir_va,
               int                     n_dims) {
    auto d = ggml::gaudi::gaudi_build(
        l, "ggml_rope_f32", { (uint32_t) a->ne[1], (uint32_t) a->ne[2], (uint32_t) (n_dims / 64) }, ggml::gaudi::in(a),
        ggml::gaudi::raw(b, { (uint32_t) b->ne[0], 0, 0, 0, 0 }),
        ggml::gaudi::in(ggml::gaudi::raw_va(tab_va, { (uint32_t) (2 * n_dims), 0, 0, 0, 0 }, 4)),
        ggml::gaudi::in(ggml::gaudi::raw_va(af_va, { 1, 0, 0, 0, 0 }, 4)),
        ggml::gaudi::in(ggml::gaudi::raw_va(dir_va, { 256, 0, 0, 0, 0 }, 1)), ggml::gaudi::out(dst));
    // h1312 Round 2: rope is over a {n_rot, n_head, T} view; T is dim2.
    d.n_tok = (uint32_t) a->ne[2];
    return l.launch(d) == 0;
}

// h21/h42: the dense flat f32 copy (the 3-D strided form stays explicit).
bool desc_copy_flat(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * dst, uint64_t n) {
    auto d  = ggml::gaudi::gaudi_build(l, "ggml_copy_f32", { (uint32_t) ((n + 63) / 64), 1, 1 },
                                       ggml::gaudi::in(ggml::gaudi::flat(a)), ggml::gaudi::out(ggml::gaudi::flat(dst)));
    // h1312 Round 2: the flat copy is the recurrent-state plane {N, 1} at every
    // token count, so its own shape cannot tell decode from prefill; carry the
    // graph's count (the state update must fold in decode, not in prefill).
    d.n_tok = g_graph_n_tok;
    return l.launch(d) == 0;
}

// h1443 (port of the h1431 candidate): 2-D strided -> dense f32 copy
// (GGML_OP_CONT, the hyper-connection stream mean's densify). The shipped
// copy_f32 body walks {N0, N1, 1} with explicit element strides, so a 2-D
// view with a dense dim0 and a wider row stride copies element for element:
// one 64-lane block along dim0 per work item, dim1 = rows (1 at decode),
// dim2 = 1. Descriptor form of the CPY conv-state path below, two dims
// instead of three; the form predicate (gaudi-cont-claim.h) proves the
// destination dense, the source dim0 dense, the row stride a whole f32
// element count within uint32, and the src a stream-0 view.
bool desc_copy_2d(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * dst) {
    const uint32_t n0 = (uint32_t) dst->ne[0];
    const uint32_t n1 = (uint32_t) dst->ne[1];
    if (n0 == 0 || n1 == 0) {
        return true;  // zero-sized: no work item (the graph loop skips empty nodes)
    }
    if (a->nb[0] != 4 || dst->nb[0] != 4 || a->nb[1] % 4 != 0) {
        return false;
    }
    const uint32_t s1 = (uint32_t) (a->nb[1] / 4);
    auto d = ggml::gaudi::gaudi_build(
        l, "ggml_copy_f32", { (n0 + 63) / 64, n1, 1 },
        ggml::gaudi::raw(a, { n0, n1, 0, 0, 0 }, { 1, s1, 0, 0, 0 }),
        ggml::gaudi::out(dst, { n0, n1, 0, 0, 0 }, { 1, n0, 0, 0, 0 }));
    // the CONT plane carries the token axis on dim1 (1 at decode)
    d.n_tok = n1;
    return l.launch(d) == 0;
}

// h1441: the attention gate's strided 3-D -> dense 2-D f32 copy
// (GGML_OP_CONT; src/models/qwen4exp.cpp:1336-1340). The shipped copy_f32
// body walks {N0, N1, N2} with EXPLICIT element strides: the source view
// {n_embd_head, n_head, n_tokens} has row stride 2*n_embd_head elements (the
// gate half of every packed Q+gate head) and token stride 2*n_embd_head*n_head;
// the destination is the dense {n_embd_head, n_head, n_tokens} view of the
// 2-D result {n_embd_head*n_head, n_tokens} (strides {1, n_embd_head,
// n_embd_head*n_head}). The predicate cont_attn_claim_refusal admits only
// decode (n_tokens == 1); the 2-D dims are trimmed the same way the other
// strided descriptors are. One work item = one 64-lane block along dim0,
// dim1 = n_head, dim2 = n_tokens.
bool desc_copy_attn_gate(ggml::gaudi::launcher & l, const ggml_tensor * a, const ggml_tensor * dst) {
    const uint32_t n0 = (uint32_t) a->ne[0];
    const uint32_t n1 = (uint32_t) a->ne[1];
    const uint32_t n2 = (uint32_t) a->ne[2];
    if (n0 == 0 || n1 == 0 || n2 == 0) {
        return true;  // zero-sized: no work item (the graph loop skips empty nodes)
    }
    const uint32_t s1 = (uint32_t) (a->nb[1] / 4);
    const uint32_t s2 = n2 > 1 ? (uint32_t) (a->nb[2] / 4) : 0;
    const uint32_t d2 = n2 > 1 ? n2 : 0;
    auto d = ggml::gaudi::gaudi_build(
        l, "ggml_copy_f32", { (n0 + 63) / 64, n1, n2 },
        ggml::gaudi::raw(a, { n0, n1, d2, 0, 0 }, { 1, s1, s2, 0, 0 }),
        ggml::gaudi::out(dst, { n0, n1, d2, 0, 0 }, { 1, n0, d2 != 0 ? n0 * n1 : 0, 0, 0 }));
    d.n_tok = n2;  // the view's dim2 is the token axis (1 at decode)
    return l.launch(d) == 0;
}

// h1441: the fused hyper-connection combine (GGML_OP_DSV4_HC_POST, comb ==
// nullptr). Index space {ceil(n_embd/64), hc, n_tokens}; the operands are the
// dense {n_embd, n_tokens} x, {hc, n_tokens} post, {n_embd, hc, n_tokens}
// residual and dst (in()/out() trim trailing 1s, so the kernel's coordinates
// {base, t} / {h, t} / {base, h, t} stay inside each descriptor's rank).
bool desc_hc_post(ggml::gaudi::launcher & l, const ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const uint32_t      ne       = (uint32_t) x->ne[0];
    const uint32_t      hc       = (uint32_t) residual->ne[1];
    const uint32_t      nt       = (uint32_t) x->ne[1];
    if (ne == 0 || hc == 0 || nt == 0) {
        return true;  // zero-sized: no work item
    }
    auto d = ggml::gaudi::gaudi_build(l, "ggml_dsv4_hc_post_f32", { (ne + 63) / 64, hc, nt },
                                      ggml::gaudi::in(x), ggml::gaudi::in(post), ggml::gaudi::in(residual),
                                      ggml::gaudi::out(dst));
    d.n_tok = nt;  // the token axis is x's dim1 (1 at decode; prefill keeps the full list)
    return l.launch(d) == 0;
}

// h299: the packed conv-state copy (decode form only; opt-in).
//   src: the conv_snap/conv_state_last VIEW, base = concat + one element,
//        declared flat {4C-1, 1, S} (sequence stride 4C)
//   dst: the dense cache row, declared flat {3C, 1, S} (sequence stride 3C)
// One work item = a contiguous 64-lane load (16 channels x 4 taps) plus one
// squeeze store of the 48 kept lanes ((lane & 3) != 3). The host gate below
// proves the view/stride pair, so this helper assumes it.
bool desc_copy_packed(ggml::gaudi::launcher & l,
                      const ggml_tensor *     a,
                      const ggml_tensor *     dst,
                      uint32_t                k1,
                      uint32_t                c,
                      uint32_t                s,
                      uint32_t                es) {
    const uint32_t src_flat = (c - 1) * (uint32_t) (a->nb[1] / es) + k1;  // 4C-1
    const uint32_t dst_flat = k1 * c;                                     // 3C
    const uint32_t items    = (src_flat + 63) / 64;                       // C/16
    if (items == 0 || (uint64_t) items * 48 != dst_flat) {
        return false;
    }

    ggml::gaudi::gaudi_launch_desc d = {};
    // h332/h347: the kernel-name seam. Empty/unset selects the DEFAULT body;
    // GGML_GAUDI_CPY_PACKED_KERNEL (non-empty) selects an A/B ELF by name, the
    // same form as the GDN/FA seams. h347 flips the default to the h341-exact
    // SQZ body (0/30720 at C=10240, 42.96 us). The shipped dead-store body
    // (h325 proved it writes nothing) stays reachable by name as the A/B
    // control: GGML_GAUDI_CPY_PACKED_KERNEL=ggml_copy_packed_f32. The value is
    // read once in the knob table; this sits on the per-dispatch path.
    // h440: the name is validated against the flat-view plane. Only the two
    // copy_packed bodies implement the 1-in/1-out {4C-1} -> {3C} form; a
    // generic copy named here would read the view as {k1, c} and store the
    // wrong extent, so it is refused to the shipped body.
    // The kernel name and its refusal warning are resolved once in the knob
    // table; this sits on the per-dispatch path.
    d.kernel_name                    = ops_knobs::instance().cpy_packed_kernel();
    d.index_space[0]                 = items;  // 640 at C = 10240
    d.index_space[1]                 = 1;
    d.index_space[2]                 = s;

    d.tensors[0]            = gaudi_tensor_view(a, l.device_fd());
    d.tensors[0].dims[0]    = src_flat;
    d.tensors[0].dims[1]    = 1;
    d.tensors[0].dims[2]    = s > 1 ? s : 0;
    d.tensors[0].strides[0] = 1;
    d.tensors[0].strides[1] = 1;                                       // size-1 dim: inert, never advances
    d.tensors[0].strides[2] = s > 1 ? (uint32_t) (a->nb[2] / es) : 0;  // == 4C

    d.tensors[1]            = gaudi_tensor_view(dst, l.device_fd());
    d.tensors[1].dims[0]    = dst_flat;
    d.tensors[1].dims[1]    = 1;
    d.tensors[1].dims[2]    = s > 1 ? s : 0;
    d.tensors[1].strides[0] = 1;
    d.tensors[1].strides[1] = 1;
    // the admitted destination is the 2-D {3C, S} view (delta-net-base
    // build_conv_state), so its sequence axis is dim1 and nb[1] == 3C * es.
    d.tensors[1].strides[2] = s > 1 ? (uint32_t) (dst->nb[1] / es) : 0;  // == 3C

    d.n_inputs  = 1;
    d.n_outputs = 1;
    // h1312 Round 2: decode-only packed conv-state copy; carry the graph count.
    d.n_tok     = g_graph_n_tok;
    return l.launch(d) == 0;
}

// P1b: the KV-cache write. dst's descriptor is the cache plane itself.
//
// h1418: a padded destination (row stride > row bytes; the Qwen4 indexer
// cache stores key | pooled key side by side, so the pooled view is the
// second half of a 256-element row) must carry explicit element strides.
// gaudi_tensor_view() leaves strides zero (dense FCD walk), which would
// make the launcher emit row stride = width and write each row into the
// neighbouring plane. make_tensor_strided() takes the stride array
// verbatim, so strides[0] = 1 must be set too (a zero would fold all 128
// lanes onto element 0). The decision is layout-only; the claim gates the
// padded form behind GGML_GAUDI_SET_ROWS_STRIDED.
bool desc_set_rows(ggml::gaudi::launcher & l,
                   const ggml_tensor *     dst,
                   const ggml_tensor *     rows,
                   const ggml_tensor *     idx,
                   uint32_t                nc,
                   uint32_t                nr) {
    auto d  = ggml::gaudi::gaudi_build(l, dst->type == GGML_TYPE_F16 ? "ggml_set_rows_f16" : "ggml_set_rows_f32",
                                       { dst->type == GGML_TYPE_F16 ? (nc + 127) / 128 : (nc + 63) / 64, nr },
                                       ggml::gaudi::in(rows),
                                       ggml::gaudi::raw(idx, { 2 * nr, 0, 0, 0, 0 }),  // i64 indices as i32 pairs
                                       ggml::gaudi::out(dst));
    if (dst->nb[1] != ggml_row_size(dst->type, dst->ne[0])) {
        const uint32_t es = (uint32_t) ggml_element_size(dst);
        d.tensors[2].strides[0] = 1;
        d.tensors[2].strides[1] = (uint32_t) (dst->nb[1] / es);
    }
    // h1312 Round 2: the KV rows to store are {D, T}; nr is the token count.
    d.n_tok = nr;
    return l.launch(d) == 0;
}

// K22: the split-K partial sum. Returns the descriptor: the caller logs
// index_space[0] before it launches.
ggml::gaudi::gaudi_launch_desc desc_reduce_splitk(ggml::gaudi::launcher & l,
                                                  uint64_t                partials_va,
                                                  uint32_t                n,
                                                  uint32_t                split_s,
                                                  uint32_t                n_tok,
                                                  const ggml_tensor *     dst) {
    auto d  = ggml::gaudi::gaudi_build(l, "ggml_reduce_splitk", { (uint32_t) ((n + 63) / 64), n_tok },
                                       ggml::gaudi::in(ggml::gaudi::raw_va(partials_va, { n, split_s, n_tok, 0, 0 }, 4)),
                                       ggml::gaudi::out(dst), ggml::gaudi::hint(24));
    // h1312 Round 2: split-K is the batched prefill path; carry its token count.
    d.n_tok = n_tok;
    return d;
}

// h133: the f16 prefill GEMM's activation cast.
bool desc_cast_f32_f16(ggml::gaudi::launcher & l, const ggml_tensor * x, uint64_t x16_va, uint32_t k, uint32_t n_tok) {
    auto d  = ggml::gaudi::gaudi_build(l, "ggml_cast_f32_to_f16", { (k + 127) / 128, n_tok }, ggml::gaudi::in(x),
                                       ggml::gaudi::out(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)));
    d.n_tok = n_tok;  // h1312 Round 2
    return l.launch(d) == 0;
}

// h1422 Job 2: the cast body by name (GGML_GAUDI_CAST_BODY, read once).
// "unroll" selects the two-group f32->bf16 body and the four-chain f16->f32
// widen; "shipped" keeps the one-group / one-line bodies.
static const char * cast_f32_bf16_kernel() {
    return ops_knobs::instance().cast_unroll() ? "ggml_cast_f32_to_bf16_u2" : "ggml_cast_f32_to_bf16";
}

// h721: the device-side f16->f32 widen of the MME's C plane -- replaces the
// seam's host d2h + widen + h2d. `c16_va` is the fp16 C in device scratch;
// `dst` is the f32 MUL_MAT output.
// h726: a dim0=64 view (64 x ceil(n/64) x n_tok) so the f16 line reads
// LINEARLY -- the 128-lane form de-interleaved against a linear f32 store.
bool desc_cast_f16_to_f32(ggml::gaudi::launcher & l,
                          uint64_t                c16_va,
                          uint64_t                d32_va,
                          uint32_t                n,
                          uint32_t                n_tok,
                          uint32_t                parts_hint = 0,
                          uint32_t                tpc_offset = 0,
                          uint32_t                parts_cap  = 0) {
    const uint32_t nb    = (n + 63) / 64;
    const bool     unrol = ops_knobs::instance().cast_unroll();
    auto           d     = ggml::gaudi::gaudi_build(l,
                                                    unrol ? "ggml_cast_f16_to_f32_u4" : "ggml_cast_f16_to_f32",
                                                    { unrol ? (nb + 3u) / 4u : nb, n_tok },
                                                    ggml::gaudi::in(ggml::gaudi::raw_va(c16_va, { 64, nb, n_tok, 0, 0 }, 2)),
                                                    ggml::gaudi::out(ggml::gaudi::raw_va(d32_va, { 64, nb, n_tok, 0, 0 }, 4)));
    d.n_tok           = n_tok;       // h1312 Round 2
    d.parts_hint      = parts_hint;  // h1337 Item 3: one engine under MME_IN_PASS
    d.tpc_offset      = tpc_offset;
    if (parts_cap != 0 && d.parts_hint == 0) {
        d.parts_hint = parts_cap;
    }
    return l.launch(d) == 0;
}

// h1391 Item 2: the strip-aware C widen+store — a strip MME's fp16 C lands
// bit-exact in the final f32 dst at dst[row0 + r + tok*N] for every strip.
//   c16_va : the strip C, fp16 {strip_n, n_tok}, token stride strip_n (the
//            MME plan's y view {n = strip_n, m = n_tok}, strides {1, strip_n});
//            the shipped full-op widen's dense {64, nb, n_tok} view equals this
//            token stride only when strip_n % 64 == 0.
//   dst_va : the full f32 {N, n_tok} plane, token stride N.
// The shipped ggml_cast_f16_to_f32 body already walks {64, nb, n_tok} and
// stores at the same coordinate through EACH operand's own descriptor, so no
// new ELF is needed (and no launcher change): the tensor unit honours explicit
// element strides (make_tensor_strided; gdn_blk_strided / desc_copy_packed use
// the same mechanism). Here the src view declares strides {1, 64, strip_n} and
// the dst view declares strides {1, 64, N} with its base shifted by row0*4 B,
// so one 64-lane store writes exactly dst[row0 + b*64 .. +64) of one token.
// Gate (until the card settles the widen's stride assumption): strip_n % 64
// == 0, which makes nb = strip_n/64 and 64*nb == strip_n; row0 % 64 == 0
// keeps the shifted dst base 256-B aligned; the strip must lie inside N.
bool desc_cast_f16_to_f32_strip(ggml::gaudi::launcher & l,
                                uint64_t                c16_va,
                                uint64_t                dst_va,
                                uint32_t                row0,
                                uint32_t                strip_n,
                                uint32_t                n,
                                uint32_t                n_tok,
                                uint32_t                parts_hint = 0) {
    if (c16_va == 0 || dst_va == 0 || strip_n == 0 || n_tok == 0 || (strip_n % 64u) != 0 ||
        (row0 % 64u) != 0 || row0 > n || strip_n > n - row0) {
        return false;
    }
    const uint32_t                  nb    = strip_n / 64u;
    const bool                      unrol = ops_knobs::instance().cast_unroll();
    ggml::gaudi::gaudi_launch_desc d      = {};
    d.kernel_name                         = unrol ? "ggml_cast_f16_to_f32_u4" : "ggml_cast_f16_to_f32";
    d.index_space[0]                      = unrol ? (nb + 3u) / 4u : nb;
    d.index_space[1]                      = n_tok;
    d.n_inputs                        = 1;
    d.n_outputs                       = 1;
    d.n_tok                           = n_tok;
    d.parts_hint                      = parts_hint;
    // h1394: the strip chain orders the store through the MME fence packet; the
    // strided dst view would make the launcher's dense range scan report a false
    // overlap, so the strip op declares its ordering.
    d.deps_declared                   = true;
    // src: the strip C fp16 {64, nb, n_tok}, element strides {1, 64, strip_n}
    d.tensors[0].device_addr  = c16_va;
    d.tensors[0].dims[0]      = 64;
    d.tensors[0].dims[1]      = nb;
    d.tensors[0].dims[2]      = n_tok;
    d.tensors[0].element_size = 2;
    d.tensors[0].strides[0]   = 1;
    d.tensors[0].strides[1]   = 64;
    d.tensors[0].strides[2]   = strip_n;
    // dst: full-N f32 {64, nb, n_tok}, strides {1, 64, N}, base + row0*4 B
    d.tensors[1].device_addr  = dst_va + (uint64_t) row0 * 4u;
    d.tensors[1].dims[0]      = 64;
    d.tensors[1].dims[1]      = nb;
    d.tensors[1].dims[2]      = n_tok;
    d.tensors[1].element_size = 4;
    d.tensors[1].strides[0]   = 1;
    d.tensors[1].strides[1]   = 64;
    d.tensors[1].strides[2]   = n;
    return l.launch(d) == 0;
}

// h133: the f16 prefill GEMM proper (repacked N-fastest weight).
bool desc_gemm_f16_wide_tok(ggml::gaudi::launcher & l,
                            uint64_t                x16_va,
                            uint64_t                w16_va,
                            const ggml_tensor *     dst,
                            uint32_t                k,
                            uint32_t                n_tok,
                            uint32_t                n) {
    auto d  = ggml::gaudi::gaudi_build(l, "ggml_gemm_f16_wide_tok", { n / 128, n_tok / 8 },
                                       ggml::gaudi::in(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)),
                                       ggml::gaudi::in(ggml::gaudi::raw_va(w16_va, { n, k, 0, 0, 0 }, 2)),
                                       ggml::gaudi::out(dst));
    d.n_tok = n_tok;  // h1312 Round 2
    return l.launch(d) == 0;
}

// K3/K15: cast the f32 activation once into scratch (f16 or bf16 body).
bool desc_cast_wide_act(ggml::gaudi::launcher & l,
                        const char *            kernel,
                        const ggml_tensor *     x,
                        uint64_t                x16_va,
                        uint32_t                k,
                        uint32_t                n_tok,
                        uint32_t                parts_hint = 0,
                        uint32_t                tpc_offset = 0,
                        uint32_t                parts_cap  = 0,
                        bool                    stage_host_act = false) {
    // h1422 Job 2: the one-kernel cast bodies; the unrolled u2 body owns
    // ceil(K/256) items (two 128-element groups per work item).
    const uint32_t cast_items = std::strcmp(kernel, "ggml_cast_f32_to_bf16_u2") == 0 ? (k + 255) / 256 : (k + 127) / 128;
    // h1493 (Phase 3 Item 2) + h1493 stage fix: host-buffer activation staging,
    // STRICT OPT-IN and DEFAULT OFF (GGML_GAUDI_HOST_ACT_STAGE=1 only), scoped
    // to the Q8 strip A-cast (only that call site passes stage_host_act=true;
    // every other caller of this helper keeps the original body). A large
    // contiguous f32 activation living in a host buffer is read by the TPC over
    // the mapped host VA (the slow PCIe path); the guard copies it once into
    // device scratch with one blocking h2d and points the cast's input
    // descriptor at that HBM scratch, so the cast itself reads HBM (rung: 3.47x
    // on 12.6 MB, 100 % bit-exact). The copy is recorded for L10 replay
    // (pass_cache_note_h2d) so a prepared-pass hit refreshes the scratch from
    // the live host source. Knob OFF (the default), stage_host_act=false, or
    // any failed guard executes the original body below unchanged.
    if (stage_host_act && ops_knobs::instance().host_act_stage()) {
        const size_t bytes = (size_t) k * (size_t) n_tok * sizeof(float);
        const int    fd    = l.device_fd();
        if (x != nullptr && x->buffer != nullptr && x->type == GGML_TYPE_F32 &&
            ggml_backend_buffer_is_host(x->buffer) && bytes >= ggml::gaudi::kHostActStageMinBytes &&
            l.real_device() && fd >= 0 && x->data != nullptr && x->ne[0] == (int64_t) k &&
            x->ne[1] == (int64_t) n_tok && x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x)) {
            const uint64_t stage_va = l.host_act_stage_slot(bytes);
            if (stage_va != 0) {
                // h1493 stage fix: the producer of a host-buffer activation can
                // be a Gaudi-claimed MUL in the SAME open pass as this cast
                // (e.g. the gated-norm mul before o_proj), which has NOT run at
                // graph-build time, and a previous pass may still be reading
                // the stage slot (WAR) or writing the host source (RAW). The
                // old range-drain saw only already-submitted passes, copied
                // stale host bytes, and never flushed the open producer pass.
                // synchronize() submits the open pass AND drains every pending
                // pass, so BOTH the producer write and the slot's previous
                // reader have retired before copy_h2d reads host memory.
                if (l.flush_pass() != 0 || l.synchronize() != 0) {
                    // A failed drain must not stage from a possibly-stale host
                    // buffer; fall through to the original direct-cast body.
                } else if (ggml::gaudi::gaudi_session_copy_h2d(fd, stage_va, x->data, bytes)) {
                    // Record the copy AFTER synchronize(): the flushed producer
                    // pass has advanced the staged-pass count to this cast's own
                    // ordinal p, so the L10 replay re-issues the copy before
                    // pass p (the cast's pass).
                    l.pass_cache_note_h2d(stage_va, (uint64_t) (uintptr_t) x->data, (uint64_t) bytes);
                    // The cast's input descriptor is the staged HBM scratch with
                    // the same shape in(x) would emit for a contiguous {k,
                    // n_tok} f32 tensor (in() trims a trailing extent-1 dim to
                    // 0; raw_va carries no strides, like the trim view).
                    auto d = ggml::gaudi::gaudi_build(
                        l, kernel, { cast_items, n_tok },
                        ggml::gaudi::in(ggml::gaudi::raw_va(
                            stage_va, { k, n_tok > 1 ? n_tok : 0u, 0u, 0u, 0u }, 4)),
                        ggml::gaudi::out(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)));
                    d.n_tok      = n_tok;       // h1312 Round 2
                    d.parts_hint = parts_hint;  // h1337 Item 3: one engine under MME_IN_PASS
                    d.tpc_offset = tpc_offset;
                    if (parts_cap != 0 && d.parts_hint == 0) {
                        d.parts_hint = parts_cap;
                    }
                    return l.launch(d) == 0;
                }
            }
        }
    }
    auto d       = ggml::gaudi::gaudi_build(l, kernel, { cast_items, n_tok }, ggml::gaudi::in(x),
                                            ggml::gaudi::out(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)));
    d.n_tok      = n_tok;       // h1312 Round 2
    d.parts_hint = parts_hint;  // h1337 Item 3: one engine under MME_IN_PASS
    d.tpc_offset = tpc_offset;
    if (parts_cap != 0 && d.parts_hint == 0) {
        d.parts_hint = parts_cap;
    }
    return l.launch(d) == 0;
}

// K3/K15: the 16-bit-activation GEMV (2 loads per MAC group).
bool desc_gemv_wide_act(ggml::gaudi::launcher & l,
                        const char *            kernel,
                        uint64_t                x16_va,
                        const ggml_tensor *     w,
                        const ggml_tensor *     dst,
                        uint32_t                k,
                        uint32_t                n_tok,
                        uint32_t                n,
                        uint32_t                tpc_offset    = 0,
                        uint32_t                parts_cap     = 0,
                        uint32_t                rows_per_item = 1) {
    // h1422: the rows-per-item bodies (r2/r6) own ceil(N/R) items;
    // the one-row f16a body keeps N items (rows_per_item == 1).
    const uint32_t items = rows_per_item <= 1 ? n : (n + rows_per_item - 1) / rows_per_item;
    auto d  = ggml::gaudi::gaudi_build(l, kernel, { items },
                                       ggml::gaudi::in(ggml::gaudi::raw_va(x16_va, { k, n_tok, 0, 0, 0 }, 2)),
                                       ggml::gaudi::in(w), ggml::gaudi::out(dst));
    d.n_tok      = n_tok;  // h1312 Round 2
    d.tpc_offset = tpc_offset;
    if (parts_cap != 0) {
        d.parts_hint = parts_cap;
    }
    return l.launch(d) == 0;
}

// H4 Phase 4 / D1: the 16-bit-weight upconvert GEMV. F16 only now: the BF16
// upconvert body was removed (BF16 always takes cast + wide-act r2/r6).
bool desc_gemv_upconvert(ggml::gaudi::launcher & l,
                         const char *            kernel,
                         const ggml_tensor *     x,
                         const ggml_tensor *     w,
                         const ggml_tensor *     dst,
                         uint32_t                n,
                         uint32_t                rows_per_item = 1) {
    const uint32_t items = rows_per_item <= 1 ? n : (n + rows_per_item - 1) / rows_per_item;
    auto d  = ggml::gaudi::gaudi_build(l, kernel, { items }, ggml::gaudi::in(x), ggml::gaudi::in(w),
                                       ggml::gaudi::out(dst));
    // h1312 Round 2: a GEMV's activation is {K, n_tok}; this body is decode-only.
    d.n_tok = x != nullptr ? (uint32_t) x->ne[1] : 0;
    return l.launch(d) == 0;
}

// h73 item 0: the f32 token-tile GEMV (kernel chosen by the caller's env seam).
bool desc_gemv_f32_tok(ggml::gaudi::launcher & l,
                       const char *            kernel,
                       const ggml_tensor *     x,
                       const ggml_tensor *     w,
                       const ggml_tensor *     dst,
                       uint32_t                n,
                       uint32_t                n_tok) {
    auto d  = ggml::gaudi::gaudi_build(l, kernel, { n, n_tok }, ggml::gaudi::in(x), ggml::gaudi::in(w),
                                       ggml::gaudi::out(dst));
    d.n_tok = n_tok;  // h1312 Round 2
    return l.launch(d) == 0;
}

// the strided operand view the GDN dispatch already uses (padded q/k/v rows)
ggml::gaudi::gaudi_tensor_view gdn_blk_strided(const ggml_tensor * t, uint32_t d0, uint32_t d1, uint32_t d2, int fd) {
    ggml::gaudi::gaudi_tensor_view view = {};
    view.device_addr                    = gaudi_tensor_addr(t, fd);
    view.element_size                   = 4;
    view.dims[0]                        = d0;
    view.dims[1]                        = d1;
    view.dims[2]                        = d2 > 1 ? d2 : 0;
    view.strides[0]                     = 1;
    view.strides[1]                     = (uint32_t) (t->nb[1] / 4);
    view.strides[2]                     = (uint32_t) (t->nb[2] / 4);
    return view;
}

// Build the block descriptor. attn_va/state_va decide where the two outputs
// land (the GDN's own dst areas, or scratch for the check).
ggml::gaudi::gaudi_launch_desc gdn_blk_desc(ggml::gaudi::launcher &             l,
                                            uint64_t                            attn_va,
                                            uint64_t                            state_va,
                                            uint32_t                            sv,
                                            uint32_t                            hv,
                                            uint32_t                            nt,
                                            ggml::gaudi::gaudi_dispatch_state & state) {
    const int                      fd    = l.device_fd();
    ggml::gaudi::gaudi_launch_desc d     = {};
    // h401: the fused body is a drop-in on this descriptor. Its row loop is
    // the shipped 4-row x2-reduce form at GDN_ROW_BLOCKS 2, so its item grid
    // is hv*2; the block body keeps its 8 row blocks.
    const bool                     fused = gdn_fused_body();
    d.kernel_name                        = fused ? "ggml_gated_delta_net_f32_fused" : "ggml_gdn_block_f32";
    d.index_space[0]                     = hv * (fused ? 2u : 8u);  // GDN_ROW_BLOCKS
    d.tensors[0]                         = gdn_blk_strided(gdn_blk.q_pre, sv, (uint32_t) gdn_blk.q_pre->ne[1], nt, fd);
    d.tensors[1]                         = gdn_blk_strided(gdn_blk.k_pre, sv, (uint32_t) gdn_blk.k_pre->ne[1], nt, fd);
    d.tensors[2]                         = gdn_blk_strided(gdn_blk.v, sv, hv, nt, fd);
    // h39: the gates are already computed by the tower's own launches; the
    // block reads them exactly as gated_delta_net_f32 does ({1, H, T}).
    d.tensors[3]                         = gdn_blk_strided(gdn_blk.beta, 1, hv, nt, fd);
    d.tensors[4]                         = gdn_blk_strided(gdn_blk.gate, 1, hv, nt, fd);
    d.tensors[5]                         = gaudi_tensor_view(gdn_blk.s_in, fd);
    // the SCALE factor the block applies itself; the outputs come last because
    // the launcher's dependency tracker reads [n_inputs, n_inputs+n_outputs) as
    // the writes.
    d.tensors[6]                         = {
        ggml::gaudi::gaudi_scalar_f32(state, fd, gdn_blk.inv_n), { 1, 0, 0, 0, 0 },
           4, {}
    };
    // flat attn, same reason as the GDN case (partial store honours dim0 only)
    d.tensors[7] = {
        attn_va, { sv * hv * nt, 0, 0, 0, 0 },
         4, {}
    };
    d.tensors[8] = {
        state_va, { sv, sv, hv, 0, 0 },
         4, {}
    };
    d.n_inputs  = 7;
    d.n_outputs = 2;
    // h1312 Round 2: the block fires only at nt == 1 (gdn_blk_fire's gate).
    d.n_tok     = nt;
    return d;
}

// Fire the block in place of the GDN launch: it writes the GDN's attn and state
// areas exactly where the recurrence kernel would, so the state CPY runs
// unchanged. Returns true when the block replaced the launch; on false the
// caller replays the held chain and dispatches the GDN normally.
bool gdn_blk_fire(ggml::gaudi::launcher &                l,
                  const ggml_tensor *                    gdn_dst,
                  const ggml::gaudi::gaudi_launch_desc & gdn_d,
                  ggml::gaudi::gaudi_dispatch_state &    state) {
    GDN_BLK_TRACE("FIRE attempt nq%d nk%d beta%d gate%d\n", (int) gdn_blk.got_norm[0], (int) gdn_blk.got_norm[1],
                  (int) (gdn_dst->src[4] != nullptr), (int) (gdn_dst->src[3] != nullptr));
    if (!gdn_blk.armed || !gdn_blk.got_norm[0] || !gdn_blk.got_norm[1] || gdn_blk.q_pre == nullptr ||
        gdn_blk.k_pre == nullptr || gdn_dst->src[3] == nullptr || gdn_dst->src[4] == nullptr) {
        return false;
    }
    // h41: the delta-net builder is the only thing that lists the pre-SCALE
    // norms as the GDN's src[6]/src[7], which is what keeps their buffers
    // alive past the held SCALE launches (ggml frees a tensor at its last
    // consumer). That gaudi-specific hook was reverted to keep framework
    // source clean, so the block must refuse unless the liveness contract is
    // actually present -- otherwise it reads buffers ggml already freed.
    if (gdn_dst->src[6] != gdn_blk.q_pre || gdn_dst->src[7] != gdn_blk.k_pre) {
        return false;
    }
    // h39: the block reads the tower's own gate outputs, so their layout is
    // the GDN's contract: {1, H_v, T}. A per-dimension gate (KDA) is not a
    // scalar and is not this kernel. Both must be plain contiguous planes --
    // the descriptor strides are the tensor's own nb[].
    const ggml_tensor * g  = gdn_dst->src[3];
    const ggml_tensor * b  = gdn_dst->src[4];
    const uint32_t      sv = (uint32_t) gdn_blk.s_in->ne[0];
    const uint32_t      hv = (uint32_t) gdn_blk.v->ne[1];
    const uint32_t      nt = (uint32_t) gdn_blk.v->ne[2];
    if (g->ne[0] != 1 || b->ne[0] != 1 || g->ne[1] != hv || b->ne[1] != hv || g->ne[2] != nt || b->ne[2] != nt ||
        g->ne[3] != 1 || b->ne[3] != 1 || !ggml_is_contiguous(g) || !ggml_is_contiguous(b)) {
        return false;
    }
    gdn_blk.beta = b;
    gdn_blk.gate = g;
    if ((sv != 64 && sv != 128) || hv == 0 || nt == 0 || gdn_blk.v->ne[3] != 1 || gdn_dst->ne[3] != 1) {
        return false;  // the kernel's shape contract (single sequence)
    }
    // h400: the block body (8 row blocks, 2-row loop) is bit-exact at nt == 1
    // (720/720 nodes on the 27B) but not at nt > 1 (69 of 240 multi-token nodes
    // differ from the unfused chain; state max |d| 0.514 at nt=2). The removed
    // SCALE launches the block targets are the decode tower's, so the block is
    // decode-only until the multi-token body matches.
    //
    // h401: the 4-row fused body was tested at nt>1 with this gate lifted
    // (GGML_GAUDI_GDN_BLOCK_CHECK): exact at nt=1 (720/720), 7 (48/48) and 42
    // (48/48) but NOT at nt=2 (34/96 nodes) or nt=4 (2/48) -- the failing rows
    // are token-1-only and the bad row/head masks vary run to run and differ
    // from h400's block run on the same nodes, i.e. the known small-nt TPC
    // data-cache signature, not a deterministic arithmetic difference. The
    // in-run check is the gate, so the fused body keeps the same nt == 1 gate
    // as the block: it is a DECODE body.
    if (nt != 1) {
        return false;
    }
    const int fd = l.device_fd();
    if (fd < 0 || (!l.real_device() && gdn_block_check() == 0)) {
        return false;  // the mock has no block body
    }

    if (gdn_block_check() != 0) {
        static bool once = false;
        if (!once) {
            once        = true;
            float rq[4] = {}, rk[4] = {}, rv[4] = {}, rb[4] = {}, rg[4] = {};
            l.read_bytes(gaudi_tensor_addr(gdn_blk.q_pre, fd), rq, sizeof(rq));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.k_pre, fd), rk, sizeof(rk));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.v, fd), rv, sizeof(rv));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.beta, fd), rb, sizeof(rb));
            l.read_bytes(gaudi_tensor_addr(gdn_blk.gate, fd), rg, sizeof(rg));
            fprintf(stderr, "[gaudi-gdnblk] ops q %.4g %.4g | k %.4g %.4g | v %.4g %.4g | beta %.4g | gate %.4g\n",
                    (double) rq[0], (double) rq[1], (double) rk[0], (double) rk[1], (double) rv[0], (double) rv[1],
                    (double) rb[0], (double) rg[0]);
            // h37: is the graph carrying the tower's raw projections as the
            // GDN's own srcs (the liveness fix), and are they the very tensors
            // the held ops resolved? h39 keeps only src6/7 (the pre-SCALE
            // norms); the gates are the GDN's own src3/4.
            fprintf(stderr,
                    "[gaudi-gdnblk] liveness: gdn src6..7 %p %p | q_pre %p k_pre %p | match %d%d | "
                    "gates gdn src3/4 beta %d gate %d\n",
                    (const void *) gdn_dst->src[6], (const void *) gdn_dst->src[7], (const void *) gdn_blk.q_pre,
                    (const void *) gdn_blk.k_pre, (int) (gdn_dst->src[6] == gdn_blk.q_pre),
                    (int) (gdn_dst->src[7] == gdn_blk.k_pre), (int) (gdn_dst->src[4] == gdn_blk.beta),
                    (int) (gdn_dst->src[3] == gdn_blk.gate));
        }
    }
    const uint64_t attn_va  = gaudi_tensor_addr(gdn_dst, fd);
    const size_t   attn_b   = (size_t) sv * hv * nt * 4;
    const uint64_t state_va = attn_va + attn_b;  // where the GDN's state sits
    const size_t   state_b  = (size_t) sv * sv * hv * 4;

    const int check = gdn_block_check();
    if (check == 0) {
        if (l.launch(gdn_blk_desc(l, attn_va, state_va, sv, hv, nt, state)) != 0) {
            return false;
        }
        GDN_BLK_TRACE("FIRED %s\n", gdn_name(gdn_dst));
        gdn_blk = gdn_blk_state{};  // the held launches are dead: the block is the GDN
        return true;
    }

    // ---- the in-run comparison (the d4chk pattern) -------------------------
    // Both arms run on the same bytes in the same pass: the block into one
    // scratch pool, the unfused chain (the held launches + the GDN) into its
    // real tensors. Then compare bitwise and let the shipped path produce the
    // graph's result.
    const uint64_t pool = l.scratch(attn_b + state_b + 0x10000);
    if (pool == 0) {
        return false;
    }
    const uint64_t                       sa  = pool;
    const uint64_t                       ss  = pool + ((attn_b + 63) & ~(size_t) 63);
    const ggml::gaudi::gaudi_launch_desc blk = gdn_blk_desc(l, sa, ss, sv, hv, nt, state);
    {
        static bool once = false;
        if (!once) {
            once = true;
            for (int i = 0; i < 10; i++) {
                const ggml::gaudi::gaudi_tensor_view & v = blk.tensors[i];
                fprintf(stderr,
                        "[gaudi-gdnblk] desc %d: addr 0x%llx dims {%u,%u,%u,%u} es %u "
                        "strides {%u,%u,%u} %s\n",
                        i, (unsigned long long) v.device_addr, v.dims[0], v.dims[1], v.dims[2], v.dims[3],
                        v.element_size, v.strides[0], v.strides[1], v.strides[2],
                        i < (int) blk.n_inputs ? "in" : "out");
            }
            fprintf(stderr, "[gaudi-gdnblk] desc index_space %u  sv %u hv %u nt %u\n", blk.index_space[0], sv, hv, nt);
        }
    }
    if (check == 2) {
        l.synchronize();
    }
    const bool ok_blk = l.launch(blk) == 0;
    for (int i = 0; i < gdn_blk.n_held; i++) {
        l.launch(gdn_blk.held[i]);
    }
    const bool ok_ref = l.launch(gdn_d) == 0;
    if (!ok_blk || !ok_ref || l.synchronize() != 0) {
        gdn_blk = gdn_blk_state{};
        return false;
    }

    std::vector<float> ra(attn_b / 4), rb(attn_b / 4), sblk(state_b / 4), sref(state_b / 4);
    l.read_bytes(sa, ra.data(), attn_b);
    ggml_backend_tensor_get(gdn_dst, rb.data(), 0, attn_b);
    l.read_bytes(ss, sblk.data(), state_b);
    ggml_backend_tensor_get(gdn_dst, sref.data(), attn_b, state_b);  // state sits after attn

    auto cmp = [](const std::vector<float> & x, const std::vector<float> & y) {
        size_t bad = 0;
        float  mx  = 0.0f;
        for (size_t i = 0; i < x.size(); i++) {
            if (memcmp(&x[i], &y[i], sizeof(float)) != 0) {
                bad++;
                const float dd = fabsf(x[i] - y[i]);
                if (dd > mx) {
                    mx = dd;
                }
            }
        }
        return std::make_pair(bad, mx);
    };
    const auto ca = cmp(ra, rb);
    const auto cs = cmp(sblk, sref);
    fprintf(stderr, "[gaudi-gdnblk] %s nt %u: attn bad %zu/%zu max %.3g | state bad %zu/%zu max %.3g\n",
            gdn_name(gdn_dst), nt, ca.first, ra.size(), (double) ca.second, cs.first, sblk.size(), (double) cs.second);
    // h40: one compact line per block. The two VAs rule out the only way an
    // "exact" block can be an artifact (the scratch aliasing the reference's
    // own state area, which would make the comparison compare a buffer with
    // itself); the exact flag makes the per-nt statistics greppable.
    fprintf(stderr,
            "[gaudi-gdnblk] blk nt %u scratch 0x%llx refstate 0x%llx s_in 0x%llx attn_b %zu "
            "exact %d %d\n",
            nt, (unsigned long long) ss, (unsigned long long) state_va,
            (unsigned long long) gaudi_tensor_addr(gdn_blk.s_in, fd), attn_b, (int) (ca.first == 0),
            (int) (cs.first == 0));
    fprintf(stderr, "[gaudi-gdnblk]   inv_n %.6g attn %.6g %.6g %.6g %.6g | ref %.6g %.6g %.6g %.6g\n",
            (double) gdn_blk.inv_n, (double) ra[0], (double) ra[1], (double) ra[2], (double) ra[3], (double) rb[0],
            (double) rb[1], (double) rb[2], (double) rb[3]);
    {
        size_t fi = ra.size();
        for (size_t i = 0; i < ra.size(); i++) {
            if (memcmp(&ra[i], &rb[i], sizeof(float)) != 0) {
                fi = i;
                break;
            }
        }
        if (fi < ra.size()) {
            const size_t j = fi % sv, h2 = (fi / sv) % hv, t2 = fi / ((size_t) sv * hv);
            fprintf(stderr, "[gaudi-gdnblk]   first attn mismatch i %zu (j %zu h %zu t %zu): blk %.6g ref %.6g\n", fi,
                    j, h2, t2, (double) ra[fi], (double) rb[fi]);
        }
        size_t fs = sblk.size();
        for (size_t i = 0; i < sblk.size(); i++) {
            if (memcmp(&sblk[i], &sref[i], sizeof(float)) != 0) {
                fs = i;
                break;
            }
        }
        if (fs < sblk.size()) {
            const size_t i0 = fs % sv, j0 = (fs / sv) % sv, h0 = fs / ((size_t) sv * sv);
            fprintf(stderr, "[gaudi-gdnblk]   first state mismatch i %zu (dim0 %zu row %zu h %zu): blk %.6g ref %.6g\n",
                    fs, i0, j0, h0, (double) sblk[fs], (double) sref[fs]);
        }
        // h39: which HEADS and which ROW BLOCKS are damaged. A count alone
        // (e.g. always 24 of 48 heads) says nothing about the shape; these
        // masks do, and they are what turned "the block is wrong" into "the
        // block reads back what it wrote".
        if (ca.first != 0 || cs.first != 0) {
            static int masks_shown = 0;
            if (masks_shown < 3) {
                masks_shown++;
                std::vector<uint32_t> mh(hv > 64 ? 64 : ((size_t) hv) + 1, 0), mrow((sv + 31) / 32, 0);
                size_t                nb_head = 0, nb_row = 0;
                for (size_t i = 0; i < ra.size(); i++) {
                    if (memcmp(&ra[i], &rb[i], sizeof(float)) == 0) {
                        continue;
                    }
                    const size_t hh = (i / sv) % hv;
                    if (hh < mh.size() * 32) {
                        if ((mh[hh >> 5] & (1u << (hh & 31))) == 0) {
                            nb_head++;
                        }
                        mh[hh >> 5] |= 1u << (hh & 31);
                    }
                }
                for (size_t i = 0; i < sblk.size(); i++) {
                    if (memcmp(&sblk[i], &sref[i], sizeof(float)) != 0) {
                        const size_t row = (i / sv) % sv;
                        mrow[row >> 5] |= 1u << (row & 31);
                    }
                }
                for (uint32_t w : mrow) {
                    nb_row += (size_t) __builtin_popcount(w);
                }
                fprintf(stderr, "[gaudi-gdnblk]   damage nt %u: %zu/%u heads, %zu/%u state rows\n", (unsigned) nt,
                        nb_head, (unsigned) hv, nb_row, (unsigned) sv);
                fprintf(stderr, "[gaudi-gdnblk]   state row mask:");
                for (size_t w = 0; w < mrow.size(); w++) {
                    fprintf(stderr, "%s%08x", w ? " " : " ", mrow[w]);
                }
                fprintf(stderr, "\n[gaudi-gdnblk]   head mask:");
                for (size_t w = 0; w < mh.size() && w < 4; w++) {
                    fprintf(stderr, "%s%08x", w ? " " : " ", mh[w]);
                }
                fprintf(stderr, "\n");
                // Is a mismatched state element the INPUT state (a store that
                // never landed) or a value the kernel actually computed? That
                // separates "the write is lost" from "the arithmetic is wrong".
                std::vector<float> sin0(sblk.size());
                l.read_bytes(gaudi_tensor_addr(gdn_blk.s_in, fd), sin0.data(), state_b);
                size_t n_in = 0, n_other = 0;
                for (size_t i = 0; i < sblk.size(); i++) {
                    if (memcmp(&sblk[i], &sref[i], sizeof(float)) == 0) {
                        continue;
                    }
                    if (memcmp(&sblk[i], &sin0[i], sizeof(float)) == 0) {
                        n_in++;
                    } else {
                        n_other++;
                    }
                }
                fprintf(stderr, "[gaudi-gdnblk]   mismatched state: %zu still equal the INPUT state, %zu computed\n",
                        n_in, n_other);
                // h40: an address-shaped mask (every odd 16-row block, invariant
                // to the row split) has exactly one mechanical reading -- the
                // damaged row's bytes came from, or went to, a DIFFERENT row.
                // Search the reference plane for the row that best matches a
                // damaged row of the first damaged head. A full match to row
                // j+-16 / j+-32 names the aliasing stride; no match at all
                // means the row was computed from wrong inputs instead.
                if (fs < sblk.size()) {
                    const size_t  hb      = fs / ((size_t) sv * sv);
                    const float * br      = &sblk[hb * sv * sv];
                    const float * rr      = &sref[hb * sv * sv];
                    size_t        n_alias = 0, n_bad_row = 0, first_row = 0, first_k = 0, first_eq = 0;
                    for (size_t j = 0; j < sv; j++) {
                        if (memcmp(&br[j * sv], &rr[j * sv], (size_t) sv * sizeof(float)) == 0) {
                            continue;
                        }
                        n_bad_row++;
                        size_t best_k = sv, best_eq = 0;
                        for (size_t k = 0; k < sv; k++) {
                            const float * rk = &rr[k * sv];
                            size_t        eq = 0;
                            for (size_t i = 0; i < sv; i++) {
                                if (memcmp(&br[j * sv + i], &rk[i], sizeof(float)) == 0) {
                                    eq++;
                                }
                            }
                            if (eq > best_eq) {
                                best_eq = eq;
                                best_k  = k;
                            }
                        }
                        if (best_eq == (size_t) sv) {
                            n_alias++;
                            if (first_eq == 0) {
                                first_row = j;
                                first_k   = best_k;
                                first_eq  = best_eq;
                            }
                        }
                    }
                    fprintf(stderr,
                            "[gaudi-gdnblk]   h %zu: %zu damaged rows, %zu are bit-identical to another ref row", hb,
                            n_bad_row, n_alias);
                    if (first_eq != 0) {
                        fprintf(stderr, " (row %zu == ref row %zu)", first_row, first_k);
                    }
                    fprintf(stderr, "\n");
                }
            }
        }
    }
    fprintf(stderr, "[gaudi-gdnblk]   state %.6g %.6g %.6g %.6g | ref %.6g %.6g %.6g %.6g\n", (double) sblk[0],
            (double) sblk[1], (double) sblk[2], (double) sblk[3], (double) sref[0], (double) sref[1], (double) sref[2],
            (double) sref[3]);
    gdn_blk = gdn_blk_state{};
    return false;  // the unfused chain wrote the real outputs
}

}  // namespace

// L10: the four one-node holds, visible to the prepared-pass replay. The GDN tower
// holds across SEGMENT boundaries by design (see the note below), and the h481 bias
// hold is released lazily, so an armed hold at a graph_compute entry is a normal
// state -- but a replay skips the node loop that would carry it, so it must refuse.
// File scope on purpose: the state is in the anonymous namespace above, this is not.
bool gaudi_holds_armed() {
    return d4_state.armed || vk_state.armed || bias_armed() || gdn_blk.armed || rms_scale_state.armed || csu_hold.stage != 0;
}

// h36 item 1: a no-op for the GDN tower. The backend's graph_compute runs once
// per scheduler SEGMENT, not per llama.cpp graph, and the delta tower spans
// several segments (the CPU conv/concat between them). Flushing here replayed
// the tower at the first segment boundary -- measured: the arm never survived
// to the GDN. Holding across segments of one llama.cpp graph is safe (the
// graph allocator keeps every tensor live for the whole graph), and the two
// real boundaries are covered elsewhere: a node that consumes a held output
// replays (the fallback rule), and the next layer's q SCALE replays an
// unfinished tower before arming. A llama.cpp graph therefore cannot end with
// a held tower in this model -- the state CPY is the trigger and the ffn
// follows it -- but if one ever did, the held launches are dropped rather than
// launched into a reused buffer: the next arm replays them inside the graph
// that owns them.
//
// h889/L8: the function now also carries the rms_norm hold's graph-end
// backstop. That hold MUST be released before the next graph_compute starts
// (its output can be consumed by a CPU split), and this is the only
// graph-end-only flush ggml-gaudi.cpp calls -- this lane may not edit that
// file. It is a no-op unless the L8 hold is armed (GGML_GAUDI_RMS_NORM_SCALE).
bool gaudi_gdn_block_flush(ggml::gaudi::launcher & l) {
    // L8 (h889): release a held rms_norm when the norm ends the graph (the 100
    // graph-enders): the fused lookahead form would flush them as plain norms.
    if (!gaudi_rms_scale_flush(l)) {
        return false;
    }
    // h933: the same graph-end backstop for the h481 bias hold. Without it an
    // armed bias hold survives the segment boundary, and gaudi_holds_armed()
    // then refuses the next segment's L10 replay (h912: 6,192 of 51,729 passes
    // lost replay, the whole -2.47 %). bias_flush is a no-op unless armed.
    if (!bias_flush(l)) {
        return false;
    }
    if (!conv_csu_flush(l)) {
        return false;
    }
    return true;
}

bool gaudi_gdn_block_enabled() {
    return gdn_block_on();
}

// h115/D16: the tail-predicated ADD body. SHIPPED ON (h115's card A/B, dev
// build 74b781699): 27B Q4_0 -nkvo 0 tg16 8.28 -> 8.54 t/s (+3.14 %) and, in
// the reversed arm order, 8.35 -> 8.63 (+3.35 %); pp32 47.95 -> 47.86 /
// 47.89 -> 47.77 (flat, -0.19 % / -0.25 %). Engagement: 144
// ggml_add_f32_tail launches in the ON descriptor dump; greedy text
// bit-identical (f32 add is exact); MUL_MAT 533/533; determinism 8/8.
// "GGML_GAUDI_ADD_TAIL=0" is the same-binary A/B (the dense body + the % 64
// predicate). Read once: this sits on the per-dispatch path.
bool gaudi_add_tail_enabled() {
    return ops_knobs::instance().add_tail();
}

// h201: DEFAULT-ON knob for the prefill strict-broadcast ADD claim
// (alpha {48,T} + ssm_dt.bias {48}). The claim measured +1.39 % forward /
// +2.20 % reverse pp32 at dev 68c82ca60 with bit-identical text (an f32
// elementwise ADD is exact). Empty is ON because compose always sets a listed
// knob; the literal "0" is the same-binary CPU A/B arm. The body
// (ggml_add_bcast_f32) is the existing block fallback.
bool add_bcast_enabled() {
    return ops_knobs::instance().add_bcast();
}

// h597 — the card half of the MME MUL_MAT seam is inline in gaudi-mme-desc.h
// (mme_submit_fp16_abt): it is shared with the card bring-up rung, whose CMake
// target links the transport but not this TU. The claim below is the ggml side
// of the same seam.

// h596/h597 — the GGML_GAUDI_MME_MUL_MAT claim seam. One contiguous fp16
// MUL_MAT is planned as the two `abt` engine descriptors, the f32 activation is
// cast into a f16 scratch by the shipped K15 cast kernel, the fp16 output plane
// is read back and widened into the f32 destination, and the pair is submitted
// through mme_submit_fp16_abt. DEFAULT ON since h1357 (unset/empty or any
// value but exactly "0"); GGML_GAUDI_MME_MUL_MAT=0 is the opt-out. Real
// device only (the mock CPU-computes a fixed kernel set and has no scal-ccb
// transport). h21's rule: an engaged claim prints a trace line naming the seam,
// both CB VAs and both descriptor md5s — a claimed op with no trace line is a
// no-op. h1357: those trace lines are gated behind GGML_GAUDI_CLAIM_TRACE, so
// a flagless run prints nothing per claimed op.
// h737 — the shipped seam's operand dtype. GGML_GAUDI_MME_DT is a three-state
// selector (h1357): absent/empty = AUTO, which follows the weight's type
// (BF16 -> bf16 seam, F16 -> fp16 seam); the literal "bf16" pins the bf16 seam;
// any other non-empty value pins the fp16 seam (the pre-flip default). Parsed
// once in ops_knobs; mme_seam_is_bf16() is the same rule supports_op uses.
static ggml::gaudi::mme_dt_t mme_seam_dt() {
    return ops_knobs::instance().mme_dt();
}

// h766 — GGML_GAUDI_MME_CG: where the claim's completion comes from. Unset,
// empty, or exactly "0" = OFF (the descriptor-SOB poll, today's path, byte for
// byte). NOT env_on: it treats "0" as ON, so a real default needs the string
// compare (the h756 staging_cg pattern). ON = the claim skips the SOB wait and
// blocks on scal's compute completion group instead — the object the 48-B
// launch's ALLOC_BARRIER_V2 already publishes into (cmpt_group_index 0) and
// the one h627's carrier waits on. The group's counter references are resolved
// lazily by gaudi-scal-stream.cpp; the OFF path never calls them.
static bool mme_cg_on() {
    return ops_knobs::instance().mme_cg();
}

static bool mme_mul_mat_claim(ggml::gaudi::launcher & l,
                              const ggml_tensor *     w,
                              ggml_tensor *           dst,
                              uint32_t                n,
                              uint32_t                k,
                              uint32_t                n_tok) {
    if (!ops_knobs::instance().mme_mul_mat()) {
        return false;
    }
    // h1357: the per-claim trace lines are gated on GGML_GAUDI_CLAIM_TRACE,
    // read once in the ops-knobs constructor. Unset => a claimed op prints
    // nothing (errors and failures below still print).
    const bool trace = ops_knobs::instance().claim_trace();
    // h737/h1357: admit F16 (fp16 seam) or BF16 (bf16 seam), but the weight's
    // type MUST match the seam dtype or the descriptor and the operand bytes
    // disagree. The seam follows an explicit GGML_GAUDI_MME_DT; under AUTO
    // (unset/empty) it follows the weight, so a bf16 weight now engages by
    // default while an F16 weight keeps the fp16 seam.
    const bool dt_bf16 = ggml::gaudi::mme_seam_is_bf16(mme_seam_dt(), w->type);
    // h1363: a Q4_0 weight with a resident f16 copy (built at set_tensor) is
    // admitted for more than one token when the seam dtype is fp16 (the copy
    // is f16; an explicit GGML_GAUDI_MME_DT=bf16 pins bf16 and refuses it).
    // One token is never claimed here: it stays on the TPC's Q4 path.
    const bool q4_f16copy = w->type == GGML_TYPE_Q4_0 &&
                            ggml::gaudi::q4_f16_copy_knob::instance().enabled() &&
                            n_tok > 1 && !dt_bf16;
    const bool f16_or_bf16 = (w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
                             ((w->type == GGML_TYPE_BF16) == dt_bf16);
    if ((!q4_f16copy && !f16_or_bf16) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (!l.real_device()) {
        return false;
    }
    const int fd = l.device_fd();
    if (fd < 0 || n == 0 || k == 0 || n_tok == 0) {
        return false;
    }
    const ggml_tensor * x = dst->src[1];
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(w)) {
        return false;
    }
    // The copy must actually exist on the tensor before any side effect; the
    // claim reads B from its device address, never from gaudi_tensor_addr(w).
    uint64_t q4_copy_va = 0;
    bool     q4_copy_ab = false;
    if (q4_f16copy) {
        q4_copy_va = ggml::gaudi::f16_plane_cached_va(w);
        // h1364b: the TPC-kernel-built copy is in the `ab` B sense ([K][N],
        // N-fastest); the host fallback keeps the shipped `abt` image.
        q4_copy_ab = q4_copy_va != 0 && ggml::gaudi::f16_plane_is_ab(w);
        if (q4_copy_va == 0) {
            return false;
        }
    }
    using namespace ggml::gaudi;

    // h1363: the descriptor generator splits some shapes into several
    // activations, and the plan below carries exactly one (gaudi-mme-desc.cpp
    // refuses any count != 1), so a split shape fails the op mid-graph. Refuse
    // it here, before any side effect (scratch/list-cache slots, the pass
    // flush, the cast, the submit), so the op falls through to the TPC path
    // with nothing left behind. Same predicate and seam dtype (dt_bf16, the
    // shared mme_seam_is_bf16 rule) as the supports_op terms, and the same
    // shape the plan builds ({ n_tok, n, k }), so the two can never disagree.
    if (!mme::fits_one_activation({ n_tok, n, k },
                                  dt_bf16 ? mme::desc_dtype::bf16 : mme::desc_dtype::fp16,
                                  /*w_transposed=*/!q4_copy_ab)) {
        return false;
    }

    // h1357: the weight must be on a DEVICE buffer, and this is decided BEFORE
    // anything else happens. The claim is the default now, so a flagless
    // f16/bf16 model whose weights are host-resident reaches this line on every
    // large MUL_MAT. Such a weight never had a card-proven MME path (h769: it
    // fails at the first MUL_MAT with `host map failed`), so the claim refuses
    // it quietly here and the op takes the TPC path with nothing left behind --
    // no pass flush, no armed cast signal, no cast launch, no scratch slot, no
    // host-map attempt and no error line per op. A refusal that is the designed
    // fallback is not an error; the diagnostic stays under GGML_GAUDI_CLAIM_TRACE.
    // The multi-token supports_op terms use the same rule (mme_weight_ok).
    if (w->buffer == nullptr || ggml_backend_buffer_is_host(w->buffer)) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: weight is not on a device buffer (refused)\n");
        }
        return false;
    }

    // h1338: the weight-size gate (mme::mme_weight_worth_it). At one token a
    // weight under 48 MiB stays on the TPC GEMV, which is faster there; above
    // one token every shape stays engaged. Refused before the scratch slot, so
    // a refused op leaves nothing behind and falls through to the TPC path.
    if (!mme::mme_weight_worth_it(n, k, n_tok)) {
        return false;
    }

    // A: the f32 activation -> the seam's operand dtype by a shipped cast
    // kernel (device side, the K15 body), into a scratch plane the MME reads as
    // [n_tok][k]. The fp16 seam uses ggml_cast_f32_to_f16; the bf16 seam uses
    // ggml_cast_f32_to_bf16 (the same 128-lane body, the other rounding) so the
    // A bytes match the descriptor's dataTypeIn. Either way A is the f32
    // activation cast into scratch; the WEIGHT (B) is never cast — it is already
    // f16 or bf16 and is fed to baseAddrB directly.
    // Scratch is keyed by SIZE: A, C and the CB get distinct slots, or two of
    // them would alias and the engine would write C over the plane it reads.
    const bool     merged      = ops_knobs::instance().mme_in_pass() && gaudi_launcher_mme_in_pass_ready(l);
    mme_claim_slot slot{};
    const bool     moe_batch   = gaudi_launcher_moe_batch_active(l);
    const bool     moe_batched = moe_batch && merged && gaudi_launcher_mme_claim_slot(l, &slot);
    const size_t   a_bytes = (size_t) k * n_tok * 2u;
    const size_t   a_alloc = (a_bytes + 0xFFFFFu) & ~(size_t) 0xFFFFFu;
    const uint64_t a_va    = moe_batched ? gaudi_launcher_claim_scratch(l, 1, a_alloc) :
                                           l.scratch_slot(1, a_alloc);
    if (a_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: activation cast failed\n");
        return false;
    }
    // h1337 Item 1 — the merged-program transport. When the launcher can fold
    // the MME dispatch into the pass's scheduler program (the MME_IN_PASS knob
    // plus the batch + scal-pass launcher), the cast stays enqueued, the MME is
    // queued at the cast's anchor with NO drain and NO poll, and the widen/trim
    // follow it as ordinary lists. Otherwise this is the shipped path unchanged.
    // h1357: the claimed op gets a pass of its own. A real decode pass carries
    // many TPC lists; with this MME folded in it exceeds the one-256-B-chunk
    // scheduler-program limit and the merged path refuses the whole pass. Flush
    // whatever the graph built so far (it is always correct, it costs a submit +
    // wait) so the cast, MME, widen and trim below form a small pass by
    // themselves. This must precede the cast launch and the queue. h1410: inside
    // a batched MoE op the pass stays open across chunks.
    if (merged && !moe_batched && l.flush_pass() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: pass flush before the claim failed\n");
        return false;
    }
    // h1337 Item 3: under the knob the cast is the producer of the chain. It
    // adds 1 into dcore0 SOB 0x401 (the object the two cast->MME monitors
    // watch), and runs on one TPC engine so the increment is exactly 1.
    if (merged) {
        const uint32_t cast_sob32 = (uint32_t) (smsync::sob_addr(0, slot.cast_sob_id) & 0xFFFFFFFFull);
        if (!gaudi_launcher_mme_cast_signal(l, cast_sob32)) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: cast signal not armed\n");
            return false;
        }
    }
    if (!desc_cast_wide_act(l, dt_bf16 ? cast_f32_bf16_kernel() : "ggml_cast_f32_to_f16", x, a_va, k, n_tok,
                            merged ? 1u : 0u, slot.tpc_offset, slot.parts_cap)) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: activation cast failed\n");
        return false;
    }
    // The MME dispatch rides the scal stream, not the launcher's CS: drain the
    // cast first or a batched/pipelined launcher would let the engine read A
    // before the TPC wrote it. h840: drain_claim_cast() is the scoped arm
    // (GGML_GAUDI_CLAIM_SCOPED_DRAIN=1) — wait only this cast's own words, so a
    // neighbour op's unreached word in the same pass does not fail the claim.
    // Default: the full synchronize() (byte-identical to the shipped path).
    // Merged: the cast is NOT drained — it and the MME ride one program (the
    // pass's words are the only wait, the next flush's).
    if (!merged && l.drain_claim_cast() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: activation cast did not drain\n");
        return false;
    }
    // C: the MME stores fp16 (the full-store dtype, §11.96); dst is f32.
    // The device widen walks C as a linear 64-lane block of 64*nb*n_tok
    // elements (nb = ceil(n/64)); source and destination offsets are identical,
    // so it is an identity copy of that block, and the real C data is its first
    // n*n_tok elements. Size the slot to the WALKED extent, not n*n_tok, or the
    // widen's read runs past it at n % 64 != 0 (the pre-fix destination overrun
    // is the test-backend-ops sent_3 sentinel mismatch).
    const uint32_t c_nb    = (n + 63) / 64;
    const size_t   c_elems = (size_t) 64u * c_nb * n_tok;
    const size_t   c_bytes = c_elems * 2u;
    const uint64_t c_va    = moe_batched ? gaudi_launcher_claim_scratch(l, 2, c_bytes) :
                                           l.scratch_slot(2, c_bytes);
    if (c_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: no C scratch\n");
        return false;
    }
    // The widen lands in its own f32 scratch plane (same padded extent): the
    // padded plane is larger than dst's n*n_tok f32 elements, so a clipped
    // flat copy trims it after the widen retires. Distinct scratch slot (4):
    // slots 1 (A) and 2 (C) are above, and mme_submit_fp16_abt takes 3 (CB).
    const uint64_t d32_va = moe_batched ? gaudi_launcher_claim_scratch(l, 4, c_elems * 4u) :
                                          l.scratch_slot(4, c_elems * 4u);
    if (d32_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: no f32 C scratch\n");
        return false;
    }
    // A device-buffer weight's address is its own data pointer (the early guard
    // refused a host-resident one), so this only catches an unplaced weight.
    // h1363: a Q4_0 weight with the resident f16 copy takes B from the copy's
    // device VA instead (the MME reads the [N][K] K-contiguous f16 plane).
    const uint64_t b_va = q4_f16copy ? q4_copy_va : gaudi_tensor_addr(w, fd);
    if (b_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: weight has no device address\n");
        return false;
    }
    const uint32_t sob32 =
        (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(GAUDI2_QID_DCORE0_MME_0_0), slot.mme_sob_id) &
                    0xFFFFFFFFull);

    mme::desc_shape    shape = { n_tok, n, k };
    mme::seam_operands ops   = { a_va, b_va, c_va, sob32, /*bind_sob=*/true };
    uint64_t           wall  = 0;
    std::string        err;
    const auto         dt = dt_bf16 ? mme::desc_dtype::bf16 : mme::desc_dtype::fp16;
    // h766 — the completion object. OFF: the SOB poll inside the submit, the
    // same call sequence as before. ON: take the group's current value BEFORE
    // the dispatch (a credit that lands earlier would be inside the seed and
    // never waited for), dispatch without the SOB poll, then wait for exactly
    // one credit — one alloc+release barrier per launch.
    if (merged) {
        // h1337 Item 1: prepare (plan + bind + publish both QMAN CBs) WITHOUT a
        // dispatch, then queue it into the pending pass at the cast's anchor.
        // No host wait: the MME and the cast ride one program, and the widen/trim
        // queued below are the pass's published words.
        // h1455: only the dense (non-batched-MoE) claim outside an open MoE
        // batch asks for command-block residency; the batched MoE path keeps
        // its rotating pages, an open MoE batch (even when claim_slot refused
        // and moe_batched is false) would mark the record cb_deferred and
        // force token 0, and the KxN strip / FP8 / MoE-ID callers keep the
        // shared slot-3 path.
        gaudi_raw_dispatch mme_raw{};
        const bool prepared =
            q4_copy_ab
                ? mme_prepare_fp16_ab(l, shape, ops, &mme_raw, dt, &err, gaudi_launcher_mme_buffers_fenced(l), trace,
                                      0x820, slot.cb_va, slot.cb_slot_bytes, moe_batched,
                                      !moe_batched && !moe_batch)
                : mme_prepare_fp16_abt(l, shape, ops, &mme_raw, dt, &err, gaudi_launcher_mme_buffers_fenced(l), trace,
                                       0x820, slot.cb_va, slot.cb_slot_bytes, moe_batched,
                                       !moe_batched && !moe_batch);
        if (!prepared) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: prepare: %s\n", err.empty() ? "(no reason)" : err.c_str());
            return false;
        }
        if (!gaudi_launcher_queue_mme(l, mme_raw)) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: queue-in-pass refused\n");
            return false;
        }
        if (trace) {
            GGML_LOG_INFO(
                "ggml-gaudi: mme-mulmat seam QUEUED-IN-PASS M=%u N=%u K=%u (the MME list rides the "
                "pass's program; A 0x%llx C 0x%llx)\n",
                shape.m, shape.n, shape.k, (unsigned long long) a_va, (unsigned long long) c_va);
        }
    } else {
        const bool cg_on   = mme_cg_on();
        uint64_t   cg_seed = 0;
        if (cg_on) {
            std::string cg_err;
            if (!scal_cg_seed_compute(fd, &cg_seed, &cg_err)) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: GGML_GAUDI_MME_CG: seed: %s\n",
                               cg_err.empty() ? "(no reason)" : cg_err.c_str());
                return false;
            }
            if (trace) {
                GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: completion on scal compute_completion_queue0, seed %llu\n",
                              (unsigned long long) cg_seed);
            }
        }
        const bool submitted =
            q4_copy_ab
                ? mme_submit_fp16_ab(l, shape, ops, &wall, &err, dt, /*skip_sob_wait=*/cg_on, trace,
                                     session_knobs::instance().arc_debug())
                : mme_submit_fp16_abt(l, shape, ops, &wall, &err, dt, /*skip_sob_wait=*/cg_on, trace,
                                      session_knobs::instance().arc_debug());
        if (!submitted) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: submit: %s\n", err.empty() ? "(no reason)" : err.c_str());
            return false;
        }
        if (cg_on) {
            std::string    cg_err;
            const uint64_t kMmeCgTimeoutUs = 2000000;  // the SOB poll's 2 s budget
            if (!scal_cg_wait_compute(fd, cg_seed + 1, kMmeCgTimeoutUs, &cg_err)) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: GGML_GAUDI_MME_CG: wait: %s\n",
                               cg_err.empty() ? "(no reason)" : cg_err.c_str());
                return false;
            }
            if (trace) {
                GGML_LOG_INFO(
                    "ggml-gaudi: mme-mulmat seam: completion on scal compute_completion_queue0, "
                    "credit %llu -> %llu\n",
                    (unsigned long long) cg_seed, (unsigned long long) (cg_seed + 1));
            }
        }
    }

    // h721: widen C on the DEVICE (fp16 plane -> f32 dst), no host round-trip.
    // The MME submit completed — its SOB poll, or (h766) the scal completion
    // group's credit — so c_va is complete; the cast reads the anchor's own
    // scratch and writes its own dst (h33: no side-read). This removes the d2h
    // (1,722 us) + host widen (17,730 us = 65 % of the node) + h2d (7,220 us) of
    // h697's node.
    // h1337 Item 3: under the knob the widen is the TPC consumer of the chain —
    // the next launch's CB heads with packet_fence{id 3, target 1, dec 1}, which
    // the MME-object monitors credit when the MME completes. It runs on one TPC
    // engine (the trim follows on the same engine's FIFO order).
    if (merged && !gaudi_launcher_mme_fence_widen(l)) {
        // h1357: the queued MME is already in the launcher; drop it or a later
        // pass would fold in an abandoned dispatch at the wrong anchor.
        gaudi_launcher_clear_pending_mme(l);
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: widen fence not armed\n");
        return false;
    }
    if (!desc_cast_f16_to_f32(l, c_va, d32_va, n, n_tok, merged ? 1u : 0u, slot.tpc_offset, slot.parts_cap)) {
        if (merged) {
            gaudi_launcher_clear_pending_mme(l);
        }
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: device C widen failed\n");
        return false;
    }
    // The widen wrote the padded {64, nb, n_tok} f32 plane; dst holds only
    // n*n_tok. Trim with the shipped clipped flat copy: copy_f32 stores the
    // tail with v_f32_st_tnsr_partial at the declared extent, so a flat view
    // of n*n_tok elements writes exactly that many floats and nothing else.
    // Both sides are raw 4 B f32 VAs; shape mirrors desc_copy_flat.
    const uint64_t copy_len = (uint64_t) n * (uint64_t) n_tok;
    {
        ggml::gaudi::gaudi_launch_desc cd = ggml::gaudi::gaudi_build(
            l, "ggml_copy_f32", { (uint32_t) ((copy_len + 63) / 64), 1, 1 },
            ggml::gaudi::in(ggml::gaudi::raw_va(d32_va, { (uint32_t) copy_len, 0, 0, 0, 0 }, 4)),
            ggml::gaudi::out(ggml::gaudi::raw_va(gaudi_tensor_addr(dst, fd), { (uint32_t) copy_len, 0, 0, 0, 0 }, 4)));
        cd.n_tok      = n_tok;             // this copy's token count: decode folds, prefill does not
        cd.parts_hint = merged ? 1u : 0u;  // h1337 Item 3: the widen's engine (FIFO order)
        cd.tpc_offset = slot.tpc_offset;
        if (slot.parts_cap != 0) {
            cd.parts_hint = slot.parts_cap;
        }
        if (l.launch(cd) != 0) {
            if (merged) {
                gaudi_launcher_clear_pending_mme(l);
            }
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: C trim copy failed\n");
            return false;
        }
    }
    // h1357: close the claim's own pass (cast + MME + widen + trim) so the
    // graph's next op starts a fresh one. A failed flush is a real failure: the
    // MME may or may not have been consumed, so clear it as on the paths above.
    if (merged && !moe_batched && l.flush_pass() != 0) {
        gaudi_launcher_clear_pending_mme(l);
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: pass flush after the claim failed\n");
        return false;
    }
    if (trace) {
        if (q4_f16copy) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: f16-copy claim %s (Q4_0 weight %s, B = cached f16 copy 0x%llx)\n",
                          dst->name, w->name, (unsigned long long) b_va);
        }
        if (merged) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam ENGAGED %s in-pass (A 0x%llx B 0x%llx C 0x%llx)\n", dst->name,
                          (unsigned long long) a_va, (unsigned long long) b_va, (unsigned long long) c_va);
        } else {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam ENGAGED %s wall=%llu us (A 0x%llx B 0x%llx C 0x%llx)\n", dst->name,
                          (unsigned long long) wall, (unsigned long long) a_va, (unsigned long long) b_va,
                          (unsigned long long) c_va);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// h1452: the decode op-count cut's tail-merge lookahead (GGML_GAUDI_BATCH_CUT_TAIL_MERGE).
//
// The launcher decides the cut per launch; it cannot see how many launches
// remain in the burst (the launches between forced pass boundaries). The graph
// loop sees the node list and supplies the count through the launcher's
// set_cut_tail_lookahead(). The classifier below is deliberately conservative:
//   * plain_one: ops whose dispatch issues exactly one launch and arms no hold
//     (holds are checked at the lookahead entry and by each op's conditions);
//   * boundary: the merged MME seam claim, whose dispatch calls flush_pass()
//     before its own cast launch (mirrors mme_mul_mat_claim's early guards);
//   * unknown: everything else (multi-launch MUL_MATs, MUL_MAT_ID, RMS_NORM,
//     the GDN tower's q/k SCALE, ...), which keeps the cut.
// No allocation and no environment read (knobs are constructor-read).
// ---------------------------------------------------------------------------
namespace ggml::gaudi {

namespace {

bool burst_plain_single_launch(const ggml_tensor * dst) {
    if (dst == nullptr) {
        return false;
    }
    switch (dst->op) {
        case GGML_OP_ADD:
        case GGML_OP_MUL:
        case GGML_OP_GET_ROWS:
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_UNARY:
        case GGML_OP_GLU:
            return true;
        case GGML_OP_SCALE:
            // The GDN tower's q_conv / k_conv SCALE arms the block hold and
            // issues no launch here (gdn_blk_try_hold); every other SCALE is
            // one desc_scale launch when no hold is armed.
            if (gdn_block_on() && dst->name[0] != '\0' &&
                (strstr(dst->name, "q_conv") != nullptr || strstr(dst->name, "k_conv") != nullptr)) {
                return false;
            }
            return true;
        default:
            return false;
    }
}

// True iff mme_mul_mat_claim will reach its pre-flush (merged && !moe_batched)
// for this node. Mirrors the early guards of mme_mul_mat_claim above; any
// mismatch (refusal, a preceding claim, an explicit seam dtype) returns false
// so the node is classified unknown, never a boundary.
bool mme_seam_will_preflush(const ggml_tensor * dst, const burst_lookahead_env & env) {
    if (dst == nullptr || dst->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ops_knobs & ok = ops_knobs::instance();
    if (!ok.mme_mul_mat() || !env.real_device || !env.fd_ok || env.moe_batch_active) {
        return false;
    }
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (w == nullptr || x == nullptr) {
        return false;
    }
    const uint32_t n     = (uint32_t) w->ne[1];
    const uint32_t k     = (uint32_t) w->ne[0];
    const uint32_t n_tok = (uint32_t) x->ne[1];
    if (n == 0 || k == 0 || n_tok == 0) {
        return false;
    }
    // Only the f16/bf16 seam reaches this claim: Q4_0 / F8 weights can be taken
    // by the kxn-strip / fp8 claims first, so they stay unknown.
    if (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) {
        return false;
    }
    const bool dt_bf16 = ggml::gaudi::mme_seam_is_bf16(mme_seam_dt(), w->type);
    if ((w->type == GGML_TYPE_BF16) != dt_bf16) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(w)) {
        return false;
    }
    if (!mme::mme_weight_worth_it(n, k, n_tok)) {
        return false;
    }
    if (!mme::fits_one_activation({ n_tok, n, k },
                                  dt_bf16 ? mme::desc_dtype::bf16 : mme::desc_dtype::fp16,
                                  /*w_transposed=*/true)) {
        return false;
    }
    if (w->buffer == nullptr || ggml_backend_buffer_is_host(w->buffer)) {
        return false;
    }
    if (!ok.mme_in_pass() || !env.mme_in_pass_ready) {
        return false;
    }
    // The activation scratch allocation sits between these guards and the
    // pre-flush; a refusal there fails the op before any launch, so the cut is
    // moot. Everything else that could refuse does so before the flush.
    return true;
}

}  // namespace

burst_lookahead_env gaudi_burst_lookahead_env(ggml::gaudi::launcher & l) {
    burst_lookahead_env env;
    env.holds_armed       = gaudi_holds_armed();
    env.real_device       = l.real_device();
    env.fd_ok             = l.device_fd() >= 0;
    env.mme_in_pass_ready = gaudi_launcher_mme_in_pass_ready(l);
    env.moe_batch_active  = gaudi_launcher_moe_batch_active(l);
    return env;
}

burst_node_kind gaudi_burst_node_kind(const ggml_tensor * node, const burst_lookahead_env & env) {
    if (node == nullptr || gaudi_graph_node_skipped(node)) {
        return burst_node_kind::skip;
    }
    if (env.holds_armed) {
        return burst_node_kind::unknown;
    }
    if (node->op == GGML_OP_MUL_MAT) {
        return mme_seam_will_preflush(node, env) ? burst_node_kind::boundary : burst_node_kind::unknown;
    }
    return burst_plain_single_launch(node) ? burst_node_kind::plain_one : burst_node_kind::unknown;
}

burst_lookahead gaudi_cut_tail_lookahead(const ggml_tensor * const * nodes, int n_nodes, int i,
                                         const burst_lookahead_env & env) {
    if (nodes == nullptr || n_nodes <= 0 || (uint32_t) n_nodes > kOpCutSmallGraphMax || i < 0 || i >= n_nodes) {
        return {};
    }
    if (env.holds_armed) {
        return {};
    }
    burst_node_kind kinds[kOpCutSmallGraphMax];
    for (int k = 0; k < n_nodes; ++k) {
        kinds[k] = gaudi_burst_node_kind(nodes[k], env);
    }
    return burst_launch_lookahead(kinds, n_nodes, i);
}

}  // namespace ggml::gaudi

// h1392: read the decode blk128 weight planes already materialised on the
// tensor — the same q/d pair the decode GEMV reads, built by the load hook's
// TPC copy builder (f16_plane_materialise, COPY on) or by
// gaudi_q4_0_blk128_prewarm / the first decode dispatch (COPY off). A plane
// that is not there is a refusal: the strip seam never runs a second repack,
// so a tensor without the shared planes falls through to the copy / TPC path.
static bool kxn_blk128_planes(const ggml_tensor * w, uint32_t n, uint32_t k, uint64_t & q_va,
                              uint64_t & d_va, uint32_t & n_pad) {
    const auto * ex = static_cast<const ggml::gaudi::gaudi_tensor_extra *>(w->extra);
    if (ex == nullptr || !ex->has_blk128 || ex->blk128.src != (uint64_t) w->data ||
        ex->blk128.allocs.size() < 2 || ex->blk128.allocs[0].va == 0 || ex->blk128.allocs[1].va == 0) {
        return false;
    }
    if ((k % 32u) != 0 || n == 0) {
        return false;
    }
    n_pad = (n + 511u) / 512u * 512u;
    q_va  = ex->blk128.allocs[0].va;
    d_va  = ex->blk128.allocs[1].va;
    return true;
}

// h1392 Item 1 — the Q4_0 multi-token KxN on-the-fly strip claim, a sibling of
// mme_mul_mat_claim tried BEFORE it when GGML_GAUDI_Q4_KXN permits (three-state
// kxn_mode in gaudi-kxn-strip.h: default AUTO tries the strips only when
// n_tok >= kKxnAutoMinTok = 128, exact "0" is off, any other value forces for
// all n_tok > 1). It dequantizes the weight N output rows per strip into one
// scratch f16 plane (the MME `ab` B sense) and runs a serial strip-per-pass
// program (dequant -> MME -> strip store -> flush) exactly as the card-proven
// h1391 rung (tests/gaudi-bringup.cpp: rung_kxn_strip) wired it:
//   A  : f32 -> f16 cast once into scratch, its own pass flushed before the loop
//   strip i: arm the cast signal (0x401), launch dequant_q4_0_f16_blk128
//            (parts_hint 24) into slot B, prepare + queue the fenced `ab` MME
//            (0x400), arm the widen fence, launch the strided strip store
//            (ggml_cast_f16_to_f32, row0-aware), flush the strip's pass.
// The strip width comes from GGML_GAUDI_Q4_KXN_STRIP_ROWS (ops_knobs, read
// once): 0 is one full-M strip (the h1397 default), a multiple of 512 splits
// at that width (serial K=1 loop), and h1400's "half" runs two equal n/2
// strips as one K=2 cumulative-SOB ping-pong pass (both strips' dequant + MME
// in one pass, shared 0x401/0x400 chain, recipe offsets 0x820 / 0x100, then
// two strip stores and one flush; requires n % 1024 == 0, else strips_invalid).
// Every guard is checked through kxn_claim_guards BEFORE any side effect
// (scratch slot, flush, cast, submit); a refusal falls through unchanged.
bool mme_mul_mat_kxn_claim(ggml::gaudi::launcher & l,
                           const ggml_tensor *     w,
                           ggml_tensor *           dst,
                           uint32_t                n,
                           uint32_t                k,
                           uint32_t                n_tok) {
    using namespace ggml::gaudi;
    // The knob is read once in the ops_knobs constructor; explicit off is the
    // only early refusal here (the auto threshold is guard #1 in
    // kxn_claim_guards, so it carries a named refusal in the trace).
    const kxn_mode mode = ops_knobs::instance().q4_kxn_mode();
    if (mode == kxn_mode::off) {
        return false;
    }
    // h1397: the strip width knob, read once in the ops_knobs constructor (0
    // = one full-M strip, the default; a multiple of 512 = fixed-width split;
    // h1400: kKxnStripRowsHalf = two equal n/2 strips on the K=2 cumulative
    // ping-pong pair path, decimal widths stay on the serial loop).
    const uint32_t strip_width = ops_knobs::instance().q4_kxn_strip_rows();
    const bool     pair_half   = strip_width == kKxnStripRowsHalf;
    // h1492 Q4 sibling: the serial strip's widen-store partition hint, read
    // once (cached by ops_knobs): 1 is the shipped single-partition store with
    // the plain (TPC0) widen fence; > 1 splits the store across that many TPC
    // partitions and uses the fan-out widen fence. The cumulative K=2 pair
    // path always stores single-partition (see the pair block below).
    const uint32_t store_parts = ops_knobs::instance().q4_strip_store_parts();
    const bool trace = ops_knobs::instance().claim_trace();
    const bool dt_bf16 = mme_seam_is_bf16(mme_seam_dt(), w->type);
    const ggml_tensor * x = dst->src[1];

    uint64_t q_va = 0, d_va = 0;
    uint32_t w_pad = 0;
    std::vector<kxn_strip> strips;
    kxn_guard_inputs g;
    g.n              = n;
    g.k              = k;
    g.n_tok          = n_tok;
    g.mode           = mode;
    g.weight_q4_0    = w->type == GGML_TYPE_Q4_0;
    g.seam_fp16      = !dt_bf16;
    g.dst_f32_contig = dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst);
    g.real_device    = l.real_device();
    g.fd_and_shape   = l.device_fd() >= 0 && n > 0 && k > 0 && n_tok > 0;
    g.x_f32_contig   = x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x);
    g.w_contig       = ggml_is_contiguous(w);
    g.w_device_buffer = w->buffer != nullptr && !ggml_backend_buffer_is_host(w->buffer) && w->data != nullptr;
    g.tpc_eligible   = f16_plane_tpc_eligible(n, k);
    // Staged guard evaluation: the exact order of kxn_claim_guards is kept,
    // while the decomposition and the MME plan predicates (which build the
    // vendor descriptor on a cache miss) run only once every cheaper guard has
    // passed. Every phase is pure — no side effect before the guard is ok.
    kxn_refusal gr = kxn_claim_guards(g);
    if (gr == kxn_refusal::ok) {
        g.strips_valid   = kxn_strip_decompose(n, strip_width, strips);
        g.worth_it       = mme::mme_weight_worth_it(n, k, n_tok);
        g.mme_mul_mat    = ops_knobs::instance().mme_mul_mat();
        g.mme_in_pass    = ops_knobs::instance().mme_in_pass();
        g.in_pass_ready  = g.mme_in_pass && gaudi_launcher_mme_in_pass_ready(l);
        g.buffers_fenced = g.in_pass_ready && gaudi_launcher_mme_buffers_fenced(l);
        g.blk128_planes  = kxn_blk128_planes(w, n, k, q_va, d_va, w_pad);
        gr               = kxn_claim_guards(g);
    }
    if (gr == kxn_refusal::ok) {
        g.one_activation = mme::fits_one_activation({ n_tok, n, k }, mme::desc_dtype::fp16,
                                                    /*w_transposed=*/false);
        g.strip_plans_ok = g.one_activation;
        for (const kxn_strip & s : strips) {
            if (!g.strip_plans_ok) {
                break;
            }
            if (!mme::fits_one_activation({ n_tok, s.rows, k }, mme::desc_dtype::fp16,
                                          /*w_transposed=*/false)) {
                g.strip_plans_ok = false;
                break;
            }
        }
        gr = kxn_claim_guards(g);
    }
    if (gr != kxn_refusal::ok) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: strip claim refused %s (%s, mode %s)\n", dst->name,
                          kxn_refusal_name(gr), kxn_mode_name(mode));
        }
        return false;
    }
    // -- all guards passed: the first side effect is below ------------------
    const int      fd     = l.device_fd();
    const uint64_t dst_va = gaudi_tensor_addr(dst, fd);
    if (dst_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: dst has no device address\n");
        return false;
    }
    const uint32_t B       = k / 32u;
    uint32_t       max_rows = 0;
    for (const kxn_strip & s : strips) {
        if (s.rows > max_rows) {
            max_rows = s.rows;
        }
    }
    const size_t a16_bytes = (size_t) k * n_tok * 2u;
    const size_t b_bytes   = (size_t) max_rows * k * 2u;
    const size_t c_bytes   = (size_t) max_rows * n_tok * 2u;
    const uint64_t a16_va  = l.scratch_slot(kKxnStripScratchASlot, a16_bytes);
    const uint64_t b_va    = l.scratch_slot(kKxnStripScratchBSlot, b_bytes);
    const uint64_t c_va    = l.scratch_slot(kKxnStripScratchCSlot, c_bytes);
    // h1400: the "half" K=2 cumulative pair holds both strips' B and C planes
    // simultaneously; every other mode keeps the single-strip slots unchanged.
    uint64_t b1_va = 0, c1_va = 0;
    if (a16_va == 0 || b_va == 0 || c_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: scratch slots unavailable\n");
        return false;
    }
    if (pair_half) {
        b1_va = l.scratch_slot(kKxnStripScratchB1Slot, b_bytes);
        c1_va = l.scratch_slot(kKxnStripScratchC1Slot, c_bytes);
        if (b1_va == 0 || c1_va == 0) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair scratch slots unavailable\n");
            return false;
        }
    }
    if (trace) {
        if (pair_half) {
            GGML_LOG_INFO(
                "ggml-gaudi: mme-mulmat seam: strip claim %s strips %u strip_width half (K=2 cumulative pair) "
                "max_rows %u (N=%u K=%u n_tok=%u, Q4_0 weight %s, blk128 q 0x%llx d 0x%llx)\n",
                dst->name, (uint32_t) strips.size(), max_rows, n, k, n_tok, w->name,
                (unsigned long long) q_va, (unsigned long long) d_va);
        } else {
            GGML_LOG_INFO(
                "ggml-gaudi: mme-mulmat seam: strip claim %s strips %u strip_width %u max_rows %u (N=%u K=%u "
                "n_tok=%u, Q4_0 weight %s, blk128 q 0x%llx d 0x%llx)\n",
                dst->name, (uint32_t) strips.size(), strip_width, max_rows, n, k, n_tok, w->name,
                (unsigned long long) q_va, (unsigned long long) d_va);
        }
    }
    // A: cast the f32 activation once, its own pass flushed before the loop
    // (the rung's mme2_cast_desc shape: parts_hint 1, one engine).
    if (!desc_cast_wide_act(l, "ggml_cast_f32_to_f16", x, a16_va, k, n_tok, 1u)) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: activation cast failed\n");
        return false;
    }
    if (l.flush_pass() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: cast pass flush failed\n");
        return false;
    }
    if (pair_half) {
        // h1400: the half pair puts two dequant launches (kKxnStripDequantParts
        // partitions) and two strip stores (1 partition) into ONE pass with
        // two pending MME records under the cumulative-SOB chain. The
        // launcher's per-launch image-arena guard would flush a pass mid-pair
        // when the append-only arena fills, and the scal pass refuses one MME
        // record under an armed cumulative chain ("needs exactly 2 records"),
        // failing real model runs. Reserve the whole pair up front here, at
        // the clean pass boundary after the cast flush: the launcher resets
        // the arena (device idle) when the remaining room is too short. The
        // MME CB images live in the launcher's slot-3 scratch, not the image
        // arena, so the four TPC launches are the whole reservation.
        const uint64_t pair_need = 2u * ((uint64_t) l.batch_arena_op_bytes(kKxnStripDequantParts) +
                                         l.batch_arena_op_bytes(1u));
        if (l.ensure_batch_arena(pair_need) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair arena reservation failed "
                           "(need %llu B, arena not at a pass boundary or reset failed)\n",
                           (unsigned long long) pair_need);
            return false;
        }
    }
    const uint32_t cast_sob32 = (uint32_t) (smsync::sob_addr(0u, gaudi_mme_sob_cast(0)) & 0xFFFFFFFFull);
    const uint32_t mme_sob32  = (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(GAUDI2_QID_DCORE0_MME_0_0),
                                                            gaudi_mme_sob_mme(0)) & 0xFFFFFFFFull);
    const uint64_t q_bytes    = (uint64_t) (w_pad / 512u) * B * 8192u;
    if (pair_half) {
        // h1400: the two equal n/2 strips run as ONE K=2 cumulative-SOB pass,
        // exactly as the card-proven h1394 rung (gaudi-bringup.cpp
        // rung_kxn_strip: db_pair_pass cumulative branch) wired it:
        //   * arm the cumulative chain; both records then carry
        //     GAUDI_MME_REQ_CUMULATIVE and share cast SOB 0x401 / MME SOB 0x400
        //     (dequant adds +1 into 0x401 -> 24 then 48; each MME CB pair adds
        //     +2 into 0x400 -> 2 then 4, crediting store0 / store1 in turn);
        //   * record 0: cast signal -> dequant strip 0 into B0 -> prepare `ab`
        //     at recipe offset 0x820 (B0/C0) -> queue;
        //   * record 1: cast signal (same 0x401) -> dequant strip 1 into B1 ->
        //     prepare `ab` at recipe offset 0x100 (B1/C1) -> queue;
        //   * fence_widen + strip store 0, fence_widen + strip store 1, then
        //     ONE pass flush for the pair.
        if (strips.size() != 2u) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: half pair is not two strips (%u)\n",
                           (uint32_t) strips.size());
            return false;
        }
        if (!gaudi_launcher_mme_cumulative(l, /*on=*/true, /*plant=*/false)) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: cumulative chain arm refused\n");
            return false;
        }
        auto dq_desc_at = [&](uint32_t row0, uint32_t rows, uint64_t b_dst) {
            gaudi_launch_desc dq = {};
            dq.kernel_name       = "dequant_q4_0_f16_blk128";
            dq.index_space[0]    = (rows / 128u) * B;
            dq.index_space[1]    = 0;
            dq.n_inputs          = 2;
            dq.n_outputs         = 1;
            dq.parts_hint        = kKxnStripDequantParts;
            // h1394: ordered by the MME cast monitors; skip the fallback wait.
            dq.deps_declared     = true;
            dq.tensors[0]        = { q_va + (uint64_t) (row0 / 512u) * B * 8192u,
                                     { (uint32_t) q_bytes, 0, 0, 0, 0 }, 1, {} };
            dq.tensors[1]        = { d_va + (uint64_t) row0 * 2u, { w_pad, B, 0, 0, 0 }, 2, {} };
            dq.tensors[2]        = { b_dst, { rows, k, 0, 0, 0 }, 2, {} };
            return dq;
        };
        std::string err;
        // -- record 0 ----------------------------------------------------------
        if (!gaudi_launcher_mme_cast_signal(l, cast_sob32)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair strip 0 cast signal not armed\n");
            return false;
        }
        if (l.launch(dq_desc_at(strips[0].row0, strips[0].rows, b_va)) != 0) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair strip 0 dequant launch failed "
                           "(row0 %u rows %u)\n",
                           strips[0].row0, strips[0].rows);
            return false;
        }
        {
            const mme::desc_shape    shape = { n_tok, strips[0].rows, k };
            const mme::seam_operands ops   = { a16_va, b_va, c_va, mme_sob32, /*bind_sob=*/true };
            gaudi_raw_dispatch       raw{};
            if (!mme_prepare_fp16_ab(l, shape, ops, &raw, mme::desc_dtype::fp16, &err, /*fence=*/true, trace,
                                     kKxnStripPairRec0CbOffset)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair prepare strip 0: %s\n",
                               err.empty() ? "(no reason)" : err.c_str());
                return false;
            }
            if (!gaudi_launcher_queue_mme(l, raw)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair queue-in-pass refused (strip 0)\n");
                return false;
            }
        }
        // -- record 1 (same shared cast SOB 0x401; own B1/C1 and 0x100 offset) --
        if (!gaudi_launcher_mme_cast_signal(l, cast_sob32)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair strip 1 cast signal not armed\n");
            return false;
        }
        if (l.launch(dq_desc_at(strips[1].row0, strips[1].rows, b1_va)) != 0) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair strip 1 dequant launch failed "
                           "(row0 %u rows %u)\n",
                           strips[1].row0, strips[1].rows);
            return false;
        }
        {
            const mme::desc_shape    shape = { n_tok, strips[1].rows, k };
            const mme::seam_operands ops   = { a16_va, b1_va, c1_va, mme_sob32, /*bind_sob=*/true };
            gaudi_raw_dispatch       raw{};
            if (!mme_prepare_fp16_ab(l, shape, ops, &raw, mme::desc_dtype::fp16, &err, /*fence=*/true, trace,
                                     kKxnStripPairRec1CbOffset)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair prepare strip 1: %s\n",
                               err.empty() ? "(no reason)" : err.c_str());
                return false;
            }
            if (!gaudi_launcher_queue_mme(l, raw)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair queue-in-pass refused (strip 1)\n");
                return false;
            }
        }
        // -- two fenced strip stores, one pass flush ----------------------------
        // h1492 Q4 sibling: the pair path stays single-partition (plain 1u
        // store, plain widen fence) even when store_parts > 1. The pair is the
        // cumulative-SOB chain with TWO MME records in one pass, and the
        // fan-out fence cannot be used there: prepared_mme_refusal refuses
        // fan-out + cumulative ("mutually exclusive") and refuses a fan-out
        // record when the pass has more than one MME record; the cumulative
        // monitor credits only the fixed TPC0 fence register, so a multi-TPC
        // store would never be released; and launch() attaches the captured
        // fan-out destinations to pending_mme_.back() (record 1 only). The
        // default serial path (strip_width 0 = one full-M strip) carries the
        // multi-part store.
        if (!gaudi_launcher_mme_fence_widen(l)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair widen fence not armed (strip 0)\n");
            return false;
        }
        if (!desc_cast_f16_to_f32_strip(l, c_va, dst_va, strips[0].row0, strips[0].rows, n, n_tok, 1u)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair strip 0 store failed (row0 %u rows %u)\n",
                           strips[0].row0, strips[0].rows);
            return false;
        }
        if (!gaudi_launcher_mme_fence_widen(l)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair widen fence not armed (strip 1)\n");
            return false;
        }
        if (!desc_cast_f16_to_f32_strip(l, c1_va, dst_va, strips[1].row0, strips[1].rows, n, n_tok, 1u)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair strip 1 store failed (row0 %u rows %u)\n",
                           strips[1].row0, strips[1].rows);
            return false;
        }
        // One pass for the pair (the rung's l->flush_pass(); identical to
        // gaudi_launcher_strip_per_pass_flush, which is just l.flush_pass()).
        if (l.flush_pass() != 0) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: pair pass flush failed\n");
            return false;
        }
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: strip ENGAGED %s strip 1/2 row0 %u rows %u "
                          "(A 0x%llx B 0x%llx C 0x%llx, K=2 cumulative pair)\n",
                          dst->name, strips[0].row0, strips[0].rows, (unsigned long long) a16_va,
                          (unsigned long long) b_va, (unsigned long long) c_va);
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: strip ENGAGED %s strip 2/2 row0 %u rows %u "
                          "(A 0x%llx B 0x%llx C 0x%llx, K=2 cumulative pair)\n",
                          dst->name, strips[1].row0, strips[1].rows, (unsigned long long) a16_va,
                          (unsigned long long) b1_va, (unsigned long long) c1_va);
        }
        return true;
    }
    for (uint32_t si = 0; si < (uint32_t) strips.size(); ++si) {
        const kxn_strip & s = strips[si];
        if (!gaudi_launcher_mme_cast_signal(l, cast_sob32)) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: cast signal not armed (strip %u)\n", si);
            return false;
        }
        gaudi_launch_desc dq = {};
        dq.kernel_name       = "dequant_q4_0_f16_blk128";
        dq.index_space[0]    = (s.rows / 128u) * B;
        dq.index_space[1]    = 0;
        dq.n_inputs          = 2;
        dq.n_outputs         = 1;
        dq.parts_hint        = kKxnStripDequantParts;
        // h1394: the strip chain's dequant is ordered by the MME cast monitors
        // (no intra-TPC range dependency); skip the launcher's fallback wait.
        dq.deps_declared     = true;
        dq.tensors[0]        = { q_va + (uint64_t) (s.row0 / 512u) * B * 8192u,
                                 { (uint32_t) q_bytes, 0, 0, 0, 0 }, 1, {} };
        dq.tensors[1]        = { d_va + (uint64_t) s.row0 * 2u, { w_pad, B, 0, 0, 0 }, 2, {} };
        dq.tensors[2]        = { b_va, { s.rows, k, 0, 0, 0 }, 2, {} };
        if (l.launch(dq) != 0) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: dequant launch failed (strip %u row0 %u "
                           "rows %u)\n",
                           si, s.row0, s.rows);
            return false;
        }
        const mme::desc_shape  shape = { n_tok, s.rows, k };
        const mme::seam_operands ops = { a16_va, b_va, c_va, mme_sob32, /*bind_sob=*/true };
        gaudi_raw_dispatch       raw{};
        std::string              err;
        if (!mme_prepare_fp16_ab(l, shape, ops, &raw, mme::desc_dtype::fp16, &err, /*fence=*/true, trace)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: prepare strip %u: %s\n", si,
                           err.empty() ? "(no reason)" : err.c_str());
            return false;
        }
        if (!gaudi_launcher_queue_mme(l, raw)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: queue-in-pass refused (strip %u)\n", si);
            return false;
        }
        const bool widen_fence_ok = store_parts > 1u
                                        ? gaudi_launcher_mme_fence_widen_fanout(l)
                                        : gaudi_launcher_mme_fence_widen(l);
        if (!widen_fence_ok) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: widen fence not armed (strip %u)\n", si);
            return false;
        }
        if (!desc_cast_f16_to_f32_strip(l, c_va, dst_va, s.row0, s.rows, n, n_tok, store_parts)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: strip store failed (strip %u row0 %u rows "
                           "%u)\n",
                           si, s.row0, s.rows);
            return false;
        }
        if (gaudi_launcher_strip_per_pass_flush(l) != 0) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: strip claim: strip %u pass flush failed\n", si);
            return false;
        }
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: strip ENGAGED %s strip %u/%u row0 %u rows %u "
                          "(A 0x%llx B 0x%llx C 0x%llx)\n",
                          dst->name, si + 1u, (uint32_t) strips.size(), s.row0, s.rows,
                          (unsigned long long) a16_va, (unsigned long long) b_va, (unsigned long long) c_va);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// h1472 Item 1 — the Q8_0 multi-token KxN on-the-fly strip claim, the sibling
// of mme_mul_mat_kxn_claim tried right after it when GGML_GAUDI_Q8_KXN permits
// (three-state kxn_mode in gaudi-kxn-strip.h: default AUTO engages only when
// n_tok >= 8 = kKxnQ8AutoMinTok 8, exact "0" is off, any other value forces
// every n_tok > 1). It reads the SAME Q8_0 natural plane the decode GEMV reads
// (gaudi_q8_0_repack / q8_repack_ensure — one repack per tensor, no second
// plane), dequantizes one strip into the same scratch f16 B slot the Q4 strip
// claim uses (slots 20..22) and runs the same chain:
//   A: f32 -> f16 cast once, its own pass flushed before the loop
//   strip i: arm the cast signal (0x401), launch dequant_q8_0_f16 (parts_hint
//            24, index space (rows/128)*(k/32)) into slot B, prepare + queue
//            the fenced `ab` MME (0x400), arm the widen fence, launch the
//            strided strip store (ggml_cast_f16_to_f32, row0-aware), flush the
//            strip's pass.
// The strip decomposition is the Q4 one (kxn_strip_decompose with the shared
// strip width knob, n % 128 == 0, strips rows % 128 == 0, row0 % 512 == 0),
// plus the Q8 kernel's own row0 % 256 == 0 requirement; the Q8 natural plane's
// volumes are re-derived for one byte per weight (n_pad = ceil(n/256)*256,
// q_bytes = n_pad * k, d_bytes = n_pad * (k/32) * 2). The q view is shifted by
// row0 bytes (a 256-row window's byte offset equals its row offset) and the d
// view by row0 f16 elements. fits_one_activation is checked for the whole
// shape and for every strip, as in the Q4 claim.
// Every pure guard runs before any side effect (the first is the shared
// natural-plane ensure, then scratch slots, flush, cast, submit); a refusal
// falls through to the TPC Q8 path unchanged.
bool mme_mul_mat_q8_kxn_claim(ggml::gaudi::launcher &                  l,
                              ggml::gaudi::gaudi_dispatch_state &       state,
                              const ggml_tensor *                       w,
                              ggml_tensor *                             dst,
                              uint32_t                                  n,
                              uint32_t                                  k,
                              uint32_t                                  n_tok) {
    using namespace ggml::gaudi;
    const kxn_mode mode = ops_knobs::instance().q8_kxn_mode();
    if (mode == kxn_mode::off) {
        return false;
    }
    // The shared strip-width knob: 0 (default) is one full-M strip; a split
    // width or "half" decomposes into multiple strips, run serially here.
    const uint32_t     strip_width = ops_knobs::instance().q4_kxn_strip_rows();
    const bool         trace       = ops_knobs::instance().claim_trace();
    const bool         dt_bf16     = mme_seam_is_bf16(mme_seam_dt(), w->type);
    const ggml_tensor * x          = dst->src[1];

    std::vector<kxn_strip> strips;
    kxn_q8_guard_inputs    g;
    g.n              = n;
    g.k              = k;
    g.n_tok          = n_tok;
    g.mode           = mode;
    g.weight_q8_0    = w->type == GGML_TYPE_Q8_0;
    g.seam_fp16      = !dt_bf16;
    g.dst_f32_contig = dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst);
    g.real_device    = l.real_device();
    g.fd_and_shape   = l.device_fd() >= 0 && n > 0 && k > 0 && n_tok > 0;
    g.x_f32_contig   = x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x);
    g.w_contig       = ggml_is_contiguous(w);
    g.w_device_buffer = w->buffer != nullptr && !ggml_backend_buffer_is_host(w->buffer) && w->data != nullptr;
    g.tpc_eligible   = f16_plane_tpc_eligible(n, k);
    g.plane_ok       = state.arena != nullptr;  // dereferenced by the ensure below
    kxn_q8_refusal gr = kxn_q8_claim_guards(g);
    if (gr == kxn_q8_refusal::ok) {
        g.strips_valid   = kxn_strip_decompose(n, strip_width, strips) && kxn_q8_strips_valid(strips);
        g.worth_it       = mme::mme_weight_worth_it(n, k, n_tok);
        g.mme_mul_mat    = ops_knobs::instance().mme_mul_mat();
        g.mme_in_pass    = ops_knobs::instance().mme_in_pass();
        g.in_pass_ready  = g.mme_in_pass && gaudi_launcher_mme_in_pass_ready(l);
        g.buffers_fenced = g.in_pass_ready && gaudi_launcher_mme_buffers_fenced(l);
        gr               = kxn_q8_claim_guards(g);
    }
    if (gr == kxn_q8_refusal::ok) {
        g.one_activation = mme::fits_one_activation({ n_tok, n, k }, mme::desc_dtype::fp16,
                                                    /*w_transposed=*/false);
        g.strip_plans_ok = g.one_activation;
        for (const kxn_strip & s : strips) {
            if (!g.strip_plans_ok) {
                break;
            }
            if (!mme::fits_one_activation({ n_tok, s.rows, k }, mme::desc_dtype::fp16,
                                          /*w_transposed=*/false)) {
                g.strip_plans_ok = false;
                break;
            }
        }
        gr = kxn_q8_claim_guards(g);
    }
    if (gr != kxn_q8_refusal::ok) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: Q8 strip claim refused %s (%s, mode %s)\n", dst->name,
                          kxn_q8_refusal_name(gr), kxn_mode_name(mode));
        }
        return false;
    }
    // -- pure guards passed -------------------------------------------------
    // h1492: the widen-store partition hint, read once (cached by ops_knobs):
    // 1 is the shipped single-partition store and plain (TPC0) widen fence;
    // > 1 widens the fence to the fan-out form and splits the store across
    // that many TPC partitions.
    const uint32_t strip_store_parts = ops_knobs::instance().q8_strip_store_parts();
    const int      fd     = l.device_fd();
    const uint64_t dst_va = gaudi_tensor_addr(dst, fd);
    if (dst_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: dst has no device address\n");
        return false;
    }
    // Ensure the one shared Q8 natural plane (the GEMV's w_q / w_d). A build
    // failure refuses cleanly: the op falls through to the TPC Q8 path.
    uint64_t q_va = 0, d_va = 0;
    if (!ggml::gaudi::gaudi_q8_0_repack(*state.arena, fd, w, q_va, d_va) || q_va == 0 || d_va == 0) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: Q8 strip claim refused %s (natural plane unavailable)\n",
                          dst->name);
        }
        return false;
    }
    // -- first side effect beyond the shared plane cache: below --------------
    const uint32_t B     = k / 32u;
    const uint32_t w_pad = kxn_q8_n_pad(n);
    const uint64_t q_bytes = kxn_q8_q_bytes(n, k);
    uint32_t max_rows = 0;
    for (const kxn_strip & s : strips) {
        if (s.rows > max_rows) {
            max_rows = s.rows;
        }
    }
    const size_t a16_bytes = (size_t) k * n_tok * 2u;
    const size_t b_bytes   = (size_t) max_rows * k * 2u;
    const size_t c_bytes   = (size_t) max_rows * n_tok * 2u;
    const uint64_t a16_va  = l.scratch_slot(kKxnStripScratchASlot, a16_bytes);
    const uint64_t b_va    = l.scratch_slot(kKxnStripScratchBSlot, b_bytes);
    const uint64_t c_va    = l.scratch_slot(kKxnStripScratchCSlot, c_bytes);
    if (a16_va == 0 || b_va == 0 || c_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: scratch slots unavailable\n");
        return false;
    }
    if (trace) {
        GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: Q8 strip claim %s strips %u strip_width %u max_rows %u "
                      "(N=%u K=%u n_tok=%u, Q8_0 weight %s, natural q 0x%llx d 0x%llx, q_bytes %llu)\n",
                      dst->name, (uint32_t) strips.size(), strip_width, max_rows, n, k, n_tok, w->name,
                      (unsigned long long) q_va, (unsigned long long) d_va, (unsigned long long) q_bytes);
    }
    // A: cast the f32 activation once, its own pass flushed before the loop.
    // Only this Q8 strip claim opts into host-activation staging (h1493).
    if (!desc_cast_wide_act(l, "ggml_cast_f32_to_f16", x, a16_va, k, n_tok, 1u, 0u, 0u, true)) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: activation cast failed\n");
        return false;
    }
    if (l.flush_pass() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: cast pass flush failed\n");
        return false;
    }
    const uint32_t cast_sob32 = (uint32_t) (smsync::sob_addr(0u, gaudi_mme_sob_cast(0)) & 0xFFFFFFFFull);
    const uint32_t mme_sob32  = (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(GAUDI2_QID_DCORE0_MME_0_0),
                                                            gaudi_mme_sob_mme(0)) & 0xFFFFFFFFull);
    for (uint32_t si = 0; si < (uint32_t) strips.size(); ++si) {
        const kxn_strip & s = strips[si];
        if (!gaudi_launcher_mme_cast_signal(l, cast_sob32)) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: cast signal not armed (strip %u)\n", si);
            return false;
        }
        gaudi_launch_desc dq = {};
        dq.kernel_name       = "dequant_q8_0_f16";
        dq.index_space[0]    = (s.rows / 128u) * B;
        dq.index_space[1]    = 0;
        dq.n_inputs          = 2;
        dq.n_outputs         = 1;
        dq.parts_hint        = kKxnStripDequantParts;
        // h1394: the strip chain's dequant is ordered by the MME cast monitors
        // (no intra-TPC range dependency); skip the launcher's fallback wait.
        dq.deps_declared     = true;
        dq.tensors[0]        = { q_va + (uint64_t) s.row0, { (uint32_t) q_bytes, 0, 0, 0, 0 }, 1, {} };
        dq.tensors[1]        = { d_va + (uint64_t) s.row0 * 2u, { w_pad, B, 0, 0, 0 }, 2, {} };
        dq.tensors[2]        = { b_va, { s.rows, k, 0, 0, 0 }, 2, {} };
        if (l.launch(dq) != 0) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: dequant launch failed (strip %u row0 %u "
                           "rows %u)\n",
                           si, s.row0, s.rows);
            return false;
        }
        const mme::desc_shape    shape = { n_tok, s.rows, k };
        const mme::seam_operands ops   = { a16_va, b_va, c_va, mme_sob32, /*bind_sob=*/true };
        gaudi_raw_dispatch       raw{};
        std::string              err;
        // h1477: opt the Q8 strip claim into CB residency (the same
        // GGML_GAUDI_MME_CB_RESIDENT gate the dense claim uses; "0" keeps the
        // legacy shared slot-3 path byte for byte) and time the prepare call.
        mme::mme_strip_prepare_result resident_result;
        const auto                    prep_t0  = std::chrono::steady_clock::now();
        const bool                    prepared = mme_prepare_fp16_ab(
            l, shape, ops, &raw, mme::desc_dtype::fp16, &err, /*fence=*/true, trace,
            /*recipe_base_offset=*/0x820, /*cb_override_va=*/0, /*cb_override_bytes=*/0, /*fast_moe=*/false,
            /*allow_resident=*/true, &resident_result);
        const auto prep_t1 = std::chrono::steady_clock::now();
        mme::mme_strip_prepare_note(
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(prep_t1 - prep_t0).count(),
            resident_result);
        if (!prepared) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: prepare strip %u: %s\n", si,
                           err.empty() ? "(no reason)" : err.c_str());
            return false;
        }
        if (!gaudi_launcher_queue_mme(l, raw)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: queue-in-pass refused (strip %u)\n", si);
            return false;
        }
        const bool widen_fence_ok = strip_store_parts > 1u
                                        ? gaudi_launcher_mme_fence_widen_fanout(l)
                                        : gaudi_launcher_mme_fence_widen(l);
        if (!widen_fence_ok) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: widen fence not armed (strip %u)\n", si);
            return false;
        }
        if (!desc_cast_f16_to_f32_strip(l, c_va, dst_va, s.row0, s.rows, n, n_tok, strip_store_parts)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: strip store failed (strip %u row0 %u rows "
                           "%u)\n",
                           si, s.row0, s.rows);
            return false;
        }
        if (gaudi_launcher_strip_per_pass_flush(l) != 0) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: Q8 strip claim: strip %u pass flush failed\n", si);
            return false;
        }
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: Q8 strip ENGAGED %s strip %u/%u row0 %u rows %u "
                          "(A 0x%llx B 0x%llx C 0x%llx)\n",
                          dst->name, si + 1u, (uint32_t) strips.size(), s.row0, s.rows,
                          (unsigned long long) a16_va, (unsigned long long) b_va, (unsigned long long) c_va);
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// h1403 — the native FP8 (E4M3) MUL_MAT claim (GGML_GAUDI_FP8, default ON
// since h1411; GGML_GAUDI_FP8=0 opts out).
//
// Contract and mapping: gaudi-fp8.h. Sequence (one claimed op, one pass; the
// h1357 rule):
//   [dynamic amax only] ggml_fp8_amax_f32: x {K*n_tok} -> partial {64} f32
//   ggml_fp8_quant[_dyn]_f32: x -> fp8_143 A {K, n_tok} (static scale: the
//       src[3] scalar tensor; dynamic: amax = max(partials), x_scale =
//       amax * (1/240), written to scratch)
//   MME fp8_143_c_bf16 `abt` pair: A fp8 {K, n_tok} x B fp8 {N, K} -> C bf16
//       {N, n_tok} (the weight plane is rule-A mapped at set_tensor)
//   [h1404, n_tok == 1 and GGML_GAUDI_FP8_TPC_PLANE=1 only] TPC fp8 GEMV
//       ggml_gemv_f8_e4m3_lanes over the N-fastest plane instead of the MME
//   ggml_fp8_epilogue_f32: dst = C * ((w_scale * row_mult) * x_scale)
// Ordering: quant's cast signal (SOB 0x401) -> MME cast monitors; MME fence ->
// epilogue. Amax -> quant is the launcher's automatic scratch range RAW edge.
// Scratch slots: 25 A, 26 C, 27 amax partials, 28 dynamic x_scale (the strip
// route owns 20..24). All guards run before any side effect (scratch slot,
// pass flush, arena reserve, launch, queue); a refusal leaves the op to fall
// through unchanged.
// ---------------------------------------------------------------------------
static ggml::gaudi::gaudi_tensor_view fp8_tensor_view(uint64_t va, uint32_t d0, uint32_t d1, uint32_t es) {
    ggml::gaudi::gaudi_tensor_view v = {};
    v.device_addr                    = va;
    v.dims[0]                        = d0;
    v.dims[1]                        = d1;
    v.element_size                   = es;
    return v;
}

namespace {
// h1407: the operands of one FP8 MUL_MAT claim step (a dense MUL_MAT or one
// MUL_MAT_ID expert chunk). Everything shape/plane/scale-specific is explicit
// so the dense claim and the MoE chunk dispatch share the exact descriptor
// sequence and numerics.
struct fp8_claim_operands {
    const char * name         = "";
    uint32_t     n            = 0;
    uint32_t     k            = 0;
    uint32_t     n_tok        = 0;
    uint64_t     x_va         = 0;
    uint64_t     dst_va       = 0;
    uint64_t     plane_va     = 0;
    uint64_t     row_mult_va  = 0;
    uint64_t     tpc_plane_va = 0;
    uint64_t     ws_va        = 0;
    uint64_t     xs_tensor_va = 0;  // static input scale (0 when dyn)
    uint32_t     remapped_rows = 0;
    bool         ws_scalar    = false;
    bool         dyn          = false;
    bool         moe          = false;  // trace tag only
    // h1417 (FP8 #1): hoisted shared activation for the batched F8 MoE op at
    // n_tok == 1 && b_rows == 1. When moe_hoist is set, x_va is the op's one
    // gathered f32 input row, shared_a_va its one fp8 activation plane,
    // shared_p_va the amax partials (dyn only) and shared_xs_va the shared
    // dynamic scale (dyn only); every record's MME reads them. Only
    // hoist_owner launches the shared amax/cast signal/quant; every record
    // tags its MME record GAUDI_MME_REQ_CAST_SHARED.
    uint64_t     shared_a_va  = 0;
    uint64_t     shared_p_va  = 0;
    uint64_t     shared_xs_va = 0;
    bool         hoist_owner  = false;
    bool         moe_hoist    = false;
};
}  // namespace

// The FP8 MUL_MAT sequence shared by the dense claim and the MoE expert
// chunks. Same scratch slots, descriptors, merge/fence handling and numerics.
static bool fp8_mul_mat_core(ggml::gaudi::launcher & l, const fp8_claim_operands & o) {
    using namespace ggml::gaudi;
    const bool trace = ops_knobs::instance().claim_trace();
    if (!ops_knobs::instance().fp8()) {
        return false;
    }
    const int      fd    = l.device_fd();
    const uint32_t n     = o.n;
    const uint32_t k     = o.k;
    const uint32_t n_tok = o.n_tok;
    if (fd < 0 || n == 0 || k == 0 || n_tok == 0) {
        return false;
    }
    const uint64_t x_va         = o.x_va;
    const uint64_t dst_va       = o.dst_va;
    const uint64_t plane_va     = o.plane_va;
    const uint64_t row_mult_va  = o.row_mult_va;
    const uint64_t tpc_plane_va = o.tpc_plane_va;
    const uint64_t ws_va        = o.ws_va;
    const uint64_t xs_tensor_va = o.xs_tensor_va;
    const bool     sa_scalar    = o.ws_scalar;
    const bool     dyn          = o.dyn;
    const char *   name         = o.name;
    if (x_va == 0 || dst_va == 0 || ws_va == 0 || (!dyn && xs_tensor_va == 0) || plane_va == 0 ||
        row_mult_va == 0) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 %sclaim refused %s (an operand has no device "
                          "address)\n", o.moe ? "MOE chunk " : "", name);
        }
        return false;
    }
    const uint64_t total = (uint64_t) k * (uint64_t) n_tok;
    if (dyn && total >= (1ull << 30)) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 %sclaim refused %s (activation too large for "
                          "the amax index range)\n", o.moe ? "MOE chunk " : "", name);
        }
        return false;
    }

    // -- all pure guards passed: scratch slots are the first side effect -----
    // h1404: n_tok == 1 with a TPC plane (built only with the opt-in
    // GGML_GAUDI_FP8_TPC_PLANE=1) takes the TPC fp8 GEMV body (no MME C
    // plane, no epilogue); every other case, including the h1409 default
    // n_tok == 1 (no TPC plane), keeps the h1403 MME path.
    const bool     tpc_gemv = (n_tok == 1) && (tpc_plane_va != 0);
    const size_t   a_bytes  = (size_t) k * (size_t) n_tok;  // 1 B/element fp8_143
    const size_t   c_bytes  = tpc_gemv ? 0u : (size_t) (((n + 127u) / 128u) * 128u) * (size_t) n_tok * 2u;
    const size_t   p_bytes  = (size_t) fp8::kAmaxPartials * sizeof(float);
    const size_t   xs_bytes = 256u;
    // h1410: in a batched MoE op every record gets its own chain slot (SOB
    // pair + CB page) and its own scratch sub-range; outside one the shipped
    // constants and slots are unchanged. TPC GEMV chunks stay on the tracked
    // shared slots (only TPC launches read/write them).
    const bool     merged = ops_knobs::instance().mme_in_pass() && gaudi_launcher_mme_in_pass_ready(l);
    mme_claim_slot slot{};
    const bool     moe_batched = gaudi_launcher_moe_batch_active(l) && merged && gaudi_launcher_mme_claim_slot(l, &slot);
    // h1417 (FP8 #1): the hoisted MoE path. The shared gather/amax/quant
    // regions live in the op's scratch block (shared_a_va != 0), so the
    // per-record A/partials/xs scratch claims are skipped; only the record's
    // C plane stays per-record scratch.
    const bool     hoisted     = moe_batched && o.moe_hoist;
    if (o.moe_hoist && (!moe_batched || tpc_gemv)) {
        return false;
    }
    if (hoisted && (o.shared_a_va == 0 || (dyn && (o.shared_p_va == 0 || o.shared_xs_va == 0)))) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 hoist: shared activation scratch unavailable\n");
        return false;
    }
    const bool     rec_scratch = moe_batched && !tpc_gemv;
    auto           claim_scratch = [&](uint32_t tag, size_t bytes) -> uint64_t {
        return rec_scratch ? gaudi_launcher_claim_scratch(l, tag, bytes) : l.scratch_slot(tag, bytes);
    };
    const uint64_t a_va   = hoisted ? o.shared_a_va : claim_scratch(fp8::kScratchASlot, a_bytes);
    const uint64_t c_va   = tpc_gemv ? 0u : claim_scratch(fp8::kScratchCSlot, c_bytes);
    uint64_t       p_va   = 0;
    uint64_t       xs_va  = 0;
    if (dyn) {
        p_va  = hoisted ? o.shared_p_va : claim_scratch(fp8::kScratchPartialSlot, p_bytes);
        xs_va = hoisted ? o.shared_xs_va : claim_scratch(fp8::kScratchXScaleSlot, xs_bytes);
    }
    if (a_va == 0 || (!tpc_gemv && c_va == 0) || (dyn && (p_va == 0 || xs_va == 0))) {
        GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: scratch slots unavailable\n");
        return false;
    }
    const uint32_t cast_sob32 =
        (uint32_t) (smsync::sob_addr(0u, slot.cast_sob_id) & 0xFFFFFFFFull);
    const uint32_t mme_sob32 =
        (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(GAUDI2_QID_DCORE0_MME_0_0), slot.mme_sob_id) &
                    0xFFFFFFFFull);

    auto build_amax = [&]() {
        gaudi_launch_desc d = {};
        d.kernel_name       = "ggml_fp8_amax_f32";
        d.index_space[0]    = fp8::kAmaxPartials;
        d.index_space[1]    = 1;
        d.n_inputs          = 1;
        d.n_outputs         = 1;
        d.parts_hint        = slot.parts_cap != 0 ? slot.parts_cap : fp8::kClaimParts;
        d.tpc_offset        = slot.tpc_offset;
        d.n_tok             = n_tok;
        d.items_are_streams = true;
        d.tensors[0]        = fp8_tensor_view(x_va, (uint32_t) total, 0, 4);
        d.tensors[1]        = fp8_tensor_view(p_va, fp8::kAmaxPartials, 0, 4);
        return d;
    };
    auto build_quant = [&]() {
        gaudi_launch_desc d = {};
        d.index_space[0]    = ((k + 255u) / 256u) * n_tok;
        d.index_space[1]    = 1;
        d.parts_hint        = slot.parts_cap != 0 ? slot.parts_cap : fp8::kClaimParts;
        d.tpc_offset        = slot.tpc_offset;
        d.n_tok             = n_tok;
        d.items_are_streams = true;
        if (dyn) {
            d.kernel_name = "ggml_fp8_quant_dyn_f32";
            d.n_inputs    = 2;
            d.n_outputs   = 2;
            d.tensors[0]  = fp8_tensor_view(x_va, k, n_tok, 4);
            d.tensors[1]  = fp8_tensor_view(p_va, fp8::kAmaxPartials, 0, 4);
            d.tensors[2]  = fp8_tensor_view(a_va, k, n_tok, 1);
            d.tensors[3]  = fp8_tensor_view(xs_va, 1, 0, 4);
        } else {
            d.kernel_name = "ggml_fp8_quant_f32";
            d.n_inputs    = 2;
            d.n_outputs   = 1;
            d.tensors[0]  = fp8_tensor_view(x_va, k, n_tok, 4);
            d.tensors[1]  = fp8_tensor_view(xs_tensor_va, 1, 0, 4);
            d.tensors[2]  = fp8_tensor_view(a_va, k, n_tok, 1);
        }
        return d;
    };
    auto build_epilogue = [&](bool declared) {
        gaudi_launch_desc d = {};
        d.kernel_name       = "ggml_fp8_epilogue_f32";
        // h1403 (W8): one work item per 128-channel block (the kernel loops
        // every token of the block, so the per-channel scale is loaded once
        // and the index space is nb, not nb * token blocks).
        d.index_space[0]    = (n + fp8::kEpilogueChannelBlock - 1u) / fp8::kEpilogueChannelBlock;
        d.index_space[1]    = 1;
        d.n_inputs          = 4;
        d.n_outputs         = 1;
        // h1403 (W8): the merged pass orders the epilogue behind the MME with
        // the fan-out widen (gaudi_launcher_mme_fence_widen_fanout): each
        // active epilogue partition's CB heads with packet_fence{id 3, target
        // 1, dec 1} on its OWN TPC QMAN, and the record's MME monitor set
        // credits every active TPC's fence register (up to 4 payload writes
        // per armed monitor). The full fan-out is what makes the epilogue
        // bandwidth-bound; a single-credit fence deadlocks any multi-partition
        // launch. The non-merged fallback has no fence and keeps the same
        // fan-out.
        d.parts_hint        = slot.parts_cap != 0 ? slot.parts_cap : fp8::kClaimParts;
        d.tpc_offset        = slot.tpc_offset;
        d.n_tok             = n_tok;
        d.deps_declared     = declared;
        d.items_are_streams = true;
        d.tensors[0]        = fp8_tensor_view(c_va, n, n_tok, 2);
        d.tensors[1]        = fp8_tensor_view(ws_va, sa_scalar ? 1u : n, 0, 4);
        d.tensors[2]        = fp8_tensor_view(row_mult_va, n, 0, 4);
        d.tensors[3]        = fp8_tensor_view(dyn ? xs_va : xs_tensor_va, 1, 0, 4);
        d.tensors[4]        = fp8_tensor_view(dst_va, n, n_tok, 4);
        return d;
    };

    if (tpc_gemv) {
        // h1404: one-token decode on the TPC fp8 GEMV body (lanes over rows,
        // 256-row items, N-fastest 4-way-interleaved plane). Own pass (h1357):
        // flush before and after, arena reserved for amax(dyn) + quant + GEMV.
        if (!moe_batched) {
            if (l.flush_pass() != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 gemv claim: pass flush before the claim "
                               "failed\n");
                return false;
            }
            const uint64_t need = (uint64_t) l.batch_arena_op_bytes(fp8::kClaimParts) * (dyn ? 3u : 2u);
            if (l.ensure_batch_arena(need) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 gemv claim: arena reservation failed "
                               "(need %llu B)\n", (unsigned long long) need);
                return false;
            }
        }
        if (dyn) {
            gaudi_launch_desc d = build_amax();
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 gemv claim: amax launch failed\n");
                return false;
            }
        }
        {
            gaudi_launch_desc d = build_quant();
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 gemv claim: activation quant launch "
                               "failed\n");
                return false;
            }
        }
        {
            const uint32_t    np = fp8::tpc_padded_rows(n);
            gaudi_launch_desc d  = {};
            d.kernel_name        = "ggml_gemv_f8_e4m3_lanes";
            d.index_space[0]     = np / 256u;
            d.index_space[1]     = 1;
            d.parts_hint         = slot.parts_cap != 0 ? slot.parts_cap : fp8::kClaimParts;
            d.tpc_offset         = slot.tpc_offset;
            d.n_tok              = 1;
            d.n_inputs           = 5;
            d.n_outputs          = 1;
            d.tensors[0]         = fp8_tensor_view(a_va, k, 1, 1);
            d.tensors[1]         = fp8_tensor_view(tpc_plane_va, np, k, 1);
            d.tensors[2]         = fp8_tensor_view(ws_va, sa_scalar ? 1u : n, 0, 4);
            d.tensors[3]         = fp8_tensor_view(row_mult_va, n, 0, 4);
            d.tensors[4]         = fp8_tensor_view(dyn ? xs_va : xs_tensor_va, 1, 0, 4);
            d.tensors[5]         = fp8_tensor_view(dst_va, n, 1, 4);
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 gemv claim: launch failed\n");
                return false;
            }
        }
        if (!moe_batched && l.flush_pass() != 0) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 gemv claim: pass flush failed\n");
            return false;
        }
        if (trace) {
            if (o.moe) {
                GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 MOE GEMV ENGAGED %s (N=%u K=%u n_tok=1, "
                              "A 0x%llx B 0x%llx, scale %s/%s, %u/%u rows remapped)\n",
                              name, n, k, (unsigned long long) a_va, (unsigned long long) tpc_plane_va,
                              sa_scalar ? "scalar" : "per-channel", dyn ? "dynamic amax/240" : "input_scale",
                              o.remapped_rows, n);
            } else {
                GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 GEMV ENGAGED %s (N=%u K=%u n_tok=1, "
                              "A 0x%llx B 0x%llx, scale %s/%s, %u/%u rows remapped)\n",
                              name, n, k, (unsigned long long) a_va, (unsigned long long) tpc_plane_va,
                              sa_scalar ? "scalar" : "per-channel", dyn ? "dynamic amax/240" : "input_scale",
                              o.remapped_rows, n);
            }
        }
        return true;
    }

    if (merged) {
        // h1357: the claimed op gets a pass of its own; h1410: inside a batched
        // MoE op the pass stays open across chunks (the op reserved the arena
        // for all of them up front).
        if (!moe_batched) {
            if (l.flush_pass() != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: pass flush before the claim failed\n");
                return false;
            }
            // h1400 rule: reserve the whole pass's image-arena append up front at
            // the clean pass boundary (amax + quant + full-fan-out epilogue; the
            // MME CBs live in slot-3 scratch, not the image arena).
            uint64_t need = (uint64_t) l.batch_arena_op_bytes(fp8::kClaimParts) * (dyn ? 3u : 2u);
            if (l.ensure_batch_arena(need) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: arena reservation failed "
                               "(need %llu B)\n", (unsigned long long) need);
                return false;
            }
        }
        if (dyn && (!hoisted || o.hoist_owner)) {
            gaudi_launch_desc d = build_amax();
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: amax launch failed\n");
                return false;
            }
        }
        // h1417 (FP8 #1): in the hoisted MoE pass only the owner record runs
        // the shared cast launch and arms the cast signal; every record's
        // cast monitors watch the one shared cast SOB 0x401 (no cast chain).
        if (!hoisted || o.hoist_owner) {
            if (!gaudi_launcher_mme_cast_signal(l, cast_sob32)) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: cast signal not armed\n");
                return false;
            }
            // h1412: in a batched MoE op record ri > 0's cast launch waits behind
            // the previous record's cast (per-record TPC fence credit), keeping
            // the records' casts in completion order on the shared MME fence.
            if (!hoisted && moe_batched && rec_scratch && slot.cast_sob_id != gaudi_mme_sob_cast(0u)) {
                if (!gaudi_launcher_mme_cast_chain_fence(l)) {
                    GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: cast chain fence not armed\n");
                    return false;
                }
            }
            {
                gaudi_launch_desc d = build_quant();
                if (l.launch(d) != 0) {
                    GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: activation quant launch failed\n");
                    return false;
                }
            }
        }
        {
            const mme::desc_shape  shape = { n_tok, n, k };
            const mme::seam_operands ops = { a_va, plane_va, c_va, mme_sob32, /*bind_sob=*/true };
            gaudi_raw_dispatch       raw{};
            std::string              err;
            if (!mme_prepare_fp16_abt(l, shape, ops, &raw, mme::desc_dtype::fp8_143_c_bf16, &err,
                                      gaudi_launcher_mme_buffers_fenced(l), trace, 0x820, slot.cb_va,
                                      slot.cb_slot_bytes, moe_batched)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: prepare: %s\n",
                               err.empty() ? "(no reason)" : err.c_str());
                return false;
            }
            if (hoisted && !gaudi_launcher_mme_cast_shared(l)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: shared cast not armed\n");
                return false;
            }
            if (!gaudi_launcher_queue_mme(l, raw)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: queue-in-pass refused\n");
                return false;
            }
        }
        if (!gaudi_launcher_mme_fence_widen_fanout(l)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: epilogue fence not armed\n");
            return false;
        }
        {
            gaudi_launch_desc d = build_epilogue(/*declared=*/true);
            if (l.launch(d) != 0) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: epilogue launch failed\n");
                return false;
            }
        }
        if (merged && !moe_batched) {
            if (l.flush_pass() != 0) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: pass flush after the claim failed\n");
                return false;
            }
        }
    } else {
        // Non-merged fallback (GGML_GAUDI_MME_IN_PASS=0 or a launcher without
        // the pass-program transport): host-drained stages, blocking MME submit.
        if (dyn) {
            gaudi_launch_desc d = build_amax();
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: amax launch failed\n");
                return false;
            }
            if (l.synchronize() != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: amax drain failed\n");
                return false;
            }
        }
        {
            gaudi_launch_desc d = build_quant();
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: activation quant launch failed\n");
                return false;
            }
        }
        if (l.drain_claim_cast() != 0) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: activation quant did not drain\n");
            return false;
        }
        {
            const mme::desc_shape  shape = { n_tok, n, k };
            const mme::seam_operands ops = { a_va, plane_va, c_va, mme_sob32, /*bind_sob=*/true };
            uint64_t               wall = 0;
            std::string            err;
            if (!mme_submit_fp16_abt(l, shape, ops, &wall, &err, mme::desc_dtype::fp8_143_c_bf16,
                                     /*skip_sob_wait=*/false, trace, session_knobs::instance().arc_debug())) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: submit: %s\n",
                               err.empty() ? "(no reason)" : err.c_str());
                return false;
            }
        }
        {
            gaudi_launch_desc d = build_epilogue(/*declared=*/false);
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: epilogue launch failed\n");
                return false;
            }
        }
        if (l.flush_pass() != 0) {
            GGML_LOG_ERROR("ggml-gaudi: mme-mulmat seam: fp8 claim: pass flush failed\n");
            return false;
        }
    }
    if (trace) {
        if (o.moe) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 MOE ENGAGED %s (N=%u K=%u n_tok=%u, A 0x%llx B "
                          "0x%llx C 0x%llx, scale %s/%s, %u/%u rows remapped)\n",
                          name, n, k, n_tok, (unsigned long long) a_va, (unsigned long long) plane_va,
                          (unsigned long long) c_va, sa_scalar ? "scalar" : "per-channel",
                          dyn ? "dynamic amax/240" : "input_scale", o.remapped_rows, n);
            if (hoisted) {
                GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 MOE HOIST %s (%s, shared A 0x%llx xs 0x%llx, "
                              "cast SOB 0x401)\n",
                              name, o.hoist_owner ? "owner" : "shared", (unsigned long long) a_va,
                              (unsigned long long) (dyn ? xs_va : xs_tensor_va));
            }
        } else {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 ENGAGED %s (N=%u K=%u n_tok=%u, A 0x%llx B "
                          "0x%llx C 0x%llx, scale %s/%s, %u/%u rows remapped)\n",
                          name, n, k, n_tok, (unsigned long long) a_va, (unsigned long long) plane_va,
                          (unsigned long long) c_va, sa_scalar ? "scalar" : "per-channel",
                          dyn ? "dynamic amax/240" : "input_scale", o.remapped_rows, n);
        }
    }
    return true;
}

// The dense FP8 MUL_MAT claim: the h1403 contract guards, then the shared
// core with the tensor's own plane / scale operands.
bool mme_mul_mat_fp8_claim(ggml::gaudi::launcher & l,
                           const ggml_tensor *     w,
                           ggml_tensor *           dst,
                           uint32_t                n,
                           uint32_t                k,
                           uint32_t                n_tok) {
    using namespace ggml::gaudi;
    const bool trace = ops_knobs::instance().claim_trace();
    if (!ops_knobs::instance().fp8()) {
        return false;
    }
    if (w == nullptr || w->type != GGML_TYPE_F8_E4M3) {
        return false;
    }
    // Contract: the same predicate supports_op uses (scale forms, dense 2-D
    // weight/activation/dst, the MME generator's fits_one_activation).
    const char * refusal = fp8::mul_mat_refusal(dst);
    if (refusal != nullptr) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 claim refused %s (%s)\n",
                          dst != nullptr && dst->name != nullptr ? dst->name : "(unnamed)", refusal);
        }
        return false;
    }
    if (!l.real_device()) {
        return false;
    }
    const int fd = l.device_fd();
    if (fd < 0 || n == 0 || k == 0 || n_tok == 0) {
        return false;
    }
    const ggml_tensor * x = dst->src[1];
    // Weight: device-resident with its rule-A plane installed at set_tensor.
    if (w->buffer == nullptr || ggml_backend_buffer_is_host(w->buffer) || w->data == nullptr) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 claim refused %s (weight is not on a device "
                          "buffer)\n", dst->name);
        }
        return false;
    }
    fp8::plane_view pv;
    if (!fp8_plane_cached(w, &pv) || pv.n != n || pv.k != k || pv.n_as != 1) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 claim refused %s (no fp8_143 weight plane "
                          "for %s)\n", dst->name, w->name != nullptr ? w->name : "(unnamed)");
        }
        return false;
    }
    const ggml_tensor * sa = ggml_get_src_scale(dst, 0);
    const ggml_tensor * sb = ggml_get_src_scale(dst, 1);
    fp8_claim_operands  o;
    o.name          = dst->name[0] != '\0' ? dst->name : "(unnamed)";
    o.n            = n;
    o.k            = k;
    o.n_tok        = n_tok;
    o.x_va         = gaudi_tensor_addr(x, fd);
    o.dst_va       = gaudi_tensor_addr(dst, fd);
    o.plane_va     = pv.plane_va;
    o.row_mult_va  = pv.row_mult_va;
    o.tpc_plane_va = pv.tpc_plane_va;
    o.ws_va        = gaudi_tensor_addr(sa, fd);
    o.ws_scalar    = ggml_is_scalar(sa);
    o.dyn          = (sb == nullptr);
    o.xs_tensor_va = o.dyn ? 0 : gaudi_tensor_addr(sb, fd);
    o.remapped_rows = pv.remapped_rows;
    o.moe          = false;
    if (o.x_va == 0 || o.dst_va == 0 || o.ws_va == 0 || (!o.dyn && o.xs_tensor_va == 0)) {
        if (trace) {
            GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: fp8 claim refused %s (an operand has no device "
                          "address)\n", dst->name);
        }
        return false;
    }
    return fp8_mul_mat_core(l, o);
}

// The MUL_MAT dispatch, moved out of ggml_gaudi_compute_forward's switch so
// that the switch stays a dispatch table (the user's request, 2026-12-12).
// Same parameters as the caller; the body's `return` statements are its own.
static bool gaudi_compute_mul_mat(ggml::gaudi::launcher &             l,
                                  ggml_tensor *                       dst,
                                  ggml::gaudi::gaudi_dispatch_state & state,
                                  bool                                moe_slice) {
    // h1408: `moe_slice` is true for the synthetic 2-D [K, N] view of one
    // expert slice built by gaudi_compute_mul_mat_id. It keeps the op off the
    // per-tensor / per-graph state that assumes a real MUL_MAT node: no Q4_0
    // blk128 plane or body (the natural plane is the single per-expert plane;
    // building a second plane per expert would double the expert memory), no
    // D6 activation cache (the stack slice tensor's identity is not stable
    // across chunks), and no KxN strip route (its guards read the node's
    // weight tensor directly; experts are bucket-sized, rarely >= 256 cols).
    // The rest of the dense quantized / F16 / BF16 / F32 routes are unchanged.
    // GEMV: one work item per output row (gemv_f32), or R rows per work item
    // through the shape-gated rows-per-item bodies (Step 1). The launcher's
    // tid slicing is opaque work-item counts, so partitioning
    // needs no change. Tensor order matches the kernel
    // signature: (activation, weight, output).
    const ggml_tensor * w = dst->src[0];  // {K, N}, FCD-first
    const ggml_tensor * x = dst->src[1];  // {K, 1}

    const uint32_t n     = (uint32_t) w->ne[1];
    const uint32_t k     = (uint32_t) w->ne[0];
    // K16: batch axis. n_tok == 1 is the decode GEMV; n_tok > 1 is
    // prefill (and the loader's 512-token weight probe). The
    // kernels carry it as index-space dim1 — one launch per op.
    const uint32_t n_tok = (uint32_t) x->ne[1];

    // h596/h1357: the MME claim seam, DEFAULT ON (GGML_GAUDI_MME_MUL_MAT=0 is
    // the opt-out); f16 or bf16 weights by MME_DT (AUTO follows the weight).
    // When it engages it owns the op (returns handled), else the shipped TPC
    // GEMV/GEMM path below runs unchanged.
    // h1392: the Q4_0 multi-token KxN strip route is tried FIRST, when its
    // three-state knob permits (default AUTO: n_tok >= kKxnAutoMinTok = 128;
    // "0" off; any other value force for all n_tok > 1), so one binary A/Bs
    // strips / resident copy / TPC. An auto threshold refusal or any other
    // guard refusal happens before side effects and falls through to the copy
    // claim and then the TPC path.
    if (!moe_slice && ops_knobs::instance().q4_kxn_mode() != ggml::gaudi::kxn_mode::off &&
        mme_mul_mat_kxn_claim(l, w, dst, n, k, n_tok)) {
        return true;
    }
    // h1472 Item 1: the Q8_0 multi-token KxN strip sibling, tried right after
    // the Q4 claim when the weight is Q8_0 and GGML_GAUDI_Q8_KXN permits
    // (default AUTO: n_tok >= 8; exact "0" off; any other value force). A
    // refusal falls through to the copy claim / TPC Q8 path unchanged.
    if (!moe_slice && w->type == GGML_TYPE_Q8_0 &&
        ops_knobs::instance().q8_kxn_mode() != ggml::gaudi::kxn_mode::off &&
        mme_mul_mat_q8_kxn_claim(l, state, w, dst, n, k, n_tok)) {
        return true;
    }
    // h1403: the native FP8 E4M3 claim (GGML_GAUDI_FP8, default ON since
    // h1411; GGML_GAUDI_FP8=0 opts out). Refuses immediately unless the weight
    // is F8_E4M3, so the other weight types are untouched.
    if (mme_mul_mat_fp8_claim(l, w, dst, n, k, n_tok)) {
        return true;
    }
    if (mme_mul_mat_claim(l, w, dst, n, k, n_tok)) {
        return true;
    }

    ggml::gaudi::gaudi_launch_desc d = {};

    // Quantized weights (catalogue K8a / D1): the int8 MAC kernel.
    // Rows live in the 256 MAC lanes and K is the software loop,
    // so the weight needs the interleaved repack and the
    // activation needs quantizing first (x_q + x_d in launcher
    // scratch). Rows pad up to a 256 multiple; the kernel
    // predicates its tail store on the real output extent.
    //
    // Q4_0 rides the same machinery: the weight plane is one
    // packed byte per (row, 2 weights) — half the Q8_0 bytes — and
    // the kernel unpacks the nibbles, pairing the low with element
    // j and the high with j+16 (ggml's block order).
    if (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_MXFP4 ||
        w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K ||
        w->type == GGML_TYPE_IQ4_XS) {
        const bool q4 = w->type == GGML_TYPE_Q4_0;
        // h1253/D3: the three REMOVED Q4 blk128 control knobs (the
        // plain "0" off arm, the old-fused _BIAS arm and Q4_ROT)
        // refuse loudly at the first decode dispatch: one ERROR
        // naming the removal rev, then a non-zero exit. A silent
        // default would let an old A/B script compare the default
        // with itself.
        if (q4 && n_tok == 1) {
            q4_removed_knob_refuse();
        }
        const bool     mx     = w->type == GGML_TYPE_MXFP4;
        const bool     q6k    = w->type == GGML_TYPE_Q6_K;
        const bool     q4k    = w->type == GGML_TYPE_Q4_K;
        const bool     q5k    = w->type == GGML_TYPE_Q5_K;
        const bool     iqx    = w->type == GGML_TYPE_IQ4_XS;
        // the affine types share the scale+min planes and the
        // quantizer variant that also emits the block sums
        const bool     affine = q4k || q5k;
        const bool     super  = q6k || q4k || q5k || iqx;  // QK_K types
        const uint32_t nb     = k / 32;
        const uint32_t n_pad  = (n + 255) / 256 * 256;
        // GGML_GAUDI_Q8_TRACE: step-by-step progress, for card bring-up
        const bool     trace  = q8_trace_on();
        // h1408: D6 activation cache off for MoE expert slices (the synthetic
        // stack slice tensor's identity is not stable across chunks).
        const bool     d6_on  = quant_cache_on() && !moe_slice;
        if (nb == 0 || x->type != GGML_TYPE_F32 || (super && (k % 256) != 0) || (uint64_t) n_pad * k > 0x7FFFFFFFu ||
            l.device_fd() < 0) {
            return false;
        }
        // Q4_K/Q5_K are affine (d*sc*q - dmin*m), so they carry a
        // third plane for the min and need the activation's block
        // sums. IQ4_XS has no min term: it is MXFP4's pair with the
        // kvalues_iq4nl table instead of E2M1.
        uint64_t w_q = 0, w_d = 0, w_m = 0;
        // h481: the bias-pair shape -- the census's ssm_alpha GEMV
        // (m=48, k=5120, one column). It keeps the natural 256-row
        // weight plane, so the bias body's row0 = rb*256 addressing
        // and w_d plane are the shipped zp body's; blk128 is off.
        // The flag is read last so non-Q4_0 types short-circuit.
        //
        // h1005: the residual family (64 attn + 64 ffn ADDs/token;
        // n == 5120 with k in {6144, 17408}) fuses behind
        // GGML_GAUDI_GEMV_BIAS_BLK128 on the blk128 plane. The gate
        // is tied to the ACTUAL plane choice (q4_blk128_selected)
        // so the stub/mock -- which has no blk128 arithmetic because
        // real_device() is false -- never names the blk128bias body
        // over a natural-plane descriptor.
        // h1250: the "all" arm widens the shape to every Q4_0
        // model's residual pairs (n >= 512 AND a 512-row multiple, so
        // n_pad is the plane's 512-row geometry; k a 32 multiple; the
        // 1B is 2048x2048 and 2048x8192). The fused body is generic
        // over (n, k), and the hold/flush replays the plain launch
        // on a pattern break, so only this allow-list changes.
        // h1408: a MoE expert slice never takes the blk128 plane/body (one
        // natural plane per active expert; see the moe_slice note at the top).
        const bool q4_blk128_sel = !moe_slice && q4_blk128_selected(n_tok, dst, l.real_device());
        bool     blk128_bias_shape = gemv_bias_blk128_on() && q4 && n_tok == 1 &&
                                 (gemv_bias_blk128_all() ? (n >= 512 && (n % 512) == 0 && (k % 32) == 0) :
                                                           (n == 5120 && (k == 6144 || k == 17408))) &&
                                 q4_blk128_sel;
        bool gemv_bias_shape = q4 && n_tok == 1 && ((n == 48 && k == 5120) || blk128_bias_shape) && gemv_bias_on();
        // h266: a decode Q4_0 MUL_MAT reads the block-128 plane
        // (the 51-cw body); every other Q4_0 reader -- the >= 4-col
        // prefill tile and the D4 gate/up pair -- keeps the natural
        // plane. Two maps, one selection, no key rewrite. w_pad is
        // the 512-row-padded row count on the blk128 plane.
        // h1005: the blk128 bias family KEEPS the blk128 plane (the
        // natural-plane h481 shape is the only one that turns it
        // off).
        bool q4_blk128 =
            q4 && q4_blk128_sel && !(gemv_bias_shape && !blk128_bias_shape);
        // decode-optimization-phase4 item B: opt-in 768-row (6 x 128-row tile)
        // exact xp body for the 27B gate/up launches only (Q4_0 decode, xp
        // plane, k == 5120, n == 17408). q4_blk128 already restricts this to
        // n_tok == 1 / real device / the blk128 plane; the shadow check keeps
        // the xr reader untouched. Read once in ops_knobs.
        const bool     gateup_r768 = q4_blk128 && !q4_xd_in_plane_reader_only() && k == 5120 && n == 17408 &&
                                 ops_knobs::instance().gemv_gateup_r768();
        uint32_t           w_pad        = n_pad;
        // h1353: would the bias hold really pair this GEMV with the next node?
        // The hold is ARMED for every n >= 512 that is a multiple of 512 (the
        // widened h1250 gate) and pairs only when the next node is the ADD of
        // this output and a 1-D bias of the same width. The chain launches a
        // paired GEMV as the fused bias body and every other armed GEMV as the
        // plain xp reader, so this is the exact test of which launches the
        // fused route may take. `state.next_node` is set by the graph loop.
        // The test runs only when the route is on or the trace asks for it, so
        // the shipped path with the knob off does no extra work.
        const uint32_t fuse_kmax = ops_knobs::instance().q4_fuse_kmax();
        const bool     skip_knob = ops_knobs::instance().q4_skip_quant();
        const bool     bias_would_pair = (fuse_kmax != 0 || skip_knob || trace) && gemv_bias_shape &&
                                         state.next_node != nullptr && bias_pair_shape(dst, n, state.next_node);
        if (trace && q4) {
            // h1353: one line per q4 MUL_MAT dispatch, before any path choice.
            fprintf(stderr, "ggml-gaudi: q4 trace: DISPATCH dst %s k %u n %u n_tok %u armed %d would_pair %d\n",
                    dst->name, k, n, n_tok, (int) gemv_bias_shape, (int) bias_would_pair);
        }
        // h323: the blk128-weights PREFILL probe. Opt-in by name
        // through Q4_TOK_KERNEL (the prefill seam), never default:
        // it reads the blk128 weight plane with its own flat grid.
        // The plane choice has to know here, before the seam struct
        // is built below, so read the two vars directly.
        const char * const q4t_seam_env = ops_knobs::instance().q4_tok_kernel();
        const char * const q4k_seam_env = ops_knobs::instance().q4_kernel();
        const bool         q4t_blk128probe =
            q4 && n_tok >= 4 && q4t_seam_env != nullptr &&
            (strcmp(q4t_seam_env, "ggml_gemv_q4_0_lanes_tok_blk128probe") == 0 ||
             strcmp(q4t_seam_env, "gemv_q4_0_lanes_tok_blk128probe") == 0) &&
            // a Q4_KERNEL force (any name that is NOT a blk128 gate
            // selector) keeps its meaning: the probe must not
            // override it. h1253: use the ONE gate list (the retired
            // plain name and the `blk128` token included) so the
            // retired literal does not survive as a stale dispatch
            // name.
            !(q4k_seam_env != nullptr && q4k_seam_env[0] != '\0' && !ggml::gaudi::blk128_gate_body_ok(q4k_seam_env));
        const bool repacked =
            q5k ? ggml::gaudi::gaudi_q5_k_repack(*state.arena, l.device_fd(), w, w_q, w_d, w_m) :
            q4k ? ggml::gaudi::gaudi_q4_k_repack(*state.arena, l.device_fd(), w, w_q, w_d, w_m) :
            iqx ? ggml::gaudi::gaudi_iq4_xs_repack(*state.arena, l.device_fd(), w, w_q, w_d) :
            mx  ? ggml::gaudi::gaudi_mxfp4_repack(*state.arena, l.device_fd(), w, w_q, w_d) :
                  (q4 ? ((q4_blk128 || q4t_blk128probe) ?
                             ggml::gaudi::gaudi_q4_0_blk128_repack(*state.arena, l.device_fd(), w, w_q, w_d, w_pad) :
                             ggml::gaudi::gaudi_q4_0_repack(*state.arena, l.device_fd(), w, w_q, w_d)) :
                        (q6k ? ggml::gaudi::gaudi_q6_k_repack(*state.arena, l.device_fd(), w, w_q, w_d) :
                               ggml::gaudi::gaudi_q8_0_repack(*state.arena, l.device_fd(), w, w_q, w_d)));
        if (!repacked) {
            return false;
        }
        // K19/K38: the 16-entry decode table, replicated over 256 B
        // and uploaded once per fd
        const uint64_t lut = mx  ? ggml::gaudi::gaudi_mxfp4_lut(state, l.device_fd()) :
                             iqx ? ggml::gaudi::gaudi_iq4_xs_lut(state, l.device_fd()) :
                                   0;
        if ((mx || iqx) && lut == 0) {
            return false;
        }
        // h1353: the fused quantizer + GEMV route for the q4 blk128 xp decode
        // GEMV (GGML_GAUDI_Q4_FUSE_KMAX, default 0 = OFF). One launch takes the
        // f32 activation and does the quantizer's work inside the reader, so the
        // quantizer launch, its ordering barrier and the D6 entry below never
        // run for this GEMV. Decode only (n_tok == 1, which q4_blk128 already
        // requires), the xp state only, and never on a launch another path
        // owns: a GEMV the bias hold would really pair (bias_would_pair, the
        // next node) stays on the chain, and D4 holds the ffn pair (D4 itself is
        // on by default for Q8_0; the Q4 pair is GGML_GAUDI_D4_Q4, off by
        // default, and q4_blk128_eligible already keeps the ffn halves off the
        // blk128 plane when it is on). A real device only -- the ELF has no
        // glue, so the mock cannot compute it. No fallback: a scratch failure is
        // an error, because a per-launch fallback with identical graph-node
        // words could replay the other route's prepared pass.
        const bool     fuse      = q4_blk128 && fuse_kmax != 0 && n_tok == 1 && k <= fuse_kmax &&
                              !q4_xd_in_plane_reader_only() && !bias_would_pair &&
                              !(d4_on() && d4_q4_on()) && l.real_device();
        // h1356: the skip-quantizer timing probe (GGML_GAUDI_Q4_SKIP_QUANT,
        // default 0 = OFF). The same launches the fused route would take, with
        // the K test dropped; the fused route wins when both knobs are on. No
        // quantizer launch, no ordering barrier, no D6 entry: the xp reader
        // runs on the plane an earlier launch left in this activation's arena.
        // The output is WRONG by design; this prices one quantizer launch.
        const bool     skip_quant = skip_knob && !fuse && q4_blk128 && n_tok == 1 &&
                                !q4_xd_in_plane_reader_only() && !bias_would_pair &&
                                !(d4_on() && d4_q4_on()) && l.real_device();
        // h1462: the Q8_0 packed-activation-plane pair (GGML_GAUDI_Q8_XP,
        // DEFAULT ON, exactly "0" off). The pure predicate (gaudi-q8-xp-gate.h)
        // admits ONLY a decode Q8_0 dense launch whose shipped choice is the
        // single-slot `_c` body: no prefill (n_tok != 1), no explicit
        // GGML_GAUDI_Q8_KERNEL seam, no split-K, no MoE slice, no D4/V+K pair
        // half (those are held/fused into the natural-plane `_gu` body), real
        // device only, and only while the shared D6 plane is the stuffed one.
        // Plane availability is checked below; a missing plane falls back to
        // the shipped chain (see q8_xp).
        const char * const q8_xp_sk_env = ops_knobs::instance().splitk();
        const bool         q8_xp_sk_all = q8_xp_sk_env != nullptr && q8_xp_sk_env[0] != '\0' &&
                                          strcmp(q8_xp_sk_env, "1") == 0;
        const bool q8_xp_pair_half = (d4_on() && d4_half(dst) != 0) || (vk_on() && vk_half(dst) != 0);
        const ggml::gaudi::q8_xp_plan q8_xp_inputs = {
            /*knob*/ ops_knobs::instance().q8_xp(),
            /*q8*/ w->type == GGML_TYPE_Q8_0,
            /*n_tok*/ n_tok,
            /*k*/ k,
            /*nb*/ nb,
            /*moe_slice*/ moe_slice,
            /*real_device*/ l.real_device(),
            /*splitk*/ q8_xp_sk_all && (n_pad / 256u) < 32u,
            /*pair_half*/ q8_xp_pair_half,
            /*seam*/ ops_knobs::instance().q8_kernel(),
            /*shared_plane_stuffed*/ !q4_xd_in_plane_reader_only(),
        };
        const bool q8_xp_want = ggml::gaudi::q8_xp_eligible(q8_xp_inputs);
        if (skip_quant) {
            static std::atomic<bool> skip_logged{ false };
            if (!skip_logged.exchange(true)) {
                GGML_LOG_WARN(
                    "ggml-gaudi: Q4 SKIP-QUANT ENGAGED (decode, xp): the quantizer launch is skipped and the GEMV "
                    "reads a stale plane. The output is WRONG by design; timing probe only "
                    "(GGML_GAUDI_Q4_SKIP_QUANT)\n");
            }
        }
        if (fuse) {
            static std::atomic<bool> fuse_logged{ false };
            if (!fuse_logged.exchange(true)) {
                GGML_LOG_INFO(
                    "ggml-gaudi: Q4 fused quantizer+GEMV ENGAGED (decode, xp: "
                    "ggml_gemv_q4_0_blk128shuf_xp_fr for k <= %u, GGML_GAUDI_Q4_FUSE_KMAX)\n",
                    fuse_kmax);
            }
            // The scratch plane: one region of B x 1024 B per work item, as
            // h1350's body addresses it (start[0] * B * 1024). h1355: two slots,
            // alternating per fused launch in this graph, so the two same-size
            // launches of one pass (the ffn gate and up, Kcur and Vcur) write
            // different planes; with one size-keyed buffer they shared a plane
            // and, as outputs, were ordered through it. The counter is per graph
            // (reset at graph entry), so the slot a launch gets is the same on
            // every rebuild of that pass.
            const uint32_t items      = w_pad / 512;
            const size_t   plane_dim0 = (size_t) items * nb * 1024;
            const uint32_t slot       = ggml::gaudi::kQ4FuseScratchSlotBase +
                                         (state.fused_in_graph % ggml::gaudi::kQ4FuseScratchSlots);
            state.fused_in_graph++;
            const uint64_t plane      = l.scratch_slot(slot, plane_dim0);
            if (plane == 0) {
                GGML_LOG_ERROR("ggml-gaudi: q4 fused: scratch plane unavailable (%zu B)\n", plane_dim0);
                return false;
            }
            d.kernel_name    = "ggml_gemv_q4_0_blk128shuf_xp_fr";
            d.index_space[0] = items;
            d.index_space[1] = 1;
            d.n_tok          = n_tok;
            g_graph_n_tok    = n_tok;
            d.parts_hint     = q4_decode_parts_hint();
            d.tensors[0]     = gaudi_tensor_view(x, l.device_fd());
            d.tensors[1]     = {
                w_q, { w_pad * (k / 2), 0, 0, 0, 0 },
                 1, {}
            };
            d.tensors[2] = {
                w_d, { w_pad, nb, 0, 0, 0 },
                 2, {}
            };
            // The plane is the kernel's fourth positional operand and an
            // OUTPUT here. h150: a consumer's INPUT waits only on records that
            // actually wrote the range, so two same-size fused launches would
            // not be ordered through a plane declared as an input on both (each
            // would skip the other's read-only record). As an output a later
            // launch on the SAME slot waits for the earlier one, which is what
            // a shared buffer needs; h1355's two slots keep the same-size
            // launches of one pass off the same buffer.
            d.tensors[3] = {
                plane, { (uint32_t) plane_dim0, 1, 0, 0, 0 },
                 1, {}
            };
            d.tensors[4] = gaudi_tensor_view(dst, l.device_fd());
            d.n_inputs   = 3;
            d.n_outputs  = 2;
            ggml::gaudi::timing::get().fused_launches++;
            if (trace) {
                // The chain's D6 test on this activation: a second consumer of
                // one another GEMV already quantized. The fused route publishes
                // nothing, so it is asked of fuse_seen (see its declaration).
                const bool d6_would_hit =
                    d6_on && state.quant_cache.fuse_would_hit(x, k, n_tok, affine);
                fprintf(stderr,
                        "ggml-gaudi: q4 trace: launching FUSED gemv (k %u, n %u, items %u, plane %zu B, kernel %s, "
                        "d6_would_hit %d, slot %u)\n",
                        k, n, items, plane_dim0, d.kernel_name, (int) d6_would_hit, slot);
            }
            if (d6_on) {
                state.quant_cache.fuse_note(x, k, n_tok, affine);
            }
            trace_q4_launch(d.kernel_name, k, n, n_tok, items);
            const int rc = l.launch(d);
            if (trace) {
                fprintf(stderr, "ggml-gaudi: q4 trace: fused gemv done rc=%d\n", rc);
            }
            return rc == 0;
        }
        // K16: the quantizer writes x_q/x_d and the GEMV reads
        // them, but they are two launches and a command submission
        // is only FIFO *per queue*. The two use different
        // partition counts (dim0 = K/32 blocks vs N_pad/256 row
        // blocks), so a GEMV partition can start on a TPC while
        // another TPC is still writing the activation it reads.
        // Card evidence (h4-notes §16): with S8 pipelining on,
        // every mid-size n > 1 case failed its NMSE gate
        // (1e-3..6e-3 vs 5e-4) and GGML_GAUDI_PIPELINE=0 made the
        // whole suite green. Drain after the quantizer.
        //
        // The scratch is double-buffered for the same reason: with
        // pipelining the *next* op's quantizer is submitted while
        // this op's GEMV is still in flight, and a single buffer
        // would be overwritten underneath it. A buffer is only
        // reused two ops later, and every op drains at this point,
        // so two slots are enough.
        static std::atomic<uint32_t> quant_rot{ 0 };
        const bool                   use_hi   = (quant_rot.fetch_add(1, std::memory_order_relaxed) & 1u) != 0;
        const size_t                 xq_bytes = (size_t) k * n_tok;
        const size_t                 xd_bytes = (size_t) nb * n_tok * sizeof(float);

        // D6: one quantize per distinct activation. `build_lora_mm`
        // hands the same `cur` to wq/wk/wv and gate/up, so a layer
        // emits 7 quantizer launches for 4 activations. The lookup
        // re-validates the store-time activation snapshot (object,
        // root, buffer, ranges, type, extents, strides, view offset,
        // epoch) and each plane's scratch-handout generation; any
        // mismatch erases the record and misses.
        const uint64_t x_dev_addr  = gaudi_tensor_addr(x, l.device_fd());
        const uint64_t x_dev_bytes = (uint64_t) ggml_nbytes(x);
        quant_cache_entry d6_ent;
        const bool d6_hit = d6_on &&
                            state.quant_cache.lookup(x, k, n_tok, affine, x_dev_addr, x_dev_bytes, &l, &d6_ent);
        uint64_t x_q = 0, x_d = 0, x_s = 0;
        if (d6_hit) {
            x_q = d6_ent.x_q.va();
            x_d = d6_ent.x_d.va();
            x_s = d6_ent.x_s.va();
            ggml::gaudi::timing::get().quant_hits++;
        } else {
            // h1044 (instrument only -- reads the same state that
            // quant_cache_find() read above; no behaviour
            // change): name why this quantize missed.
            //   (a) cls 0: the cache holds a live plane for THIS
            //       tensor but the key differs (k / n_tok / affine);
            //   (b) cls 1: no live plane for this tensor -- the
            //       reset fired (cache empty) or the
            //       entry is a different tensor object (re-alloc);
            //   (c) cls 2: quant_cache_on() is false -- every
            //       counted quantizer is this one call site, so the
            //       only "bypassed" case is the GGML_GAUDI_D6 gate;
            //   (d) cls 3: none of the above (x matches but no
            //       plane -- should stay 0).
            {
                const ggml::gaudi::quant_cache_probe p = state.quant_cache.probe(x);
                const bool same_tensor = p.same_tensor;
                const bool have_record = p.have_record;
                const int  cls         = !d6_on                     ? 2 :
                                         (same_tensor && have_record) ? 0 :
                                         !same_tensor                ? 1 :
                                                                       3;
                ggml::gaudi::timing::get().note_quant_miss(cls, k, n_tok, affine, !have_record, p.k, p.n_tok,
                                                           p.affine);
            }
            if (moe_slice && state.moe_batch_scratch) {
                // h1410: a batched MoE expert chunk owns its quantizer
                // planes (disjoint per chunk), so rotated chunks never share
                // the double-buffered scratch and never serialize on a WAR.
                x_q = gaudi_launcher_claim_scratch(l, 0x201u, xq_bytes);
                x_d = gaudi_launcher_claim_scratch(l, 0x202u, xd_bytes);
                x_s = affine ? gaudi_launcher_claim_scratch(l, 0x203u, xd_bytes) : 0u;
            } else {
                // h31 item 0 probe: h30's own-allocation form behind a
                // knob (it hangs under -nkvo 1; the shipped path below
                // uses scratch()'s low half instead).
                const uint64_t slot =
                    (d6_on && quant_cache_slot_on()) ? quant_cache_slot(l, xq_bytes, xd_bytes, affine) : 0;
                const uint64_t xq_base = slot != 0 ? slot : l.scratch(2 * xq_bytes);
                const uint64_t xd_base = slot != 0 ? slot + ((xq_bytes + 63) & ~(size_t) 63) :
                                                     l.scratch(affine ? 4 * xd_bytes : 2 * xd_bytes);
                if (xq_base == 0 || xd_base == 0) {
                    return false;
                }
                const bool lo = d6_on || slot != 0;
                x_q           = (use_hi && !lo) ? xq_base + xq_bytes : xq_base;
                x_d           = (use_hi && !lo) ? xd_base + xd_bytes : xd_base;
                x_s           = !affine   ? 0 :
                                slot != 0 ? xd_base + xd_bytes :
                                            ((use_hi && !lo) ? xd_base + 3 * xd_bytes : xd_base + 2 * xd_bytes);
            }
        }
        if (x_q == 0 || x_d == 0) {
            return false;
        }
        if (trace) {
            // h1256: fprintf under the same Q8_TRACE knob -- the trace
            // survives without -v (the `[gaudi-op]` precedent).
            fprintf(stderr,
                    "ggml-gaudi: %s trace: K %u N %u N_pad %u, w_q 0x%llx w_d 0x%llx "
                    "scratch 0x%llx/0x%llx d6 %s\n",
                    q4 ? "q4" : "q8", k, n, n_pad, (unsigned long long) w_q, (unsigned long long) w_d,
                    (unsigned long long) x_q, (unsigned long long) x_d, d6_hit ? "hit" : "miss");
        }
        if (op_trace_on()) {
            fprintf(stderr,
                    "[gaudi-d6] %s K %u n_tok %u x %p d6 %s "
                    "x_q 0x%llx x_d 0x%llx x_s 0x%llx\n",
                    q4 ? "q4" : "q8", k, n_tok, (const void *) x, d6_hit ? "hit" : "miss", (unsigned long long) x_q,
                    (unsigned long long) x_d, (unsigned long long) x_s);
        }

        // 1) quantize the activation: {K, n_tok} f32 -> i8 + f32
        //    block scales, one launch over all columns. Skipped when
        //    D6 hit: the cached planes already hold exactly these
        //    bytes, and the launcher's address-range dependencies
        //    still order this GEMV behind the quantizer that wrote
        //    them.
        // h270: with the blk128 GEMV selected, the activation
        // quantizer also writes the packed plane (the PACK=1
        // body): ONE launch carries x_q, x_d and the plane. A D6
        // hit reuses the plane the cached quantize wrote. If the
        // arena cannot be had, x_q_blk stays 0 and this op keeps
        // the shipped quantizer, the natural plane and the body.
        // h271: the plane is keyed by this activation, so only
        // this activation's GEMVs read it.
        uint64_t x_q_blk = 0;
        if (q4_blk128) {
            x_q_blk = d6_hit ? d6_ent.x_q_blk.va() :
                               ggml::gaudi::gaudi_q4_0_blk128_plane(state, l.device_fd(), k, n_tok, x);
        } else if (q8_xp_want) {
            // h1462: the same per-activation packed plane the Q4_0 blk128
            // route uses (nb*1024 B; the xp producer is dtype-agnostic). A
            // D6 hit reuses the plane its cached quantize wrote; if the hit
            // entry has no plane (a D6 record stored by a shipped
            // quantizer), q8_xp falls back to the shipped `_c` chain below.
            x_q_blk = d6_hit ? d6_ent.x_q_blk.va() :
                               ggml::gaudi::gaudi_q4_0_blk128_plane(state, l.device_fd(), k, n_tok, x);
        }
        const bool q8_xp = q8_xp_want && x_q_blk != 0;
        if (trace && q8_xp_want && !q8_xp) {
            fprintf(stderr, "ggml-gaudi: q8 xp trace: packed plane unavailable; keeping the shipped _c chain\n");
        }
        if (skip_quant && trace && !d6_hit) {
            fprintf(stderr, "ggml-gaudi: q4 trace: quantize SKIPPED (skip-quant probe; the GEMV reads a stale plane)\n");
        }
        if (!d6_hit && !skip_quant) {
            ggml::gaudi::gaudi_launch_desc q             = {};
            const bool                     quant_pack    = q4_blk128 && x_q_blk != 0;
            // h1237: the xr state keeps the SHIPPED packer (the plain
            // x_d + plain plane); only the xp state names the xp
            // producer. quant_pack is false for every n_tok != 1
            // launch, so neither name is reachable from prefill.
            // h1253: the state is two-state (xp | xr), so xp is "not
            // reader-only".
            const bool                     quant_pack_xp = quant_pack && !q4_xd_in_plane_reader_only();
            // h1462: the Q8_0 xp pair's producer writes the stuffed plane into
            // the same x_q_blk arena; q8_xp is decode-only (the predicate).
            const bool                     quant_q8_xp   = q8_xp;
            q.kernel_name    = (quant_pack || quant_q8_xp) ?
                                   ((quant_pack_xp || quant_q8_xp) ?
                                        ggml::gaudi::Q8_XP_PRODUCER :
                                        "ggml_quantize_q8_1_pack") :
                               affine     ? "ggml_quantize_q8_1s" :
                                            ggml::gaudi::Q8_PRODUCER;
            // K35: both vector quantizers own 8 blocks (256 elements)
            // per work item (keep in sync with K35_BLOCKS_PER_ITEM in
            // the kernels).
            q.index_space[0] = (nb + 7) / 8;
            q.index_space[1] = n_tok;
            q.n_tok          = n_tok;  // h1312 Round 2: decode-only fold gate
            if (moe_slice) {
                q.tpc_offset = state.moe_tpc_offset;
                if (state.moe_parts_cap != 0) {
                    q.parts_hint = state.moe_parts_cap;
                }
            }
            q.tensors[0]     = gaudi_tensor_view(x, l.device_fd());
            q.tensors[1]     = {
                x_q, { k, n_tok, 0, 0, 0 },
                 1, {}
            };
            q.tensors[2] = {
                x_d, { nb, n_tok, 0, 0, 0 },
                 4, {}
            };
            q.n_inputs  = 1;
            q.n_outputs = 2;
            if (quant_pack || quant_q8_xp) {
                // the blk128 packed activation plane: 4 x 256 B per
                // 32-k block, the map the GEMV body reads
                q.tensors[3] = {
                    x_q_blk, { nb * 1024, n_tok, 0, 0, 0 },
                     1, {}
                };
                q.n_outputs = 3;
            } else if (affine) {
                // the block sums the affine min term reads
                q.tensors[3] = {
                    x_s, { nb, n_tok, 0, 0, 0 },
                     4, {}
                };
                q.n_outputs = 3;
            }
            if (trace) {
                fprintf(stderr, "ggml-gaudi: %s trace: launching quantize\n", q4 ? "q4" : "q8");
            }
            ggml::gaudi::timing::get().quant_launches++;
            if (l.launch(q) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: %s: quantize launch failed\n", q4 ? "q4" : "q8");
                return false;
            }
            // ordering barrier (see the scratch comment above): the
            // GEMV must not read x_q/x_d until every quantizer
            // partition has retired. A batching launcher orders it
            // itself — the pass's address-range dependencies see the
            // quantizer's x_q/x_d outputs — and a drain here would
            // split every MUL_MAT into two passes, which at 7 GEMVs per
            // layer is most of a decode graph's passes.
            if ((!l.batches() || batch_drain_on()) && l.synchronize() != 0) {
                GGML_LOG_ERROR("ggml-gaudi: %s: quantize drain failed\n", q4 ? "q4" : "q8");
                return false;
            }
            if (trace) {
                fprintf(stderr, "ggml-gaudi: %s trace: quantize done\n", q4 ? "q4" : "q8");
            }
            if (d6_on) {
                // h270: the record knows whether the packed plane exists, so a
                // q/k/v trio (one activation) re-reads this exact buffer
                // instead of launching a producer.
                quant_cache_store(state, l, x, k, n_tok, affine, x_q, x_d, x_s,
                                  (quant_pack || quant_q8_xp) ? x_q_blk : 0, x_dev_addr, x_dev_bytes);
            }
        }

        // h266/h270: the packed activation plane the blk128 body
        // reads is the quantizer's third output (above), so there
        // is no producer launch here: the GEMV reads the plane the
        // quantize wrote -- or, on a D6 hit, the one its cached
        // quantize wrote. If it could not be produced, drop back
        // to the natural plane and the shipped body.
        if (q4_blk128 && x_q_blk == 0) {
            q4_blk128 = false;
            w_pad     = n_pad;
            // h1005: the plane fallback also invalidates a blk128
            // bias hold -- the descriptor below is now the natural
            // plane, so hold only the natural 48/5120 shape; a
            // residual GEMV takes the shipped two-launch chain.
            if (blk128_bias_shape) {
                blk128_bias_shape = false;
                gemv_bias_shape   = q4 && n_tok == 1 && n == 48 && k == 5120 && gemv_bias_on();
            }
            if (!ggml::gaudi::gaudi_q4_0_repack(*state.arena, l.device_fd(), w, w_q, w_d)) {
                return false;
            }
        }

        // 2) int8 GEMV: w_q is flat bytes (one per weight for Q8_0,
        //    one per 2 weights for Q4_0), w_d is {N_pad, blocks}
        //    fp16 in natural row order. The output descriptor keeps
        //    the real N, which is what bounds the tail store.
        //
        // K22: rows live in the 256 MAC lanes, so a launch has only
        // N_pad/256 work items -- 16 at N=4096, against 24 TPCs.
        // Below that the kernel is item-starved (311 GB/s at 16
        // items vs 576 at 256, h4-notes §23.1), so Q8_0 splits K
        // four ways and reduces: 200.2 -> 132.1 us at
        // K=14336/N=4096 (§23.2). Q4_0/MXFP4 keep the split-1 path
        // until they are measured the same way.
        const uint32_t nrb = n_pad / 256;

        // OPT-IN: the split-K path is correct in the sim and in the
        // mock (which agree with the reference on every shape) but
        // wrong on the card, and the difference is not yet explained
        // -- see h4-notes §23.3. Off by default so the shipped path
        // stays the numeric one; GGML_GAUDI_SPLITK=1 enables it.
        // ON by default for PREFILL only: with split-K the decode
        // bench drops 39.1 -> 33.1 t/s (a second launch per GEMV, and
        // decode is chunk-bound) while prefill goes 223.9 -> 253.4.
        // GGML_GAUDI_SPLITK=0 disables, =1 forces it on for decode too.
        // h32 item 0: the kernel-name and split-K seams are
        // process-lifetime constants; h1327 moved every read into
        // the knob table, so this block (which runs for every
        // quantized GEMV, 3584 dispatches per pp32 iteration) only
        // touches members.
        struct gemv_seams_t {
            const char * splitk;
            const char * q4;
            const char * q4_tok;
            const char * mx;
            const char * q8;
            const char * q4k;
            const char * q5k;
            const char * q6k;
            const char * iqx;
        };

        const ops_knobs &  opsk  = ops_knobs::instance();
        const gemv_seams_t seams = {
            opsk.splitk(),     opsk.q4_kernel(),  opsk.q4_tok_kernel(), opsk.mx_kernel(),  opsk.q8_kernel(),
            opsk.q4k_kernel(), opsk.q5k_kernel(), opsk.q6k_kernel(),    opsk.iqx_kernel(),
        };
        const char *   sk_env   = seams.splitk;
        const bool     sk_off   = sk_env != nullptr && sk_env[0] != '\0' && strcmp(sk_env, "0") == 0;
        const bool     sk_all   = sk_env != nullptr && sk_env[0] != '\0' && strcmp(sk_env, "1") == 0;
        // "1" forces split-K for decode as well (the old meaning of
        // any non-"0" value); any other non-empty value is a kernel
        // name for the prefill path -- the same-binary A/B seam (K42:
        // "ggml_gemv_q8_0_lanes_splitk4_k2").
        const bool     sk_named = sk_env != nullptr && sk_env[0] != '\0' && !sk_off && !sk_all;
        // h1408: MoE expert slices keep the single-launch token tile (no
        // split-K). The split-K token-tile kernel mis-computes the narrow
        // expert shapes (test-backend-ops Q8_0 MUL_MAT_ID n_mats=16 n_used=16
        // n=65536, weight N=32 K=256: NMSE ~1.0 with split-K, exact with
        // GGML_GAUDI_SPLITK=0); real expert buckets are small column counts
        // where the tile kernel is the right route anyway.
        const bool     split_k = !moe_slice && !sk_off && !q4 && !mx && !q6k && !affine && !iqx && nrb < 32u &&
                             (n_tok > 1 || sk_all);
        const uint32_t split_s = split_k ? 4u : 1u;
        // scratch() is keyed by size and every distinct size costs a full 768 MiB
        // page (the driver rounds allocations), so an exact per-shape
        // request starves the repack arena across many shapes. Round to
        // 1 MiB buckets: a handful of sizes instead of one per shape.
        const size_t   partials_bytes =
            split_k ? (((size_t) n * n_tok * split_s * sizeof(float)) + 0xFFFFF) & ~(size_t) 0xFFFFF : 0;
        uint64_t partials_va = partials_bytes != 0 ? l.scratch(partials_bytes) : 0;
        bool     use_splitk  = split_k && partials_va != 0;
        if (use_splitk && d6_on &&
            state.quant_cache.range_overlaps_planes(x, k, n_tok, affine, partials_va, partials_va + partials_bytes)) {
            // The split-K partials scratch request returned a range that
            // aliases one of the cached/just-stored activation planes. Skip
            // split-K for this op rather than overwriting the planes it reads;
            // the handout itself already bumped that range's scratch
            // generation, so the D6 record is invalidated for future lookups.
            partials_va = 0;
            use_splitk  = false;
        }
        if (split_k && !use_splitk) {
            GGML_LOG_WARN("ggml-gaudi: q8: split-K scratch unavailable or aliases D6 planes, using the split-1 "
                          "kernel\n");
        }

        // Probe seam: a Q4_0 kernel variant can be A/B'd through the
        // real dispatch path (test-backend-ops / llama-bench) with
        // GGML_GAUDI_Q4_KERNEL, without touching the shipped
        // default. Same convention as the rung's GAUDI_Q8_KERNEL:
        // the loader maps a dispatch name to kernels/<name>.o
        // (e.g. ggml_gemv_q4_0_k2_pipe2). Empty/unset = shipped.
        // (`q4kern`, not `q4k`: the latter is the Q4_K type flag.)
        const char * q4kern       = q4 ? seams.q4 : nullptr;
        const bool   q4kern_on    = q4kern != nullptr && q4kern[0] != '\0';
        // h266: the blk128 body is shape-gated (n_tok == 1) and its
        // plane is 512-row. A seam naming it must NOT force it at
        // prefill: the natural plane and a 256-row index space would
        // be launched with the blk body (OOB). It is a gate
        // selector, not a kernel-name force.
        const bool   q4kern_blk   = q4kern_on && (ggml::gaudi::blk128_gate_body_ok(q4kern) ||
                                              // h388: a blk128-plane body name on the
                                              // decode seam is a gate selector, not a
                                              // force. Forcing the prefill probe here
                                              // would launch it against the NATURAL
                                              // plane, where it reads n_pad/256 items
                                              // as 512-row blocks (2x the rows; h364
                                              // row 7). Refused: the name falls back
                                              // to the natural q4_0_zp body below.
                                              strcmp(q4kern, "ggml_gemv_q4_0_lanes_tok_blk128probe") == 0 ||
                                              strcmp(q4kern, "gemv_q4_0_lanes_tok_blk128probe") == 0);
        const bool   q4kern_force = q4kern_on && !q4kern_blk;
        // Prefill (>= 4 columns) uses the token-tiled Q4_0 kernel:
        // one weight load/unpack feeds 4 columns, worth 1.30x at n=8
        // and 1.20x at n=512 (h4-notes §25.2). Its last tile clamps
        // dead columns onto the last real one, so it must not be used
        // below 4 columns -- decode would do 4x the work for one.
        const bool   q4_tok       = q4 && n_tok >= 4;
        // K21/Q4_0 zero-point diet: A/B the tiled prefill kernel
        // without touching the shipped default. Only consulted on
        // the tiled path (n_tok >= 4); decode uses Q4_KERNEL above.
        const char * q4t          = q4 ? seams.q4_tok : nullptr;
        const bool   q4t_on       = q4t != nullptr && q4t[0] != '\0';
        // h142: ship the column-split body only on the shape the
        // class measured a win for. `nrb == 1` is one 256-row
        // weight tile -- m <= 256, the starved shape whose split
        // pays 5.05x; every wider tile loses (h141: the broad
        // `nrb < 24` gate is -0.64 % at n=8, -4.21 % at n=512).
        // An explicit env name still wins, so the seam keeps its
        // zw4/tok4/csplit controls. This is ONE predicate consumed
        // by both the kernel name and the index space: splitting
        // either one alone is h138's silent-mismatch trap.
        // `!q4kern_force`: the decode seam's named body keeps its
        // unsplit index space. (The blk128 seam name is a gate
        // selector, not a force, so it does not disable the split.)
        const bool   q4t_split    = q4 && q4_tok && !q4kern_force &&
                               (q4t_on ? strcmp(q4t, "ggml_gemv_q4_0_lanes_tok_zw4_csplit") == 0 : nrb == 1);
        // MXFP4 has the same loop nest, same tiling, same guard
        const bool   mx_tok = mx && n_tok >= 4;
        // same seam for Q8_0; not applied to the split-K path, which
        // has its own kernel and its own probe
        const char * mxk    = mx ? seams.mx : nullptr;
        const bool   mxk_on = mxk != nullptr && mxk[0] != '\0';
        const char * q8k    = (!q4 && !mx && !q6k && !affine && !iqx && !use_splitk) ? seams.q8 : nullptr;
        // K25: on the split-1 route (i.e. when split-K is off, or
        // its scratch is unavailable) prefill tiles 4 columns per
        // weight load, exactly like Q4_0/MXFP4. It is *only* the
        // split-1 route: split-K stays the shipped prefill default
        // because its f32 partial-sum order is what keeps the card
        // bit-identical to the CPU (h4-notes §25.5), and tiling a
        // path nothing dispatches would just be dead code. Below
        // 4 columns the last tile clamps dead lanes onto the last
        // real column -- 4x the work for one -- so decode keeps the
        // untiled kernel.
        const bool   q8_tok = !q4 && !mx && !q6k && !affine && !iqx && !use_splitk && n_tok >= 4;
        // h157: the q8 kernel-name choice is a pure function
        // (gaudi-q8-kernel-name.h) so its seam guard has a
        // card-free test. The split-K route keeps its own kernel;
        // decode (< 4 columns) may name any body; prefill may only
        // be overridden by a name that is itself a tile variant
        // (`_tok`), because any other named body silently replaced
        // the tok4 tile and invalidated h155's pp rows.
        const char * q8_splitk_name =
            use_splitk ?
                (sk_named ? sk_env :
                            (n_tok >= 2 ? "ggml_gemv_q8_0_lanes_splitk4_tok2_adiet" : "ggml_gemv_q8_0_lanes_splitk4")) :
                nullptr;
        // h1273: the decode default is the reader-only C body (selected by
        // the pure selector below when the seam is unset/empty). An explicit
        // seam still names any body -- the legacy `_lanes` and `_bc` bodies
        // stay loadable opt-outs / A/B controls. q8_seam_set: compose always
        // assigns the knob, so "unset" arrives as "".
        const char * q8_seam = q8k;
        const ggml::gaudi::q8_kernel_choice q8_choice =
            ggml::gaudi::q8_gemv_kernel_name(q8_splitk_name, q8_tok, q8_seam);
        if (q8_choice.refused) {
            // once per process: this block runs per quantized GEMV
            static const bool logged = [] {
                GGML_LOG_WARN(
                    "ggml-gaudi: q8: GGML_GAUDI_Q8_KERNEL names a non-tile "
                    "body; prefill selects the tok4 tile, refusing the seam "
                    "(a tile variant must contain \"_tok\")\n");
                return true;
            }();
            (void) logged;
        }

        // K36/K37: the affine types get the same token tile at
        // prefill (>= 4 columns; the tile clamps dead columns onto
        // the last real one, so below that it would do 4x the work).
        // They stay out of split-K. Each seam selects a grid variant
        // by name (e.g. ggml_gemv_q4_k_tok2_uj4) for the card sweep.
        const char * q4kk    = q4k ? seams.q4k : nullptr;
        const bool   q4kk_on = q4kk != nullptr && q4kk[0] != '\0';
        const bool   q4k_tok = q4k && n_tok >= 4;
        const char * q5kk    = q5k ? seams.q5k : nullptr;
        const bool   q5kk_on = q5kk != nullptr && q5kk[0] != '\0';
        const bool   q5k_tok = q5k && n_tok >= 4;
        // K43: q6_K body/tile A/B by name. Empty = the shipped
        // tiled body; ggml_gemv_q6_k_lanes_pre_k21 is the pre-K21
        // control and ggml_gemv_q6_k_lanes the untiled control.
        // h76: the 4-column prefill point is the n_tok >= 4 body.
        // h75/h76 card: 1.63x n=8 / 1.51x n=512, exact 532/532, and
        // 1B Q4_K_M pp32 735.89 -> 774.64 t/s (+5.27 %); it spills
        // 2816 B / 11 st_l_v (fewer than every other shipped
        // 4-column default) and ships under the counted
        // check_no_vlm exception in kernels/CMakeLists.txt. Decode
        // and short tiles keep the 2-column/untiled bodies.
        // h1274: the seam is DECODE-ONLY -- a named body applies at
        // n_tok == 1 only; every n_tok >= 2 launch is exactly the
        // seam-off body (h1263's pp512 regression came from the old
        // unguarded `q6kk_on`). The choice is the pure header below.
        const char * q6kk    = q6k ? seams.q6k : nullptr;
        // K38: IQ4_XS ships untiled and tiled like MXFP4
        const char * iqxk    = iqx ? seams.iqx : nullptr;
        const bool   iqxk_on = iqxk != nullptr && iqxk[0] != '\0';
        const bool   iqx_tok = iqx && n_tok >= 4;

        // 2026-10-30: both Q4_0 defaults are the zero-point + index-walk
        // kernels (K26/K21). Decode 266.74 -> 254.83 us (-4.5 %), prefill
        // n=512 37.78 -> 35.53 ms (-6.0 %), 296/296, arithmetic exact.
        // The pre-diet kernels stay loadable by name for A/B:
        // Q4_KERNEL=ggml_gemv_q4_0_lanes, Q4_TOK_KERNEL=ggml_gemv_q4_0_lanes_tok4.
        // h1234: decode-only engagement proof, once per process.
        // q4_blk128 is true only for n_tok == 1, so this (and the
        // xp name below) cannot fire on any prefill/batched launch.
        if (q4_blk128) {
            static std::atomic<bool> xd_logged{ false };
            if (!xd_logged.exchange(true)) {
                // h1237: the state's own pair, once per process
                if (q4_xd_in_plane_reader_only()) {
                    GGML_LOG_INFO(
                        "ggml-gaudi: Q4 xd-in-plane ENGAGED (decode, xr: reader "
                        "ggml_gemv_q4_0_blk128shuf_xr, producer "
                        "ggml_quantize_q8_1_pack)\n");
                } else {
                    GGML_LOG_INFO(
                        "ggml-gaudi: Q4 xd-in-plane ENGAGED (decode: reader "
                        "ggml_gemv_q4_0_blk128shuf_xp, producer "
                        "ggml_quantize_q8_1_pack_xp)\n");
                }
            }
        }
        d.kernel_name =
            q5k ? (q5kk_on ? q5kk : (q5k_tok ? "ggml_gemv_q5_k_lanes_tok4" : "ggml_gemv_q5_k_lanes")) :
            q4k ? (q4kk_on ? q4kk : (q4k_tok ? "ggml_gemv_q4_k_lanes_tok4" : "ggml_gemv_q4_k_lanes")) :
            iqx ? (iqxk_on ? iqxk : (iqx_tok ? "ggml_gemv_iq4_xs_lanes_tok4" : "ggml_gemv_iq4_xs_lanes")) :
            q6k ? ggml::gaudi::q6_gemv_kernel_name(n_tok, q6kk) :
            mx  ? (mxk_on ? mxk : (mx_tok ? "ggml_gemv_mxfp4_lanes_tok4" : "ggml_gemv_mxfp4_lanes")) :
                  (q4 ?
                       (q4_blk128
                           // h1253: two states only.
                           // "xr" = the reader-only body
                           // (x_d read as a tensor row);
                           // every other value is the xp body.
                            ?
                            (q4_xd_in_plane_reader_only() ? "ggml_gemv_q4_0_blk128shuf_xr" :
                             gateup_r768 ? "ggml_gemv_q4_0_blk128shuf_xp_r768_c0x2" :
                                                            "ggml_gemv_q4_0_blk128shuf_xp") :
                            (q4kern_force ? q4kern :
                                            (q4t_blk128probe ?
                                                 "ggml_gemv_q4_0_lanes_tok_blk128probe" :
                                                 (q4_tok ? (q4t_on ? q4t :
                                                                     (q4t_split ? "ggml_gemv_q4_0_lanes_tok_zw4_csplit" :
                                                                                  "ggml_gemv_q4_0_lanes_tok_zw4")) :
                                                           "ggml_gemv_q4_0_zp")))) :
                       (q8_xp ? ggml::gaudi::Q8_XP_BODY : q8_choice.name));
        // h1249: name the FIRST launched Q4_0 decode body once per
        // process, so a log says which ELF ran and which gate value
        // selected it. "unset" means the variable was absent or
        // empty (compose forwards unset as EMPTY).
        if (q4 && n_tok == 1) {
            static std::atomic<bool> decode_body_logged{ false };
            if (!decode_body_logged.exchange(true)) {
                const char * q4_gate = (q4kern != nullptr && q4kern[0] != '\0') ? q4kern : "unset";
                GGML_LOG_INFO(
                    "ggml-gaudi: Q4 decode body: %s "
                    "(gate GGML_GAUDI_Q4_KERNEL='%s')\n",
                    d.kernel_name, q4_gate);
            }
        }
        // h1273: the same once-per-process line for the Q8_0 decode route
        // (unset/empty => ggml_gemv_q8_0_lanes_c; an explicit name is
        // launched as given; a non-"_tok" name is refused at the prefill
        // tile and hits the warning above). "unset" means the variable was
        // absent or empty (compose forwards unset as EMPTY).
        if (!q4 && !mx && !q6k && !affine && !iqx && n_tok == 1) {
            static std::atomic<bool> q8_decode_body_logged{ false };
            if (!q8_decode_body_logged.exchange(true)) {
                const char * q8_gate = (seams.q8 != nullptr && seams.q8[0] != '\0') ? seams.q8 : "unset";
                GGML_LOG_INFO(
                    "ggml-gaudi: Q8 decode body: %s "
                    "(gate GGML_GAUDI_Q8_KERNEL='%s')\n",
                    d.kernel_name, q8_gate);
                // h1462: GGML_GAUDI_Q8_XP engagement proof rides the existing
                // once-per-process guard so the xp path adds no new per-launch
                // state. Only a launch that actually took the packed-plane pair
                // reaches this with q8_xp set, so the line names the real
                // reader/producer.
                if (q8_xp) {
                    GGML_LOG_INFO(
                        "ggml-gaudi: Q8 xp plane ENGAGED (decode: reader %s, producer %s, "
                        "gate GGML_GAUDI_Q8_XP)\n",
                        ggml::gaudi::Q8_XP_BODY, ggml::gaudi::Q8_XP_PRODUCER);
                }
            }
        }
        // h1249: GGML_GAUDI_D4_Q4 fuses gate/up on the NATURAL
        // plane, so those two halves leave the blk128 plane. Once
        // per process.
        if (d4_on() && d4_q4_on()) {
            static std::atomic<bool> d4_q4_blk128_warned{ false };
            if (!d4_q4_blk128_warned.exchange(true)) {
                GGML_LOG_WARN(
                    "ggml-gaudi: GGML_GAUDI_D4_Q4=1: gate/up are fused on the "
                    "natural plane and leave the blk128 plane\n");
            }
        }
        // h1238: widen ONLY the Q4_0 blk128 decode GEMV's fan-out
        // (n_tok == 1 only -- q4_blk128 is set only there). The
        // hint is applied by the launcher before its caps (the TPC count and the
        // item count) and before
        // the S13 min-items rule (which exempts ggml_gemv); the
        // same `parts` feeds the per-op and the batch-carrier chunk
        // plan. 0 = unset = the shipped per-graph policy.
        if (q4_blk128) {
            d.parts_hint = q4_decode_parts_hint();
        }
        // h1304 Part C: the Q6 decode fan-out hint, decode only
        // (the LM head's one launch per token). Unset/0 leaves the
        // launcher's per-graph policy untouched; the launcher's S13
        // min-items rule exempts ggml_gemv, so an explicit value
        // reaches the chunk plan like the Q4 hint.
        if (q6k) {
            const uint32_t q6_parts = ggml::gaudi::q6_decode_parts_apply(n_tok, q6_decode_parts_hint());
            if (q6_parts != 0) {
                d.parts_hint = q6_parts;
            }
        }
        // h138/h142: the column-split Q4_0 prefill body folds the
        // column tile into dim0 (one item per row block x column
        // tile), so it needs a flat index space instead of
        // dim1 = n_tok. The same `q4t_split` predicate selected
        // the kernel name above -- they must move together.
        // h266: the blk128 body's item is a 512-row block.
        // h323: the probe's item is (512-row block, ONE column), so
        // dim0 = (w_pad/512) * n_tok and dim1 = 1.
        d.index_space[0] =
            q4t_blk128probe ?
                (w_pad / 512) * n_tok :
                (q4t_split ? nrb * ((n_tok + 3) / 4) :
                             (q4_blk128 ? (gateup_r768 ? (w_pad / 128 + 5) / 6 : w_pad / 512) :
                                          nrb * (use_splitk ? split_s : 1u)));
        d.index_space[1] = (q4t_split || q4t_blk128probe) ? 1u : n_tok;
        // h1312 Round 2: the MUL_MAT's token axis is x->ne[1], not
        // index_space[1] (the Q4 column-split body leaves that at 1
        // in prefill). Partitions fold only at decode (1).
        d.n_tok          = n_tok;
        g_graph_n_tok    = n_tok;
        if (moe_slice) {
            d.tpc_offset = state.moe_tpc_offset;
            if (state.moe_parts_cap != 0 && d.parts_hint == 0) {
                d.parts_hint = state.moe_parts_cap;
            }
        }
        if (affine) {
            // six operands: activation (q, scale, block sum) then
            // weight (codes, scale, min), output last. Q4_K packs
            // two codes per byte, Q5_K one per byte.
            d.tensors[0] = {
                x_q, { k, n_tok, 0, 0, 0 },
                 1, {}
            };
            d.tensors[1] = {
                x_d, { nb, n_tok, 0, 0, 0 },
                 4, {}
            };
            d.tensors[2] = {
                x_s, { nb, n_tok, 0, 0, 0 },
                 4, {}
            };
            d.tensors[3] = {
                w_q, { n_pad * (q5k ? k : k / 2), 0, 0, 0, 0 },
                 1, {}
            };
            d.tensors[4] = {
                w_d, { n_pad, nb, 0, 0, 0 },
                 2, {}
            };
            d.tensors[5] = {
                w_m, { n_pad, nb, 0, 0, 0 },
                 2, {}
            };
            d.tensors[6] = gaudi_tensor_view(dst, l.device_fd());
            d.n_inputs   = 6;
        } else {
            // h155/W-B: the `_bc` seam body reads x_q through a
            // 4-byte-element i32 view {K/4, n} (one packed load
            // feeds four broadcasts); every other body takes one
            // byte per element. Arithmetic is identical.
            const size_t qkl   = strlen(d.kernel_name);
            const bool   q8_bc = qkl > 3 && strcmp(d.kernel_name + qkl - 3, "_bc") == 0;
            if (q4t_blk128probe) {
                // h323: the blk128 weight plane + the `_bc` 4-byte
                // activation view; the body mints the acc16 low/high
                // operands with two lane-parity shuffles.
                d.tensors[0] = {
                    x_q, { k / 4, n_tok, 0, 0, 0 },
                     4, {}
                };
                d.tensors[1] = {
                    x_d, { nb, n_tok, 0, 0, 0 },
                     4, {}
                };
                d.tensors[2] = {
                    w_q, { w_pad * (k / 2), 0, 0, 0, 0 },
                     1, {}
                };
                d.tensors[3] = {
                    w_d, { w_pad, nb, 0, 0, 0 },
                     2, {}
                };
                d.tensors[4] = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs   = 4;
            } else if (q4_blk128) {
                // h266: flat packed activation plane (4 x 256 B per
                // 32-k block) and a 512-row-padded weight item; the
                // body walks both as flat byte addresses.
                d.tensors[0] = {
                    x_q_blk, { nb * 1024, n_tok, 0, 0, 0 },
                     1, {}
                };
                d.tensors[1] = {
                    x_d, { nb, n_tok, 0, 0, 0 },
                     4, {}
                };
                d.tensors[2] = {
                    w_q, { w_pad * (k / 2), 0, 0, 0, 0 },
                     1, {}
                };
                d.tensors[3] = {
                    w_d, { w_pad, nb, 0, 0, 0 },
                     2, {}
                };
                d.tensors[4] = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs   = 4;
            } else if (q8_xp) {
                // h1462: the packed-plane pair's 5-in / 1-out descriptor:
                //   x_q {K, n_tok}, x_d {nb, n_tok}, x_pack {nb*1024, n_tok},
                //   w_q natural plane, w_d natural plane, output.
                // The reader takes the activation codes AND the block scale
                // from x_pack (x_q / x_d are retained in the signature but not
                // read); weights are the natural plane, unchanged.
                d.tensors[0] = {
                    x_q, { k, n_tok, 0, 0, 0 },
                     1, {}
                };
                d.tensors[1] = {
                    x_d, { nb, n_tok, 0, 0, 0 },
                     4, {}
                };
                d.tensors[2] = {
                    x_q_blk, { nb * 1024, n_tok, 0, 0, 0 },
                     1, {}
                };
                d.tensors[3] = {
                    w_q, { n_pad * k, 0, 0, 0, 0 },
                     1, {}
                };
                d.tensors[4] = {
                    w_d, { n_pad, nb, 0, 0, 0 },
                     2, {}
                };
                d.tensors[5] = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs   = 5;
            } else if (q8_bc) {
                d.tensors[0] = {
                    x_q, { k / 4, n_tok, 0, 0, 0 },
                     4, {}
                };
            } else {
                d.tensors[0] = {
                    x_q, { k, n_tok, 0, 0, 0 },
                     1, {}
                };
            }
            if (!q4_blk128 && !q4t_blk128probe && !q8_xp) {
                d.tensors[1] = {
                    x_d, { nb, n_tok, 0, 0, 0 },
                     4, {}
                };
                d.tensors[2] = {
                    w_q, { (q4 || mx || iqx) ? n_pad * (k / 2) : n_pad * k, 0, 0, 0, 0 },
                     1, {}
                };
                // MXFP4's block scale is E8M0 (2^(e-128)) and IQ4_XS's
                // is the signed d*(ls-32); both live in f32 and the
                // kernel loads them directly. Q6_K's scale block is 16
                // elements (ggml's sub-scale granularity), not the
                // activation quantizer's 32.
                d.tensors[3] = {
                    w_d, { n_pad, q6k ? k / 16 : nb, 0, 0, 0 },
                     (mx || iqx) ? 4u : 2u, {}
                };
            }
            if (mx || iqx) {
                d.tensors[4] = {
                    lut, { 256, 0, 0, 0, 0 },
                     1, {}
                };
                d.tensors[5] = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs   = 5;
            } else if (use_splitk) {
                d.tensors[4] = {
                    partials_va, { n, split_s, n_tok, 0, 0 },
                     4, {}
                };
                d.n_inputs = 4;
            } else if (q8_xp) {
                // h1462: all six operands were set in the q8_xp branch above.
            } else {
                d.tensors[4] = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs   = 4;
            }
        }
        d.n_outputs = 1;
        if (use_splitk) {
            // the items exist now, so every TPC can be filled (the
            // S7b decode cap was set from a 16-item shape)
            d.parts_hint = 24;  // clamped to the launcher's TPC count
        }
        if (trace) {
            fprintf(stderr, "ggml-gaudi: %s trace: launching gemv (items %u, kernel %s)\n", q4 ? "q4" : "q8",
                    d.index_space[0], d.kernel_name);
        }
        // D4: gate and up as one launch. h33 extends it to Q4_0
        // (the 27B's ffn pair) through GGML_GAUDI_D4_Q4, which is
        // DEFAULT OFF since h1088: the fused body is stuck on the
        // natural plane (96 cw/8192) where the unfused halves get
        // the 51-cw blk128 body, and unfusing measured +5.48 % 27B
        // tg64 / +4.52 % 1B tg16 (the table is in d4_q4_on()).
        // NOT the reason: the h33 batch-carrier divergence, which
        // h38 fixed. Split-K and the >= 4-column token tile have
        // their own kernels and stay two-launch.
        const bool d4_q4_ok  = q4 && !q4_tok && d4_q4_on();
        // h104: the affine Q4_K pair. h112 adds the same pair for
        // Q5_K (opt-in until its card gate): the >= 4-column
        // prefill tile keeps its own two-launch kernel (`*_tok`).
        const bool d4_q4k_ok = q4k && !q4k_tok && d4_q4k_on();
        const bool d4_q5k_ok = q5k && !q5k_tok && d4_q5k_on();
        const bool d4_ok     = d4_on() && l.real_device() && !mx && !q6k && !iqx && !use_splitk && !q8_tok &&
                           (!q5k || d4_q5k_ok) && (!q4k || d4_q4k_ok) && (!q4 || d4_q4_ok);
        if (op_trace_on() && strstr(dst->name, "ffn") != nullptr) {
            fprintf(stderr, "[gaudi-d4] cand %s ok %d pairs %d held %d\n", dst->name, (int) d4_ok, (int) d4_pairs(dst),
                    (int) d4_state.armed);
        }
        const int d4_h = d4_ok ? d4_half(dst) : 0;
        if (d4_h != 0 && d4_pairs(dst)) {
            if (affine) {
                // affine pair: 11 operands (see d4_launch_fused_q4k)
                const bool fused = d4_launch_fused_q4k(l, d4_state, dst, d4_h, x_q, x_d, x_s, w_q, w_d, w_m, k, n_tok,
                                                       nb, n_pad, nrb, q5k, "up+gate");
                d4_state.armed   = false;
                return fused;
            }
            const uint32_t wq_n  = q4 ? n_pad * (k / 2) : n_pad * k;
            const bool     fused = d4_launch_fused(l, d4_state, dst, d4_h, x_q, x_d, w_q, w_d, k, n_tok, nb, n_pad, nrb,
                                                   wq_n, q4 ? d4_q4_kernel_name() : d4_q8_kernel_name(), "up+gate");
            d4_state.armed       = false;
            return fused;
        }
        if (d4_h != 0) {
            // hold this launch for one dispatch; the next node is
            // either the other half (fuse) or something else (flush
            // first, at the dispatch entry)
            d4_state       = d4_pending{};
            d4_state.armed = true;
            d4_state.half  = d4_h;
            d4_state.d     = d;
            d4_state.x     = x;
            d4_state.w     = w;
            d4_state.dst   = dst;
            d4_state.n     = n;
            d4_state.k     = k;
            d4_state.n_tok = n_tok;
            return true;
        }
        // h89: V+K as one launch. Same one-node hold rule; the
        // shipped pair kernel is valid here because V and K share
        // the activation, K and the padded row count (the kernel
        // derives nrb from wd_a and uses one row0 for both slots).
        // Q8_0 plain lanes only: the Q4_0 half is the 27B's, whose
        // own fused path has separate guards.
        const bool vk_ok =
            vk_on() && l.real_device() && !q4 && !mx && !q6k && !affine && !iqx && !use_splitk && !q8_tok;
        const int vk_h = vk_ok ? vk_half(dst) : 0;
        if (vk_h != 0 && vk_pairs(dst)) {
            const bool fused = d4_launch_fused(l, vk_state, dst, vk_h, x_q, x_d, w_q, w_d, k, n_tok, nb, n_pad, nrb,
                                               n_pad * k, d4_q8_kernel_name(), "v+k");
            vk_state.armed   = false;
            return fused;
        }
        if (vk_h != 0) {
            vk_state       = d4_pending{};
            vk_state.armed = true;
            vk_state.half  = vk_h;
            vk_state.d     = d;
            vk_state.x     = x;
            vk_state.w     = w;
            vk_state.dst   = dst;
            vk_state.n     = n;
            vk_state.k     = k;
            vk_state.n_tok = n_tok;
            return true;
        }
        // h481: hold the census's GEMV for its bias-pair ADD. The
        // held descriptor keeps the ordinary Q4_0 kernel name: if
        // the next node is not the paired ADD, bias_flush launches
        // it exactly as the shipped path would. Only the fused
        // launch below renames it.
        if (gemv_bias_shape) {
            bias_state        = bias_pending{};
            bias_state.stage  = bias_pending::gemv;
            bias_state.d      = d;
            bias_state.dst    = dst;
            bias_state.n      = n;
            bias_state.k      = k;
            // h1005: pick the fused body by the plane actually held
            bias_state.blk128 = blk128_bias_shape;
            return true;
        }
        if (dump_gemv_on()) {
            // canary: if the output still holds this after the
            // launch, the kernel's store loop never executed
            const float canary[8] = { -777.0f, -777.0f, -777.0f, -777.0f, -777.0f, -777.0f, -777.0f, -777.0f };
            ggml_backend_tensor_set(dst, canary, 0, sizeof(canary));
        }
        if (q4) {
            // h1353: after the holds, so a deferred launch prints once, at its
            // real launch site (bias_flush or the ADD's fused bias launch).
            trace_q4_launch(d.kernel_name, k, n, n_tok, d.index_space[0]);
        }
        const int rc = l.launch(d);
        if (trace) {
            fprintf(stderr, "ggml-gaudi: %s trace: gemv done rc=%d\n", q4 ? "q4" : "q8", rc);
        }
        if (rc == 0 && use_splitk) {
            // K22: sum the S partials into dst. Both launches land in
            // the same pass; the pass's address-range dependencies see
            // partials as this launch's output and the reduce's input,
            // so no drain is needed here.
            const ggml::gaudi::gaudi_launch_desc r = desc_reduce_splitk(l, partials_va, n, split_s, n_tok, dst);
            if (trace) {
                fprintf(stderr, "ggml-gaudi: q8 trace: reduce launch (items %u)\n", r.index_space[0]);
            }
            if (l.launch(r) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: q8: split-K reduce launch failed\n");
                return false;
            }
        }
        if (rc == 0 && dump_gemv_on()) {
            // diagnostic oracle: the same dispatch runs under the
            // mock (stub) with the same real weights/activations, so
            // comparing these lines between card and stub says
            // whether the device kernel or the wiring is wrong
            l.synchronize();
            float v[8]  = {};
            float xv[4] = {};
            ggml_backend_tensor_get(dst, v, 0, sizeof(v));
            ggml_backend_tensor_get(dst->src[1], xv, 0, sizeof(xv));
            GGML_LOG_INFO(
                "ggml-gaudi: DUMP_GEMV %s [%u x %u, k %u] x: %.6f %.6f %.6f %.6f "
                "| out: %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n",
                dst->name, n, n_tok, k, xv[0], xv[1], xv[2], xv[3], v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]);
            if (dump_gemv_hex_on()) {
                dump_gemv_hex(dst, v, xv);
            }
            if (dump_gemv_hash_on()) {
                GGML_LOG_INFO("%s", dump_gemv_hash(dst));
            }
        }
        return rc == 0;
    }

    // K5 (default): 64 output rows in the 64 lanes. Needs a
    // N-fastest weight copy — the tensor unit will not walk a
    // non-unit dim0 stride (h4-oracle-notes §6), so the first GEMV
    // on a weight materialises one (2x device memory for f32).
    // Falls back to the row-per-item kernel whenever that is not
    // possible (mock launcher, N % 64 != 0, allocation failure).
    // GGML_GAUDI_GEMV_LANES=0 forces the old path.
    {
        // OPT-IN while the kernel's per-k broadcast is unresolved:
        // v_f32_mov_b does not broadcast (the .tpcasm reuses one
        // vector for every MAC), which x==1 hides — see
        // h4-oracle-notes §6. Enable with GGML_GAUDI_GEMV_LANES=1
        // only for further probing. f32 only: the N-fastest
        // repack is an f32 copy.
        const bool want = ops_knobs::instance().gemv_lanes();
        if (want && n_tok == 1 && w->type == GGML_TYPE_F32 && n >= 64 && (n % 64) == 0 && l.device_fd() >= 0) {
            const uint64_t repacked = ggml::gaudi::gaudi_gemv_repack(*state.arena, l.device_fd(), w);
            if (repacked != 0) {
                d.kernel_name            = "ggml_gemv_lanes";
                d.index_space[0]         = n / 64;
                d.tensors[0]             = gaudi_tensor_view(x, l.device_fd());
                d.tensors[1]             = gaudi_tensor_view(w, l.device_fd());
                d.tensors[1].device_addr = repacked;
                // {N, K} over the N-fastest copy: dim0 (rows) is
                // contiguous, so a 64-lane load walks rows
                d.tensors[1].dims[0]     = n;
                d.tensors[1].dims[1]     = k;
                d.tensors[1].strides[0]  = 1;
                d.tensors[1].strides[1]  = n;
                d.tensors[2]             = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs               = 2;
                d.n_outputs              = 1;
                return l.launch(d) == 0;
            }
        }
    }

    // bf16 / f16 weights (H4 Phase 4 / catalogue D1): the H2 bf16
    // kernel and its f16 twin upconvert the weight row exactly
    // (convert_{bfloat,half}128_to_float128) and run the same f32
    // MAC + reduce, so the launch form is unchanged — only the
    // weight descriptor's element size (2 B -> element-size type 1)
    // and the load intrinsic differ.
    if (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16) {
        if (n_tok != 1) {
            // h133: the f16 token-tile prefill GEMM. The f32
            // activation is cast once into scratch (exactly like
            // the K3/K15 wide-activation GEMV path), the weight is
            // repacked N-fastest once per tensor, and one launch
            // covers ceil(N/128) row blocks x ceil(n_tok/8) column
            // tiles, 8 MACs per weight load. The shape gates match
            // supports_op: N % 128 == 0 (full 128-lane stores),
            // n_tok % 8 == 0 (full column tiles).
            // GGML_GAUDI_F16_GEMM=1 enables it: the card A/B at
            // ce59a1e00 measured the GEMM SLOWER than the CPU
            // fallback (1B F16 pp512 363.53 vs 389.77 t/s, -6.75 %),
            // so the shipped default is the CPU path. bf16 keeps
            // the old decode-only path until its own twin lands.
            // Mock/stub runs never take this (real_device()).
            const bool f16g_on  = ops_knobs::instance().f16_gemm();
            const bool f16_gemm = f16g_on && l.real_device() && w->type == GGML_TYPE_F16 && n_tok >= 8 &&
                                  (n_tok % 8) == 0 && (n % 128) == 0;
            if (!f16_gemm) {
                // the upconvert kernels carry no token axis
                // (supports_op rejects this form; keep the
                // dispatcher honest)
                return false;
            }
            const size_t x16_bytes = (size_t) k * n_tok * 2;
            const size_t x16_alloc = (x16_bytes + 0xFFFFF) & ~(size_t) 0xFFFFF;
            uint64_t     x16_va    = 0;
            if (moe_slice && state.moe_batch_scratch) {
                x16_va = gaudi_launcher_claim_scratch(l, 0x204u, x16_alloc);
            } else {
                static std::atomic<uint32_t> wide_rot{ 0 };
                const uint64_t               x16_base = l.scratch(2 * x16_alloc);
                const bool                   use_hi   = (wide_rot.fetch_add(1, std::memory_order_relaxed) & 1u) != 0;
                x16_va = x16_base == 0 ? 0 : x16_base + (use_hi ? x16_alloc : 0);
            }
            if (x16_va == 0) {
                return false;
            }
            if (!desc_cast_f32_f16(l, x, x16_va, k, n_tok)) {
                GGML_LOG_ERROR("ggml-gaudi: f16 GEMM: cast launch failed\n");
                return false;
            }
            const uint64_t w16_va = f16_repack_ensure(*state.arena, l.device_fd(), w);
            if (w16_va == 0) {
                return false;
            }
            // 128 output rows per item, K2_N = 8 columns per item
            return desc_gemm_f16_wide_tok(l, x16_va, w16_va, dst, k, n_tok, n);
        }
        // K3/K15 (measured 2026-10-31): a 16-bit ACTIVATION turns
        // the per-row upconvert + 2 f32 MACs into one
        // v_bf16/f16_mac_acc32_b (128 MACs, f32 accumulate) and 3
        // loads into 2 -- 699.4 -> 404.5 us at m=4096/k=14336/6
        // parts, 416.7 -> 250.8 at 12 parts (1.66-1.73x). The
        // activation is cast once into scratch (K/128 work items
        // against the GEMV's N rows), so the GEMV never re-pays it.
        // Numerics: bf16 activation NMSE 3.2e-6 / f16 3.0e-8 at
        // k=14336 against the MUL_MAT gate's 5e-4.
        // Part 2: the BF16 upconvert body is gone. BF16 weights always take
        // this cast + wide-act path; GGML_GAUDI_WIDE_ACT now selects the F16
        // narrow body (GGML_GAUDI_WIDE_ACT=0) versus cast + f16a. The mock/stub
        // also takes BF16 cast + wide with a single exact-size cast plane
        // (its scratch pool is not the 48 MiB device SRAM; the 1 MiB-rounded
        // double buffer is real-device only).
        const bool bf16w    = w->type == GGML_TYPE_BF16;
        const bool f16w     = w->type == GGML_TYPE_F16;
        const bool real     = l.real_device();
        const bool wide_act = bf16w || (real && ops_knobs::instance().wide_act());
        if (wide_act) {
            // double-buffered like the quantizer on a real device: with S18's
            // pass overlap the next op's cast can be in flight while this GEMV
            // still reads the previous slot. Mock/stub: one exact-size plane.
            static std::atomic<uint32_t> wide_rot{ 0 };
            const size_t                 x16_bytes = (size_t) k * n_tok * 2;
            const size_t                 x16_alloc = real ? (x16_bytes + 0xFFFFF) & ~(size_t) 0xFFFFF : x16_bytes;
            const size_t                 x16_buf   = real ? 2 * x16_alloc : x16_alloc;
            // h1421: with BF16_CAST_CACHE on (BF16 weights, decode n_tok == 1,
            // not an MoE slice) a second GEMV on the same activation reuses the
            // cast plane the first one's cast wrote (the D6 state's x16 plane,
            // plane kind cast16). A hit takes no scratch handout and issues no
            // cast; the launcher's address-range dependencies still order the
            // GEMV behind the cast that wrote the plane. The cached plane gets a
            // per-k stride slot so a cast of another k cannot invalidate a live
            // record through the shared-scratch generation track.
            const bool     cast_cache = ops_knobs::instance().bf16_cast_cache() && !f16w && !moe_slice &&
                                    n_tok == 1 && x->type == GGML_TYPE_F32;
            const uint64_t x_dev_addr  = cast_cache ? gaudi_tensor_addr(x, l.device_fd()) : 0;
            const uint64_t x_dev_bytes = cast_cache ? (uint64_t) ggml_nbytes(x) : 0;
            quant_cache_entry c16_ent;
            const bool        c16_hit =
                cast_cache && state.quant_cache.lookup(x, k, n_tok, false, x_dev_addr, x_dev_bytes, &l, &c16_ent,
                                                       ggml::gaudi::quant_plane_kind::cast16);
            const size_t x16_stride = (x16_bytes + 255) & ~(size_t) 255;
            uint64_t     x16_va     = c16_hit ? c16_ent.x16.va() : 0;
            if (c16_hit) {
                // h1446: this pass has no cast chunk, so it is not a pure
                // function of its node list -- the plane it reads is per-token
                // state. Tell the launcher, which refuses to store the graph in
                // the persistent pass cache.
                l.pass_cache_note_token_cache_read();
            }
            if (!c16_hit) {
                const uint64_t x16_base =
                    cast_cache ? l.scratch_slot(0xD7u, 2 * x16_stride) : l.scratch(x16_buf);
                const bool use_hi = real && (wide_rot.fetch_add(1, std::memory_order_relaxed) & 1u) != 0;
                const size_t stride = cast_cache ? x16_stride : x16_alloc;
                x16_va = x16_base == 0 ? 0 : x16_base + (use_hi ? stride : 0);
            }
            if (x16_va == 0) {
                // Part 2: no upconvert fallback remains. On a real device
                // scratch() returns 0 only when its arena allocation/map fails
                // (device memory exhausted); the mock/stub reaches this only
                // with no scratch-capable fd. Fail the op loudly.
                GGML_LOG_ERROR("ggml-gaudi: %s wide-act GEMV: cast scratch unavailable (x16 VA 0)\n",
                               bf16w ? "BF16" : "F16");
                return false;
            }
            const uint32_t tpc_off = moe_slice ? state.moe_tpc_offset : 0u;
            const uint32_t p_cap   = moe_slice ? state.moe_parts_cap : 0u;
            const uint32_t cast_off = tpc_off;
            const uint32_t cast_cap = p_cap;
            if (!c16_hit &&
                !desc_cast_wide_act(l, f16w ? "ggml_cast_f32_to_f16" : cast_f32_bf16_kernel(), x, x16_va, k,
                                    n_tok, 0u, cast_off, cast_cap)) {
                GGML_LOG_ERROR("ggml-gaudi: cast: launch failed\n");
                return false;
            }
            if (cast_cache && !c16_hit) {
                quant_cast_cache_store(state, l, x, k, n_tok, x16_va, x_dev_addr, x_dev_bytes);
            }
            // h1422: the dense BF16 decode GEMV body is selected by name
            // (GGML_GAUDI_BF16_GEMV_BODY, read once in ops_knobs; auto --
            // the default -- resolves via the pure shape gate); the r2/r6
            // bodies launch ceil(N/R) items. f16 weights keep the shipped f16a.
            const uint32_t kn   = (uint32_t) k;
            const uint32_t nn   = (uint32_t) n;
            const char *   body = f16w ? ops_knobs::instance().f16a_gemv_kernel(kn, nn)
                                       : ops_knobs::instance().bf16_gemv_kernel(kn, nn);
            const uint32_t rows = f16w ? ops_knobs::instance().f16a_gemv_rows(kn, nn)
                                       : ops_knobs::instance().bf16_gemv_rows(kn, nn);
            return desc_gemv_wide_act(l, body, x16_va, w, dst, k, n_tok, n, tpc_off, p_cap, rows);
        }
        // F16 with GGML_GAUDI_WIDE_ACT=0 keeps the narrow f16 upconvert body.
        if (!f16w) {
            GGML_LOG_ERROR("ggml-gaudi: wide-act GEMV: no non-wide route for weight type %s\n",
                           ggml_type_name(w->type));
            return false;
        }
        {
            const uint32_t kn   = (uint32_t) k;
            const uint32_t nn   = (uint32_t) n;
            const char *   body = ops_knobs::instance().f16_gemv_kernel(kn, nn);
            const uint32_t rows = ops_knobs::instance().f16_gemv_rows(kn, nn);
            return desc_gemv_upconvert(l, body, x, w, dst, n, rows);
        }
    }

    // h73 item 0: f32 token tile. The shipped body runs its k loop
    // inside the column loop and the launcher partitions only dim0,
    // so every work item re-reads the whole weight plane per token
    // prefill. GGML_GAUDI_F32_KERNEL names a variant through this
    // same dispatch path (the loader maps the name to
    // kernels/<name>.o): ggml_gemv_f32_tok4 (the shipping shape, four
    // columns share each weight load) or ggml_gemv_f32_tok2 (the
    // low-pressure control). Empty/unset = the shipped untiled call,
    // byte-identical. Below 2 columns a tile would re-read the one
    // real column K2_TOK times, so decode never takes it. The mock
    // launcher CPU-computes a fixed kernel set and knows neither
    // body, so the discriminator is real_device().
    if (l.real_device() && w->type == GGML_TYPE_F32 && n_tok >= 2) {
        // read once in the knob table (h31's seam cache)
        const char * const f32k_env = ops_knobs::instance().f32_kernel();
        if (f32k_env != nullptr && f32k_env[0] != '\0' && strcmp(f32k_env, "0") != 0) {
            // dim1 is COLUMNS, not tiles: dispatch and simulation use
            // the same index space as the shipped f32 GEMV, and the
            // kernel advances its own c0 loop by K2_TOK.
            return desc_gemv_f32_tok(l, strcmp(f32k_env, "1") == 0 ? "ggml_gemv_f32_tok4" : f32k_env, x, w, dst, n,
                                     n_tok);
        }
    }

    // Step 1: the f32 body knob (old gemv_f32 default; row bodies forceable)
    // keeps the token-column loop: the new f32 row bodies read N from output
    // dim0 and loop columns start[1]..end[1].
    const char * f32_body = ops_knobs::instance().f32_gemv_kernel(k, n);
    uint32_t     rows     = ops_knobs::instance().f32_gemv_rows(k, n);

    d.kernel_name    = f32_body;
    d.index_space[0] = (n + rows - 1) / rows;
    d.index_space[1] = n_tok;
    d.tensors[0]     = gaudi_tensor_view(x, l.device_fd());
    d.tensors[1]     = gaudi_tensor_view(w, l.device_fd());
    if (rows > 1) {
        // the block kernel reads N from the weight descriptor to
        // bound its tail rows: keep dim1 declared even when N == 1
        // (the backend otherwise trims a {K,1} weight to 1-D)
        d.tensors[1].dims[1] = n;
    }
    d.tensors[2] = gaudi_tensor_view(dst, l.device_fd());
    d.n_inputs   = 2;
    d.n_outputs  = 1;
    if (moe_slice) {
        d.tpc_offset = state.moe_tpc_offset;
        if (state.moe_parts_cap != 0 && d.parts_hint == 0) {
            d.parts_hint = state.moe_parts_cap;
        }
    }

    return l.launch(d) == 0;
}

// ---------------------------------------------------------------------------
// h1407 — MoE MUL_MAT_ID / ADD_ID dispatch (candidate A: host-grouped
// per-expert dispatch through the existing dense routes).
//
// MUL_MAT_ID (ggml_mul_mat_id_ext): the ids tensor is read to the host (a host
// ids tensor directly; a device ids tensor after synchronize + read-back),
// bucketed by moe::group_rows, and every active expert's columns run through
// an existing dense route on a gathered activation [K, m_e]; each expert's
// [N, m_e] result is scattered into dst[:, slot, token] by the shipped
// set_rows body. The gather is the shipped get_rows body over b viewed as a
// [K, b_rows*n_tok] column table. Skipped slots (id == -1) are zeroed after the
// device work has drained. F8_E4M3 weights ride fp8_mul_mat_core per expert
// (3-D expert plane slice + per-expert weight/input scales + rule-A
// row_mult; the activation quant is per chunk, dynamic amax/240 when scale_b
// is absent -- the h1403 activation rule).
//
// ADD_ID (F32): b is copied into a gather table with one extra zero column
// for id == -1, get_rows gathers [ne0, n_used*n_tok], and the flat f32 ADD
// produces dst = a + gathered (a bit-exact copy of a where id == -1).
//
// Candidate A trade: one synchronize at entry (drains whatever is in flight
// before the host ids read and keeps host-written scratch from racing an
// earlier pending pass) and one at exit (drains this op's launches so the
// shared scratch slots are free for the next op). Item 3 prices the ids
// readback share against the candidate-B (> 30 %) falsifier.
// ---------------------------------------------------------------------------
namespace {

constexpr uint32_t kMoeScratchTag = 0x70u;

size_t moe_align4k(size_t v) {
    return (v + 4095u) & ~static_cast<size_t>(4095u);
}

// Host-memory / device-memory read of one span. Host-buffer tensors are read
// directly; device tensors go through the launcher's read_bytes (a
// copy_d2h_direct) with the session copy as the stub/mock fallback.
bool moe_read_bytes(ggml::gaudi::launcher & l, int fd, bool host, const void * host_ptr, uint64_t va, void * dst,
                    size_t bytes) {
    if (bytes == 0) {
        return true;
    }
    if (host) {
        std::memcpy(dst, host_ptr, bytes);
        return true;
    }
    if (l.read_bytes(va, dst, bytes)) {
        return true;
    }
    return ggml::gaudi::gaudi_session_copy_d2h(fd, dst, va, bytes);
}

struct moe_chunk {
    uint32_t expert   = 0;
    uint32_t start    = 0;  // first row_ref inside group::by_expert[expert]
    uint32_t c        = 0;
    size_t   x_off    = 0;
    size_t   y_off    = 0;
    size_t   idxg_off = 0;
    size_t   idxs_off = 0;
    size_t   ws_off   = 0;
    bool     stage_ws = false;
    bool     bf16_mme = false;
};

}  // namespace

// h1407: one BF16 weight MoE chunk through the bf16/bf16 -> bf16 MME arm.
// The shipped bf16 seam stores C in fp16 (range 65504), so the battery's
// wide-range BF16 cases overflow to inf; this arm keeps C in bf16 (the full
// bf16 range) and widens with the existing fp8 epilogue at scale 1 (bf16 C ->
// f32; w_scale 1, x_scale 1, row_mult ones). Same merged/fan-out fence
// protocol as the h1403 FP8 claim (a multi-partition epilogue under a
// single-credit fence deadlocks).
static bool moe_bf16_mme_chunk(ggml::gaudi::launcher &              l,
                               ggml::gaudi::gaudi_dispatch_state &  state,
                               uint32_t                             n,
                               uint32_t                             k,
                               uint32_t                             n_tok,
                               uint64_t                             x_va,
                               uint64_t                             w_va,
                               uint64_t                             y_va,
                               uint64_t                             ones_va,
                               const char *                         name) {
    using namespace ggml::gaudi;
    const bool trace = ops_knobs::instance().claim_trace();
    if (!ops_knobs::instance().mme_mul_mat() || !l.real_device()) {
        return false;
    }
    const int fd = l.device_fd();
    if (fd < 0 || n == 0 || k == 0 || n_tok == 0 || x_va == 0 || w_va == 0 || y_va == 0 || ones_va == 0) {
        return false;
    }
    if (!mme::fits_one_activation({ n_tok, n, k }, mme::desc_dtype::bf16_c_bf16, /*w_transposed=*/true)) {
        return false;
    }
    const uint64_t one_va = gaudi_scalar_f32(state, fd, 1.0f);
    if (one_va == 0) {
        return false;
    }
    const bool     merged = ops_knobs::instance().mme_in_pass() && gaudi_launcher_mme_in_pass_ready(l);
    mme_claim_slot slot{};
    const bool     moe_batched = gaudi_launcher_moe_batch_active(l) && merged && gaudi_launcher_mme_claim_slot(l, &slot);
    const uint32_t cast_sob32 =
        (uint32_t) (smsync::sob_addr(0u, slot.cast_sob_id) & 0xFFFFFFFFull);
    const uint32_t mme_sob32 =
        (uint32_t) (smsync::sob_addr(gaudi2_qid_dcore(GAUDI2_QID_DCORE0_MME_0_0), slot.mme_sob_id) &
                    0xFFFFFFFFull);
    const uint64_t a_va   = moe_batched ?
                                gaudi_launcher_claim_scratch(l, fp8::kScratchASlot, (size_t) k * (size_t) n_tok * 2u) :
                                l.scratch_slot(fp8::kScratchASlot, (size_t) k * (size_t) n_tok * 2u);
    const uint64_t c_va   = moe_batched ?
                                gaudi_launcher_claim_scratch(l, fp8::kScratchCSlot,
                                                             (size_t) (((n + 127u) / 128u) * 128u) * (size_t) n_tok * 2u) :
                                l.scratch_slot(fp8::kScratchCSlot,
                                               (size_t) (((n + 127u) / 128u) * 128u) * (size_t) n_tok * 2u);
    if (a_va == 0 || c_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk scratch unavailable\n");
        return false;
    }
    auto build_cast = [&]() {
        gaudi_launch_desc d = {};
        d.kernel_name       = cast_f32_bf16_kernel();
        d.index_space[0]    = ops_knobs::instance().cast_unroll() ? (k + 255u) / 256u : (k + 127u) / 128u;
        d.index_space[1]    = n_tok;
        d.n_tok             = n_tok;
        d.tpc_offset        = slot.tpc_offset;
        if (slot.parts_cap != 0) {
            d.parts_hint = slot.parts_cap;
        }
        d.tensors[0]        = { x_va, { k, n_tok, 0, 0, 0 }, 4, {} };
        d.tensors[1]        = { a_va, { k, n_tok, 0, 0, 0 }, 2, {} };
        d.n_inputs          = 1;
        d.n_outputs         = 1;
        return d;
    };
    auto build_epilogue = [&](bool declared) {
        gaudi_launch_desc d = {};
        d.kernel_name       = "ggml_fp8_epilogue_f32";
        d.index_space[0]    = (n + fp8::kEpilogueChannelBlock - 1u) / fp8::kEpilogueChannelBlock;
        d.index_space[1]    = 1;
        d.n_inputs          = 4;
        d.n_outputs         = 1;
        d.parts_hint        = slot.parts_cap != 0 ? slot.parts_cap : fp8::kClaimParts;
        d.tpc_offset        = slot.tpc_offset;
        d.n_tok             = n_tok;
        d.deps_declared     = declared;
        d.items_are_streams = true;
        d.tensors[0]        = { c_va, { n, n_tok, 0, 0, 0 }, 2, {} };
        d.tensors[1]        = { one_va, { 1, 0, 0, 0, 0 }, 4, {} };
        d.tensors[2]        = { ones_va, { n, 0, 0, 0, 0 }, 4, {} };
        d.tensors[3]        = { one_va, { 1, 0, 0, 0, 0 }, 4, {} };
        d.tensors[4]        = { y_va, { n, n_tok, 0, 0, 0 }, 4, {} };
        return d;
    };
    if (merged) {
        if (!moe_batched) {
            if (l.flush_pass() != 0) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: pass flush before failed\n");
                return false;
            }
            const uint64_t need = (uint64_t) l.batch_arena_op_bytes(fp8::kClaimParts) * 2u;
            if (l.ensure_batch_arena(need) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: arena reservation failed (need %llu B)\n",
                               (unsigned long long) need);
                return false;
            }
        }
        if (!gaudi_launcher_mme_cast_signal(l, cast_sob32)) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: cast signal not armed\n");
            return false;
        }
        // h1412: record ri > 0's cast waits behind the previous record's cast
        // (per-record TPC fence credit) so the records' casts stay in order on
        // the shared MME fence.
        if (moe_batched && slot.cast_sob_id != gaudi_mme_sob_cast(0u)) {
            if (!gaudi_launcher_mme_cast_chain_fence(l)) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: cast chain fence not armed\n");
                return false;
            }
        }
        {
            gaudi_launch_desc d = build_cast();
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: cast launch failed\n");
                return false;
            }
        }
        {
            const mme::desc_shape   shape = { n_tok, n, k };
            const mme::seam_operands ops  = { a_va, w_va, c_va, mme_sob32, /*bind_sob=*/true };
            gaudi_raw_dispatch      raw{};
            std::string             err;
            if (!mme_prepare_fp16_abt(l, shape, ops, &raw, mme::desc_dtype::bf16_c_bf16, &err,
                                      gaudi_launcher_mme_buffers_fenced(l), trace, 0x820, slot.cb_va,
                                      slot.cb_slot_bytes, moe_batched)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: prepare: %s\n",
                               err.empty() ? "(no reason)" : err.c_str());
                return false;
            }
            if (!gaudi_launcher_queue_mme(l, raw)) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: queue-in-pass refused\n");
                return false;
            }
        }
        if (!gaudi_launcher_mme_fence_widen_fanout(l)) {
            gaudi_launcher_clear_pending_mme(l);
            GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: epilogue fence not armed\n");
            return false;
        }
        {
            gaudi_launch_desc d = build_epilogue(/*declared=*/true);
            if (l.launch(d) != 0) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: epilogue launch failed\n");
                return false;
            }
        }
        if (merged && !moe_batched) {
            if (l.flush_pass() != 0) {
                gaudi_launcher_clear_pending_mme(l);
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: pass flush after failed\n");
                return false;
            }
        }
    } else {
        {
            gaudi_launch_desc d = build_cast();
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: cast launch failed\n");
                return false;
            }
        }
        if (l.drain_claim_cast() != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: cast did not drain\n");
            return false;
        }
        {
            const mme::desc_shape   shape = { n_tok, n, k };
            const mme::seam_operands ops  = { a_va, w_va, c_va, mme_sob32, /*bind_sob=*/true };
            uint64_t                wall  = 0;
            std::string             err;
            if (!mme_submit_fp16_abt(l, shape, ops, &wall, &err, mme::desc_dtype::bf16_c_bf16,
                                     /*skip_sob_wait=*/false, trace, session_knobs::instance().arc_debug())) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: submit: %s\n",
                               err.empty() ? "(no reason)" : err.c_str());
                return false;
            }
        }
        {
            gaudi_launch_desc d = build_epilogue(/*declared=*/false);
            if (l.launch(d) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: epilogue launch failed\n");
                return false;
            }
        }
        if (l.flush_pass() != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 mme chunk: pass flush failed\n");
            return false;
        }
    }
    if (trace) {
        GGML_LOG_INFO("ggml-gaudi: mme-mulmat seam: bf16 MOE chunk ENGAGED %s (N=%u K=%u n_tok=%u, A 0x%llx B "
                      "0x%llx C bf16 0x%llx)\n",
                      name, n, k, n_tok, (unsigned long long) a_va, (unsigned long long) w_va,
                      (unsigned long long) c_va);
    }
    return true;
}

// ---------------------------------------------------------------------------
// h1450 route C: the static-slot device-routed TPC MoE path for F8 MUL_MAT_ID
// at n_tok == 1 (moe_slot_tpc_node, gaudi-moe-slot-gate.h — the same predicate
// the pass-cache fold calls). The ids are read ON DEVICE by the fused kernel
// and each slot is written straight into dst[:, slot]:
//   gate/up (b_rows == 1): ggml_fp8_amax_f32 -> ggml_fp8_quant_dyn_f32 ->
//                          ggml_moe_f8_slot_gemv_kc
//                          (the hoisted path's amax and quant launches, reading
//                          b's one contiguous column)
//   down    (b_rows == 8): ggml_fp8_amax_cols_f32 ->
//                          ggml_fp8_quant_dyn_cols_f32 ->
//                          ggml_moe_f8_slot_gemv_kc
//                          (one dynamic scale per slot column)
// The K-contiguous fused kernel reads the existing MME expert plane directly
// (w_q {K, N, n_as}, strides {1, K, N*K} at the plane address, K contiguous
// per row) and its row_mult vector: no second TPC plane is needed or built.
// One item per (slot, row): index space n_used * N.
// A scalar input scale (scale_b) drops the amax launch and uses the shipped
// static ggml_fp8_quant_f32 over all columns with that one scale.
// Three launches on both projections for the fixture (dynamic scale). No host
// ids read, no host grouping, no chunk/bucket planning, no control h2d, no
// scatter and no skipped-slot host zeroing.
//
// Returns 1 handled, 0 not engaged (keep the shipped route), -1 engaged and
// failed. `dst` must pass moe_slot_tpc_node.
// ---------------------------------------------------------------------------
static int moe_slot_tpc_dispatch(ggml::gaudi::launcher & l, ggml_tensor * dst) {
    using namespace ggml::gaudi;
    const ops_knobs & ok = ops_knobs::instance();
    if (!moe_slot_tpc_node(dst)) {
        return 0;
    }
    // The pass fold calls the same predicate: on the real launcher a true
    // predicate means this node's pass is storable, so the runtime checks
    // below do not fall back to the host-grouped route. The mock/stub launcher
    // has no pass cache and keeps the shipped route.
    if (!l.real_device()) {
        return 0;
    }
    if (!ok.mul_mat_id() || !ok.fp8()) {
        return 0;
    }
    const int fd = l.device_fd();
    if (fd < 0) {
        return -1;
    }
    const ggml_tensor * as  = dst->src[0];
    const ggml_tensor * b   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const ggml_tensor * sa  = ggml_get_src_scale(dst, 0);
    const ggml_tensor * sb  = ggml_get_src_scale(dst, 1);
    const int64_t       K      = as->ne[0];
    const int64_t       N      = as->ne[1];
    const int64_t       n_as   = as->ne[2];
    const int64_t       b_rows = b->ne[1];
    const int64_t       n_used = ids->ne[0];
    const bool          dyn    = (sb == nullptr);
    moe::scale_desc     d_sa{};
    moe::scale_desc     d_sb{};
    if (moe::scale_as_desc(sa, /*required=*/true, N, n_as, &d_sa) != nullptr ||
        moe::scale_b_desc(sb, n_as, &d_sb) != nullptr) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot: scale form refused\n");
        return -1;
    }
    fp8::plane_view pv;
    if (!fp8_plane_cached(as, &pv) || pv.n != (uint32_t) N || pv.k != (uint32_t) K ||
        pv.n_as != (uint32_t) n_as || pv.plane_va == 0 || pv.row_mult_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot: MME plane unavailable\n");
        return -1;
    }
    const uint64_t b_va   = gaudi_tensor_addr(b, fd);
    const uint64_t dst_va = gaudi_tensor_addr(dst, fd);
    const uint64_t sa_va  = gaudi_tensor_addr(sa, fd);
    // ids stay on the device: a device-resident tensor is its own VA, a CPU
    // router's host tensor is mapped in place (the router-weight GET_ROWS
    // path), so the kernel reads the ids at the tensor's address.
    const uint64_t ids_va = gaudi_tensor_addr(ids, fd);
    const uint64_t sb_va  = dyn ? 0u : gaudi_tensor_addr(sb, fd);
    if (b_va == 0 || dst_va == 0 || sa_va == 0 || ids_va == 0 || (!dyn && sb_va == 0)) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot: an operand has no device address\n");
        return -1;
    }
    const uint32_t k_u      = (uint32_t) K;
    const uint32_t n_u      = (uint32_t) N;
    const uint32_t n_as_u   = (uint32_t) n_as;
    const uint32_t b_rows_u = (uint32_t) b_rows;
    const uint32_t n_used_u = (uint32_t) n_used;
    const bool     per_col  = b_rows_u > 1;

    // -- scratch: fp8 activation plane + (dynamic) amax partials + x_scale ---
    const uint64_t a_va = l.scratch_slot(fp8::kSlotASlot, (size_t) k_u * b_rows_u);
    uint64_t       p_va = 0;
    uint64_t       xs_va = 0;
    if (dyn) {
        p_va  = l.scratch_slot(fp8::kSlotPartialSlot, (size_t) fp8::kAmaxPartials * b_rows_u * sizeof(float));
        xs_va = l.scratch_slot(fp8::kSlotXScaleSlot, 256u);
    }
    if (a_va == 0 || (dyn && (p_va == 0 || xs_va == 0))) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot: scratch slots unavailable\n");
        return -1;
    }

    timing &       moe_tm    = timing::get();
    const uint64_t moe_pass0 = l.pass_count();
    moe_tm.moe_ops++;
    scoped_timing moe_op_meas(moe_tm.moe_op);

    // -- pass boundary / arena reservation ------------------------------------
    // h1452: GGML_GAUDI_MOE_SLOT_MERGE (default ON; exactly "0" is the
    // same-binary OFF arm). OFF keeps the shipped entry and exit flush_pass()
    // pair and the up-front ensure_batch_arena() reservation byte-for-byte. ON
    // drops both flushes so the op joins the surrounding pass: the reservation
    // is then lazy (it fits -> no-op; short -> the launcher flushes the open
    // pass and resets the arena), ordering relies on the launcher's
    // range-dependency scan, i.e. on GGML_GAUDI_BATCH_WAR being ON (the
    // default) for the shared activation scratch slots, and the graph is
    // exempt from the decode op-count cut so the merged MoE pass stays whole
    // (the chunk cap and the other soft caps still apply). The host waits for
    // nothing on this route.
    const bool merge = backend_knobs::instance().moe_slot_merge();
    if (merge) {
        l.exempt_graph_from_op_cut();
    }
    if (!merge && l.flush_pass() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot: pass flush before failed\n");
        return -1;
    }
    {
        const uint64_t need = (uint64_t) l.batch_arena_op_bytes(fp8::kClaimParts) * (dyn ? 3u : 2u);
        if (need != 0 && (merge ? l.ensure_batch_arena_lazy(need) : l.ensure_batch_arena(need)) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id slot: arena reservation failed (need %llu B)\n",
                           (unsigned long long) need);
            return -1;
        }
    }

    // -- amax (dynamic only; the hoisted path's launch at b_rows == 1) --------
    if (dyn) {
        gaudi_launch_desc d = {};
        d.kernel_name       = per_col ? "ggml_fp8_amax_cols_f32" : "ggml_fp8_amax_f32";
        d.index_space[0]    = per_col ? fp8::kAmaxPartials * b_rows_u : fp8::kAmaxPartials;
        d.index_space[1]    = 1u;
        d.n_inputs          = 1;
        d.n_outputs         = 1;
        d.parts_hint        = fp8::kClaimParts;
        d.n_tok             = per_col ? b_rows_u : 1u;
        d.items_are_streams = true;
        d.tensors[0]        = per_col ? fp8_tensor_view(b_va, k_u, b_rows_u, 4)
                                      : fp8_tensor_view(b_va, k_u * b_rows_u, 0, 4);
        d.tensors[1]        = per_col ? fp8_tensor_view(p_va, fp8::kAmaxPartials, b_rows_u, 4)
                                      : fp8_tensor_view(p_va, fp8::kAmaxPartials, 0, 4);
        if (l.launch(d) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id slot: amax launch failed\n");
            return -1;
        }
    }
    // -- quant ----------------------------------------------------------------
    {
        gaudi_launch_desc d = {};
        d.index_space[0]    = ((k_u + 255u) / 256u) * b_rows_u;
        d.index_space[1]    = 1u;
        d.parts_hint        = fp8::kClaimParts;
        d.n_tok             = b_rows_u;
        d.items_are_streams = true;
        if (dyn) {
            d.kernel_name = per_col ? "ggml_fp8_quant_dyn_cols_f32" : "ggml_fp8_quant_dyn_f32";
            d.n_inputs    = 2;
            d.n_outputs   = 2;
            d.tensors[0]  = fp8_tensor_view(b_va, k_u, b_rows_u, 4);
            d.tensors[1]  = per_col ? fp8_tensor_view(p_va, fp8::kAmaxPartials, b_rows_u, 4)
                                    : fp8_tensor_view(p_va, fp8::kAmaxPartials, 0, 4);
            d.tensors[2]  = fp8_tensor_view(a_va, k_u, b_rows_u, 1);
            d.tensors[3]  = fp8_tensor_view(xs_va, per_col ? b_rows_u : 1u, 0, 4);
        } else {
            // scalar input scale: the shipped static quantizer handles both
            // projections (one scale for every column, x {K, b_rows})
            d.kernel_name = "ggml_fp8_quant_f32";
            d.n_inputs    = 2;
            d.n_outputs   = 1;
            d.tensors[0]  = fp8_tensor_view(b_va, k_u, b_rows_u, 4);
            d.tensors[1]  = fp8_tensor_view(sb_va, 1u, 0, 4);
            d.tensors[2]  = fp8_tensor_view(a_va, k_u, b_rows_u, 1);
        }
        if (l.launch(d) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id slot: activation quant launch failed\n");
            return -1;
        }
    }
    // -- fused device-routed MoE GEMV -----------------------------------------
    {
        gaudi_launch_desc d = {};
        // h1456: wide work-item body (4 rows/item, 2 K chunks in flight) when
        // opted in and the shape has >= 4 chunks per row (K >= 1024) and
        // N >= 4. Default off: base launch unchanged.
        const bool wide_ok = backend_knobs::instance().moe_slot_wide() && k_u >= 1024u && n_u >= 4u;
        if (wide_ok) {
            d.kernel_name    = "ggml_moe_f8_slot_gemv_kc_wide";
            d.index_space[0] = n_used_u * ((n_u + 3u) / 4u);
        } else {
            d.kernel_name       = "ggml_moe_f8_slot_gemv_kc";
            d.index_space[0]    = n_used_u * n_u;
        }
        d.index_space[1]    = 1u;
        d.parts_hint        = 24u;
        d.n_tok             = 1u;
        d.items_are_streams = true;
        d.n_inputs          = 6;
        d.n_outputs         = 1;
        // x_q {K, b_rows} fp8
        d.tensors[0] = fp8_tensor_view(a_va, k_u, b_rows_u, 1);
        // w_q {K, N, n_as} fp8 at the MME expert plane address, strides
        // {1, K, N*K}: [n_as][N][K], K contiguous per row, expert e at dim2
        // coordinate e (no TPC plane)
        d.tensors[1]            = fp8_tensor_view(pv.plane_va, k_u, n_u, 1);
        d.tensors[1].dims[2]    = n_as_u;
        d.tensors[1].strides[0] = 1u;
        d.tensors[1].strides[1] = k_u;
        d.tensors[1].strides[2] = n_u * k_u;
        // w_scale: {N, n_as} per-channel-expert / {1, n_as} per-expert /
        // {1, 1} shared scalar, with the scale table's own element strides
        if (d_sa.form == moe::scale_form::per_channel_expert) {
            d.tensors[2]            = fp8_tensor_view(sa_va, n_u, n_as_u, 4);
            d.tensors[2].strides[0] = (uint32_t) (d_sa.nb0 / sizeof(float));
            d.tensors[2].strides[1] = (uint32_t) (d_sa.nb1 / sizeof(float));
        } else if (d_sa.form == moe::scale_form::per_expert) {
            d.tensors[2]            = fp8_tensor_view(sa_va, 1u, n_as_u, 4);
            d.tensors[2].strides[0] = 1u;
            d.tensors[2].strides[1] = (uint32_t) (d_sa.nb0 / sizeof(float));
        } else {
            d.tensors[2] = fp8_tensor_view(sa_va, 1u, 1u, 4);
        }
        // row_mult {N, n_as} f32 (dense: dim1 stride N)
        d.tensors[3] = fp8_tensor_view(pv.row_mult_va, n_u, n_as_u, 4);
        // x_scale {b_rows} (per-column dynamic) / {1} (shared dynamic or a
        // scalar static input scale, which the kernel reads at index 0)
        d.tensors[4] = fp8_tensor_view(dyn ? xs_va : sb_va, (dyn && per_col) ? b_rows_u : 1u, 0, 4);
        // ids {n_used} i32 at its tensor address, dim0 stride nb0/4 elements
        d.tensors[5]            = fp8_tensor_view(ids_va, n_used_u, 0, 4);
        d.tensors[5].strides[0] = (uint32_t) (ids->nb[0] / sizeof(int32_t));
        // dst {N, n_used} f32: slot s is column s (element offset s*N)
        d.tensors[6] = fp8_tensor_view(dst_va, n_u, n_used_u, 4);
        if (l.launch(d) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id slot: fused GEMV launch failed\n");
            return -1;
        }
    }
    if (!merge && l.flush_pass() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot: pass flush after failed\n");
        return -1;
    }
    moe_tm.moe_passes += (size_t) (l.pass_count() - moe_pass0);
    if (ok.claim_trace()) {
        GGML_LOG_INFO("ggml-gaudi: moe-id slot: MUL_MAT_ID %s engaged (F8, N=%u K=%u n_as=%u, n_used %u, "
                      "b_rows %u, %s scale, fused TPC slot GEMV, ids on device)\n",
                      dst->name[0] != '\0' ? dst->name : "(unnamed)", n_u, k_u, n_as_u, n_used_u, b_rows_u,
                      dyn ? (per_col ? "per-column dynamic" : "dynamic") : "scalar static");
    }
    return 1;
}

// ---------------------------------------------------------------------------
// h1458: the Q4_0 / Q8_0 device-routed MoE slot path beside route C.
// Predicate: moe_slot_quant_node (gaudi-moe-slot-gate.h, shared with the pass
// fold; Q4_0 under GGML_GAUDI_MOE_SLOT_QUANT, Q8_0 under
// GGML_GAUDI_MOE_SLOT_QUANT_Q8; both default ON, exactly "0" off). Two
// launches per node, no host ids read, no
// host grouping, no control h2d, no scatter and no skipped-slot host zeroing:
//   1. ggml_quantize_q8_1 over b's columns (one launch: x_q {K,b_rows},
//      x_d {K/32,b_rows}); self-contained, no amax launch.
//   2. ggml_moe_q4_0_slot_gemv_kc (Q4_0) / ggml_moe_q8_0_slot_gemv_kc (Q8_0)
//      over n_used * (N/256) items, reading the tensor-level {plane, n_as}
//      arena and the ids at their tensor address, writing dst[row, slot]
//      directly.
// The pair joins the surrounding pass (GGML_GAUDI_MOE_SLOT_MERGE, default ON)
// and takes activation scratch from two alternating tag pairs so gate and up do
// not WAR-serialize in one pass.
//
// Returns 1 handled, 0 not engaged (keep the shipped route), -1 engaged and
// failed. `dst` must pass moe_slot_quant_shape_ok; when the weight is in a
// device buffer and the arena is not built yet (a decode-only first pass, or
// test-backend-ops), the dispatch attempts the on-demand arena fill and falls
// back to the host-grouped route on any refusal or fill failure.
// ---------------------------------------------------------------------------
static int moe_slot_quant_dispatch(ggml::gaudi::launcher & l, ggml::gaudi::gaudi_dispatch_state & state,
                                   ggml_tensor * dst) {
    using namespace ggml::gaudi;
    const ops_knobs & ok = ops_knobs::instance();
    if (dst == nullptr) {
        return 0;
    }
    if (!l.real_device()) {
        return 0;
    }
    if (!ok.mul_mat_id()) {
        return 0;
    }
    if (!moe_slot_quant_shape_ok(dst)) {
        return 0;
    }
    const int fd = l.device_fd();
    if (fd < 0) {
        return -1;
    }
    const ggml_tensor * as              = dst->src[0];
    const bool          is_q8           = as->type == GGML_TYPE_Q8_0;
    const bool          device_resident = as->data != nullptr && as->buffer != nullptr &&
                                          !ggml_backend_buffer_is_host(as->buffer);
    if (!moe_slot_quant_dispatch_ready(dst, l.real_device(), device_resident, [&]() {
            return state.arena != nullptr && gaudi_moe_slot_quant_arena_ensure(*state.arena, fd, as);
        })) {
        return 0;  // fallback to the shipped host-grouped route
    }
    if (!moe_slot_quant_node(dst)) {
        return 0;  // fallback: the on-demand fill did not produce a usable arena
    }
    const ggml_tensor * b   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const int64_t       K      = as->ne[0];
    const int64_t       N      = as->ne[1];
    const int64_t       n_as   = as->ne[2];
    const int64_t       b_rows = b->ne[1];
    const int64_t       n_used = ids->ne[0];
    moe_slot_quant_arena_spec spec;
    if (!moe_slot_quant_arena_spec_of(as->type, static_cast<uint32_t>(K), static_cast<uint32_t>(N),
                                      static_cast<uint32_t>(n_as), &spec)) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: shape refused by arena spec\n");
        return 0;  // fallback to the shipped host-grouped route
    }
    const gaudi_tensor_extra * ex = static_cast<const gaudi_tensor_extra *>(as->extra);
    if (ex == nullptr || !ex->moe_slot_arena.has || ex->moe_slot_arena.entry.src !=
                                                         static_cast<uint64_t>(reinterpret_cast<uintptr_t>(as->data)) ||
        ex->moe_slot_arena.entry.allocs.size() < 2 || ex->moe_slot_arena.entry.allocs[0].va == 0 ||
        ex->moe_slot_arena.entry.allocs[1].va == 0 || ex->moe_slot_arena.type != as->type ||
        ex->moe_slot_arena.k != spec.k || ex->moe_slot_arena.n != spec.n ||
        ex->moe_slot_arena.n_as != spec.n_as) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: plane arena unavailable\n");
        return 0;  // fallback to the shipped host-grouped route
    }
    const uint64_t wq_va  = ex->moe_slot_arena.entry.allocs[0].va;
    const uint64_t wd_va  = ex->moe_slot_arena.entry.allocs[1].va;
    const uint64_t b_va   = gaudi_tensor_addr(b, fd);
    const uint64_t dst_va = gaudi_tensor_addr(dst, fd);
    // ids stay on the device: a CPU router's host tensor is mapped in place
    // by P1a (the F8 route-C precedent), a device tensor is its own VA.
    const uint64_t ids_va = gaudi_tensor_addr(ids, fd);
    if (b_va == 0 || dst_va == 0 || ids_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: an operand has no device address\n");
        return -1;
    }
    const uint32_t k_u      = static_cast<uint32_t>(K);
    const uint32_t n_u      = static_cast<uint32_t>(N);
    const uint32_t n_as_u   = static_cast<uint32_t>(n_as);
    const uint32_t nb_u     = spec.nb;
    const uint32_t b_rows_u = static_cast<uint32_t>(b_rows);
    const uint32_t n_used_u = static_cast<uint32_t>(n_used);

    // two alternating activation scratch slots (per-graph node order)
    const uint32_t side   = state.moe_slot_quant_in_graph % kMoeSlotQuantScratchSlots;
    state.moe_slot_quant_in_graph++;
    const uint32_t xq_tag = kMoeSlotQuantScratchSlotBase + side * 2u;
    const uint32_t xd_tag = xq_tag + 1u;
    const size_t   xq_bytes = static_cast<size_t>(k_u) * static_cast<size_t>(b_rows_u);
    const size_t   xd_bytes = static_cast<size_t>(nb_u) * static_cast<size_t>(b_rows_u) * sizeof(float);
    const uint64_t xq_va    = l.scratch_slot(xq_tag, xq_bytes);
    const uint64_t xd_va    = l.scratch_slot(xd_tag, xd_bytes);
    if (xq_va == 0 || xd_va == 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: activation scratch unavailable (%zu + %zu B)\n", xq_bytes,
                       xd_bytes);
        return -1;
    }

    timing &       moe_tm    = timing::get();
    const uint64_t moe_pass0 = l.pass_count();
    moe_tm.moe_ops++;
    scoped_timing moe_op_meas(moe_tm.moe_op);

    const bool merge = backend_knobs::instance().moe_slot_merge();
    if (merge) {
        l.exempt_graph_from_op_cut();
    }
    if (!merge && l.flush_pass() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: pass flush before failed\n");
        return -1;
    }
    {
        const uint64_t need = static_cast<uint64_t>(l.batch_arena_op_bytes(fp8::kClaimParts)) * 2u;
        if (need != 0 && (merge ? l.ensure_batch_arena_lazy(need) : l.ensure_batch_arena(need)) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: arena reservation failed (need %llu B)\n",
                           (unsigned long long) need);
            return -1;
        }
    }

    // -- quantize: b {K, b_rows} f32 -> x_q {K, b_rows} i8 + x_d {nb, b_rows} f32
    {
        gaudi_launch_desc q = {};
        q.kernel_name       = "ggml_quantize_q8_1";
        q.index_space[0]    = (nb_u + 7u) / 8u;  // K35: 8 blocks per work group
        q.index_space[1]    = b_rows_u;
        q.n_tok             = b_rows_u;
        q.parts_hint        = fp8::kClaimParts;
        q.items_are_streams = true;
        q.tensors[0]        = fp8_tensor_view(b_va, k_u, b_rows_u, 4);
        q.tensors[1]        = fp8_tensor_view(xq_va, k_u, b_rows_u, 1);
        q.tensors[2]        = fp8_tensor_view(xd_va, nb_u, b_rows_u, 4);
        q.n_inputs          = 1;
        q.n_outputs         = 2;
        ggml::gaudi::timing::get().quant_launches++;
        if (l.launch(q) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: activation quant launch failed\n");
            return -1;
        }
    }
    // -- fused device-routed Q4_0 / Q8_0 slot GEMV
    {
        gaudi_launch_desc d = {};
        d.kernel_name       = is_q8 ? "ggml_moe_q8_0_slot_gemv_kc" : "ggml_moe_q4_0_slot_gemv_kc";
        d.index_space[0]    = n_used_u * (spec.n_pad / 256u);
        d.index_space[1]    = 1u;
        d.parts_hint        = 24u;
        d.n_tok             = 1u;
        d.items_are_streams = true;
        d.n_inputs          = 5;
        d.n_outputs         = 1;
        d.tensors[0]        = fp8_tensor_view(xq_va, k_u, b_rows_u, 1);  // x_q {K, b_rows} i8
        d.tensors[1]        = fp8_tensor_view(xd_va, nb_u, b_rows_u, 4); // x_d {K/32, b_rows} f32
        d.tensors[2]        = moe_slot_quant_wq_view(wq_va, spec);       // {wq_plane, n_as}
        d.tensors[3]        = moe_slot_quant_wd_view(wd_va, spec);       // {wd_plane, n_as} fp16
        // ids {n_used} i32 at its tensor address, dim0 stride nb0/4 elements
        d.tensors[4]            = fp8_tensor_view(ids_va, n_used_u, 0, 4);
        d.tensors[4].strides[0] = static_cast<uint32_t>(ids->nb[0] / sizeof(int32_t));
        // dst {N, n_used} f32: slot s is column s (element offset s*N)
        d.tensors[5] = fp8_tensor_view(dst_va, n_u, n_used_u, 4);
        if (l.launch(d) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: slot GEMV launch failed\n");
            return -1;
        }
    }
    if (!merge && l.flush_pass() != 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id slot-quant: pass flush after failed\n");
        return -1;
    }
    moe_tm.moe_passes += static_cast<size_t>(l.pass_count() - moe_pass0);
    if (ok.claim_trace()) {
        GGML_LOG_INFO("ggml-gaudi: moe-id slot-quant: MUL_MAT_ID %s engaged (%s, N=%u K=%u n_as=%u, n_used %u, "
                      "b_rows %u, %u experts, arena 0x%llx/0x%llx, ids on device, 2 launches)\n",
                      dst->name[0] != '\0' ? dst->name : "(unnamed)", ggml_type_name(as->type), n_u, k_u,
                      n_as_u, n_used_u, b_rows_u, spec.n_as, (unsigned long long) wq_va,
                      (unsigned long long) wd_va);
    }
    return 1;
}

static bool gaudi_compute_mul_mat_id(ggml::gaudi::launcher &             l,
                                     ggml_tensor *                       dst,
                                     ggml::gaudi::gaudi_dispatch_state & state) {
    using namespace ggml::gaudi;
    const ops_knobs & ok    = ops_knobs::instance();
    const bool        trace = ok.claim_trace();
    if (!ok.mul_mat_id()) {
        return false;
    }
    const int fd = l.device_fd();
    if (fd < 0) {
        return false;
    }
    const ggml_tensor * as  = dst->src[0];
    const ggml_tensor * b   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (as == nullptr || b == nullptr || ids == nullptr) {
        return false;
    }
    const int64_t K      = as->ne[0];
    const int64_t N      = as->ne[1];
    const int64_t n_as   = as->ne[2];
    const int64_t b_rows = b->ne[1];
    const int64_t n_tok  = b->ne[2];
    const int64_t n_used = ids->ne[0];
    if (K <= 0 || N <= 0 || n_as <= 0 || b_rows <= 0 || n_tok <= 0 || n_used <= 0 || n_tok > 0x7FFFFFFF ||
        n_used > 0x7FFFFFFF) {
        return false;
    }
    const bool is_f8    = as->type == GGML_TYPE_F8_E4M3;
    const bool is_quant = moe::quant_weight_type(as->type);
    if (!(is_f8 || is_quant || as->type == GGML_TYPE_F32 || as->type == GGML_TYPE_F16 ||
          as->type == GGML_TYPE_BF16)) {
        return false;
    }
    if (is_quant) {
        // h1408: quantized 3-D expert weights ride the dense quantized routes
        // through a per-expert host repack (gaudi_moe_expert_repack), which
        // reads the device weight bytes: the weight must be device-resident
        // and its rows/slices dense with the expert stride as->nb[2].
        if (as->data == nullptr || as->buffer == nullptr || ggml_backend_buffer_is_host(as->buffer) ||
            !moe::quant_weight_k_ok(as->type, K) || as->nb[0] != ggml_type_size(as->type) ||
            as->nb[1] != ggml_row_size(as->type, K) ||
            as->nb[2] < static_cast<size_t>(N) * static_cast<size_t>(as->nb[1])) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: quantized weight %s refused (type %s, K %lld, device %d)\n",
                           as->name, ggml_type_name(as->type), (long long) K,
                           (int) (as->buffer != nullptr && !ggml_backend_buffer_is_host(as->buffer)));
            return false;
        }
    }
    if (as->ne[3] != 1 || b->ne[3] != 1 || b->ne[0] != K || ids->ne[1] != n_tok || ids->ne[2] != 1 ||
        ids->ne[3] != 1) {
        return false;
    }
    if (dst->ne[0] != N || dst->ne[1] != n_used || dst->ne[2] != n_tok || dst->ne[3] != 1) {
        return false;
    }
    if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || ids->type != GGML_TYPE_I32 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }

    // h1450 route C: the static-slot device-routed TPC path. The predicate is
    // shared with the pass-cache fold (gaudi-moe-slot-gate.h); on a match the
    // ids are never read on the host and the fused kernel writes dst directly.
    {
        const int slot_rc = moe_slot_tpc_dispatch(l, dst);
        if (slot_rc < 0) {
            return false;
        }
        if (slot_rc > 0) {
            return true;
        }
    }
    // h1458: the Q4_0 / Q8_0 device-routed slot path, beside route C.
    {
        const int qslot_rc = moe_slot_quant_dispatch(l, state, dst);
        if (qslot_rc < 0) {
            return false;
        }
        if (qslot_rc > 0) {
            return true;
        }
    }

    // h1410: per-op host-path breakdown counters (always counted, timed under
    // GGML_GAUDI_LAUNCH_TIMING).
    timing &       moe_tm    = timing::get();
    const uint64_t moe_pass0 = l.pass_count();
    moe_tm.moe_ops++;
    scoped_timing moe_op_meas(moe_tm.moe_op);

    // -- entry synchronize: nothing in flight before the host ids read --------
    {
        scoped_timing meas(timing::get().moe_ids_sync);
        if (l.synchronize() != 0) {
            return false;
        }
    }

    // -- ids to host and the per-expert buckets ------------------------------
    moe::group           grp;
    std::vector<uint8_t> ids_raw;
    {
        scoped_timing meas(timing::get().moe_ids_read);
        const bool    ids_host = ids->buffer != nullptr && ggml_backend_buffer_is_host(ids->buffer);
        const size_t  span     = static_cast<size_t>(n_tok - 1) * ids->nb[1] +
                             static_cast<size_t>(n_used - 1) * ids->nb[0] + sizeof(int32_t);
        const void * src = nullptr;
        if (ids_host) {
            src = ids->data;
        } else {
            try {
                ids_raw.resize(span);
            } catch (const std::exception &) {
                return false;
            }
            if (!moe_read_bytes(l, fd, false, nullptr, reinterpret_cast<uint64_t>(ids->data), ids_raw.data(), span)) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: ids read-back failed (%zu B)\n", span);
                return false;
            }
            src = ids_raw.data();
        }
        const moe::group_status gs =
            moe::group_rows(src, n_used, n_tok, ids->nb[0], ids->nb[1], b_rows, n_as, &grp);
        if (gs != moe::group_status::ok) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: ids grouping failed (status %d, n_used %lld n_tok %lld b_rows %lld "
                           "n_as %lld)\n", (int) gs, (long long) n_used, (long long) n_tok, (long long) b_rows,
                           (long long) n_as);
            return false;
        }
    }

    // -- F8 weight: plane (+ lazy build for an m_v view) and scale forms ------
    fp8::plane_view     pv;
    const ggml_tensor * sa = ggml_get_src_scale(dst, 0);
    const ggml_tensor * sb = ggml_get_src_scale(dst, 1);
    moe::scale_desc     d_sa{};
    moe::scale_desc     d_sb{};
    uint64_t            sa_va = 0;
    uint64_t            sb_va = 0;
    if (!is_f8) {
        if (sa != nullptr || sb != nullptr) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: scale-carrying non-F8 weights are not dispatched\n");
            return false;
        }
    } else {
        if (!ok.fp8() || !l.real_device()) {
            return false;
        }
        if (as->buffer == nullptr || ggml_backend_buffer_is_host(as->buffer) || as->data == nullptr) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: F8 weight is not device-resident\n");
            return false;
        }
        const char * why = moe::scale_as_desc(sa, /*required=*/true, N, n_as, &d_sa);
        if (why != nullptr) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: weight scale refused (%s)\n", why);
            return false;
        }
        why = moe::scale_b_desc(sb, n_as, &d_sb);
        if (why != nullptr) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: input scale refused (%s)\n", why);
            return false;
        }
        sa_va = gaudi_tensor_addr(sa, fd);
        sb_va = sb != nullptr ? gaudi_tensor_addr(sb, fd) : 0;
        if (sa_va == 0 || (sb != nullptr && sb_va == 0)) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: scale operand has no device address\n");
            return false;
        }
        bool have_plane = fp8_plane_cached(as, &pv) && pv.n == (uint32_t) N && pv.k == (uint32_t) K &&
                          pv.n_as == (uint32_t) n_as;
        if (!have_plane) {
            // m_v view (or an eager build that never ran): build the op
            // geometry's plane from the device bytes the op will read.
            if (!fp8::moe_weight_geometry_ok(as)) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: F8 weight geometry refused\n");
                return false;
            }
            const size_t       eb   = static_cast<size_t>(N) * static_cast<size_t>(K);
            const size_t       span = static_cast<size_t>(n_as - 1) * as->nb[2] + eb;
            std::vector<uint8_t> wbytes;
            try {
                wbytes.resize(span);
            } catch (const std::exception &) {
                return false;
            }
            if (!moe_read_bytes(l, fd, false, nullptr, reinterpret_cast<uint64_t>(as->data), wbytes.data(), span)) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: F8 weight read-back failed (%zu B)\n", span);
                return false;
            }
            if (fp8_plane_materialise_experts(*state.arena, fd, as, (uint32_t) N, (uint32_t) K, (uint32_t) n_as,
                                              as->nb[2], wbytes.data(), wbytes.size(),
                                              backend_knobs::instance().fp8_tpc_plane()) == 0) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: F8 plane build failed\n");
                return false;
            }
            pv = fp8::plane_view{};
            have_plane = fp8_plane_cached(as, &pv) && pv.n == (uint32_t) N && pv.k == (uint32_t) K &&
                         pv.n_as == (uint32_t) n_as;
            if (!have_plane) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: F8 plane missing after build\n");
                return false;
            }
        }
    }

    // -- chunk planning + scratch carve --------------------------------------
    const bool sa_stage = is_f8 && d_sa.form == moe::scale_form::per_channel_expert && d_sa.nb0 != sizeof(float);
    const bool as_mme_weight_ok =
        as->buffer != nullptr && !ggml_backend_buffer_is_host(as->buffer) && as->data != nullptr;
    const mme_dt_t mme_dt = ok.mme_dt();
    std::vector<moe_chunk> chunks;
    try {
        for (int64_t e = 0; e < n_as; ++e) {
            const auto & bucket = grp.by_expert[static_cast<size_t>(e)];
            if (bucket.empty()) {
                continue;
            }
            std::vector<uint32_t> sizes;
            bool bf16_mme_ok = false;
            if (as->type == GGML_TYPE_F32) {
                sizes.push_back(static_cast<uint32_t>(bucket.size()));
            } else if (as->type == GGML_TYPE_F8_E4M3) {
                sizes = moe::plan_chunks_f8(static_cast<uint32_t>(bucket.size()), (uint32_t) N, (uint32_t) K);
            } else if (is_quant) {
                // h1408: the dense quantized route takes every column of the
                // bucket in one launch (the token tiles / split-K handle any
                // n_tok), so one chunk per active expert; a chunk's c is the
                // expert's token count. Cap the columns per launch: the TPC
                // grid's token axis is 16-bit, so n_tok == 65536 wrapped to 0
                // (the battery's Q8_0 n_mats=16 n_used=16 n=65536 case showed
                // an unwritten output); larger buckets are split into chunks
                // of kMoeMaxChunkColumns, each a normal gather/route/scatter.
                constexpr uint32_t kMoeMaxChunkColumns = 8192u;
                uint32_t           rem                 = static_cast<uint32_t>(bucket.size());
                while (rem > 0) {
                    const uint32_t c = rem > kMoeMaxChunkColumns ? kMoeMaxChunkColumns : rem;
                    sizes.push_back(c);
                    rem -= c;
                }
            } else {
                const ggml_type wt = as->type;
                const bool      bf16_seam = mme_seam_is_bf16(mme_dt, wt);
                const bool      dt_ok = mme_dt == mme_dt_t::auto_ ||
                                        (wt == GGML_TYPE_BF16 ? mme_dt == mme_dt_t::bf16 : mme_dt == mme_dt_t::fp16);
                const bool mme_ok = l.real_device() && ok.mme_mul_mat() && as_mme_weight_ok && dt_ok &&
                                    ((wt == GGML_TYPE_BF16) == bf16_seam);
                if (wt == GGML_TYPE_BF16) {
                    // h1407: BF16 chunks ride the bf16/bf16 -> bf16 MME arm
                    // (full bf16 C range; the shipped fp16-C seam overflows on
                    // wide-range weights/activations). Single columns with a
                    // small weight keep the TPC wide-act route below.
                    bf16_mme_ok = mme_ok;
                    sizes = moe::plan_chunks(static_cast<uint32_t>(bucket.size()), [&](uint32_t c) {
                        return bf16_mme_ok &&
                               mme::fits_one_activation({ c, (uint32_t) N, (uint32_t) K },
                                                        mme::desc_dtype::bf16_c_bf16, /*w_transposed=*/true) &&
                               mme::mme_weight_worth_it((uint32_t) N, (uint32_t) K, c);
                    });
                } else {
                    sizes = moe::plan_chunks(static_cast<uint32_t>(bucket.size()), [&](uint32_t c) {
                        return mme_ok &&
                               mme::fits_one_activation({ c, (uint32_t) N, (uint32_t) K }, mme::desc_dtype::fp16,
                                                        /*w_transposed=*/true) &&
                               mme::mme_weight_worth_it((uint32_t) N, (uint32_t) K, c);
                    });
                }
            }
            uint32_t at = 0;
            for (uint32_t c : sizes) {
                moe_chunk ch;
                ch.expert   = static_cast<uint32_t>(e);
                ch.start    = at;
                ch.c        = c;
                ch.stage_ws = sa_stage;
                if (as->type == GGML_TYPE_BF16) {
                    ch.bf16_mme = bf16_mme_ok &&
                                  mme::fits_one_activation({ c, (uint32_t) N, (uint32_t) K },
                                                           mme::desc_dtype::bf16_c_bf16, /*w_transposed=*/true) &&
                                  mme::mme_weight_worth_it((uint32_t) N, (uint32_t) K, c);
                }
                chunks.push_back(std::move(ch));
                at += c;
            }
        }
    } catch (const std::exception &) {
        return false;
    }

    moe_tm.moe_chunks += chunks.size();
    const uint32_t kMoeGroupMax = 12u;  // mirrors hlthunk_launcher::kMoeBatchMaxRecords
    // h1417 (FP8 #1): hoist gather + amax + quant once per batched F8 MoE op
    // at n_tok == 1 && b_rows == 1. Guards beyond the shape: the input scale
    // is absent (dynamic amax/240) or scalar (a per-expert scale_b would
    // quantise the same x differently per expert); no TPC GEMV plane (MME
    // path only); every chunk is one column (a bucket with duplicate expert
    // ids would need a multi-column shared plane); and the chunks fit ONE
    // grouped pass (2..kMoeGroupMax records), because the shared cast runs in
    // record 0's slice and a mid-op pass boundary restarts record numbering.
    // Every other shape keeps the shipped per-record path byte for byte.
    bool hoist_want = ok.fp8_moe_hoist() && is_f8 && n_tok == 1 && b_rows == 1 &&
                      (sb == nullptr || d_sb.form == moe::scale_form::scalar) && pv.tpc_plane_va == 0 &&
                      chunks.size() > 1 && chunks.size() <= kMoeGroupMax;
    for (const moe_chunk & ch : chunks) {
        if (ch.c != 1) {
            hoist_want = false;
        }
    }
    // h1410: all host-written control arrays (per-chunk gather/scatter indices,
    // staged per-channel scales, bf16 ones) live in one contiguous control
    // block at the head of the op's scratch, so the whole op is ONE h2d copy
    // instead of two per chunk (a h2d copy costs ~11.5 us fixed). The
    // device-written x/y planes follow.
    size_t ctrl = 0;
    for (moe_chunk & ch : chunks) {
        ch.idxg_off = ctrl;
        ctrl        = moe_align4k(ctrl + static_cast<size_t>(ch.c) * sizeof(int32_t));
        ch.idxs_off = ctrl;
        ctrl        = moe_align4k(ctrl + static_cast<size_t>(ch.c) * sizeof(int64_t));
        if (ch.stage_ws) {
            ch.ws_off = ctrl;
            ctrl      = moe_align4k(ctrl + static_cast<size_t>(N) * sizeof(float));
        }
    }
    size_t hoist_idxg_off = 0;
    if (hoist_want) {
        // One zero gather index: at n_tok == 1 && b_rows == 1 every bucket row
        // gathers b column 0 anyway (gather_column == 0), so the shared gather
        // reads the single activation row once.
        hoist_idxg_off = ctrl;
        ctrl           = moe_align4k(ctrl + sizeof(int32_t));
    }
    size_t ones_off  = 0;
    bool   need_ones = false;
    for (const moe_chunk & ch : chunks) {
        if (ch.bf16_mme) {
            need_ones = true;
        }
    }
    if (need_ones) {
        ones_off = ctrl;
        ctrl     = moe_align4k(ctrl + static_cast<size_t>(N) * sizeof(float));
    }
    const size_t control_bytes = ctrl;
    size_t       total         = ctrl;
    for (moe_chunk & ch : chunks) {
        ch.x_off = total;
        total    = moe_align4k(total + static_cast<size_t>(K) * ch.c * sizeof(float));
        ch.y_off = total;
        total    = moe_align4k(total + static_cast<size_t>(N) * ch.c * sizeof(float));
    }
    // h1417: the hoisted op's ONE shared activation regions live in the same
    // op scratch block, 4 KiB aligned: gathered f32 x {K}, fp8_143 A {K}, and
    // (dynamic amax only) the 64 amax partials + the shared x_scale. They are
    // launcher-owned scratch (cached by tag + total bytes for the launcher
    // lifetime); the op's exit synchronize retires every reader before the
    // next op reuses the slot.
    size_t hoist_x_off  = 0;
    size_t hoist_a_off  = 0;
    size_t hoist_p_off  = 0;
    size_t hoist_xs_off = 0;
    if (hoist_want) {
        hoist_x_off  = total;
        total        = moe_align4k(total + static_cast<size_t>(K) * sizeof(float));
        hoist_a_off  = total;
        total        = moe_align4k(total + static_cast<size_t>(K));
        if (sb == nullptr) {
            hoist_p_off  = total;
            total        = moe_align4k(total + static_cast<size_t>(fp8::kAmaxPartials) * sizeof(float));
            hoist_xs_off = total;
            total        = moe_align4k(total + 256u);
        }
    }
    uint64_t scratch_base = 0;
    if (total != 0) {
        scratch_base = l.scratch_slot(kMoeScratchTag, total);
        if (scratch_base == 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: scratch unavailable (%zu B)\n", total);
            return false;
        }
    }
    const uint64_t hoist_x_va  = hoist_want ? scratch_base + hoist_x_off : 0;
    const uint64_t hoist_a_va  = hoist_want ? scratch_base + hoist_a_off : 0;
    const uint64_t hoist_p_va  = (hoist_want && sb == nullptr) ? scratch_base + hoist_p_off : 0;
    const uint64_t hoist_xs_va = (hoist_want && sb == nullptr) ? scratch_base + hoist_xs_off : 0;

    // -- host staging (ids indices, non-contiguous scales) + ONE upload -------
    {
    scoped_timing moe_upload_meas(moe_tm.moe_upload);
    std::vector<int32_t> idx_g;
    std::vector<int64_t> idx_s;
    std::vector<float>   ws_stage;
    std::vector<uint8_t> ctrl_host;
    try {
        idx_g.resize(static_cast<size_t>(n_used) * static_cast<size_t>(n_tok));
        idx_s.resize(static_cast<size_t>(n_used) * static_cast<size_t>(n_tok));
        if (sa_stage) {
            ws_stage.resize(static_cast<size_t>(N));
        }
        ctrl_host.assign(control_bytes, 0);
    } catch (const std::exception &) {
        return false;
    }
    if (hoist_want) {
        const int32_t zero = 0;
        std::memcpy(ctrl_host.data() + hoist_idxg_off, &zero, sizeof(zero));
    }
    for (const moe_chunk & ch : chunks) {
        const auto & bucket = grp.by_expert[ch.expert];
        for (uint32_t i = 0; i < ch.c; ++i) {
            const moe::row_ref & r = bucket[ch.start + i];
            idx_g[i] = static_cast<int32_t>(moe::gather_column(r, b_rows));
            idx_s[i] = static_cast<int64_t>(moe::scatter_row(r, n_used));
        }
        std::memcpy(ctrl_host.data() + ch.idxg_off, idx_g.data(), static_cast<size_t>(ch.c) * sizeof(int32_t));
        std::memcpy(ctrl_host.data() + ch.idxs_off, idx_s.data(), static_cast<size_t>(ch.c) * sizeof(int64_t));
        if (ch.stage_ws) {
            // [N, n_as] scale with a non-unit dim0 stride (scale_view): read
            // this expert's N floats through their byte stride.
            const bool           sa_host = sa->buffer != nullptr && ggml_backend_buffer_is_host(sa->buffer);
            const char *         base    = static_cast<const char *>(sa->data) + ch.expert * d_sa.nb1;
            const size_t         span    = static_cast<size_t>(N - 1) * d_sa.nb0 + sizeof(float);
            std::vector<uint8_t> raw;
            raw.resize(span);
            if (!moe_read_bytes(l, fd, sa_host, base, reinterpret_cast<uint64_t>(base), raw.data(), span)) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: scale read-back failed (expert %u)\n", ch.expert);
                return false;
            }
            for (int64_t n = 0; n < N; ++n) {
                std::memcpy(ctrl_host.data() + ch.ws_off + static_cast<size_t>(n) * sizeof(float),
                            raw.data() + static_cast<size_t>(n) * d_sa.nb0, sizeof(float));
            }
        }
    }
    if (need_ones) {
        for (int64_t n = 0; n < N; ++n) {
            const float one = 1.0f;
            std::memcpy(ctrl_host.data() + ones_off + static_cast<size_t>(n) * sizeof(float), &one, sizeof(float));
        }
    }
    if (control_bytes != 0 &&
        !gaudi_session_copy_h2d(fd, scratch_base, ctrl_host.data(), control_bytes)) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id: control upload failed (%zu B)\n", control_bytes);
        return false;
    }

    }

    // -- launches: gather -> per-expert dense route -> scatter ----------------
    const uint64_t b_va   = gaudi_tensor_addr(b, fd);
    const uint64_t dst_va = gaudi_tensor_addr(dst, fd);
    if (b_va == 0 || dst_va == 0) {
        return false;
    }
    const uint32_t n_used_u = static_cast<uint32_t>(n_used);
    const uint32_t n_tok_u  = static_cast<uint32_t>(n_tok);

    // h1410: ONE pass for the whole op. In batch mode every MME-bearing chunk
    // queues its own record into the open pass (grouped into one 256-B
    // scheduler program per record by the launcher's scal builder); the op's
    // launches all ride it and the pass is closed once at the exit (or at a
    // group boundary when the record/chunk caps require a mid-op flush).
    // h1452: a host-grouped MoE op starts its own pass; close any open pass
    // first so it cannot inherit a merged route-C pass (a no-op today: the
    // entry synchronize above already flushed the pass).
    if (l.flush_pass() != 0) {
        return false;
    }
    const bool moe_batch = gaudi_launcher_moe_batch_begin(l);
    auto       fits_claim16 = [&](uint32_t c) -> bool {
        return as->type == GGML_TYPE_F16 && l.real_device() && ok.mme_mul_mat() && as_mme_weight_ok &&
               (ok.mme_dt() == mme_dt_t::auto_ || ok.mme_dt() == mme_dt_t::fp16) &&
               mme::fits_one_activation({ c, (uint32_t) N, (uint32_t) K }, mme::desc_dtype::fp16,
                                        /*w_transposed=*/true) &&
               mme::mme_weight_worth_it((uint32_t) N, (uint32_t) K, c);
    };
    auto chunk_claims_mme = [&](const moe_chunk & ch) -> bool {
        if (is_f8) {
            const bool tpc_gemv = ch.c == 1 && pv.tpc_plane_va != 0;
            return !tpc_gemv;
        }
        if (as->type == GGML_TYPE_BF16) {
            return ch.bf16_mme;
        }
        if (as->type == GGML_TYPE_F16) {
            return fits_claim16(ch.c);
        }
        return false;
    };
    // Reserve the per-record claim scratch region (one region for the whole op,
    // disjoint sub-ranges per record/tag) and the image-arena append for the
    // first pass group. A refusal falls back to the shipped per-chunk path.
    // Mixed MME / TPC chunks in one op keep the shipped per-chunk path: a
    // grouped program assumes every chunk owns one record.
    size_t n_mme_chunks = 0;
    for (const moe_chunk & ch : chunks) {
        if (chunk_claims_mme(ch)) {
            n_mme_chunks++;
        }
    }
    const bool mixed_routes = n_mme_chunks != 0 && n_mme_chunks != chunks.size();
    bool       moe_batched  = moe_batch && !mixed_routes;
    if (moe_batch && mixed_routes) {
        gaudi_launcher_moe_batch_end(l);
    } else if (moe_batched) {
        // Range edges cover every dependency of a batched MoE op (each chunk
        // has its own scratch/CB page and its TPC stages share one queue), so
        // drop the conservative previous-op chain and let chunks overlap.
        gaudi_launcher_moe_batch_set_drop_prevdep(l, true);
    }
    const uint32_t kMoeChunksPerPassMax = 16u;
    if (moe_batched) {
        // The scratch region is reused per pass (moe_group_reset), so it only
        // needs the worst kMoeChunksPerPassMax chunks of this op.
        std::vector<size_t> chunk_need;
        try {
            chunk_need.reserve(chunks.size());
        } catch (const std::exception &) {
            gaudi_launcher_moe_batch_end(l);
            moe_batched = false;
        }
        for (const moe_chunk & ch : moe_batched ? chunks : std::vector<moe_chunk>{}) {
            const uint32_t c     = ch.c;
            auto           a4k   = [](size_t v) -> size_t { return (v + 4095u) & ~static_cast<size_t>(4095u); };
            const size_t   x16_alloc = (static_cast<size_t>(K) * c * 2u + 0xFFFFFu) & ~static_cast<size_t>(0xFFFFFu);
            // Over-reserve per chunk type (the claim predicates can differ
            // from the planner in edge shapes): a missing range only turns
            // into one extra rounded scratch region, never a zero VA.
            size_t need = 0;
            if (is_f8) {
                if (hoist_want) {
                    // h1417: only the record's C plane is claimed per record;
                    // the shared x/A/partials/xs live in the op scratch block.
                    need += a4k(static_cast<size_t>(((N + 127) / 128) * 128) * c * 2u);
                } else {
                    need += a4k(static_cast<size_t>(K) * c);
                    need += a4k(static_cast<size_t>(((N + 127) / 128) * 128) * c * 2u);
                    need += a4k(256) + a4k(256);
                }
            } else if (as->type == GGML_TYPE_BF16 || as->type == GGML_TYPE_F16) {
                need += a4k(static_cast<size_t>(K) * c * 2u);
                need += a4k(static_cast<size_t>(((N + 127) / 128) * 128) * c * 2u);
                const size_t c_elems = static_cast<size_t>(64 * ((N + 63) / 64)) * c;
                need += a4k(c_elems * 2u) + a4k(c_elems * 4u);
                need += a4k(x16_alloc);
            } else if (is_quant) {
                const size_t xq = static_cast<size_t>(K) * c;
                const size_t xd = static_cast<size_t>(K / 32) * c * 4u;
                need += a4k(xq) + a4k(xd) +
                        ((as->type == GGML_TYPE_Q4_K || as->type == GGML_TYPE_Q5_K) ? a4k(xd) : 0u);
            }
            chunk_need.push_back(need);
        }
        if (moe_batched) {
            std::sort(chunk_need.begin(), chunk_need.end(), std::greater<size_t>());
            size_t claim_need = 0;
            for (size_t i = 0; i < chunk_need.size() && i < kMoeChunksPerPassMax; i++) {
                claim_need += chunk_need[i];
            }
            if (!gaudi_launcher_moe_scratch_reserve(l, claim_need != 0 ? claim_need : 4096u)) {
                gaudi_launcher_moe_batch_end(l);
                moe_batched = false;
            } else {
                state.moe_batch_scratch = true;
            }
        }
    }
    const uint64_t arena_per_chunk = (uint64_t) l.batch_arena_op_bytes(24) * 6u;
    if (moe_batched && arena_per_chunk != 0) {
        const uint64_t need = (uint64_t) std::min<size_t>(chunks.size(), kMoeGroupMax) * arena_per_chunk;
        if (l.ensure_batch_arena(need) != 0) {
            gaudi_launcher_moe_batch_end(l);
            moe_batched = false;
        }
    }
    // h1417: the hoist is taken only once the batched merged pass is confirmed
    // (the shared cast / monitor topology is that pass's); a refused batch
    // falls back to the shipped per-record path with the shared region unused.
    const bool fp8_hoist = hoist_want && moe_batched;
    // Conservative per-chunk TPC partition-chunk estimates for the batch's
    // 256-chunk soft cap (over-estimating only flushes a boundary earlier).
    auto est_parts = [](uint32_t items, uint32_t cols, bool streams, bool is_gemv, uint32_t hint) -> uint32_t {
        uint32_t parts = hint != 0 ? hint : (cols > 1 ? 24u : 16u);
        if (parts > 24u) {
            parts = 24u;
        }
        if (parts > items) {
            parts = items;
        }
        if (parts == 0) {
            parts = 1;
        }
        if (!streams && !is_gemv && cols <= 1) {
            const uint32_t fit = items / 8u;
            if (fit < parts) {
                parts = fit > 0 ? fit : 1u;
            }
        }
        return parts;
    };
    auto chunk_est_chunks = [&](const moe_chunk & ch) -> uint32_t {
        const uint32_t c = ch.c;
        uint32_t       n = 0;
        n += est_parts(static_cast<uint32_t>((K + 63) / 64), c, false, false, 0);            // gather
        n += est_parts(static_cast<uint32_t>((N + 63) / 64), c, false, false, 0);            // scatter
        if (is_f8 && chunk_claims_mme(ch)) {
            n += est_parts(64u, 1, true, false, fp8::kClaimParts);                          // amax
            n += est_parts(static_cast<uint32_t>(((K + 255) / 256) * c), 1, true, false,
                           fp8::kClaimParts);                                               // quant
            n += est_parts(static_cast<uint32_t>((N + 127) / 128), 1, true, false, fp8::kClaimParts);
        } else if (as->type == GGML_TYPE_BF16 && ch.bf16_mme) {
            n += est_parts(static_cast<uint32_t>((K + 127) / 128), c, false, false, 0);     // cast
            n += est_parts(static_cast<uint32_t>((N + 127) / 128), 1, true, false, fp8::kClaimParts);
        } else if (as->type == GGML_TYPE_F16 && fits_claim16(c)) {
            n += 1u;  // cast parts_hint 1
            n += 1u;  // widen parts_hint 1
            n += 1u;  // trim parts_hint 1
        } else if (is_quant) {
            const bool     q4v = as->type == GGML_TYPE_Q4_0;
            const uint32_t nb  = static_cast<uint32_t>(K / 32);
            n += est_parts((nb + 7u) / 8u, c, false, false, 0);                             // quantize
            const uint32_t nrb = static_cast<uint32_t>(((N + 255) / 256));
            if (q4v && c >= 4 && nrb == 1) {
                n += est_parts((c + 3u) / 4u, 1, false, true, 0);
            } else {
                n += est_parts(nrb, c, false, true, 0);                                      // gemv
            }
        } else if (as->type == GGML_TYPE_F16 || as->type == GGML_TYPE_BF16) {
            n += est_parts(static_cast<uint32_t>((K + 127) / 128), c, false, false, 0);     // cast
            n += est_parts(static_cast<uint32_t>(N), 0, false, true, 0);                    // gemv
        } else {
            n += 24u;
        }
        return n > 0 ? n : 1u;
    };
    uint32_t mme_records_in_pass = 0;
    uint32_t moe_chunks_in_pass  = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        const moe_chunk & ch          = chunks[ci];
        const uint32_t    c           = ch.c;
        const uint32_t    left_before = moe_batched ? gaudi_launcher_pass_chunks_left(l) : 0u;
        if (moe_batched) {
            gaudi_launcher_moe_chunk_begin(l);
        }
        // h1410: a TPC-route chunk of a batched multi-chunk op gets a disjoint
        // TPC subset (rotated offset + partition cap) so the op's chunks run in
        // parallel across TPCs instead of serializing on TPC 0..parts-1. The
        // subset size is the chunk gemv's own partition count capped to
        // floor(24 / chunks); a single-chunk op (or an MME chunk) is unchanged.
        uint32_t chunk_tpc_offset = 0;
        uint32_t chunk_parts_cap  = 0;
        if (moe_batched) {
            if (chunk_claims_mme(ch)) {
                // An MME chunk TPC stages share ONE TPC queue: same-queue FIFO
                // orders gather -> amax/cast -> quant -> epilogue/widen ->
                // scatter with no wait chunks, and each record program fits
                // (5 TPC lists + 1 MME + its LBWs <= 256 B). Decode (one
                // column) folds its waits already, so a 6-TPC subset keeps the
                // epilogue fan-out parallel; prefill uses one TPC per chunk.
                // Every MME chunk TPC stage runs on ONE TPC for both decode
                // and prefill: same-queue FIFO orders the whole chunk with no
                // cross-queue wait chunks, and chunks occupy disjoint TPCs.
                // h1412: the records' cast completions are ordered by the
                // launcher's cast-chain fence (a per-record TPC fence credit
                // from the previous record's cast SOB), so the shared MME
                // QMAN fence credit can never cross records.
                chunk_parts_cap  = 1;
                chunk_tpc_offset = as->type == GGML_TYPE_F16 ? 0u : (uint32_t) (ci % 24u);
            } else if (chunks.size() > 1) {
                uint32_t def_parts = 16u;
                if (is_f8) {
                    def_parts = std::min<uint32_t>(24u, fp8::tpc_padded_rows((uint32_t) N) / 256u);
                } else if (is_quant) {
                    const bool     q4v = as->type == GGML_TYPE_Q4_0;
                    const uint32_t nrb = static_cast<uint32_t>((N + 255) / 256);
                    if (q4v && c >= 4 && nrb == 1) {
                        def_parts = est_parts((c + 3u) / 4u, 1u, false, true, 0);
                    } else {
                        def_parts = est_parts(nrb, c, false, true, 0);
                    }
                } else if (as->type == GGML_TYPE_F16 || as->type == GGML_TYPE_BF16) {
                    def_parts = est_parts((uint32_t) N, 0u, false, true, 0);
                } else {
                    def_parts = est_parts((uint32_t) N, c, false, true, 0);
                }
                const uint32_t max_per = std::max<uint32_t>(1u, 24u / (uint32_t) chunks.size());
                const uint32_t p_eff   = std::max<uint32_t>(1u, std::min(def_parts, max_per));
                chunk_parts_cap  = p_eff;
                chunk_tpc_offset = (uint32_t) (((uint64_t) ci * p_eff) % 24u);
            }
        }
        state.moe_tpc_offset     = chunk_tpc_offset;
        state.moe_parts_cap      = chunk_parts_cap;
        state.moe_rotate_gemv_only = false;
        if (moe_batched) {
            gaudi_launcher_moe_chunk_place(l, chunk_tpc_offset, chunk_parts_cap);
        }
        const uint64_t x_va    = fp8_hoist ? hoist_x_va : scratch_base + ch.x_off;
        const uint64_t y_va    = scratch_base + ch.y_off;
        const uint64_t idxg_va = fp8_hoist ? scratch_base + hoist_idxg_off : scratch_base + ch.idxg_off;
        const uint64_t idxs_va = scratch_base + ch.idxs_off;
        // h1417: the hoisted op gathers the one activation row once, in record
        // 0's slice, into the shared x plane; the later records launch no
        // gather (their MME reads the shared fp8 plane built from it).
        if (!fp8_hoist || ci == 0u) {
            const uint32_t g_cols = fp8_hoist ? 1u : c;
            gaudi_launch_desc d  = {};
            d.kernel_name        = "ggml_get_rows_f32";
            d.index_space[0]     = static_cast<uint32_t>((K + 63) / 64);
            d.index_space[1]     = g_cols;
            if (fp8_hoist) {
                d.n_tok = 1u;
            } else if (c > 1) {
                g_graph_n_tok = c;
                d.n_tok       = c;
            } else {
                d.n_tok = g_graph_n_tok;
            }
            d.tensors[0] = { b_va, { (uint32_t) K, (uint32_t) (b_rows * n_tok), 0, 0, 0 }, 4, {} };
            d.tensors[1] = { idxg_va, { g_cols, 0, 0, 0, 0 }, 4, {} };
            d.tensors[2] = { x_va, { (uint32_t) K, g_cols, 0, 0, 0 }, 4, {} };
            d.n_inputs   = 2;
            d.n_outputs  = 1;
            d.tpc_offset = chunk_tpc_offset;
            if (chunk_parts_cap != 0) {
                d.parts_hint = chunk_parts_cap;
            }
            bool gather_ok = false;
            {
                scoped_timing meas(moe_tm.moe_gather);
                gather_ok = l.launch(d) == 0;
            }
            moe_tm.moe_gather_n++;
            if (!gather_ok) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: gather launch failed (expert %u)\n", ch.expert);
                return false;
            }
        }
        char cname[96];
        std::snprintf(cname, sizeof(cname), "%s[e%u]",
                      dst->name[0] != '\0' ? dst->name : "mul_mat_id", ch.expert);
        if (is_f8) {
            fp8_claim_operands fo;
            fo.name         = cname;
            fo.n            = static_cast<uint32_t>(N);
            fo.k            = static_cast<uint32_t>(K);
            fo.n_tok        = c;
            fo.x_va         = x_va;
            fo.dst_va       = y_va;
            fo.plane_va     = pv.plane_va +
                          static_cast<uint64_t>(ch.expert) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
            fo.row_mult_va  = pv.row_mult_va + static_cast<uint64_t>(ch.expert) * static_cast<uint64_t>(N) *
                                                  sizeof(float);
            fo.tpc_plane_va = pv.tpc_plane_va == 0 ? 0
                                                   : pv.tpc_plane_va +
                                                         static_cast<uint64_t>(ch.expert) *
                                                             fp8::tpc_plane_bytes(static_cast<uint32_t>(N),
                                                                                  static_cast<uint32_t>(K));
            fo.remapped_rows = pv.remapped_rows;
            fo.moe          = true;
            if (d_sa.form == moe::scale_form::per_channel_expert) {
                fo.ws_scalar = false;
                fo.ws_va = ch.stage_ws ? scratch_base + ch.ws_off
                                       : sa_va + moe::scale_as_offset(d_sa, ch.expert, 0);
            } else {
                fo.ws_scalar = true;
                fo.ws_va     = sa_va + moe::scale_as_offset(d_sa, ch.expert, 0);
            }
            fo.dyn          = (sb == nullptr);
            fo.xs_tensor_va = fo.dyn ? 0 : sb_va + moe::scale_b_offset(d_sb, ch.expert);
            if (fp8_hoist) {
                // h1417: every record's MME reads the op's one shared fp8
                // activation plane; only record 0 (the owner) launches the
                // shared gather/amax/cast signal/quant.
                fo.x_va         = hoist_x_va;
                fo.moe_hoist    = true;
                fo.hoist_owner  = (ci == 0u);
                fo.shared_a_va  = hoist_a_va;
                fo.shared_p_va  = hoist_p_va;
                fo.shared_xs_va = hoist_xs_va;
            }
            bool fp8_ok = false;
            {
                scoped_timing meas(moe_tm.moe_route);
                fp8_ok = fp8_mul_mat_core(l, fo);
            }
            if (!fp8_ok) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: fp8 expert %u chunk failed\n", ch.expert);
                return false;
            }
        } else {
            ggml_tensor w_t = {};
            // h1408: per-expert repack for quantized weights. The dense
            // quantized route reads the repacked planes through the slice
            // tensor's `extra` (natural_hit: src == w_t.data), so the
            // tensor's own per-expert entry is copied into this stack extra.
            gaudi_tensor_extra moe_ex = {};
            const size_t wts = ggml_type_size(as->type);
            w_t.type         = as->type;
            w_t.ne[0]        = K;
            w_t.ne[1]        = N;
            w_t.ne[2]        = 1;
            w_t.ne[3]        = 1;
            w_t.nb[0]        = wts;
            w_t.nb[1]        = ggml_row_size(as->type, K);
            w_t.nb[2]        = w_t.nb[1] * static_cast<size_t>(N);
            w_t.nb[3]        = w_t.nb[2];
            w_t.data         = static_cast<char *>(as->data) + static_cast<size_t>(ch.expert) * as->nb[2];
            w_t.buffer       = as->buffer;
            std::snprintf(w_t.name, sizeof(w_t.name), "moeid.w");
            if (is_quant) {
                if (state.arena == nullptr ||
                    !ggml::gaudi::gaudi_moe_expert_repack(*state.arena, fd, as, ch.expert, &moe_ex)) {
                    GGML_LOG_ERROR("ggml-gaudi: moe-id: expert %u repack failed (type %s)\n", ch.expert,
                                   ggml_type_name(as->type));
                    return false;
                }
                w_t.extra = &moe_ex;
            }

            ggml_tensor x_t = {};
            x_t.type        = GGML_TYPE_F32;
            x_t.ne[0]       = K;
            x_t.ne[1]       = c;
            x_t.ne[2]       = 1;
            x_t.ne[3]       = 1;
            x_t.nb[0]       = sizeof(float);
            x_t.nb[1]       = static_cast<size_t>(K) * sizeof(float);
            x_t.nb[2]       = x_t.nb[1] * c;
            x_t.nb[3]       = x_t.nb[2];
            x_t.data        = reinterpret_cast<void *>(x_va);
            x_t.buffer      = nullptr;
            std::snprintf(x_t.name, sizeof(x_t.name), "moeid.x");

            ggml_tensor d_t = {};
            d_t.type        = GGML_TYPE_F32;
            d_t.op          = GGML_OP_MUL_MAT;
            d_t.ne[0]       = N;
            d_t.ne[1]       = c;
            d_t.ne[2]       = 1;
            d_t.ne[3]       = 1;
            d_t.nb[0]       = sizeof(float);
            d_t.nb[1]       = static_cast<size_t>(N) * sizeof(float);
            d_t.nb[2]       = d_t.nb[1] * c;
            d_t.nb[3]       = d_t.nb[2];
            d_t.data        = reinterpret_cast<void *>(y_va);
            d_t.buffer      = nullptr;
            d_t.src[0]      = &w_t;
            d_t.src[1]      = &x_t;
            std::snprintf(d_t.name, sizeof(d_t.name), "moeid.out");
            bool route_ok = false;
            {
            scoped_timing moe_route_meas(moe_tm.moe_route);
            if (as->type == GGML_TYPE_BF16 && ch.bf16_mme) {
                // h1407: BF16 chunk on the bf16/bf16 -> bf16 MME arm (full range)
                route_ok = moe_bf16_mme_chunk(l, state, (uint32_t) N, (uint32_t) K, c, x_va,
                                              reinterpret_cast<uint64_t>(w_t.data), y_va,
                                              scratch_base + ones_off, cname);
            } else if (as->type == GGML_TYPE_BF16) {
                // BF16 single-column fallback: TPC cast + wide-act GEMV (real
                // device and mock/stub); never the fp16-C MME seam. Part 2
                // removed the upconvert body, so there is no fallback body.
                if (c != 1) {
                    GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 TPC fallback expects one column (got %u)\n", c);
                    return false;
                }
                const bool   real      = l.real_device();
                const size_t x16_bytes = static_cast<size_t>(K) * 2u;
                // Real device keeps the 1 MiB-rounded double buffer; mock/stub
                // takes one exact-size cast plane.
                const size_t x16_alloc = real ? (x16_bytes + 0xFFFFF) & ~static_cast<size_t>(0xFFFFF) : x16_bytes;
                uint64_t     x16_va    = 0;
                if (state.moe_batch_scratch) {
                    x16_va = gaudi_launcher_claim_scratch(l, 0x204u, x16_alloc);
                } else {
                    static std::atomic<uint32_t> moe_wide_rot{ 0 };
                    const uint64_t x16_base = l.scratch(real ? 2 * x16_alloc : x16_alloc);
                    const bool     use_hi = real && (moe_wide_rot.fetch_add(1, std::memory_order_relaxed) & 1u) != 0;
                    x16_va = x16_base == 0 ? 0 : x16_base + (use_hi ? x16_alloc : 0);
                }
                if (x16_va == 0) {
                    GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 wide-act GEMV: cast scratch unavailable "
                                   "(x16 VA 0)\n");
                    return false;
                }
                if (!desc_cast_wide_act(l, cast_f32_bf16_kernel(), &x_t, x16_va, (uint32_t) K, 1u, 0u,
                                        chunk_tpc_offset, chunk_parts_cap)) {
                    GGML_LOG_ERROR("ggml-gaudi: moe-id: bf16 cast launch failed\n");
                    return false;
                }
                // The route check matches what now runs: r2 (2 rows/item,
                // ceil(N/2) items) over the wide activation plane.
                route_ok = desc_gemv_wide_act(l, "ggml_gemv_bf16a_r2", x16_va, &w_t, &d_t, (uint32_t) K, 1u,
                                              (uint32_t) N, chunk_tpc_offset, chunk_parts_cap, 2u);
            } else {
                route_ok = gaudi_compute_mul_mat(l, &d_t, state, /*moe_slice=*/true);
            }
            }
            if (!route_ok) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: expert %u dense route failed (type %s, c %u)\n", ch.expert,
                               ggml_type_name(as->type), c);
                return false;
            }
        }
        {
            gaudi_launch_desc d = {};
            d.kernel_name       = "ggml_set_rows_f32";
            d.index_space[0]    = static_cast<uint32_t>((N + 63) / 64);
            d.index_space[1]    = c;
            d.n_tok             = c;
            d.tensors[0]        = { y_va, { (uint32_t) N, c, 0, 0, 0 }, 4, {} };
            d.tensors[1]        = { idxs_va, { 2u * c, 0, 0, 0, 0 }, 4, {} };
            d.tensors[2]        = { dst_va, { (uint32_t) N, n_used_u * n_tok_u, 0, 0, 0 }, 4, {} };
            d.n_inputs          = 2;
            d.n_outputs         = 1;
            d.tpc_offset = chunk_tpc_offset;
            if (chunk_parts_cap != 0) {
                d.parts_hint = chunk_parts_cap;
            }
            bool scatter_ok = false;
            {
                scoped_timing meas(moe_tm.moe_scatter);
                scatter_ok = l.launch(d) == 0;
            }
            moe_tm.moe_scatter_n++;
            if (!scatter_ok) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: scatter launch failed (expert %u)\n", ch.expert);
                return false;
            }
        }
        if (moe_batched) {
            if (chunk_claims_mme(ch)) {
                mme_records_in_pass++;
            }
            moe_chunks_in_pass++;
            if (ci + 1 < chunks.size()) {
                const uint32_t left     = gaudi_launcher_pass_chunks_left(l);
                const uint32_t used_now = left_before > left ? left_before - left : 0u;
                uint32_t       next_est = chunk_est_chunks(chunks[ci + 1]);
                if (used_now > next_est) {
                    next_est = used_now;  // wait chunks push a chunk past the partition estimate
                }
                next_est += 32u;          // headroom for a larger next chunk / its wait chunks
                if (mme_records_in_pass >= kMoeGroupMax || moe_chunks_in_pass >= kMoeChunksPerPassMax ||
                    left < next_est) {
                    if (l.flush_pass() != 0) {
                        gaudi_launcher_moe_batch_end(l);
                        GGML_LOG_ERROR("ggml-gaudi: moe-id: batch boundary flush failed\n");
                        return false;
                    }
                    // Drain the submitted group before the next group reuses the
                    // per-record CB pages and scratch sub-ranges (the CB images
                    // are host-published at prepare time, so they must not be
                    // overwritten while the previous pass is in flight).
                    if (l.synchronize() != 0) {
                        gaudi_launcher_moe_batch_end(l);
                        GGML_LOG_ERROR("ggml-gaudi: moe-id: batch group drain failed\n");
                        return false;
                    }
                    mme_records_in_pass = 0;
                    moe_chunks_in_pass  = 0;
                    gaudi_launcher_moe_group_reset(l);
                    if (arena_per_chunk != 0) {
                        const uint64_t need =
                            (uint64_t) std::min<size_t>(chunks.size() - ci - 1, kMoeGroupMax) * arena_per_chunk;
                        if (l.ensure_batch_arena(need) != 0) {
                            gaudi_launcher_moe_batch_end(l);
                            GGML_LOG_ERROR("ggml-gaudi: moe-id: batch arena reservation failed\n");
                            return false;
                        }
                    }
                }
            }
        }
    }
    state.moe_tpc_offset      = 0;
    state.moe_parts_cap       = 0;
    state.moe_batch_scratch   = false;
    state.moe_rotate_gemv_only = false;

    // -- exit synchronize: our launches must retire before the host zeroes
    //    skipped slots (same cache lines) and before the next op reuses the
    //    scratch slots ---------------------------------------------------------
    {
        scoped_timing meas(timing::get().moe_sync);
        if (l.synchronize() != 0) {
            if (moe_batched) {
                gaudi_launcher_moe_batch_end(l);
            }
            return false;
        }
    }
    if (moe_batched) {
        gaudi_launcher_moe_batch_end(l);
    }

    // -- skipped slots (id == -1) are zero ------------------------------------
    if (!grp.skipped.empty()) {
        scoped_timing moe_zero_meas(moe_tm.moe_zero);
        const bool dst_host = dst->buffer != nullptr && ggml_backend_buffer_is_host(dst->buffer);
        const size_t rows   = static_cast<size_t>(n_used) * static_cast<size_t>(n_tok);
        if (grp.skipped.size() == rows) {
            std::vector<float> zeros(static_cast<size_t>(N) * rows, 0.0f);
            const bool okz = dst_host ? (std::memcpy(dst->data, zeros.data(), zeros.size() * sizeof(float)), true)
                                      : gaudi_session_copy_h2d(fd, dst_va, zeros.data(),
                                                               zeros.size() * sizeof(float));
            if (!okz) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: skipped-slot zeroing failed\n");
                return false;
            }
        } else {
            std::vector<float> zeros(static_cast<size_t>(N), 0.0f);
            for (const auto & sk : grp.skipped) {
                const size_t col =
                    (static_cast<size_t>(sk.first) + static_cast<size_t>(n_used) * static_cast<size_t>(sk.second)) *
                    static_cast<size_t>(N);
                const bool okz = dst_host ? (std::memcpy(static_cast<float *>(dst->data) + col, zeros.data(),
                                                         zeros.size() * sizeof(float)), true)
                                          : gaudi_session_copy_h2d(fd, dst_va + col * sizeof(float), zeros.data(),
                                                                   zeros.size() * sizeof(float));
                if (!okz) {
                    GGML_LOG_ERROR("ggml-gaudi: moe-id: skipped-slot zeroing failed\n");
                    return false;
                }
            }
        }
    }

    moe_tm.moe_passes += (size_t) (l.pass_count() - moe_pass0);
    if (trace) {
        GGML_LOG_INFO("ggml-gaudi: moe-id: MUL_MAT_ID %s engaged (type %s%s, n_used %lld, n_tok %lld, n_expert "
                      "%lld, chunks %zu, skipped %zu)\n",
                      dst->name[0] != '\0' ? dst->name : "(unnamed)", ggml_type_name(as->type),
                      is_f8 ? "/fp8" : "", (long long) n_used, (long long) n_tok, (long long) n_as, chunks.size(),
                      grp.skipped.size());
    }
    return true;
}

static bool gaudi_compute_add_id(ggml::gaudi::launcher &             l,
                                 ggml_tensor *                       dst,
                                 ggml::gaudi::gaudi_dispatch_state & state) {
    using namespace ggml::gaudi;
    GGML_UNUSED(state);
    const ops_knobs & ok    = ops_knobs::instance();
    const bool        trace = ok.claim_trace();
    if (!ok.mul_mat_id()) {
        return false;
    }
    const int fd = l.device_fd();
    if (fd < 0) {
        return false;
    }
    const ggml_tensor * a   = dst->src[0];
    const ggml_tensor * b   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (a == nullptr || b == nullptr || ids == nullptr) {
        return false;
    }
    const int64_t ne0      = a->ne[0];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    const int64_t n_expert = b->ne[1];
    if (ne0 <= 0 || n_used <= 0 || n_tok <= 0 || n_expert <= 0) {
        return false;
    }
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32) {
        return false;
    }
    if (b->ne[0] != ne0 || b->ne[2] != 1 || b->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        a->ne[1] != n_used || a->ne[2] != n_tok || a->ne[3] != 1 || dst->ne[0] != ne0 ||
        dst->ne[1] != n_used || dst->ne[2] != n_tok || dst->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const uint64_t rows = static_cast<uint64_t>(n_used) * static_cast<uint64_t>(n_tok);
    const uint64_t flat = static_cast<uint64_t>(ne0) * rows;
    if (flat > 0xFFFFFFFFull || rows > 0xFFFFFFFFull) {
        return false;
    }

    {
        scoped_timing meas(timing::get().moe_ids_sync);
        if (l.synchronize() != 0) {
            return false;
        }
    }

    std::vector<uint8_t> ids_raw;
    std::vector<int32_t> idx;
    try {
        idx.resize(static_cast<size_t>(rows));
    } catch (const std::exception &) {
        return false;
    }
    {
        scoped_timing meas(timing::get().moe_ids_read);
        const bool    ids_host = ids->buffer != nullptr && ggml_backend_buffer_is_host(ids->buffer);
        const size_t  span     = static_cast<size_t>(n_tok - 1) * ids->nb[1] +
                             static_cast<size_t>(n_used - 1) * ids->nb[0] + sizeof(int32_t);
        const uint8_t * src = nullptr;
        if (ids_host) {
            src = static_cast<const uint8_t *>(ids->data);
        } else {
            try {
                ids_raw.resize(span);
            } catch (const std::exception &) {
                return false;
            }
            if (!moe_read_bytes(l, fd, false, nullptr, reinterpret_cast<uint64_t>(ids->data), ids_raw.data(), span)) {
                GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID ids read-back failed (%zu B)\n", span);
                return false;
            }
            src = ids_raw.data();
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t s = 0; s < n_used; ++s) {
                int32_t id = 0;
                std::memcpy(&id, src + static_cast<size_t>(t) * ids->nb[1] + static_cast<size_t>(s) * ids->nb[0],
                            sizeof(id));
                if (id < -1 || id >= n_expert) {
                    GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID id %d out of range (n_expert %lld)\n", id,
                                   (long long) n_expert);
                    return false;
                }
                idx[static_cast<size_t>(s) + static_cast<size_t>(n_used) * static_cast<size_t>(t)] =
                    moe::add_id_gather_index(id, n_expert);
            }
        }
    }

    // Scratch: idx | T [ne0, n_expert+1] | gathered [ne0, rows].
    const size_t L       = static_cast<size_t>(ne0) * static_cast<size_t>(n_expert);
    const size_t off_T   = moe_align4k(static_cast<size_t>(rows) * sizeof(int32_t));
    const size_t off_c   = moe_align4k(off_T + (L + static_cast<size_t>(ne0)) * sizeof(float));
    const size_t total   = moe_align4k(off_c + static_cast<size_t>(flat) * sizeof(float));
    const uint64_t base  = l.scratch_slot(kMoeScratchTag, total);
    if (base == 0) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID scratch unavailable (%zu B)\n", total);
        return false;
    }
    const uint64_t idx_va = base;
    const uint64_t T_va   = base + off_T;
    const uint64_t c_va   = base + off_c;
    if (!gaudi_session_copy_h2d(fd, idx_va, idx.data(), idx.size() * sizeof(int32_t))) {
        GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID index upload failed\n");
        return false;
    }
    {
        std::vector<float> zeros(static_cast<size_t>(ne0), 0.0f);
        if (!gaudi_session_copy_h2d(fd, T_va + L * sizeof(float), zeros.data(), zeros.size() * sizeof(float))) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID zero column upload failed\n");
            return false;
        }
    }
    const uint64_t a_va   = gaudi_tensor_addr(a, fd);
    const uint64_t b_va   = gaudi_tensor_addr(b, fd);
    const uint64_t dst_va = gaudi_tensor_addr(dst, fd);
    if (a_va == 0 || b_va == 0 || dst_va == 0) {
        return false;
    }
    {
        // T[0..L) = b flat
        gaudi_launch_desc d = {};
        d.kernel_name       = "ggml_copy_f32";
        d.index_space[0]    = static_cast<uint32_t>((L + 63) / 64);
        d.index_space[1]    = 1;
        d.index_space[2]    = 1;
        d.n_tok             = g_graph_n_tok;
        d.tensors[0]        = { b_va, { (uint32_t) L, 0, 0, 0, 0 }, 4, {} };
        d.tensors[1]        = { T_va, { (uint32_t) L, 0, 0, 0, 0 }, 4, {} };
        d.n_inputs          = 1;
        d.n_outputs         = 1;
        if (l.launch(d) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID table copy failed\n");
            return false;
        }
    }
    {
        // c[r, t] = T[r, idx[t]]  (rows = n_used*n_tok)
        gaudi_launch_desc d = {};
        d.kernel_name       = "ggml_get_rows_f32";
        d.index_space[0]    = static_cast<uint32_t>((ne0 + 63) / 64);
        d.index_space[1]    = static_cast<uint32_t>(rows);
        if (rows > 1) {
            g_graph_n_tok = static_cast<uint32_t>(rows);
            d.n_tok       = static_cast<uint32_t>(rows);
        } else {
            d.n_tok = g_graph_n_tok;
        }
        d.tensors[0] = { T_va, { (uint32_t) ne0, (uint32_t) (n_expert + 1), 0, 0, 0 }, 4, {} };
        d.tensors[1] = { idx_va, { (uint32_t) rows, 0, 0, 0, 0 }, 4, {} };
        d.tensors[2] = { c_va, { (uint32_t) ne0, (uint32_t) rows, 0, 0, 0 }, 4, {} };
        d.n_inputs   = 2;
        d.n_outputs  = 1;
        if (l.launch(d) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID gather failed\n");
            return false;
        }
    }
    {
        // dst flat = a flat + c flat
        const bool tail = (flat % 64) != 0 && gaudi_add_tail_enabled();
        if ((flat % 64) != 0 && !tail) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID flat add needs the tail body\n");
            return false;
        }
        gaudi_launch_desc d = {};
        d.kernel_name       = tail ? "ggml_add_f32_tail" : "ggml_add_f32";
        d.index_space[0]    = static_cast<uint32_t>((flat + 63) / 64);
        d.index_space[1]    = 1;
        d.n_tok             = static_cast<uint32_t>(rows);
        d.tensors[0]        = { a_va, { (uint32_t) flat, 0, 0, 0, 0 }, 4, {} };
        d.tensors[1]        = { c_va, { (uint32_t) flat, 0, 0, 0, 0 }, 4, {} };
        d.tensors[2]        = { dst_va, { (uint32_t) flat, 0, 0, 0, 0 }, 4, {} };
        d.n_inputs          = 2;
        d.n_outputs         = 1;
        if (l.launch(d) != 0) {
            GGML_LOG_ERROR("ggml-gaudi: moe-id: ADD_ID add failed\n");
            return false;
        }
    }
    {
        scoped_timing meas(timing::get().moe_sync);
        if (l.synchronize() != 0) {
            return false;
        }
    }
    if (trace) {
        GGML_LOG_INFO("ggml-gaudi: moe-id: ADD_ID %s engaged (ne0 %lld, n_used %lld, n_tok %lld, n_expert %lld)\n",
                      dst->name[0] != '\0' ? dst->name : "(unnamed)", (long long) ne0, (long long) n_used,
                      (long long) n_tok, (long long) n_expert);
    }
    return true;
}

bool ggml_gaudi_compute_forward(ggml::gaudi::launcher &             l,
                                ggml_tensor *                       dst,
                                ggml::gaudi::gaudi_dispatch_state & state) {
    // D17: the arena lives on the owning device object; a state without one is
    // not attached to a backend and cannot allocate from it. The context sets
    // this in its constructor (ggml-gaudi.cpp).
    if (state.arena == nullptr) {
        return false;
    }
    // h1359 Item 0(b): this op writes `dst`, so any D6 record anchored on that
    // tensor's root or whose activation/plane range overlaps the written range
    // describes stale bytes. Buffer set_tensor/memset/clear/free hooks cover
    // host and CPU-split writes; this covers every claimed op's output.
    gaudi_quant_cache_invalidate(state, dst);
    // h31 item 0: the extra-allocation probe (GGML_GAUDI_ALLOC_PROBE), fired by
    // op name so the same build can price construct / first / matmul / norm.
    // The knob was read once, in the knobs constructor. With it off the call is
    // skipped outright: entering the launcher once per op (virtual call, op
    // name, one bool) only to learn there is no probe is work a run should not do.
    if (const char * probe = ggml::gaudi::session_knobs::instance().alloc_probe();
        probe != nullptr && probe[0] != '\0') {
        l.probe_alloc(ggml_op_name(dst->op));
    }
    // D4: a held up-projection is released here unless this dispatch is the
    // gate it pairs with. That keeps the hold window to exactly one node.
    if (d4_state.armed && !d4_pairs(dst) && !gaudi_d4_flush(l)) {
        return false;
    }
    // h89: the same one-node rule for the V+K pair.
    if (vk_state.armed && !vk_pairs(dst) && !gaudi_vk_flush(l)) {
        return false;
    }
    // h481: the same rule for the held bias-pair GEMV. A node that is not the
    // paired ADD releases it first; a paired ADD fuses it below.
    if (bias_armed() && !bias_pairs(dst) && !bias_sp_pairs(dst) && !bias_mul_pairs(dst) && !bias_flush(l)) {
        return false;
    }
    // L8 (h889): the same one-node rule for the held rms_norm. A node that is
    // not the paired rank-1 MUL releases the plain norm first; the paired MUL
    // fuses below.
    if (rms_scale_state.armed && !rms_scale_pairs(dst) && !gaudi_rms_scale_flush(l)) {
        return false;
    }
    if (csu_hold.stage != 0 && !conv_csu_will_pair(dst) && !conv_csu_flush(l)) {
        return false;
    }
    // h36 item 1: while the delta block is armed, a node that consumes a held
    // output (and is not the state CPY that fires the block) forces the held
    // launches out first. Same rule as D4: the fallback is unconditional.
    // The GDN itself reads the held chain's outputs by design (the block takes
    // its raw projections instead), and the state CPY is the trigger; every
    // other consumer of a held output forces the held launches out first.
    if (gdn_blk.armed && !gdn_blk_candidate(dst)) {
        bool reads_held = false;
        for (int i = 0; i < GGML_MAX_SRC && !reads_held; i++) {
            reads_held = gdn_blk_reads_held(dst->src[i]);
        }
        if (reads_held) {
            GDN_BLK_TRACE("ABORT at %s %s\n", ggml_op_name(dst->op), gdn_name(dst));
            gdn_blk_replay(l);
        }
        GDN_BLK_TRACE("SEEN %s %s\n", ggml_op_name(dst->op), gdn_name(dst));
    }
    if (op_trace_on()) {
        const int fdt = l.device_fd();
        fprintf(stderr, "[gaudi-op] %s %s dst %p va 0x%llx ne %lld %lld src0 0x%llx src1 0x%llx\n",
                ggml_op_name(dst->op), dst->name, (void *) dst, (unsigned long long) gaudi_tensor_addr(dst, fdt),
                (long long) dst->ne[0], (long long) dst->ne[1],
                dst->src[0] != nullptr ? (unsigned long long) gaudi_tensor_addr(dst->src[0], fdt) : 0ull,
                dst->src[1] != nullptr ? (unsigned long long) gaudi_tensor_addr(dst->src[1], fdt) : 0ull);
    }
    // profile: one row per op, so the summariser can rank ops by host enqueue
    // cost and compare the total against the device time of the passes.
    GGML_GAUDI_PROF_SPAN(prof_op, "op", ggml_op_name(dst->op), -1, -1, -1);
#if defined(GGML_GAUDI_PROFILING)
    // per-op table row (GGML_GAUDI_PERF_LOGGER): signature + FLOPs, and the
    // pass accumulator's delta gives this op's device time on the per-op carrier.
    // The whole row is compiled only in a profiling build: the off form of
    // GGML_GAUDI_PROF_OP_STAT only *uses* its arguments, so without this guard a
    // release build formats the signature (one snprintf per op) for nothing.
    char   op_sig[96];
    double op_flops = 0.0;
    if (dst->op == GGML_OP_MUL_MAT) {
        // ggml: src0 = weights [k, m], dst = [m, n]
        const long long m = (long long) dst->ne[0];
        const long long n = (long long) dst->ne[1];
        const long long k = dst->src[0] != nullptr ? (long long) dst->src[0]->ne[0] : 0;
        snprintf(op_sig, sizeof(op_sig), "MUL_MAT(m=%lld,n=%lld,k=%lld)", m, n, k);
        op_flops = 2.0 * (double) m * (double) n * (double) k;
    } else {
        snprintf(op_sig, sizeof(op_sig), "%s(%lldx%lldx%lld)", ggml_op_name(dst->op), (long long) dst->ne[0],
                 (long long) dst->ne[1], (long long) dst->ne[2]);
    }
    GGML_GAUDI_PROF_OP_STAT(op_stat, op_sig, op_flops);
#endif
    // P1a: every host-resident operand must be mapped before any descriptor
    // is built. A failed map yields address 0 and would fault the TPC, so
    // refuse the launch instead of submitting it.
    {
        const int fd = l.device_fd();
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (dst->src[i] != nullptr && gaudi_tensor_addr(dst->src[i], fd) == 0) {
                GGML_LOG_ERROR("ggml-gaudi: %s: host map failed for src[%d]\n", ggml_op_name(dst->op), i);
                return false;
            }
        }
        if (gaudi_tensor_addr(dst, fd) == 0) {
            GGML_LOG_ERROR("ggml-gaudi: %s: host map failed for dst\n", ggml_op_name(dst->op));
            return false;
        }
    }

    switch (dst->op) {
        case GGML_OP_ADD:
            {
                // h481: the fused bias epilogue. The held GEMV's operands are
                // unchanged; the fifth input is the ADD's bias and the output
                // is the ADD's destination. The MUL_MAT's own output is never
                // written -- the census found this ADD is its only consumer,
                // and every other next node flushed the held launch at the
                // dispatch entry above.
                if (bias_pairs(dst)) {
                    if (gemv_sp_on() && !bias_state.blk128) {
                        // h971: the softplus and its scale are fused at the
                        // MUL, so neither the bias body nor the ADD's output
                        // is needed on the way there. h1005: the softplus x
                        // scale body is natural-plane only, so a blk128 hold
                        // takes the plain bias body + a separate softplus.
                        bias_state.stage   = bias_pending::add;
                        bias_state.add_dst = dst;
                        return true;
                    }
                    ggml::gaudi::gaudi_launch_desc f = bias_state.d;
                    bias_state.stage                 = bias_pending::none;
                    f.kernel_name                    = bias_fused_kernel();  // h1005: h481 or blk128bias
                    if (bias_fused_r256()) {
                        f.index_space[0] *= 2;  // phase4 item A: 256-row items, N/256
                    }
                    f.tensors[4]                     = gaudi_tensor_view(dst->src[1], l.device_fd());  // bias
                    f.tensors[5]                     = gaudi_tensor_view(dst, l.device_fd());          // the ADD's dst
                    f.n_inputs                       = 5;
                    f.n_outputs                      = 1;
                    trace_q4_launch(f.kernel_name, bias_state.k, bias_state.n, 1, f.index_space[0]);
                    return l.launch(f) == 0;
                }
                // elementwise: 1-D index space, one work item per 64-lane
                // vector (matches the kernel + the glue's index-space geometry)
                // h36 item 1: the delta tower's alpha gate is a rank-1
                // broadcast ADD (alpha {H,T} + dt {H}). Claimed only for the
                // block (it is one op inside a fused tower otherwise); the
                // bcast kernel is the unconditional fallback.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if ((gdn_block_on() || add_bcast_enabled()) && a != nullptr && b != nullptr &&
                    a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && b->ne[0] == a->ne[0] && b->ne[1] == 1 &&
                    b->ne[2] == 1 && b->ne[3] == 1 && ggml_nelements(dst) == ggml_nelements(a) &&
                    ggml_nelements(a) != ggml_nelements(b)) {
                    const uint32_t k    = (uint32_t) a->ne[0];
                    const uint32_t rows = (uint32_t) ggml_nrows(a);
                    return desc_add_bcast(l, a, b, dst, k, rows);
                }

                // h115/D16: a non-multiple-of-64 same-shape ADD reaches here
                // only when the tail body is selected (supports_op keeps the
                // `% 64` predicate otherwise). The geometry is unchanged --
                // ceil(N/64) whole groups; the tail body predicates its last
                // group's store instead of writing past the output.
                const bool tail = (ggml_nelements(dst) % 64) != 0 && gaudi_add_tail_enabled();
                return desc_add_flat(l, tail ? "ggml_add_f32_tail" : "ggml_add_f32", dst->src[0], dst->src[1], dst,
                                     (uint64_t) ggml_nelements(dst));
            }
        case GGML_OP_MUL:
            {
                // h971: the MUL that scales softplus(alpha + b). The fused
                // body's epilogue is softplus(acc + b) * s, so it writes THIS
                // node's destination and the held descriptor keeps the GEMV's
                // dependency words (h933's rule, one node later).
                if (bias_mul_pairs(dst)) {
                    ggml::gaudi::gaudi_launch_desc f       = bias_state.d;
                    const ggml_tensor *            add_dst = bias_state.add_dst;
                    bias_state.stage                       = bias_pending::none;
                    // h1047: the exact-rung garbage-body arm. Empty/unset keeps
                    // the shipped log1p body (the default and every normal run);
                    // a non-empty name selects a twin ELF with the SAME operands,
                    // descriptor and store but a deliberately wrong per-block
                    // accumulation order, so the exact rung can reject a REAL
                    // defect (not a plant). Read once; the default is the shipped
                    // name, so the empty arm is byte-identical.
                    const char * const splp_seam           = ops_knobs::instance().gemv_sp_kernel();
                    f.kernel_name                          = (splp_seam != nullptr && splp_seam[0] != '\0') ?
                                                                 splp_seam :
                                                                 "ggml_gemv_q4_0_bias_splp";  // h992: log1p-accurate softplus
                    f.tensors[4]                           = gaudi_tensor_view(add_dst->src[1], l.device_fd());  // bias
                    f.tensors[5]                           = gaudi_tensor_view(dst->src[1], l.device_fd());  // scale
                    f.tensors[6]                           = gaudi_tensor_view(dst, l.device_fd());          // output
                    f.n_inputs                             = 6;
                    f.n_outputs                            = 1;
                    trace_q4_launch(f.kernel_name, bias_state.k, bias_state.n, 1, f.index_space[0]);
                    // h981: perturb (dump-gated) -> submit -> the dump's d2h
                    // forces completion -> restore. All three are no-ops with
                    // the chain dump off, so the default launch is unchanged.
                    const bias_perturb pert                = bias_perturb_begin(dst, add_dst->src[1]);
                    const bool         ok                  = l.launch(f) == 0;
                    if (ok) {
                        chain_dump_48(l, dst);
                    }
                    bias_perturb_end(l, pert);
                    return ok;
                }
                // D7: a * b, same shape (SWIGLU's silu(gate) * up) or b a
                // rank-1 {K} weight broadcast over rows (the model-norm
                // weight). Rows flatten to one work item each; K is the
                // kernel's 64-lane loop. Descriptors stay {K, rows} so the
                // kernel's {k, row} coordinates are plain k + row*K.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if (a == nullptr || b == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t k    = (uint32_t) a->ne[0];
                const uint32_t rows = (uint32_t) ggml_nrows(a);
                const bool     bc   = b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1;

                // h1441: the scalar right operand ({1,1,1,1}) is the
                // shared-expert / PLE gate's multiply — y[i] = a[i] * b[0]
                // over the flattened a. Chosen by shape: mul_f32_gaudi2.c can
                // only express same-shape or a {K} row broadcast, and a scalar
                // b with a->ne[0] != 1 passes neither supports_op form.
                if (b->ne[0] == 1 && b->ne[1] == 1 && b->ne[2] == 1 && b->ne[3] == 1 && a->ne[0] != 1 &&
                    ggml_nelements(dst) == ggml_nelements(a) && ggml_is_contiguous(a) && ggml_is_contiguous(dst)) {
                    return desc_mul_scalar(l, a, b, dst, (uint32_t) ggml_nelements(a));
                }

                // h1443: the dim1 per-column right operand ({1, k, 1, 1}) is
                // the MoE weighted combine's dim0-broadcast MUL —
                // dst[i, j] = a[i, j] * b[0, j] over a {n, k, 1, 1} f32. Chosen
                // by shape: mul_f32_gaudi2.c can only express same-shape or a
                // {K} row broadcast (b->ne[0] == a->ne[0]), which rejects
                // b->ne[0] == 1 with a->ne[0] > 1.
                if (b->ne[0] == 1 && b->ne[1] == a->ne[1] && b->ne[1] > 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                    a->ne[0] != 1 && a->ne[2] == 1 && a->ne[3] == 1 && ggml_nelements(dst) == ggml_nelements(a) &&
                    ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(dst)) {
                    return desc_mul_dim0(l, a, b, dst, (uint32_t) a->ne[0], (uint32_t) a->ne[1]);
                }

                // L8 (h889): the fused rms_norm × weight epilogue. The held
                // norm's operands are x and eps_va; the MUL's rank-1 weight is
                // the third input and the output is the MUL's destination. The
                // norm's own output is never written -- llama.cpp's build_norm
                // makes this MUL its only consumer, and any other next node
                // flushed the held launch at the dispatch entry above.
                if (rms_scale_pairs(dst)) {
                    auto f = ggml::gaudi::gaudi_build(
                        l, "ggml_rms_norm_scale_f32", { rms_scale_state.rows },
                        ggml::gaudi::raw(rms_scale_state.x, { rms_scale_state.k, rms_scale_state.rows, 0, 0, 0 }),
                        ggml::gaudi::raw(b, { rms_scale_state.k, 0, 0, 0, 0 }),
                        ggml::gaudi::in(ggml::gaudi::raw_va(rms_scale_state.eps_va, { 1, 0, 0, 0, 0 }, 4)),
                        ggml::gaudi::out(dst, { rms_scale_state.k, rms_scale_state.rows, 0, 0, 0 }));
                    f.n_tok               = rms_scale_state.n_tok;  // h1312 Round 2
                    rms_scale_state.armed = false;
                    return l.launch(f) == 0;
                }

                const bool mul_ok = desc_mul(l, a, b, dst, k, rows, bc);
                if (mul_ok) {
                    // h981: the shipped arm's half of the chain dump. No-op
                    // unless the chain dump is on and this is the gate MUL.
                    chain_dump_48(l, dst);
                }
                return mul_ok;
            }
        case GGML_OP_GLU:
            {
                // D7: ggml_swiglu_split -> silu(gate) * up in one launch. The
                // FFN is [gate/up MUL_MATs] -> SWIGLU -> [down MUL_MAT], so
                // claiming it merges two device segments and removes the
                // gate/up panel copy per layer.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if (a == nullptr || b == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t k    = (uint32_t) dst->ne[0];
                const uint32_t rows = (uint32_t) ggml_nrows(dst);

                return desc_swiglu(l, a, b, dst, k, rows);
            }
        case GGML_OP_RMS_NORM:
            {
                // D7: one work point per row. eps lives in op_params and TPC
                // kernels only see tensors, so it is uploaded once per value
                // into the fd's repack arena (ggml-gaudi scalar cache).
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                float eps = 0.0f;
                memcpy(&eps, dst->op_params, sizeof(eps));
                const uint64_t eps_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), eps);
                if (eps_va == 0) {
                    return false;
                }

                ggml::gaudi::gaudi_launch_desc d = {};

                // h1312 Round 2: the norm is the first node of every layer, so
                // it anchors the graph's token count (and the fused body built
                // at the following MUL/SCALE reuses it).
                const uint32_t norm_n_tok = token_hint(a);
                if (norm_n_tok != 0) {
                    g_graph_n_tok = norm_n_tok;
                }

                const bool contiguous = ggml_is_contiguous(a);
                if (contiguous) {
                    // shipped one-axis body: descriptor bytes unchanged
                    const uint32_t k    = (uint32_t) a->ne[0];
                    const uint32_t rows = (uint32_t) ggml_nrows(a);

                    d = desc_rms_norm(l, a, dst, eps_va, k, rows);
                } else {
                    d.tensors[1] = {
                        eps_va, { 1, 0, 0, 0, 0 },
                         4, {}
                    };
                    d.n_inputs         = 2;
                    d.n_outputs        = 1;
                    // h192: the strided prefill views (delta q/k conv, attn Q).
                    // The op gate admits only dim0-unit f32 with dims 1-2 the
                    // only strided axes; the body carries index space
                    // {ne1, ne2} and walks the tensor unit through ELEMENT
                    // strides {1, nb1/4, nb2/4}. The output is dense (the gate
                    // requires ggml_is_contiguous(dst)), so its strides stay 0
                    // and the launcher takes the FCD-derived make_tensor.
                    const uint32_t k   = (uint32_t) a->ne[0];
                    const uint32_t ne1 = (uint32_t) a->ne[1];
                    const uint32_t ne2 = (uint32_t) a->ne[2];

                    ggml::gaudi::gaudi_tensor_view in = gaudi_tensor_view(a, l.device_fd());
                    in.strides[0]                     = 1;
                    in.strides[1]                     = (uint32_t) (a->nb[1] / 4);
                    in.strides[2]                     = (uint32_t) (a->nb[2] / 4);

                    d.kernel_name    = "ggml_rms_norm_f32_strided";
                    d.index_space[0] = ne1;
                    d.index_space[1] = ne2;
                    d.index_space[2] = 1;
                    d.tensors[0]     = in;
                    d.tensors[2]     = {
                        gaudi_tensor_addr(dst, l.device_fd()), { k, ne1, ne2, 0, 0 },
                          4, {}
                    };
                    d.n_tok = norm_n_tok;
                }
                if (d.n_tok == 0) {
                    d.n_tok = norm_n_tok;
                }
                if (gdn_blk_try_hold(l, dst, d)) {
                    return true;
                }
                // L8 (h889): hold a qualifying contiguous norm for one node;
                // the next dispatch either fuses it with the rank-1 MUL or
                // releases this plain launch. The strided twin is refused (the
                // fused body is contiguous-only) and the mock/stub is refused
                // (it has no CPU implementation for the fused kernel).
                if (contiguous && rms_norm_scale_on() && l.real_device() && a->type == GGML_TYPE_F32 &&
                    dst->type == GGML_TYPE_F32) {
                    rms_scale_state        = rms_scale_pending{};
                    rms_scale_state.armed  = true;
                    rms_scale_state.d      = d;
                    rms_scale_state.x      = a;
                    rms_scale_state.dst    = dst;
                    rms_scale_state.eps_va = eps_va;
                    rms_scale_state.k      = (uint32_t) a->ne[0];
                    rms_scale_state.rows   = (uint32_t) ggml_nrows(a);
                    rms_scale_state.n_tok  = d.n_tok;  // h1312 Round 2
                    return true;
                }
                return l.launch(d) == 0;
            }
        case GGML_OP_SCALE:
            {
                // h1201: the scalar l2-norm fold. A SCALE that consumes the held
                // norm's output folds into that one launch: the fused body
                // (rms_norm_scale_f32) computes `(x*rsqrt(mean(x^2)+eps)) * w[k]`
                // with w[k]=s, which is bitwise the norm output times s. No added
                // launch (the separate ggml_scale_f32 and its d2h/h2d island
                // leave). rms_scale_pairs() already required the fold knob, the
                // same norm output, bias==0, contiguous in/out and the shape.
                if (rms_scale_pairs(dst)) {
                    const ggml_tensor * x = rms_scale_state.x;
                    const uint32_t      k = rms_scale_state.k;
                    float               s = 0.0f;
                    memcpy(&s, dst->op_params, sizeof(s));
                    const uint64_t w_va = rms_scale_const_ensure(state, l.device_fd(), k, s);
                    if (w_va == 0) {
                        return false;
                    }
                    auto f = ggml::gaudi::gaudi_build(
                        l, "ggml_rms_norm_scale_f32", { rms_scale_state.rows },
                        ggml::gaudi::raw(x, { k, rms_scale_state.rows, 0, 0, 0 }),
                        ggml::gaudi::in(ggml::gaudi::raw_va(w_va, { k, 0, 0, 0, 0 }, 4)),
                        ggml::gaudi::in(ggml::gaudi::raw_va(rms_scale_state.eps_va, { 1, 0, 0, 0, 0 }, 4)),
                        ggml::gaudi::out(dst, { k, rms_scale_state.rows, 0, 0, 0 }));
                    f.n_tok               = rms_scale_state.n_tok;  // h1312 Round 2
                    rms_scale_state.armed = false;
                    return l.launch(f) == 0;
                }
                // qwen3.5 hybrid ladder: dst = src * s over a flattened {N}.
                // The factor rides op_params and goes through the same
                // session-cached 4-byte device word as RMS_NORM's eps. One
                // work item per 64 f32 lanes (add_f32's geometry).
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                float s = 0.0f;
                memcpy(&s, dst->op_params, sizeof(s));
                float bias = 0.0f;
                memcpy(&bias, dst->op_params + 1, sizeof(bias));  // int32 array: index, not bytes
                if (bias != 0.0f) {
                    return false;                                 // ggml_scale_bias: the kernel has no add
                }
                const uint64_t s_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), s);
                if (s_va == 0) {
                    return false;
                }
                const uint64_t n = (uint64_t) ggml_nelements(dst);

                // h1443: the exact-SCALE decode claim (GGML_GAUDI_CLAIM_SCALE_DECODE,
                // default ON, `=0` off). With the knob on, the admitted
                // nodes (gaudi-scale-decode-gate.h) run the bit-exact u32-bit
                // body; every other scale and the knob-off path keep the
                // shipped ggml_scale_f32 body unchanged.
                const char * kernel = ggml::gaudi::backend_knobs::instance().claim_scale_decode() ? "ggml_scale_f32_exact"
                                                                                                   : "ggml_scale_f32";
                return desc_scale(l, kernel, dst, a, s_va, n);
            }
        case GGML_OP_UNARY:
            {
                // qwen3.5 hybrid ladder: SILU / SIGMOID / SOFTPLUS, one ELF
                // per op (compile-time variant, no mode word in the kernel).
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                if (bias_sp_pairs(dst)) {
                    bias_state.stage  = bias_pending::sp;
                    bias_state.sp_dst = dst;
                    return true;
                }

                if (csu_hold.stage == 2 && csu_hold.expected_silu == dst && !csu_in_flush &&
                    ggml_get_unary_op(dst) == GGML_UNARY_OP_SILU &&
                    ggml::gaudi::conv_update_silu_form(dst) && l.real_device()) {
                    const int fd = l.device_fd();
                    const ggml_tensor * sx = csu_hold.ssm_node->src[0];
                    const ggml_tensor * cw = csu_hold.ssm_node->src[1];
                    const uint64_t v_va = sx != nullptr ? gaudi_tensor_addr(sx, fd) : 0;
                    const uint64_t w_va = cw != nullptr ? conv_weight_ensure(state, fd, cw) : 0;
                    const uint64_t d_va = conv_silu_dir_ensure(state, fd);
                    const uint64_t o_va = gaudi_tensor_addr(dst, fd);
                    const uint64_t st_va = csu_hold.cpy_node != nullptr ? gaudi_tensor_addr(csu_hold.cpy_node, fd) : 0;
                    const uint32_t ch = (uint32_t) dst->ne[0];
                    if (sx != nullptr && cw != nullptr && v_va != 0 && w_va != 0 && d_va != 0 && o_va != 0 &&
                        st_va != 0 && ch > 0 && ch == (uint32_t) sx->ne[1]) {
                        ggml::gaudi::gaudi_launch_desc f = {};
                        f.kernel_name    = "ggml_ssm_conv_silu_state_f32";
                        f.index_space[0] = (ch + 63) / 64;
                        f.index_space[1] = 1;
                        f.index_space[2] = 1;
                        f.n_tok          = 1;
                        f.tensors[0]     = { v_va,  { 4u * ch, 0, 0, 0, 0 }, 4, {} };
                        f.tensors[1]     = { w_va,  { 4u * ch, 0, 0, 0, 0 }, 4, {} };
                        f.tensors[2]     = { d_va,  { 2560, 0, 0, 0, 0 },     1, {} };
                        f.tensors[3]     = { o_va,  { ch, 0, 0, 0, 0 },       4, {} };
                        f.tensors[4]     = { st_va, { 3u * ch, 0, 0, 0, 0 },  4, {} };
                        f.n_inputs       = 3;
                        f.n_outputs      = 2;
                        csu_hold = {};
                        return l.launch(f) == 0;
                    }
                    if (!conv_csu_flush(l)) {
                        return false;
                    }
                }
                const char * kernel = nullptr;
                switch (ggml_get_unary_op(dst)) {
                    case GGML_UNARY_OP_SILU:
                        // h1485: with GGML_GAUDI_CONV_SILU on, the bit-exact
                        // body (kernels/silu_exact_f32_gaudi2.c, the ggml-cpu
                        // AVX2+FMA vec.h ggml_v_silu formula over every f32
                        // input) replaces the LUT-tanh unary body. The knob is
                        // read once in backend_knobs; the narrow claim
                        // predicate (gaudi-conv-update-claims.h
                        // conv_update_silu_form) is what admits a node at the
                        // scheduler, desc_unary is unchanged (same flat
                        // geometry, same hold path).
                        kernel = ggml::gaudi::backend_knobs::instance().conv_silu() ? "ggml_silu_exact_f32"
                                                                                     : "ggml_unary_silu";
                        break;
                    case GGML_UNARY_OP_SIGMOID:
                        // h1440 Item 2: with GGML_GAUDI_SIGMOID_EXACT on, the
                        // bit-exact body (kernels/sigmoid_exact_f32_gaudi2.c)
                        // replaces the LUT-tanh unary body. The knob is read
                        // once in backend_knobs; supports_op's shape gate
                        // (gaudi-sigmoid-exact-gate.h) is what admits a node
                        // at the scheduler. desc_unary is unchanged (same
                        // flat geometry, same hold path).
                        kernel = ggml::gaudi::backend_knobs::instance().sigmoid_exact() ? "ggml_sigmoid_exact_f32"
                                                                                         : "ggml_unary_sigmoid";
                        break;
                    case GGML_UNARY_OP_SOFTPLUS:
                        kernel = "ggml_unary_softplus";
                        break;
                    default:
                        return false;
                }
                const uint64_t n = (uint64_t) ggml_nelements(dst);

                return desc_unary(l, kernel, a, dst, n);
            }
        case GGML_OP_ROPE:
            {
                // P1b: NORMAL-mode f32 rope with the device-side cos/sin. The
                // per-pair inverse frequency (freq_base, freq_scale and the
                // rope_freqs factors folded together) is a host-built table
                // cached by content, so nothing transcendental runs per token.
                const ggml_tensor * a  = dst->src[0];  // {n_rot, n_head, n_tok}
                const ggml_tensor * b  = dst->src[1];  // pos, I32
                const ggml_tensor * f  = dst->src[2];  // optional freq factors
                const int           fd = l.device_fd();
                if (a == nullptr || b == nullptr || fd < 0) {
                    return false;
                }

                const int32_t * op     = (const int32_t *) dst->op_params;
                const int       n_dims = op[1];
                float           freq_base, freq_scale, attn_factor;
                memcpy(&freq_base, op + 5, sizeof(float));
                memcpy(&freq_scale, op + 6, sizeof(float));
                memcpy(&attn_factor, op + 8, sizeof(float));

                std::vector<float> factors;
                if (!rope_factors_read(fd, f, n_dims, factors)) {
                    return false;
                }
                const uint64_t tab_va = rope_table_ensure(state, fd, n_dims, freq_base, freq_scale,
                                                          f != nullptr ? factors.data() : nullptr);
                const uint64_t af_va  = ggml::gaudi::gaudi_scalar_f32(state, fd, attn_factor);
                const uint64_t dir_va = rope_dir_ensure(state, fd);
                if (tab_va == 0 || af_va == 0 || dir_va == 0) {
                    return false;
                }

                return desc_rope(l, a, b, dst, tab_va, af_va, dir_va, n_dims);
            }
        case GGML_OP_GET_ROWS:
            {
                // h20: the delta-net tower's gather — dst[r, t] = table[r, idx[t]].
                // src[0] is the table (device-resident), src[1] the i32 row
                // indices, which llama keeps on the host: P1a pins that buffer
                // and the descriptor carries the driver VA, so the kernel reads
                // it in place. The row is data-dependent, so the table
                // descriptor's row axis is the whole plane.
                const ggml_tensor * table = dst->src[0];
                const ggml_tensor * idx   = dst->src[1];
                if (table == nullptr || idx == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t nc = (uint32_t) dst->ne[0];
                const uint32_t nr = (uint32_t) idx->ne[0];

                ggml::gaudi::gaudi_launch_desc d = {};
                d.kernel_name                    = "ggml_get_rows_f32";
                d.index_space[0]                 = (nc + 63) / 64;
                d.index_space[1]                 = nr;  // output rows
                // h1312 Round 2: a gather over >1 index is a multi-token launch
                // (the token embedding); a single-index gather is the
                // recurrent-state read, whose plane is {N, 1} at every token
                // count, so it carries the graph's count instead.
                if (nr > 1) {
                    g_graph_n_tok = nr;
                    d.n_tok       = nr;
                } else {
                    d.n_tok = g_graph_n_tok;
                }
                d.tensors[0]      = gaudi_tensor_view(table, l.device_fd());
                // the table may be a view with a padded row stride (the op-gate
                // `vs0` cases): the descriptor's dim1 stride must then carry
                // it, or the gather reads the wrong rows
                const uint32_t es = (uint32_t) ggml_element_size(table);
                if (table->nb[1] != (size_t) nc * es) {
                    d.tensors[0].strides[1] = (uint32_t) (table->nb[1] / es);
                }
                d.tensors[1] = {
                    gaudi_tensor_addr(idx, l.device_fd()), { nr, 0, 0, 0, 0 },
                      4, {}
                };
                d.tensors[2] = gaudi_tensor_view(dst, l.device_fd());
                d.n_inputs   = 2;
                d.n_outputs  = 1;
                return l.launch(d) == 0;
            }
        case GGML_OP_CPY:
            {
                // h21: flat f32 copy. The claim admits only operands that are
                // dense over the same element count (the delta-net's 3 MB state
                // write-back), so the copy is one 64-lane stream whatever the
                // tensors' ranks.
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const int      fd = l.device_fd();
                const uint64_t n  = (uint64_t) ggml_nelements(dst);

                // h42: the claim now admits the zero-element state CPY that a
                // single-sequence decode emits. graph_compute skips empty
                // nodes, but keep the dispatcher a no-op as well: dim0 would
                // be ceil(0/64) = 0, and a zero index space has bitten this
                // project before.
                if (n == 0) {
                    return true;
                }

                // Fused conv+SiLU state chain: hold the store CPY when its immediate
                // next non-metadata node is a qualifying SSM_CONV on the same window.
                if (ggml::gaudi::backend_knobs::instance().csu_fused_active() && l.real_device() && !csu_in_flush &&
                    csu_hold.stage == 0 && ggml::gaudi::conv_update_state_cpy_form(dst)) {
                    const ggml_tensor * nx = state.next_node != nullptr ? state.next_node : nullptr;
                    const ggml_tensor * sx = a->view_src != nullptr ? a->view_src : a->src[0];
                    const uint64_t cpy_va = gaudi_tensor_addr(dst, fd);
                    const uint64_t st_va  = (sx != nullptr && sx->src[0] != nullptr) ? gaudi_tensor_addr(sx->src[0], fd) : 0;
                    if (nx != nullptr && nx->op == GGML_OP_SSM_CONV && sx != nullptr && nx->src[0] == sx &&
                        ggml::gaudi::conv_update_ssm_conv_form(nx) && nx->src[1] != nullptr &&
                        nx->src[0] != nullptr && nx->src[0]->src[0] != nullptr &&
                        cpy_va != 0 && cpy_va == st_va) {
                        csu_hold.stage         = 1;
                        csu_hold.state_ptr     = &state;
                        csu_hold.cpy_node      = dst;
                        csu_hold.ssm_node      = nullptr;
                        csu_hold.expected_ssm  = nx;
                        csu_hold.expected_silu = nullptr;
                        return true;
                    }
                }

                const uint32_t es = (uint32_t) ggml_element_size(a);

                // h42: the conv-state update. Source {K1, C, S} with a padded
                // row stride, destination the dense {K1*C, S} cache view; the
                // kernel walks both as 3-D tensors with explicit strides, one
                // 64-lane block along dim0 per work item (dim0 = K1 is short,
                // so the descriptor clips the load and the store is partial).
                if (!(ggml_is_contiguous(a) && ggml_is_contiguous(dst) && a->nb[0] == es && dst->nb[0] == es)) {
                    const uint32_t k1 = (uint32_t) a->ne[0];
                    const uint32_t c  = (uint32_t) a->ne[1];
                    const uint32_t s  = (uint32_t) a->ne[2];

                    // h299/h347: the packed decode-form conv copy, DEFAULT ON
                    // (h347). The default body is the h341-exact SQZ form and
                    // the h344 e2e paid +4.17 % t/s under -nkvo 0. a->nb[1] ==
                    // 4*es means the concat's dim0 is exactly K1+1 (one new
                    // token), and the view must start one element in (s_idx = 1)
                    // on the dense 3C-row cache. Prefill (T > 1), the offset-0
                    // rollback copies and bailingmoe3's 3-D {3,C,S} cache view
                    // (per-seq stride 9C) all fail the gate and take the
                    // current-strided arm unchanged. The literal "0" is the
                    // same-binary opt-out: env_on treats "0" as ON, so this
                    // needs the d4_on() lambda form.
                    const bool cpy_packed = ops_knobs::instance().cpy_packed();
                    if (cpy_packed && k1 == 3 && (c % 16) == 0 && a->nb[1] == (size_t) 4 * es &&
                        a->view_src != nullptr && (const char *) a->data == (const char *) a->view_src->data + es &&
                        dst->ne[0] == (int64_t) k1 * c && dst->ne[1] == (int64_t) s && dst->ne[2] == 1 &&
                        dst->nb[1] == (size_t) k1 * c * es) {
                        return desc_copy_packed(l, a, dst, k1, c, s, es);
                    }

                    ggml::gaudi::gaudi_launch_desc d = {};
                    d.kernel_name                    = "ggml_copy_f32";
                    d.index_space[0]                 = (k1 + 63) / 64;
                    d.index_space[1]                 = c;
                    d.index_space[2]                 = s;
                    // h1312 Round 2: the conv-state plane is {K1, C, n_seqs};
                    // another state copy, so carry the graph's token count.
                    d.n_tok                          = g_graph_n_tok;

                    d.tensors[0] = gaudi_tensor_view(a, fd);
                    d.tensors[1] = gaudi_tensor_view(dst, fd);
                    for (int i = 0; i < 2; i++) {
                        d.tensors[i].dims[0]    = k1;
                        d.tensors[i].dims[1]    = c;
                        d.tensors[i].dims[2]    = s > 1 ? s : 0;
                        d.tensors[i].strides[0] = 1;
                    }
                    d.tensors[0].strides[1] = (uint32_t) (a->nb[1] / es);
                    d.tensors[1].strides[1] = k1;
                    if (s > 1) {
                        d.tensors[0].strides[2] = (uint32_t) (a->nb[2] / es);
                        d.tensors[1].strides[2] = k1 * c;
                    }
                    d.n_inputs  = 1;
                    d.n_outputs = 1;
                    return l.launch(d) == 0;
                }

                return desc_copy_flat(l, a, dst, n);
            }
        case GGML_OP_CONT:
            {
                const ggml_tensor * a = dst->src[0];
                if (a == nullptr || l.device_fd() < 0) {
                    return false;
                }
                // h1443 (h1431 port): the hyper-connection stream mean's
                // densify — a 2-D f32 view of a wider-row tensor copied to a
                // contiguous 2-D f32 tensor. Pure element copy through the
                // shipped copy_f32 body with explicit element strides, bit-
                // exact to the CPU reference. Same-shape 2-D source/dst; the
                // claim predicate (gaudi-cont-claim.h) admits only the decode
                // stream-mean width.
                if (a->ne[2] == 1 && a->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
                    dst->ne[0] == a->ne[0] && dst->ne[1] == a->ne[1]) {
                    return desc_copy_2d(l, a, dst);
                }
                // h1441: the attention gate's strided 3-D -> dense 2-D copy
                // (qwen4exp.cpp:1336-1340). Pure element copy through the
                // shipped copy_f32 body with explicit element strides; no
                // arithmetic, so bit-exact to the CPU cont.
                if (a->ne[2] != 1 || a->ne[3] != 1 || a->ne[0] <= 0 || a->ne[1] <= 0 ||
                    (int64_t) dst->ne[0] != a->ne[0] * a->ne[1] || dst->ne[1] != 1 || dst->ne[2] != 1 ||
                    dst->ne[3] != 1) {
                    return false;
                }
                return desc_copy_attn_gate(l, a, dst);
            }
        case GGML_OP_GATED_DELTA_NET:
            {
                // h21: the delta-net recurrence. src[0..5] are q, k, v, g,
                // beta, state; the op's output packs the per-token attn scores
                // first and the K state snapshots after them, so the two output
                // descriptors point into dst at the two offsets. q/k/v are
                // views of the conv output with padded rows: their head/token
                // strides are passed through, dim0 is dense.
                const ggml_tensor * q    = dst->src[0];
                const ggml_tensor * kk   = dst->src[1];
                const ggml_tensor * v    = dst->src[2];
                const ggml_tensor * g    = dst->src[3];
                const ggml_tensor * beta = dst->src[4];
                const ggml_tensor * st   = dst->src[5];
                const int           fd   = l.device_fd();
                if (q == nullptr || kk == nullptr || v == nullptr || g == nullptr || beta == nullptr || st == nullptr ||
                    fd < 0) {
                    return false;
                }
                int32_t snapshots = 1;
                memcpy(&snapshots, dst->op_params, sizeof(snapshots));
                if (snapshots != 1) {
                    return false;  // the kernel writes the final snapshot only
                }

                const uint32_t sv = (uint32_t) st->ne[0];
                const uint32_t hv = (uint32_t) v->ne[1];
                const uint32_t nt = (uint32_t) v->ne[2];
                const uint32_t es = 4;  // f32: the flat attn/state output views below

                ggml::gaudi::gaudi_launch_desc d       = {};
                // h139: A/B seam -- empty/unset selects the shipped 2-row body;
                // "ggml_gated_delta_net_f32_uj8" selects the unroll-8 ELF (the
                // loader strips the ggml_ prefix and appends _gaudi2.o, so this
                // resolves to kernels/gated_delta_net_f32_uj8_gaudi2.o). The
                // value is read once in the knob table; this sits on the
                // per-dispatch path.
                const char * const             gdn_env = ops_knobs::instance().gdn_kernel();
                // h401: the fused body's name selects the BLOCK's descriptor
                // (its operand order is q,k,v,beta,gate,s_in,invn,...), not
                // this launch's (q,k,v,g,beta,s_in,attn,s_out). Keep the
                // shipped body here so a refused block replays correctly.
                d.kernel_name                 = (gdn_env != nullptr && gdn_env[0] != '\0' && !gdn_fused_body()) ?
                                                    gdn_env :
                                                    "ggml_gated_delta_net_f32";
                // one item per (head, row block): the item-count curve is the
                // measured lever on this part (K27). Keep in sync with
                // GDN_ROW_BLOCKS in the kernel and GGML_GAUDI_GDN_ROW_BLOCKS
                // in the glue.
                //
                // h173: the SHIPPED body is GDN_ROW_BLOCKS 2 (the 4-row
                // x2-reduce body at two row blocks), so the unset/empty default
                // and the shipped name take hv * 2. The h139 uj8 body (and any
                // unrecognised name) falls through to 8; rb16 is the one
                // 16-block body. h1390 removed the other GDN probe bodies. A new block count must be named here. The
                // count is resolved once in the knob table, so this is a plain
                // member read with no per-dispatch lookup.
                const uint32_t gdn_row_blocks = ops_knobs::instance().gdn_row_blocks();
                d.index_space[0]              = hv * gdn_row_blocks;
                d.tensors[0]                  = gdn_blk_strided(q, sv, (uint32_t) q->ne[1], nt, fd);
                d.tensors[1]                  = gdn_blk_strided(kk, sv, (uint32_t) kk->ne[1], nt, fd);
                d.tensors[2]                  = gdn_blk_strided(v, sv, hv, nt, fd);
                d.tensors[3]                  = gdn_blk_strided(g, 1, hv, nt, fd);
                d.tensors[4]                  = gdn_blk_strided(beta, 1, hv, nt, fd);
                d.tensors[5]                  = gaudi_tensor_view(st, fd);
                // attn is declared FLAT {sv*hv*nt}: the kernel's scalar store
                // (v_f32_st_tnsr_partial) honours only dim0 of its address --
                // measured h41, every (h,t) collapsed onto h=0,t=0 with a 3-D
                // descriptor. Flat indexing is the same memory element.
                const uint64_t dst_va         = gaudi_tensor_addr(dst, fd);
                const uint64_t attn_sz        = (uint64_t) sv * hv * nt * es;
                d.tensors[6]                  = {
                    dst_va, { sv * hv * nt, 0, 0, 0, 0 },
                     es, {}
                };
                d.tensors[7] = {
                    dst_va + attn_sz, { sv, sv, hv, 0, 0 },
                       es, {}
                };
                for (int i = 0; i < 5; i++) {
                    d.tensors[i].device_addr = gaudi_tensor_addr(dst->src[i], fd);
                }
                d.n_inputs    = 6;
                d.n_outputs   = 2;
                // h1312 Round 2: the delta recurrence is a strict decode claim
                // (supports_op refuses nt != 1); carry the token axis.
                d.n_tok       = nt;
                g_graph_n_tok = nt;
                // h36 item 1: the block replaces this launch when every tower
                // operand resolved. It writes the same two dst areas, so the
                // state CPY downstream is unchanged; on refusal the held chain
                // is replayed and the shipped kernel runs.
                if (gdn_block_on() && gdn_blk.armed) {
                    gdn_blk.s_in = st;
                    gdn_blk.v    = v;
                    if (gdn_blk_fire(l, dst, d, state)) {
                        return true;
                    }
                    gdn_blk_replay(l);
                }
                return l.launch(d) == 0;
            }
        case GGML_OP_SET_ROWS:
            {
                // P1b: the KV-cache write. src[0] = the rows to store (f32),
                // src[1] = the i64 destination rows, and the op's *result* is
                // a view of the cache (src[2] == the cache tensor), so dst's
                // descriptor is the cache plane and the store is in place.
                // Under `-nkvo 1` that plane is host memory: P1a pins it and
                // the descriptor carries the driver VA, which is what lets the
                // write happen on the device without moving the cache.
                // Under `-nkvo 0` it is device memory (the VA already folds
                // the view offset), and a padded destination row (key | pooled
                // side by side) gets explicit strides in desc_set_rows.
                const ggml_tensor * rows = dst->src[0];
                const ggml_tensor * idx  = dst->src[1];
                if (rows == nullptr || idx == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const uint32_t nc = (uint32_t) dst->ne[0];
                const uint32_t nr = (uint32_t) rows->ne[1];

                // f16 stores are 128 elements wide (one converted f32 pair),
                // f32 stores are one 64-lane vector
                return desc_set_rows(l, dst, rows, idx, nc, nr);
            }
        case GGML_OP_FLASH_ATTN_EXT:
            {
                // P1c: the fused decode attention. q/k/v arrive as *views*: llama
                // permutes the cache to {DK, heads, n_kv} and keeps q as
                // {DK, 1, n_head}, while test-backend-ops can hand over the
                // transposed twins. The descriptors therefore carry element
                // strides from nb[] and the dims are normalized here to
                // {DK, n_head, 1} / {DK, n_head_kv, n_kv} / {DV, n_head, 1}, so
                // the kernel has exactly one layout to reason about.
                const ggml_tensor * q  = dst->src[0];
                const ggml_tensor * k  = dst->src[1];
                const ggml_tensor * v  = dst->src[2];
                const ggml_tensor * m  = dst->src[3];
                const int           fd = l.device_fd();
                if (q == nullptr || k == nullptr || v == nullptr || m == nullptr || fd < 0) {
                    return false;
                }
                // h1095: the fused FA body reads K/V as f16 lanes; there is no
                // quantized K/V read path here (README: "Open: ... quantized
                // K/V"), so claim FA only for f16 K/V. A q8_0 K/V then falls
                // back cleanly instead of being claimed and misread by the
                // f16-lane body.
                if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) {
                    return false;
                }
                float scale = 0.0f;
                memcpy(&scale, dst->op_params, sizeof(float));
                const uint64_t scale_va = ggml::gaudi::gaudi_scalar_f32(state, fd, scale);
                if (scale_va == 0) {
                    return false;
                }

                // element strides; when `swap` the 1/2 axes are exchanged.
                auto view = [fd](const ggml_tensor * t, bool swap) {
                    ggml::gaudi::gaudi_tensor_view out = gaudi_tensor_view(t, fd);
                    const uint32_t                 es  = (uint32_t) ggml_element_size(t);
                    // ggml tensors carry GGML_MAX_DIMS (4) strides; GAUDI_MAX_DIMS
                    // is 5, so reading t->nb[4] was one element past the array
                    for (int i = 0; i < GGML_MAX_DIMS; i++) {
                        out.strides[i] = (uint32_t) (t->nb[i] / es);
                    }
                    if (swap) {
                        std::swap(out.dims[1], out.dims[2]);
                        std::swap(out.strides[1], out.strides[2]);
                        // `gaudi_tensor_view` zeroes trailing extent-1 dims, and
                        // the swap can move such a zero onto an axis the kernel
                        // reads: a single KV head (nh == 1) presents k as
                        // {DK, n_kv, 1}, which trims to {DK, n_kv, 0} and swaps
                        // to {DK, 0, n_kv} — the kernel's NHK came out 0 and it
                        // divided by it (inf output). A zeroed dim is always an
                        // extent of 1, so restoring it is exact. (The caller
                        // then pins the axes it knows explicitly.)
                        if (out.dims[1] == 0) {
                            out.dims[1] = 1;
                        }
                        if (out.dims[2] == 0) {
                            out.dims[2] = 1;
                        }
                    }
                    return out;
                };

                // D8: which of q's dims 1/2 is the token axis. Mirrors the
                // claim in ggml-gaudi.cpp: the mask's row count when it is > 1,
                // else q's degenerate axis, else llama's {DK, n_tok, n_head}.
                const bool    q_tok1 = m->ne[1] > 1 ? (q->ne[1] == m->ne[1]) : q->ne[1] == 1 ? true : q->ne[2] != 1;
                const int64_t n_tok  = q_tok1 ? q->ne[1] : q->ne[2];
                const int64_t n_head = q_tok1 ? q->ne[2] : q->ne[1];
                const int64_t n_kv   = m->ne[0];

                // k/v: the rows axis is the one whose extent is the mask's
                // (llama permutes to {DK, heads, n_kv}, the test's kv_view twin
                // presents {DK, n_kv, heads}); we always hand the kernel
                // {DK, heads, n_kv}, so swap when rows sit in dim1
                const bool kv_swap = k->ne[1] == n_kv;
                const bool v_swap  = v->ne[1] == n_kv;

                ggml::gaudi::gaudi_launch_desc d              = {};
                // h109/h113: the FA body seam. The default is the stage-(b)
                // 2-chain ELF (h113's card A/B at dev d75670174: 1B Q8_0
                // -nkvo 0 tg16 87.69 -> 105.94 (+20.8 %) and reversed
                // 87.72 -> 105.69 (+20.5 %); 1B Q5_K_M +18.7 %; pp32 flat to
                // -2.4 % (arm-order bias); kv4096 dk64 107.8 -> 77.9 ns/row/head
                // and dk128/256 faster, FLASH_ATTN_EXT 26/26, determinism 8/8).
                // "ggml_flash_attn_ext_f32" selects the shipped LUT-exp body
                // and "..._cephes" the stage-(a) body, both kept as A/B
                // controls. Read once — this sits on the per-dispatch path.
                const char * const             fa_kernel_name = ops_knobs::instance().fa_kernel();
                d.kernel_name                                 = fa_kernel_name;
                // one work item per (q head, q token), flat (D8). The second
                // dim carries the token count: it is the launcher's prefill
                // hint (columns > 1 -> every TPC) even though the kernel walks
                // the flat item range.
                d.index_space[0]                              = (uint32_t) (n_head * n_tok);
                d.index_space[1]                              = (uint32_t) n_tok;
                // h1365: head-parallel decode fill. One work item per (q head,
                // q token) and the body slices start[0]..end[0] with direct
                // per-item stores, so at decode (n_tok == 1) one head per TPC
                // is exact. Without this the launcher's decode cap (16) and
                // its S13 items/8 floor would leave 24 heads on 3 TPCs; the
                // hint fills every TPC (clamped to the launcher's TPC count
                // and to the item count) and the stream flag exempts the
                // launch from the floor. Prefill (n_tok > 1) keeps the
                // launcher policy. GGML_GAUDI_FA_HEAD_PARALLEL=0 is the
                // same-binary A/B.
                if (n_tok == 1 && ops_knobs::instance().fa_head_parallel()) {
                    d.parts_hint        = (uint32_t) (n_head * n_tok);
                    d.items_are_streams = true;
                }
                // q / out normalized to {D, n_tok, n_head}; out is ggml's
                // {DV, q->ne[2], q->ne[1]}, so its axes are swapped exactly
                // when q's are not.
                d.tensors[0]                                  = view(q, !q_tok1);
                d.tensors[0].dims[0]                          = (uint32_t) q->ne[0];
                d.tensors[0].dims[1]                          = (uint32_t) n_tok;
                d.tensors[0].dims[2]                          = (uint32_t) n_head;
                d.tensors[1]                                  = view(k, kv_swap);
                d.tensors[1].dims[1]                          = (uint32_t) (k->ne[1] * k->ne[2] / n_kv);
                d.tensors[1].dims[2]                          = (uint32_t) n_kv;
                d.tensors[2]                                  = view(v, v_swap);
                d.tensors[2].dims[1]                          = (uint32_t) (v->ne[1] * v->ne[2] / n_kv);
                d.tensors[2].dims[2]                          = (uint32_t) n_kv;
                d.tensors[3]                                  = view(m, false);
                // the mask is {n_kv, n_tok}: one row per q token (the claim
                // rejects a broadcast mask on a token batch), so the token
                // stride is the tensor's own
                d.tensors[3].dims[0]                          = (uint32_t) n_kv;
                d.tensors[3].dims[1]                          = (uint32_t) n_tok;
                d.tensors[3].strides[1]                       = n_tok > 1 ? d.tensors[3].strides[1] : 0u;
                d.tensors[3].dims[2]                          = 0;
                d.tensors[3].strides[2]                       = 0;
                d.tensors[4]                                  = {
                    scale_va, { 1, 0, 0, 0, 0 },
                     4, {}
                };
                d.tensors[5]         = view(dst, q_tok1);
                d.tensors[5].dims[0] = (uint32_t) dst->ne[0];
                d.tensors[5].dims[1] = (uint32_t) n_tok;
                d.tensors[5].dims[2] = (uint32_t) n_head;
                d.n_inputs           = 5;
                d.n_outputs          = 1;
                // h1312 Round 2: the attention's q-token axis.
                d.n_tok              = (uint32_t) n_tok;
                g_graph_n_tok        = (uint32_t) n_tok;

                if (ops_knobs::instance().claim_trace()) {
                    // Dispatch-time half of the 2026-10-30 fault trace (h11
                    // item 0). supports_op runs before allocation, so the
                    // claim cannot bounds-check; here the buffer exists and
                    // the VA is resolved, which is the pair of facts that
                    // separates "the descriptor walks outside a faithful
                    // tensor" from "the mapping under it is short".
                    auto where = [](const ggml_tensor * t) {
                        const bool host = t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
                        return t->buffer == nullptr ? "none" : host ? "host" : "dev";
                    };
                    auto dump = [&](const char * tag, const ggml_tensor * t,
                                    const ggml::gaudi::gaudi_tensor_view & tv) {
                        const size_t bsize  = t->buffer != nullptr ? ggml_backend_buffer_get_size(t->buffer) : 0;
                        const size_t off    = t->buffer != nullptr ?
                                                  (size_t) ((const char *) t->data -
                                                         (const char *) ggml_backend_buffer_get_base(t->buffer)) :
                                                  0;
                        const size_t extent = (size_t) (t->ne[1] - 1) * t->nb[1] + (size_t) (t->ne[2] - 1) * t->nb[2] +
                                              (size_t) t->ne[0] * t->nb[0];
                        GGML_LOG_INFO(
                            "ggml-gaudi: fattn dispatch %s: %s buf %zu off %zu nbytes %zu extent %zu "
                            "data %p va 0x%llx view=%d | desc dims %u %u %u strides %u %u %u es %u\n",
                            tag, where(t), bsize, off, ggml_nbytes(t), extent, t->data,
                            (unsigned long long) tv.device_addr, (int) (t->view_src != nullptr), tv.dims[0], tv.dims[1],
                            tv.dims[2], tv.strides[0], tv.strides[1], tv.strides[2], tv.element_size);
                    };
                    dump("q", q, d.tensors[0]);
                    dump("k", k, d.tensors[1]);
                    dump("v", v, d.tensors[2]);
                    dump("m", m, d.tensors[3]);
                    dump("out", dst, d.tensors[5]);
                    GGML_LOG_INFO(
                        "ggml-gaudi: fattn dispatch: index_space %u %u ntok %lld tok_dim1 %d "
                        "kv_swap %d v_swap %d scale 0x%llx\n",
                        d.index_space[0], d.index_space[1], (long long) n_tok, (int) q_tok1, (int) kv_swap,
                        (int) v_swap, (unsigned long long) scale_va);
                }

                return l.launch(d) == 0;
            }
        case GGML_OP_MUL_MAT:
            // Moved out of the switch: see gaudi_compute_mul_mat above.
            return gaudi_compute_mul_mat(l, dst, state, /*moe_slice=*/false);
        case GGML_OP_MUL_MAT_ID:
            // h1407: MoE candidate A (host grouping, per-expert dense routes).
            return gaudi_compute_mul_mat_id(l, dst, state);
        case GGML_OP_ADD_ID:
            return gaudi_compute_add_id(l, dst, state);
        case GGML_OP_SSM_CONV:
            {
                // h1180: depthwise 1-D conv, f32, d_conv == 4 (the supports_op
                // branch fixes the tap count). One work item per 16-channel
                // block; dim1 is the sequence. The kernel walks the tokens
                // internally, so the index space does not depend on n_t.
                const ggml_tensor * sx = dst->src[0];
                const ggml_tensor * c  = dst->src[1];
                if (sx == nullptr || c == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const int fd = l.device_fd();
                // h1479 L3: the decode conv-update claim (GGML_GAUDI_CONV_UPDATE,
                // default OFF). The update body (kernels/ssm_conv_update_f32_gaudi2.c)
                // reads the concatenated window that the claimed CONCAT wrote
                // (sx, contiguous {4*ch}) and a device copy of the weight
                // ({4*ch}), and rewrites the conv-state row view (sx->src[0],
                // contiguous {3*ch}, slot 0 = the row itself, one sequence)
                // with the same [h1, h2, x] bytes the graph's own store wrote.
                // The 64-lane loads walk contiguous elements (a stride only
                // scales the coordinate offset), so the body keeps the
                // 16-channels-per-vector tile and transposes with the f32
                // shuffle under the card rule: the compaction and the state
                // gather are each TWO disjoint-lane shuffles summed together,
                // driven by the 1536-byte host direction table
                // (gaudi-conv-update-dirs.h: r1, r2, cA, cB, snA, snB).
                // 5 op operands (v, weight, dir_tab, out, state_wr) + 3 sync
                // records = 8 of the 12 GAUDI_MAX_TENSORS slots. NOTHING IS
                // ELIDED: the claimed CONCAT and the state store always run
                // their normal bodies, so a graph whose weight or consumer
                // does not qualify (or a rollback-split store) is unaffected --
                // only this SSM_CONV dispatch switches on the predicate. Launch
                // order is graph order: conv update -> recurrence (GDN) ->
                // state write (the GDN new-state CPY).
                if (csu_hold.stage == 1 && csu_hold.expected_ssm == dst && !csu_in_flush) {
                    // Held store CPY pairs with this SSM_CONV; hold SSM_CONV too and
                    // release both with SILU in one fused launch.
                    const ggml_tensor * nx = state.next_node != nullptr ? state.next_node : nullptr;
                    if (nx != nullptr && nx != dst && nx->op == GGML_OP_UNARY &&
                        nx->src[0] == dst && ggml::gaudi::conv_update_silu_form(nx)) {
                        csu_hold.stage         = 2;
                        csu_hold.ssm_node      = dst;
                        csu_hold.expected_silu = nx;
                        return true;
                    }
                    // SILU did not follow in this split or form mismatch: release held CPY now.
                    if (!conv_csu_flush(l)) {
                        return false;
                    }
                }
                if (ggml::gaudi::backend_knobs::instance().csu_fused_active() && l.real_device() && !csu_in_flush &&
                    csu_hold.stage == 0 && ggml::gaudi::conv_update_ssm_conv_form(dst) &&
                    state.next_node != nullptr && state.next_node->op == GGML_OP_UNARY &&
                    state.next_node->src[0] == dst && ggml::gaudi::conv_update_silu_form(state.next_node)) {
                    // SSM_CONV without a held CPY before it: cannot absorb state CPY safely; do not hold.
                }
                if (ggml::gaudi::backend_knobs::instance().conv_update() &&
                    ggml::gaudi::conv_update_ssm_conv_form(dst)) {
                    const ggml_tensor * st = sx->src[0];            // conv-state row {3, ch, 1}
                    const uint64_t      v_va = gaudi_tensor_addr(sx, fd);
                    const uint64_t      w_va = conv_weight_ensure(state, fd, c);
                    const uint64_t      d_va = conv_dir_ensure(state, fd);
                    const uint64_t      o_va = gaudi_tensor_addr(dst, fd);
                    const uint64_t      st_va = gaudi_tensor_addr(st, fd);
                    if (w_va == 0 || v_va == 0 || d_va == 0 || o_va == 0 || st_va == 0) {
                        GGML_LOG_ERROR("ggml-gaudi: conv update: unavailable address "
                                       "(weight 0x%llx window 0x%llx dirs 0x%llx out 0x%llx state 0x%llx)\n",
                                       (unsigned long long) w_va, (unsigned long long) v_va,
                                       (unsigned long long) d_va, (unsigned long long) o_va,
                                       (unsigned long long) st_va);
                        return false;
                    }
                    const uint32_t ch = (uint32_t) dst->ne[0];
                    ggml::gaudi::gaudi_launch_desc d = {};
                    d.kernel_name    = "ggml_ssm_conv_update_f32";
                    d.index_space[0] = (ch + 63) / 64;
                    d.index_space[1] = 1;
                    d.index_space[2] = 1;
                    d.n_tok          = 1;
                    // contiguous flat descriptors: lane 4j+k = (channel c+j,
                    // tap k) of the {4, ch} window / weight; dir_tab is the
                    // 1536-byte shuffle direction table (es 1)
                    d.tensors[0]     = { v_va,   { 4u * ch, 0, 0, 0, 0 }, 4, {} };
                    d.tensors[1]     = { w_va,   { 4u * ch, 0, 0, 0, 0 }, 4, {} };
                    d.tensors[2]     = { d_va,   { 1536, 0, 0, 0, 0 }, 1, {} };
                    d.tensors[3]     = { o_va,   { ch, 0, 0, 0, 0 }, 4, {} };
                    d.tensors[4]     = { st_va,  { 3u * ch, 0, 0, 0, 0 }, 4, {} };
                    d.n_inputs       = 3;
                    d.n_outputs      = 2;
                    return l.launch(d) == 0;
                }
                const uint32_t d_inner = (uint32_t) dst->ne[0];
                const uint32_t n_s     = (uint32_t) dst->ne[2];

                ggml::gaudi::gaudi_launch_desc d = {};
                d.kernel_name                    = "ggml_ssm_conv_f32";
                d.index_space[0]                 = (d_inner + 7) / 8;
                d.index_space[1]                 = n_s;
                d.index_space[2]                 = 1;
                // h1312 Round 2: the body walks the tokens internally; the
                // launch is per-graph, so carry the graph's count (not claimed
                // in the two shipped decode graphs, but kept truthful).
                d.n_tok                          = g_graph_n_tok;
                d.tensors[0]                     = gaudi_tensor_view(sx, fd);
                d.tensors[1]                     = gaudi_tensor_view(c, fd);
                d.tensors[2]                     = gaudi_tensor_view(dst, fd);
                d.n_inputs                       = 2;
                d.n_outputs                      = 1;
                return l.launch(d) == 0;
            }
        case GGML_OP_CONCAT:
            {
                // h54: dim-0 row interleave, dense dim0 only. The claim admits
                // nb[0] == 4 on both sources: the tensor unit does not walk a
                // non-unit dim0 stride (gaudi-ops.cpp:50-52,
                // kernels/gemv_lanes_gaudi2.c:11-15), so the delta tower's
                // transposed qkv (dim0 stride = the whole 10 240-wide row at
                // prefill) is not claimable and stays on the CPU. Dims 1..4
                // keep explicit element strides so a padded row stride (the
                // conv-state view) still copies correctly.
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                if (a == nullptr || b == nullptr || l.device_fd() < 0) {
                    return false;
                }
                const int      fd = l.device_fd();
                const uint32_t es = 4;

                ggml::gaudi::gaudi_launch_desc d = {};
                d.kernel_name                    = "ggml_concat_f32";
                // h1312 Round 2: the concat is a whole-plane copy at any token
                // count; carry the graph's count (not claimed in the shipped
                // graphs, but kept truthful).
                d.n_tok                          = g_graph_n_tok;
                d.index_space[0]                 = (uint32_t) dst->ne[1];
                d.index_space[1]                 = (uint32_t) dst->ne[2];
                d.index_space[2]                 = (uint32_t) dst->ne[3];
                d.tensors[0]                     = gaudi_tensor_view_strided(a, fd, es);
                d.tensors[1]                     = gaudi_tensor_view_strided(b, fd, es);
                d.tensors[2]                     = gaudi_tensor_view(dst, fd);
                d.n_inputs                       = 2;
                d.n_outputs                      = 1;
                return l.launch(d) == 0;
            }
        case GGML_OP_FILL:
            {
                // h1187: the recurrent-state zero-init `ggml_fill_inplace(
                // state_zero, 0.0f)` that the post-merge graph emits (see
                // supports_op). The op's whole effect is a constant written
                // into dst, which in the in-place form shares memory with
                // src[0]. There is no TPC body, so use the buffer interface:
                //   c == 0.0f  -> memset_tensor's staged zero h2d (device) or
                //                 host memset — the 27B's only case;
                //   c != 0.0f  -> one filled host staging buffer -> set_tensor.
                // The bit pattern matches the CPU reference
                // (ggml_compute_forward_fill_f32/_f16): memset 0 is +0.0f for
                // both dtypes, and an f16 value rounds through
                // ggml_fp32_to_fp16, so the fill is exact and the delta state
                // it zeroes is bit-identical.
                const size_t nbytes = ggml_nbytes(dst);
                if (nbytes == 0) {
                    return true;  // zero-sized view: the graph's documented no-op
                }
                float c;
                memcpy(&c, dst->op_params, sizeof(c));
                if (c == 0.0f) {
                    ggml_backend_tensor_memset(dst, 0, 0, nbytes);
                    return true;
                }
                std::vector<uint8_t> staging(nbytes);
                if (dst->type == GGML_TYPE_F32) {
                    float * p = reinterpret_cast<float *>(staging.data());
                    for (size_t i = 0; i < nbytes / sizeof(float); i++) {
                        p[i] = c;
                    }
                } else {  // F16, the only other dtype supports_op admits
                    const ggml_fp16_t h = ggml_fp32_to_fp16(c);
                    ggml_fp16_t *     p = reinterpret_cast<ggml_fp16_t *>(staging.data());
                    for (size_t i = 0; i < nbytes / sizeof(ggml_fp16_t); i++) {
                        p[i] = h;
                    }
                }
                ggml_backend_tensor_set(dst, staging.data(), 0, nbytes);
                return true;
            }
        case GGML_OP_DSV4_HC_POST:
            {
                // h1441: the fused hyper-connection combine. The claim
                // predicate (gaudi-h1441-claims.h) already proved F32, comb ==
                // nullptr, the exact shape contract and dense operands; keep
                // the dispatch defensive on src presence and device.
                const ggml_tensor * x        = dst->src[0];
                const ggml_tensor * residual = dst->src[1];
                const ggml_tensor * post     = dst->src[2];
                if (x == nullptr || residual == nullptr || post == nullptr || dst->src[3] != nullptr ||
                    l.device_fd() < 0) {
                    return false;
                }
                if (dst->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
                    post->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !ggml_is_contiguous(residual) ||
                    !ggml_is_contiguous(post) || !ggml_is_contiguous(dst)) {
                    return false;
                }
                return desc_hc_post(l, dst);
            }
        case GGML_OP_SUM_ROWS:
            {
                // h1451 Stage A: the MoE router's row sum [8,1] -> [1,1] with
                // the exact binary64 accumulator emulation
                // (kernels/sum_rows_f32_exact_gaudi2.c). The shared predicate
                // (gaudi-router-claim.h) admits only the model's decode shape;
                // the default-ON (`=0` off) knob is read once in backend_knobs.
                if (!ggml::gaudi::backend_knobs::instance().router_norm_exact() ||
                    ggml::gaudi::router_norm_claim_refusal(dst) != nullptr || l.device_fd() < 0) {
                    return false;
                }
                const ggml_tensor * a = dst->src[0];
                auto d = ggml::gaudi::gaudi_build(l, "ggml_sum_rows_f32_exact", { 1 },
                                                  ggml::gaudi::in(ggml::gaudi::flat(a)),
                                                  ggml::gaudi::out(ggml::gaudi::flat(dst)));
                d.n_tok = token_hint(a);
                return l.launch(d) == 0;
            }
        case GGML_OP_CLAMP:
            {
                // h1451 Stage A: the router's [1,1] clamp, min = 2^-14 and
                // max = +inf as session-cached scalar words (the same
                // gaudi_scalar_f32 cache RMS_NORM's eps and SCALE's factor
                // use). Exact raw-u32 body (kernels/clamp_f32_exact_gaudi2.c).
                if (!ggml::gaudi::backend_knobs::instance().router_norm_exact() ||
                    ggml::gaudi::router_norm_claim_refusal(dst) != nullptr || l.device_fd() < 0) {
                    return false;
                }
                const ggml_tensor * a = dst->src[0];
                float mn = 0.0f;
                float mx = 0.0f;
                memcpy(&mn, dst->op_params, sizeof(mn));
                memcpy(&mx, dst->op_params + 1, sizeof(mx));
                const uint64_t mn_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), mn);
                const uint64_t mx_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), mx);
                if (mn_va == 0 || mx_va == 0) {
                    return false;
                }
                const uint32_t n = (uint32_t) ggml_nelements(dst);
                auto d = ggml::gaudi::gaudi_build(
                    l, "ggml_clamp_f32_exact", { (n + 63) / 64 }, ggml::gaudi::in(ggml::gaudi::flat(a)),
                    ggml::gaudi::in(ggml::gaudi::raw_va(mn_va, { 1, 0, 0, 0, 0 }, 4)),
                    ggml::gaudi::in(ggml::gaudi::raw_va(mx_va, { 1, 0, 0, 0, 0 }, 4)),
                    ggml::gaudi::out(ggml::gaudi::flat(dst)));
                d.n_tok = token_hint(a);
                return l.launch(d) == 0;
            }
        case GGML_OP_DIV:
            {
                // h1451 Stage B: the absorbed router chain head. graph_compute
                // set the chain context because this DIV's SUM_ROWS -> CLAMP
                // chain was recognised and both upstream nodes were skipped;
                // launch the fused exact kernel reading the SUM_ROWS source
                // with the CLAMP node's bounds. Every runtime check here also
                // held in the plan; a mismatch refuses rather than running the
                // plain divide (sum_rows/clamp already skipped).
                if (state.router_chain_clamp != nullptr || state.router_chain_weights != nullptr) {
                    const ggml_tensor * w = state.router_chain_weights;
                    const ggml_tensor * c = state.router_chain_clamp;
                    if (!ggml::gaudi::router_norm_fused_armed() || w == nullptr || c == nullptr ||
                        dst->op != GGML_OP_DIV || dst->src[0] != w || dst->src[1] != c ||
                        ggml::gaudi::router_div_refusal(dst) != nullptr ||
                        ggml::gaudi::router_clamp_refusal(c) != nullptr || l.device_fd() < 0) {
                        return false;
                    }
                    float mn = 0.0f;
                    float mx = 0.0f;
                    memcpy(&mn, c->op_params, sizeof(mn));
                    memcpy(&mx, c->op_params + 1, sizeof(mx));
                    const uint64_t mn_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), mn);
                    const uint64_t mx_va = ggml::gaudi::gaudi_scalar_f32(state, l.device_fd(), mx);
                    if (mn_va == 0 || mx_va == 0) {
                        return false;
                    }
                    // One work item: the router weights are exactly {8,1} and
                    // the kernel writes lanes 0..7 of the DIV destination.
                    auto d = ggml::gaudi::gaudi_build(
                        l, "ggml_router_norm_f32_exact", { 1 }, ggml::gaudi::in(ggml::gaudi::flat(w)),
                        ggml::gaudi::in(ggml::gaudi::raw_va(mn_va, { 1, 0, 0, 0, 0 }, 4)),
                        ggml::gaudi::in(ggml::gaudi::raw_va(mx_va, { 1, 0, 0, 0, 0 }, 4)),
                        ggml::gaudi::out(ggml::gaudi::flat(dst)));
                    d.n_tok = token_hint(w);
                    return l.launch(d) == 0;
                }
                // h1451 Stage A: the router's [8,1] / [1,1] broadcast divide
                // with the exact integer quotient (kernels/div_f32_exact_gaudi2.c).
                if (!ggml::gaudi::backend_knobs::instance().router_norm_exact() ||
                    ggml::gaudi::router_norm_claim_refusal(dst) != nullptr || l.device_fd() < 0) {
                    return false;
                }
                const ggml_tensor * a = dst->src[0];
                const ggml_tensor * b = dst->src[1];
                const uint32_t n = (uint32_t) ggml_nelements(dst);
                auto d = ggml::gaudi::gaudi_build(
                    l, "ggml_div_f32_exact", { (n + 63) / 64 }, ggml::gaudi::in(ggml::gaudi::flat(a)),
                    ggml::gaudi::in(ggml::gaudi::flat(b)), ggml::gaudi::out(ggml::gaudi::flat(dst)));
                d.n_tok = token_hint(a);
                return l.launch(d) == 0;
            }
        default:
            return false;
    }
}
