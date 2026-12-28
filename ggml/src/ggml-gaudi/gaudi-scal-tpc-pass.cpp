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

// gaudi-scal-tpc-pass.cpp — see gaudi-scal-tpc-pass.h.

#include "gaudi-scal-tpc-pass.h"
#include "gaudi-scal-pass-knobs.h"  // h1327: the scal-pass knobs, read once per process
#include "gaudi-session-knobs.h"    // h1466: GGML_GAUDI_ARC_DEBUG (read once)

#include "gaudi-ecb-list.h"
#include "gaudi-hlthunk-session.h"  // h1317: the per-fd scal shim + copy transport
#include "gaudi-mme-desc.h"  // detail::mme_sob_read — the backend-linked SOB read
#include "gaudi-ops.h"       // knob_getenv (the list-home control)
#include "gaudi-qids.h"
#include "gaudi-scal-stream.h"
#include "gaudi-scal-sync.h"  // h1337 Item 3: smsync::mon_addr / mon_reg (the one-time arming)

#include "vendor/scal/gaudi2_stream_pkts.h"

#include "ggml-impl.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ggml::gaudi {

namespace {

bool refuse(std::string * err, const char * what) {
    if (err != nullptr) {
        *err = what;
    }
    GGML_LOG_ERROR("ggml-gaudi: scal-tpc-pass: %s\n", what);
    return false;
}

// Format + refuse. Keeps every out-of-contract message named and distinct.
template <typename... Args>
bool refusef(std::string * err, const char * fmt, Args... args) {
    char msg[320];
    if constexpr (sizeof...(Args) == 0) {
        std::snprintf(msg, sizeof(msg), "%s", fmt);
    } else {
        std::snprintf(msg, sizeof(msg), fmt, args...);
    }
    return refuse(err, msg);
}


// One steady-clock bucket: how many samples, their sum, the largest. The summed
// buckets are printed at exit; `count` is kept so a caller can tell a bucket
// that never ran from one that summed to zero.
struct scal_pass_timing_bucket {
    uint64_t count  = 0;
    double   sum_us = 0.0;
    double   max_us = 0.0;
};

struct scal_pass_timing_state {
    scal_pass_timing_bucket build;
    scal_pass_timing_bucket stage;
    scal_pass_timing_bucket submit;
    scal_pass_timing_bucket wait_prev;
    // h1331: the host time around the unit, so the gap between two launches
    // splits. prep: the launcher, from the wait for the previous pass
    // returning to the unit call. unit: the whole scal_tpc_pass_submit call.
    // tail: the launcher, from the unit returning to the pass row's stamp.
    scal_pass_timing_bucket prep;
    scal_pass_timing_bucket unit;
    scal_pass_timing_bucket tail;
    uint64_t                passes   = 0;
    uint64_t                programs = 0;
};

scal_pass_timing_state g_scal_pass_timing;

double scal_pass_elapsed_us(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

void scal_pass_timing_add(scal_pass_timing_bucket * b, double us) {
    b->count++;
    b->sum_us += us;
    if (us > b->max_us) {
        b->max_us = us;
    }
}

constexpr uint32_t kRecipeIndex = RECIPE_IDX_PATCHING;  // 0; index 6 faults (§11.200)
constexpr uint32_t kDescSizeMax = 0x1FFF;               // STATIC_DESC_V2's 13-bit field
// h1317 Item 29: the static descriptor's broadcast engine tag (CPU_INDEX_ALL,
// gaudi-ecb-list.h:87; gaudi-launch.h:127). Every engine of the group runs the
// CB; valid only when the whole pass names ONE engine (the one-partition guard
// in scal_tpc_pass_build).
constexpr uint32_t kCpuIndexAll = 0xFE;
// The 256-B static list's own descriptor budget (4 B LIST_SIZE + 8 B per
// descriptor + 4 B switch NOP + 4 B filler = 252 <= 256). Under the `split`
// rounding a list never carries more than the 24 TPC engines (a repeated engine
// starts a new list), so this bound is unreachable there; under `merge` a list
// is cut exactly at it. Keep the fixed stack array at the hard ceiling.
constexpr uint32_t kMaxDescsPerList = ecb::MAX_STATIC_DESCS_2CHUNK;  // 30

}  // namespace

bool scal_tpc_pass_build(const scal_pass_chunk * chunks, size_t n, const scal_pass_build_opts & o, uint8_t * list_area,
                         uint32_t list_area_bytes, uint32_t list_area_core_addr, uint8_t * program,
                         uint32_t program_capacity, scal_tpc_pass_plan * plan, std::string * err) {
    if (plan != nullptr) {
        *plan = scal_tpc_pass_plan{};
    }
    if (n == 0 || chunks == nullptr) {
        return refuse(err, "empty chunk array");
    }
    if (list_area == nullptr || program == nullptr) {
        return refuse(err, "null list area or program buffer");
    }
    if ((list_area_core_addr & 0xFFu) != 0) {
        return refusef(err, "list area core address 0x%x is not 256-byte aligned", list_area_core_addr);
    }
    if ((reinterpret_cast<uintptr_t>(program) & 3u) != 0) {
        return refuse(err, "program buffer is not dword aligned");
    }

    // ---- 1. validate every chunk before anything is built or submitted -----
    // The per-engine launch queue the descriptor targets is the linear TPC
    // index (0..23) — the inverse of gaudi2_tpc_qid, and the GROUP-LOCAL
    // cpu_index the card-proven bytes carry. NOT gaudi2_queue_to_arc_cpu(qid),
    // which returns the global ARC id 6..29.
    // h1464 A13: reuse the caller's builder scratch when supplied.
    scal_build_scratch      local_scratch;
    scal_build_scratch &    scratch = o.scratch != nullptr ? *o.scratch : local_scratch;
    std::vector<uint32_t> & tpc     = scratch.tpc;
    std::vector<uint32_t> & off     = scratch.off;
    tpc.assign(n, 0);
    off.assign(n, 0);
    uint32_t              engines = 0;  // bit mask of the distinct built engines
    for (size_t i = 0; i < n; i++) {
        const scal_pass_chunk & c = chunks[i];
        const uint32_t t = gaudi2_tpc_index_for_qid(c.qid);
        if (t == GAUDI2_TPC_INDEX_INVALID) {
            return refusef(err,
                           "chunk %zu: qid %u is not a stream-0 TPC launch queue (tpc index 0..23; the "
                           "isolated 25th TPC qid 44 is not in the group-local range)",
                           i, c.qid);
        }
        if (c.cb_size == 0) {
            return refusef(err, "chunk %zu: zero-length command buffer", i);
        }
        if (c.cb_size > kDescSizeMax) {
            return refusef(err, "chunk %zu: cb_size %u exceeds the 13-bit descriptor field (max %u)", i,
                           c.cb_size, kDescSizeMax);
        }
        if (c.cb_va < o.recipe_base_va) {
            return refusef(err,
                           "chunk %zu: cb_va 0x%llx is below recipe_base_va 0x%llx (the descriptor offset "
                           "would underflow)",
                           i, (unsigned long long) c.cb_va, (unsigned long long) o.recipe_base_va);
        }
        const uint64_t delta = c.cb_va - o.recipe_base_va;
        if (delta > 0xFFFFFFFFull || delta + c.cb_size > 0x100000000ull) {
            return refusef(err, "chunk %zu: offset 0x%llx (+ %u B) does not fit the descriptor's 32-bit field", i,
                           (unsigned long long) delta, c.cb_size);
        }
        tpc[i] = t;
        off[i] = (uint32_t) delta;
        engines |= 1u << t;
    }

    // h1317 Item 29: CPU_INDEX_ALL broadcasts a descriptor to every engine of
    // the group, so it is only valid when the pass names exactly ONE engine (a
    // one-partition pass). A multi-engine pass must keep its per-engine tags:
    // 24 engines must never each run a partition-specific command buffer.
    bool broadcast = o.cpu_all;
    if (broadcast) {
        uint32_t n_engines = 0;
        for (uint32_t m = engines; m != 0; m &= m - 1) {
            n_engines++;
        }
        if (n_engines != 1) {
            GGML_LOG_INFO("ggml-gaudi: scal-tpc-pass: GGML_GAUDI_SCAL_PASS_CPU_ALL not applied: the pass "
                          "names %u engines (CPU_INDEX_ALL is one-partition only); running unchanged\n",
                          n_engines);
            broadcast = false;
        }
    }

    // ---- h1337 Item 0/1, h1391: ONE program, K MME records ---------------
    // A pass that carries one or more MME dispatches builds ONE scheduler
    // program holding the TPC lists and one MME list pair per record (dynamic
    // shell + the two-engine static pair, 768 B each). It is the mixed form of
    // mme-code-research.md §11.206 `c1_sram`, reduced to one program:
    //
    //   UPDATE_RECIPE_BASE_V2 {MME, record 0 bases {0,2}}        24 B
    //   [per later record with a different base/index: 24 B at its anchor]
    //   UPDATE_RECIPE_BASE_V2 {TPC, base  0   }                  16 B
    //   sched NOP                                                 8 B
    //   ALLOC_BARRIER_V2 {MME, TPC}, target 30 (launch bracket)  12 B
    //   [resets of every record, then arm words of every record] 12 B each
    //   TPC dispatch(es) + one MME dispatch per record           12 B each
    //   DISPATCH_BARRIER {MME, TPC} (launch bracket)               8 B
    //
    // Record r's dispatch sits at its own `after_chunks` anchor: a list
    // boundary is forced at every anchor so the chunks a record's cast queued
    // before it land in earlier lists than its widen/trim. The dependency per
    // record is the h1337/h1364 chain: the record's own cast SOB, cast monitors,
    // MME SOB and MME monitor (disjoint objects per record, see gaudi-launch.h),
    // emitted as the record's reset/arm LBWs at the program head. For K=1 the
    // bytes are exactly the pre-h1391 program. h1394: a K=2 pass marked
    // GAUDI_MME_REQ_CUMULATIVE instead shares one cast SOB 0x401 / one MME SOB
    // 0x400 with 2 resets + 6 arms = 8 LBW = 96 B (record 0 carries the resets
    // and its three arms, record 1 its three arms); the budget becomes
    // 48 + 96 + 12*(n_tpc_lists + 2) <= 256, i.e. n_tpc_lists <= 7. K>1 must
    // still fit the one 256-B scheduler chunk or the builder refuses by name;
    // the per-record disjoint two-strip program is 264 B and refuses (fallback:
    // gaudi_launcher_strip_per_pass_flush in gaudi-launch.h). The TPC-only path
    // never reaches this block, so its bytes are unchanged.
    // ---- h1410: grouped multi-program MME pass (one program per record) ----
    // A MUL_MAT_ID op batches its per-expert MME chunks into ONE pass: each
    // record owns a contiguous slice of the pass TPC chunk list
    // [prog_first, prog_last) and gets its own self-contained 256-B scheduler
    // program (its own disjoint SOB pair + monitor id bank, so programs may be
    // queued back-to-back without a barrier between them). The legacy K=1 and
    // K=2 strip paths (prog_last == 0) keep the single-program code below byte
    // for byte.
    if (!o.mmes.empty() && o.mmes.size() > 1 && o.mmes[0].prog_last > o.mmes[0].prog_first) {
        const uint32_t k_mme = (uint32_t) o.mmes.size();
        if (k_mme > SCAL_PASS_MAX_PROGRAMS) {
            return refusef(err, "grouped mme pass: %u records exceed the %u-program cap", k_mme,
                           SCAL_PASS_MAX_PROGRAMS);
        }
        if (o.rounding != scal_pass_rounding::split) {
            return refuse(err, "grouped mme pass supports the split rounding only");
        }
        const scal_pass_bracket bracket =
            o.bracket != scal_pass_bracket::none
                ? o.bracket
                : (o.barrier_bracket ? scal_pass_bracket::dispatch : scal_pass_bracket::none);
        if (bracket == scal_pass_bracket::dispatch) {
            return refuse(err, "grouped mme pass does not support the per-dispatch bracket (use none or launch)");
        }
        const bool     launch_bracket = bracket == scal_pass_bracket::launch;
        const uint32_t launch_extra_bytes =
            launch_bracket ? (SCAL_PASS_ALLOC_BARRIER_BYTES + SCAL_PASS_MME_DISPATCH_BARRIER_BYTES) : 0u;
        const uint32_t tpc_update_bytes = o.skip_recipe_base_update ? 0u : SCAL_PASS_UPDATE_BYTES;

        uint32_t prev_last = 0;
        for (uint32_t r = 0; r < k_mme; r++) {
            const scal_pass_mme & m = o.mmes[r];
            if (m.static_chunks != 2 || m.cb_size == 0 || m.recipe_base_va == 0 || m.recipe_base_index > 7) {
                return refusef(err, "grouped mme list %u: incomplete dispatch", r);
            }
            if (m.prog_first != prev_last || m.prog_last <= m.prog_first || m.prog_last > n) {
                return refusef(err, "grouped mme list %u: chunk range [%u,%u) is not contiguous (prev %u, n %zu)",
                               r, m.prog_first, m.prog_last, prev_last, n);
            }
            if (m.after_chunks < m.prog_first || m.after_chunks >= m.prog_last) {
                return refusef(err, "grouped mme list %u: anchor %u is outside its range [%u,%u)", r,
                               m.after_chunks, m.prog_first, m.prog_last);
            }
            if (m.n_reset > scal_pass_mme::mme_max_lbw || m.n_arm > scal_pass_mme::mme_max_lbw ||
                m.n_mon > scal_pass_mme::mme_max_mon) {
                return refusef(err, "grouped mme list %u: too many LBW writes/monitors", r);
            }
            if ((m.mme_req & ~GAUDI_MME_REQ_KNOWN_MASK) != 0) {
                return refusef(err, "grouped mme list %u: unknown requirement bits 0x%x", r, m.mme_req);
            }
            if ((m.mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0) {
                return refuse(err, "grouped mme pass does not support the cumulative chain");
            }
            prev_last = m.prog_last;
        }
        if (prev_last != n) {
            return refusef(err, "grouped mme pass: programs cover %u of %zu chunks", prev_last, n);
        }

        uint32_t area_used = 0, prog_used = 0, list_total = 0, desc_total = 0, max_prog = 0;
        for (uint32_t r = 0; r < k_mme; r++) {
            const scal_pass_mme & m   = o.mmes[r];
            const uint32_t        lo  = m.prog_first;
            const uint32_t        hi  = m.prog_last;
            const uint32_t        n_p = hi - lo;
            const uint32_t        anchor_local = m.after_chunks - lo;
            std::vector<uint32_t> & list_of = scratch.list_of_a;
            list_of.assign(n_p, 0);
            uint32_t              nl = 0, mask = 0;
            for (uint32_t i = 0; i < n_p; i++) {
                const uint32_t idx  = lo + i;
                const uint32_t bit  = 1u << tpc[idx];
                const bool     anch = i != 0 && i == anchor_local;
                if (i != 0 && ((mask & bit) != 0 || anch)) {
                    nl++;
                    mask = 0;
                }
                list_of[i] = nl;
                mask |= bit;
            }
            const uint32_t n_lists_p    = n_p == 0 ? 0 : list_of[n_p - 1] + 1;
            const uint32_t anchor_list  = anchor_local < n_p ? list_of[anchor_local] : n_lists_p;
            const uint64_t lbw_bytes    = (uint64_t) (m.n_reset + m.n_arm) * SCAL_PASS_LBW_WRITE_BYTES;
            const uint64_t prog_bytes_p = (uint64_t) SCAL_PASS_MME_UPDATE_BYTES + (uint64_t) tpc_update_bytes +
                                          (uint64_t) SCAL_PASS_NOP_BYTES + (uint64_t) launch_extra_bytes + lbw_bytes +
                                          (uint64_t) SCAL_PASS_DISPATCH_BYTES * (uint64_t) (n_lists_p + 1);
            if (prog_bytes_p > SCAL_PASS_PROGRAM_LIMIT) {
                return refusef(err,
                               "grouped mme list %u: %u TPC lists + 1 MME + %u LBW -> program %llu B exceeds the %u-B "
                               "chunk", r, n_lists_p, m.n_reset + m.n_arm, (unsigned long long) prog_bytes_p,
                               SCAL_PASS_PROGRAM_LIMIT);
            }
            const uint64_t area_p = (uint64_t) n_lists_p * SCAL_PASS_LIST_PAIR_BYTES + SCAL_PASS_MME_PAIR_BYTES;
            if (area_used + area_p > list_area_bytes) {
                return refusef(err, "grouped mme list %u: needs %llu B of list area (have %u B)", r,
                               (unsigned long long) (area_used + area_p), list_area_bytes);
            }
            if (prog_used + prog_bytes_p > program_capacity) {
                return refusef(err, "grouped mme pass: program %u does not fit the %u-B buffer", r, program_capacity);
            }

            // Build this program TPC lists and MME pair.
            const uint32_t area_off = area_used;
            for (uint32_t l = 0; l < n_lists_p; l++) {
                uint8_t * dyn  = list_area + (size_t) area_off + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES;
                uint8_t * stat = dyn + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
                if (ecb::build_dynamic_ecb_list_2chunk(dyn, SCAL_PASS_LIST_PAIR_BYTES) == 0) {
                    return refusef(err, "grouped mme list %u: dynamic list %u build failed", r, l);
                }
                ecb::static_desc descs[kMaxDescsPerList];
                uint32_t         nd = 0;
                for (uint32_t i = 0; i < n_p; i++) {
                    if (list_of[i] != l) {
                        continue;
                    }
                    if (nd == kMaxDescsPerList) {
                        return refusef(err, "grouped mme list %u: list %u exceeds %u descriptors", r, l,
                                       kMaxDescsPerList);
                    }
                    const uint32_t idx = lo + i;
                    descs[nd++]        = ecb::static_desc{ chunks[idx].cb_size, kRecipeIndex, off[idx], tpc[idx] };
                }
                const uint32_t stat_bytes =
                    o.list_end == scal_pass_list_end::switch_cq
                        ? ecb::build_static_ecb_list_2chunk(stat, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, descs, nd,
                                                            ecb::kStaticDescV2Fw)
                        : ecb::build_static_ecb_list_2chunk_padend(stat, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, descs, nd,
                                                                   ecb::kStaticDescV2Fw);
                if (stat_bytes == 0) {
                    return refusef(err, "grouped mme list %u: static list %u build failed", r, l);
                }
                desc_total += nd;
            }
            uint8_t * mme_pair = list_area + (size_t) area_off + (size_t) n_lists_p * SCAL_PASS_LIST_PAIR_BYTES;
            if (ecb::build_dynamic_ecb_list_2chunk(mme_pair, SCAL_PASS_MME_PAIR_BYTES) == 0 ||
                ecb::build_static_pair_2chunk(mme_pair + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                              SCAL_PASS_MME_PAIR_BYTES - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, m.cb_size,
                                              m.recipe_base_index, m.cb_va_offset, ecb::kStaticDescV2Fw) == 0) {
                return refusef(err, "grouped mme list %u: MME list pair build failed", r);
            }

            // Emit the program.
            uint8_t * prog = program + prog_used;
            uint32_t  w    = 0;
            {
                const uint64_t base     = m.recipe_base_va;
                const uint64_t addrs[2] = { base, base };
                const uint8_t  idx[2]   = { (uint8_t) m.recipe_base_index, (uint8_t) RECIPE_IDX_DYNAMIC };
                const uint8_t  grp[1]   = { (uint8_t) SCHED_GROUP_MME_COMPUTE };
                if (sched_write_update_recipe_base(prog + w, addrs, idx, 2, 1, grp) != SCAL_PASS_MME_UPDATE_BYTES) {
                    return refusef(err, "grouped mme list %u: MME recipe-base update build failed", r);
                }
                w += SCAL_PASS_MME_UPDATE_BYTES;
            }
            if (!o.skip_recipe_base_update) {
                const uint64_t base   = o.recipe_base_va;
                const uint8_t  idx[1] = { (uint8_t) kRecipeIndex };
                const uint8_t  grp[1] = { (uint8_t) SCHED_GROUP_TPC_COMPUTE };
                if (sched_write_update_recipe_base(prog + w, &base, idx, 1, 1, grp) != SCAL_PASS_UPDATE_BYTES) {
                    return refusef(err, "grouped mme list %u: TPC recipe-base update build failed", r);
                }
                w += SCAL_PASS_UPDATE_BYTES;
            }
            {
                const uint32_t nop = sched_nop_word(1);
                const uint32_t z   = 0;
                std::memcpy(prog + w, &nop, 4);
                std::memcpy(prog + w + 4, &z, 4);
                w += SCAL_PASS_NOP_BYTES;
            }
            if (launch_bracket) {
                ecb::alloc_barrier ab{};
                ab.comp_group_index      = 0;
                ab.target_value          = SCAL_PASS_MME_BARRIER_TARGET;
                ab.rel_so_set            = 1;
                ab.allocate_so_set       = 1;
                ab.num_engine_group_type = 2;
                ab.engine_group_type[0]  = (uint8_t) SCHED_GROUP_MME_COMPUTE;
                ab.engine_group_type[1]  = (uint8_t) SCHED_GROUP_TPC_COMPUTE;
                ab.degrade_mcid_count    = 1;
                ab.discard_mcid_count    = 0;
                if (ecb::build_alloc_barrier_v2(prog + w, program_capacity - (prog_used + w), ab) !=
                    SCAL_PASS_ALLOC_BARRIER_BYTES) {
                    return refuse(err, "grouped mme: alloc barrier build failed");
                }
                w += SCAL_PASS_ALLOC_BARRIER_BYTES;
            }
            for (uint32_t i = 0; i < m.n_reset; i++) {
                const uint32_t nb = ecb::sched_write_lbw(prog + w, program_capacity - (prog_used + w), m.reset[i].addr,
                                                         m.reset[i].val);
                if (nb != SCAL_PASS_LBW_WRITE_BYTES) {
                    return refuse(err, "grouped mme: object-reset LBW build failed");
                }
                w += nb;
            }
            for (uint32_t i = 0; i < m.n_arm; i++) {
                const uint32_t nb =
                    ecb::sched_write_lbw(prog + w, program_capacity - (prog_used + w), m.arm[i].addr, m.arm[i].val);
                if (nb != SCAL_PASS_LBW_WRITE_BYTES) {
                    return refuse(err, "grouped mme: monitor re-arm LBW build failed");
                }
                w += nb;
            }
            const uint32_t mme_dyn_core =
                list_area_core_addr + area_off + n_lists_p * SCAL_PASS_LIST_PAIR_BYTES;
            auto emit_mme_dispatch = [&]() -> void {
                uint32_t * dw = reinterpret_cast<uint32_t *>(prog + w);
                dw[0] = sched_dispatch_ecb_list_word0(SCHED_GROUP_MME_COMPUTE, true, true, 0, false);
                dw[1] = sched_dispatch_ecb_list_word1(STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                                      m.eng_offset_chunks * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
                dw[2] = sched_dispatch_ecb_list_word2_hi24(mme_dyn_core);
                w += SCAL_PASS_DISPATCH_BYTES;
            };
            for (uint32_t l = 0; l < n_lists_p; l++) {
                if (anchor_list == l) {
                    emit_mme_dispatch();
                }
                const uint32_t dyn_core = list_area_core_addr + area_off + l * SCAL_PASS_LIST_PAIR_BYTES;
                uint32_t *     dw       = reinterpret_cast<uint32_t *>(prog + w);
                dw[0] = sched_dispatch_ecb_list_word0(SCHED_GROUP_TPC_COMPUTE, true, true, 0, false);
                dw[1] = sched_dispatch_ecb_list_word1(STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, 0);
                dw[2] = sched_dispatch_ecb_list_word2_hi24(dyn_core);
                w += SCAL_PASS_DISPATCH_BYTES;
            }
            if (anchor_list == n_lists_p) {
                emit_mme_dispatch();
            }
            if (launch_bracket) {
                ecb::dispatch_barrier db{};
                db.watchdog              = 0;
                db.num_engine_group_type = 2;
                db.engine_group_type[0]  = (uint8_t) SCHED_GROUP_MME_COMPUTE;
                db.engine_group_type[1]  = (uint8_t) SCHED_GROUP_TPC_COMPUTE;
                if (ecb::build_dispatch_barrier(prog + w, program_capacity - (prog_used + w), db) !=
                    SCAL_PASS_MME_DISPATCH_BARRIER_BYTES) {
                    return refuse(err, "grouped mme: dispatch barrier build failed");
                }
                w += SCAL_PASS_MME_DISPATCH_BARRIER_BYTES;
            }
            if ((uint64_t) w != prog_bytes_p) {
                return refusef(err, "grouped mme list %u: program size mismatch (%u built, %llu planned)", r, w,
                               (unsigned long long) prog_bytes_p);
            }
            if (plan != nullptr) {
                plan->program_offset[r]     = prog_used;
                plan->program_size[r]       = w;
                plan->program_dispatches[r] = n_lists_p + 1;
            }
            if (w > max_prog) {
                max_prog = w;
            }
            prog_used += w;
            area_used += (uint32_t) area_p;
            list_total += n_lists_p;
        }
        if (plan != nullptr) {
            uint32_t n_engines = 0;
            for (uint32_t m = engines; m != 0; m &= m - 1) {
                n_engines++;
            }
            plan->n_lists                 = list_total + k_mme;
            plan->n_descriptors           = desc_total;
            plan->n_engines               = n_engines;
            plan->program_bytes           = prog_used;
            plan->area_bytes              = area_used;
            plan->list_home               = o.list_home;
            plan->staged_bytes            = 0;
            plan->list_end                = o.list_end;
            plan->bracket                 = bracket;
            plan->skip_recipe_base_update = o.skip_recipe_base_update;
            plan->n_programs              = k_mme;
            plan->max_program_bytes       = max_prog;
        }
        return true;
    }

    if (!o.mmes.empty()) {
        const uint32_t k_mme = (uint32_t) o.mmes.size();
        for (uint32_t r = 0; r < k_mme; r++) {
            const scal_pass_mme & m = o.mmes[r];
            if (m.static_chunks != 2 || m.cb_size == 0 || m.recipe_base_va == 0 || m.recipe_base_index > 7) {
                if (k_mme == 1) {
                    return refuse(err,
                                  "mme list: incomplete dispatch (needs 2 static chunks, a CB size, a recipe base and "
                                  "a 0..7 base index)");
                }
                return refusef(err,
                               "mme list %u: incomplete dispatch (needs 2 static chunks, a CB size, a recipe base and "
                               "a 0..7 base index)",
                               r);
            }
            if (m.after_chunks > n) {
                if (k_mme == 1) {
                    return refusef(err, "mme list: anchor %u is past the pass's %zu chunks", m.after_chunks, n);
                }
                return refusef(err, "mme list %u: anchor %u is past the pass's %zu chunks", r, m.after_chunks, n);
            }
            if (m.n_reset > scal_pass_mme::mme_max_lbw || m.n_arm > scal_pass_mme::mme_max_lbw ||
                m.n_mon > scal_pass_mme::mme_max_mon) {
                return refusef(err, "mme list %u: too many LBW writes/monitors (max %u LBW, %u monitors)", r,
                               scal_pass_mme::mme_max_lbw, scal_pass_mme::mme_max_mon);
            }
            if ((m.mme_req & ~GAUDI_MME_REQ_KNOWN_MASK) != 0) {
                return refusef(err, "mme list %u: unknown requirement bits 0x%x", r, m.mme_req);
            }
            if (r > 0 && m.after_chunks < o.mmes[r - 1].after_chunks) {
                return refusef(err, "mme list %u: anchors are not in non-decreasing order (%u after %u)", r,
                               m.after_chunks, o.mmes[r - 1].after_chunks);
            }
        }
        // h1394: the cumulative-SOB chain is a K=2 pass-level property. Every
        // record must carry the flag and there must be exactly two: the
        // cumulative geometry has three monitors per record (six total, the
        // two armings fit 256 B) and the target math is the K=2 prefix sum.
        {
            const bool any_cum = (o.mmes[0].mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0u;
            for (uint32_t r = 1; r < k_mme; r++) {
                if (((o.mmes[r].mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0u) != any_cum) {
                    return refuse(err, "mme list: records mix cumulative and disjoint chains");
                }
            }
            if (any_cum && k_mme != 2) {
                return refuse(err, "mme list: the cumulative-SOB chain needs exactly 2 records");
            }
        }
        if (o.rounding != scal_pass_rounding::split) {
            return refuse(err, "mme list: the merged program supports the split rounding only");
        }

        // Grouping: today's split rule, plus a forced list boundary exactly at
        // every record's anchor. The chunk at an anchor (the first chunk queued
        // after that MME) always opens a new list, even when its engine did not
        // repeat.
        std::vector<uint32_t> & list_of = scratch.list_of_b;
        list_of.assign(n, 0);
        {
            uint32_t nl   = 0;
            uint32_t mask = 0;
            for (size_t i = 0; i < n; i++) {
                const uint32_t bit = 1u << tpc[i];
                bool           anchor = false;
                if (i != 0) {
                    for (uint32_t r = 0; r < k_mme; r++) {
                        if (o.mmes[r].after_chunks == i) {
                            anchor = true;
                            break;
                        }
                    }
                }
                if (i != 0 && ((mask & bit) != 0 || anchor)) {
                    nl++;
                    mask = 0;
                }
                list_of[i] = nl;
                mask |= bit;
            }
        }
        const uint32_t        n_tpc_lists = n == 0 ? 0 : list_of[n - 1] + 1;
        std::vector<uint32_t> anchor_list(k_mme);
        for (uint32_t r = 0; r < k_mme; r++) {
            anchor_list[r] =
                o.mmes[r].after_chunks < n ? list_of[o.mmes[r].after_chunks] : n_tpc_lists;
        }

        // h1337 leg 4: the merged branch honours the caller's bracket exactly as
        // the TPC-only path does. `none` (the pass default) is barrier-less: the
        // MME recipe base, the TPC recipe base, the sched NOP and one 12-B
        // dispatch per list (72 B for one TPC list + one MME list). `launch`
        // keeps the 92-B form (one ALLOC_BARRIER_V2 over {MME,TPC} target 30, then
        // one DISPATCH_BARRIER). `dispatch` is refused by name for a merged pass.
        const scal_pass_bracket bracket =
            o.bracket != scal_pass_bracket::none
                ? o.bracket
                : (o.barrier_bracket ? scal_pass_bracket::dispatch : scal_pass_bracket::none);
        if (bracket == scal_pass_bracket::dispatch) {
            return refuse(err,
                          "mme list: the merged program does not support the per-dispatch bracket (use none or "
                          "launch)");
        }
        const bool     launch_bracket = bracket == scal_pass_bracket::launch;
        const uint32_t launch_extra_bytes =
            launch_bracket ? (SCAL_PASS_ALLOC_BARRIER_BYTES + SCAL_PASS_MME_DISPATCH_BARRIER_BYTES) : 0u;

        const uint32_t tpc_update_bytes = o.skip_recipe_base_update ? 0u : SCAL_PASS_UPDATE_BYTES;
        // h1391: how many MME recipe-base updates the program carries beyond the
        // header's one? Every record whose base/index differs from the active one
        // gets its own update immediately before its dispatch.
        uint32_t mme_updates = 1;
        {
            uint64_t active_base = o.mmes[0].recipe_base_va;
            uint32_t active_idx  = o.mmes[0].recipe_base_index;
            for (uint32_t r = 1; r < k_mme; r++) {
                if (o.mmes[r].recipe_base_va != active_base || o.mmes[r].recipe_base_index != active_idx) {
                    mme_updates++;
                    active_base = o.mmes[r].recipe_base_va;
                    active_idx  = o.mmes[r].recipe_base_index;
                }
            }
        }
        const uint32_t extra_mme_updates      = mme_updates - 1u;
        const uint64_t extra_mme_update_bytes = (uint64_t) extra_mme_updates * SCAL_PASS_MME_UPDATE_BYTES;
        // h1337 Item 3: the per-op LBW writes (object resets, then arm words) sit
        // after the header (and the launch's alloc barrier when bracketed) and
        // before every dispatch. h1391: one record's resets/arms per record, all
        // resets then all arms (record order) so K=1 is byte-identical.
        uint64_t lbw_bytes = 0;
        for (uint32_t r = 0; r < k_mme; r++) {
            lbw_bytes += (uint64_t) (o.mmes[r].n_reset + o.mmes[r].n_arm) * SCAL_PASS_LBW_WRITE_BYTES;
        }
        const uint64_t prog_bytes =
            (uint64_t) SCAL_PASS_MME_UPDATE_BYTES + extra_mme_update_bytes + (uint64_t) tpc_update_bytes +
            (uint64_t) SCAL_PASS_NOP_BYTES + (uint64_t) launch_extra_bytes + lbw_bytes +
            (uint64_t) SCAL_PASS_DISPATCH_BYTES * ((uint64_t) n_tpc_lists + k_mme);
        if (prog_bytes > SCAL_PASS_PROGRAM_LIMIT) {
            const uint64_t fixed =
                (uint64_t) SCAL_PASS_MME_UPDATE_BYTES + extra_mme_update_bytes + (uint64_t) tpc_update_bytes +
                (uint64_t) SCAL_PASS_NOP_BYTES + (uint64_t) launch_extra_bytes + lbw_bytes;
            const uint64_t max_disp =
                SCAL_PASS_PROGRAM_LIMIT > fixed
                    ? ((uint64_t) SCAL_PASS_PROGRAM_LIMIT - fixed) / SCAL_PASS_DISPATCH_BYTES
                    : 0;
            if (k_mme == 1) {
                const uint64_t lbw1 = (uint64_t) (o.mmes[0].n_reset + o.mmes[0].n_arm);
                return refusef(err,
                               "mme list: %u TPC lists + 1 MME dispatch + %llu LBW -> scheduler program %llu B exceeds "
                               "one %u-B chunk (at most %llu dispatches; a program that spans two chunks faults the "
                               "card)",
                               n_tpc_lists, (unsigned long long) lbw1, (unsigned long long) prog_bytes,
                               SCAL_PASS_PROGRAM_LIMIT, (unsigned long long) max_disp);
            }
            return refusef(err,
                           "mme list: %u TPC lists + %u MME dispatches + %llu LBW + %u extra recipe-base update(s) -> "
                           "scheduler program %llu B exceeds one %u-B chunk (at most %llu dispatches; a program that "
                           "spans two chunks faults the card)",
                           n_tpc_lists, k_mme, (unsigned long long) (lbw_bytes / SCAL_PASS_LBW_WRITE_BYTES),
                           extra_mme_updates, (unsigned long long) prog_bytes, SCAL_PASS_PROGRAM_LIMIT,
                           (unsigned long long) max_disp);
        }
        if (prog_bytes > program_capacity) {
            return refusef(err, "mme list: scheduler program %llu B does not fit the caller's %u-B buffer",
                           (unsigned long long) prog_bytes, program_capacity);
        }
        const uint64_t area_bytes =
            (uint64_t) n_tpc_lists * SCAL_PASS_LIST_PAIR_BYTES + (uint64_t) k_mme * SCAL_PASS_MME_PAIR_BYTES;
        if (area_bytes > list_area_bytes) {
            if (k_mme == 1) {
                return refusef(err,
                               "mme list: %u TPC lists + the MME pair need %llu B but the list area holds %u B",
                               n_tpc_lists, (unsigned long long) area_bytes, list_area_bytes);
            }
            return refusef(err,
                           "mme list: %u TPC lists + %u MME pairs need %llu B but the list area holds %u B",
                           n_tpc_lists, k_mme, (unsigned long long) area_bytes, list_area_bytes);
        }

        // Build every TPC list (switch/pad end chosen by the caller's options).
        uint32_t desc_total = 0;
        for (uint32_t l = 0; l < n_tpc_lists; l++) {
            uint8_t * dyn  = list_area + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES;
            uint8_t * stat = dyn + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
            if (ecb::build_dynamic_ecb_list_2chunk(dyn, SCAL_PASS_LIST_PAIR_BYTES) == 0) {
                return refusef(err, "mme list %u: dynamic list build failed", l);
            }
            ecb::static_desc descs[kMaxDescsPerList];
            uint32_t         nd = 0;
            for (size_t i = 0; i < n; i++) {
                if (list_of[i] != l) {
                    continue;
                }
                if (nd == kMaxDescsPerList) {
                    return refusef(err, "mme list %u: more than %u descriptors (internal grouping fault)", l,
                                   kMaxDescsPerList);
                }
                descs[nd++] = ecb::static_desc{ chunks[i].cb_size, kRecipeIndex, off[i], tpc[i] };
            }
            // The TPC list's end is the one the caller's options name, exactly as
            // the TPC-only path selects it (switch_cq is the pass default; pad is
            // the A/B control). h1337: the merged branch must NOT hard-code the
            // padding end — the padding end froze the production TPC pass at pass
            // 7 (words that never publish, later passes that do not run) until the
            // switch end became the default (h1317 Items 25-31); the same
            // signature froze the merged arm at pass 6.
            const uint32_t stat_bytes =
                o.list_end == scal_pass_list_end::switch_cq
                    ? ecb::build_static_ecb_list_2chunk(stat, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, descs, nd,
                                                        ecb::kStaticDescV2Fw)
                    : ecb::build_static_ecb_list_2chunk_padend(stat, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, descs, nd,
                                                               ecb::kStaticDescV2Fw);
            if (stat_bytes == 0) {
                return refusef(err, "mme list %u: static list build failed (%u descriptors)", l, nd);
            }
            desc_total += nd;
        }
        // Each record's own MME list pair, past the TPC lists: a 256-B dynamic
        // shell and the two-engine static pair (chunk 0 -> base + cb_va_offset,
        // chunk 1 -> +0x400), exactly the standalone claim's
        // `build_static_pair_2chunk`.
        for (uint32_t r = 0; r < k_mme; r++) {
            const scal_pass_mme & m        = o.mmes[r];
            uint8_t *             mme_pair = list_area + (size_t) n_tpc_lists * SCAL_PASS_LIST_PAIR_BYTES +
                                 (size_t) r * SCAL_PASS_MME_PAIR_BYTES;
            if (ecb::build_dynamic_ecb_list_2chunk(mme_pair, SCAL_PASS_MME_PAIR_BYTES) == 0 ||
                ecb::build_static_pair_2chunk(mme_pair + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                              SCAL_PASS_MME_PAIR_BYTES - STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                              m.cb_size, m.recipe_base_index, m.cb_va_offset,
                                              ecb::kStaticDescV2Fw) == 0) {
                if (k_mme == 1) {
                    return refuse(err, "mme list: MME list pair build failed");
                }
                return refusef(err, "mme list %u: MME list pair build failed", r);
            }
        }

        // ---- emit the one program -------------------------------------------
        uint32_t w = 0;
        {
            const uint64_t base     = o.mmes[0].recipe_base_va;
            const uint64_t addrs[2] = { base, base };
            const uint8_t  idx[2]   = { (uint8_t) o.mmes[0].recipe_base_index, (uint8_t) RECIPE_IDX_DYNAMIC };
            const uint8_t  grp[1]   = { (uint8_t) SCHED_GROUP_MME_COMPUTE };
            if (sched_write_update_recipe_base(program + w, addrs, idx, 2, 1, grp) != SCAL_PASS_MME_UPDATE_BYTES) {
                return refuse(err, "mme list: MME recipe-base update build failed");
            }
            w += SCAL_PASS_MME_UPDATE_BYTES;
        }
        if (!o.skip_recipe_base_update) {
            const uint64_t base   = o.recipe_base_va;
            const uint8_t  idx[1] = { (uint8_t) kRecipeIndex };
            const uint8_t  grp[1] = { (uint8_t) SCHED_GROUP_TPC_COMPUTE };
            if (sched_write_update_recipe_base(program + w, &base, idx, 1, 1, grp) != SCAL_PASS_UPDATE_BYTES) {
                return refuse(err, "mme list: TPC recipe-base update build failed");
            }
            w += SCAL_PASS_UPDATE_BYTES;
        }
        {
            const uint32_t nop = sched_nop_word(1);
            const uint32_t z   = 0;
            std::memcpy(program + w, &nop, 4);
            std::memcpy(program + w + 4, &z, 4);
            w += SCAL_PASS_NOP_BYTES;
        }
        if (launch_bracket) {
            ecb::alloc_barrier ab{};
            ab.comp_group_index      = 0;  // compute_completion_queue0
            ab.target_value          = SCAL_PASS_MME_BARRIER_TARGET;  // 30 = 5 (MME) + 25 (TPC)
            ab.rel_so_set            = 1;  // vendor per-launch lifecycle
            ab.allocate_so_set       = 1;
            ab.num_engine_group_type = 2;
            ab.engine_group_type[0]  = (uint8_t) SCHED_GROUP_MME_COMPUTE;
            ab.engine_group_type[1]  = (uint8_t) SCHED_GROUP_TPC_COMPUTE;
            ab.degrade_mcid_count    = 1;
            ab.discard_mcid_count    = 0;
            if (ecb::build_alloc_barrier_v2(program + w, program_capacity - w, ab) != SCAL_PASS_ALLOC_BARRIER_BYTES) {
                return refuse(err, "mme list: alloc barrier build failed");
            }
            w += SCAL_PASS_ALLOC_BARRIER_BYTES;
        }
        // h1337 Item 3: object resets first (so the producer's +1 starts at 0),
        // then each monitor's arm word (re-armed every op — never assume it stays
        // armed after it fires). h1391: every record's resets, then every
        // record's arms, each in record order.
        for (uint32_t r = 0; r < k_mme; r++) {
            const scal_pass_mme & m = o.mmes[r];
            for (uint32_t i = 0; i < m.n_reset; i++) {
                const uint32_t nb =
                    ecb::sched_write_lbw(program + w, program_capacity - w, m.reset[i].addr, m.reset[i].val);
                if (nb != SCAL_PASS_LBW_WRITE_BYTES) {
                    return refuse(err, "mme list: object-reset LBW build failed");
                }
                w += nb;
            }
        }
        for (uint32_t r = 0; r < k_mme; r++) {
            const scal_pass_mme & m = o.mmes[r];
            for (uint32_t i = 0; i < m.n_arm; i++) {
                const uint32_t nb = ecb::sched_write_lbw(program + w, program_capacity - w, m.arm[i].addr, m.arm[i].val);
                if (nb != SCAL_PASS_LBW_WRITE_BYTES) {
                    return refuse(err, "mme list: monitor re-arm LBW build failed");
                }
                w += nb;
            }
        }
        uint64_t active_base = o.mmes[0].recipe_base_va;
        uint32_t active_idx  = o.mmes[0].recipe_base_index;
        const auto emit_record = [&](uint32_t r) -> bool {
            const scal_pass_mme & m = o.mmes[r];
            if (m.recipe_base_va != active_base || m.recipe_base_index != active_idx) {
                const uint64_t base     = m.recipe_base_va;
                const uint64_t addrs[2] = { base, base };
                const uint8_t  idx[2]   = { (uint8_t) m.recipe_base_index, (uint8_t) RECIPE_IDX_DYNAMIC };
                const uint8_t  grp[1]   = { (uint8_t) SCHED_GROUP_MME_COMPUTE };
                if (w + SCAL_PASS_MME_UPDATE_BYTES > program_capacity ||
                    sched_write_update_recipe_base(program + w, addrs, idx, 2, 1, grp) !=
                        SCAL_PASS_MME_UPDATE_BYTES) {
                    refuse(err, "mme list: MME recipe-base update build failed");
                    return false;
                }
                w += SCAL_PASS_MME_UPDATE_BYTES;
                active_base = m.recipe_base_va;
                active_idx  = m.recipe_base_index;
            }
            const uint32_t mme_dyn_core =
                list_area_core_addr + n_tpc_lists * SCAL_PASS_LIST_PAIR_BYTES + r * SCAL_PASS_MME_PAIR_BYTES;
            uint32_t * dw = reinterpret_cast<uint32_t *>(program + w);
            dw[0] = sched_dispatch_ecb_list_word0(SCHED_GROUP_MME_COMPUTE, /*ssc=*/true, /*sdc=*/true,
                                                  /*cmpt_stream_index=*/0, /*use_gc_nop=*/false);
            dw[1] = sched_dispatch_ecb_list_word1(STATIC_COMPUTE_ECB_LIST_BUFF_SIZE,
                                                  m.eng_offset_chunks * STATIC_COMPUTE_ECB_LIST_BUFF_SIZE);
            dw[2] = sched_dispatch_ecb_list_word2_hi24(mme_dyn_core);
            w += SCAL_PASS_DISPATCH_BYTES;
            return true;
        };
        for (uint32_t l = 0; l < n_tpc_lists; l++) {
            for (uint32_t r = 0; r < k_mme; r++) {
                if (anchor_list[r] == l) {
                    if (!emit_record(r)) {
                        return false;
                    }
                }
            }
            const uint32_t dyn_core = list_area_core_addr + l * SCAL_PASS_LIST_PAIR_BYTES;
            uint32_t *     dw       = reinterpret_cast<uint32_t *>(program + w);
            dw[0] = sched_dispatch_ecb_list_word0(SCHED_GROUP_TPC_COMPUTE, /*ssc=*/true, /*sdc=*/true,
                                                  /*cmpt_stream_index=*/0, /*use_gc_nop=*/false);
            dw[1] = sched_dispatch_ecb_list_word1(STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, /*eng_offset=*/0);
            dw[2] = sched_dispatch_ecb_list_word2_hi24(dyn_core);
            w += SCAL_PASS_DISPATCH_BYTES;
        }
        for (uint32_t r = 0; r < k_mme; r++) {
            if (anchor_list[r] == n_tpc_lists) {
                if (!emit_record(r)) {
                    return false;
                }
            }
        }
        if (launch_bracket) {
            ecb::dispatch_barrier db{};
            db.watchdog              = 0;  // TDR off
            db.num_engine_group_type = 2;
            db.engine_group_type[0]  = (uint8_t) SCHED_GROUP_MME_COMPUTE;
            db.engine_group_type[1]  = (uint8_t) SCHED_GROUP_TPC_COMPUTE;
            if (ecb::build_dispatch_barrier(program + w, program_capacity - w, db) !=
                SCAL_PASS_MME_DISPATCH_BARRIER_BYTES) {
                return refuse(err, "mme list: dispatch barrier build failed");
            }
            w += SCAL_PASS_MME_DISPATCH_BARRIER_BYTES;
        }
        if ((uint64_t) w != prog_bytes) {
            return refusef(err, "mme list: program size mismatch (%u built, %llu planned)", w,
                           (unsigned long long) prog_bytes);
        }
        if (plan != nullptr) {
            uint32_t n_engines = 0;
            for (uint32_t m = engines; m != 0; m &= m - 1) {
                n_engines++;
            }
            plan->n_lists               = n_tpc_lists + k_mme;  // dispatches (one per record)
            plan->n_descriptors         = desc_total;
            plan->n_engines             = n_engines;
            plan->program_bytes         = w;
            plan->area_bytes            = (uint32_t) area_bytes;
            plan->list_home             = o.list_home;
            plan->staged_bytes          = 0;
            plan->list_end              = o.list_end;
            plan->bracket               = bracket;
            plan->skip_recipe_base_update = o.skip_recipe_base_update;
            plan->n_programs            = 1;
            plan->max_program_bytes     = w;
            plan->program_offset[0]     = 0;
            plan->program_size[0]       = w;
            plan->program_dispatches[0] = n_tpc_lists + k_mme;
        }
        return true;
    }

    // ---- 2. group the chunks into per-launch lists -------------------------
    // LOAD-BEARING: the legacy chunk array is submitted in order and each
    // queue's FIFO gives that engine its chunks in array order. A scal list
    // carries at most one descriptor per engine under `split`, so a repeated
    // engine starts the next list. That reproduces, across the program-ordered
    // dispatches, exactly the per-engine order the array has today.
    //
    // h1331 (`merge`): segment-wise. A chunk the launcher flags BEGINS_ROUND
    // OPENS a segment: it starts a new list, and consecutive round-start chunks
    // share that list under today's engine-repeat rule among themselves. Every
    // non-wait chunk up to the next round-start chunk then goes into ONE list
    // for the segment, in array order, engine repeats allowed, cut only when a
    // list holds its kMaxDescsPerList budget (the next list continues in array
    // order). No chunk is ever MOVED: a list is a contiguous run of the array,
    // so the lists concatenated in order are 0..n-1. That is what makes the
    // merge safe on the product carrier, where the wait chunks sit BETWEEN ops
    // (the one-op carrier's wait-first array is simply the case where chunk 0
    // begins a round): an engine executes the descriptors of a list in order,
    // so its own chunks are still the array order, and each wait keeps its
    // place immediately before the chunks it was pushed to gate. The closer is
    // not flagged (it ENDS the pass), so it stays in the trailing merged list
    // after the publish chunks it waits on. `split` (the default) ignores the
    // flags entirely, so a flagged array builds today's lists byte for byte.
    std::vector<uint32_t> & list_of = scratch.list_of_c;
    list_of.assign(n, 0);
    {
        uint32_t n_lists = 0;
        if (o.rounding == scal_pass_rounding::merge) {
            uint32_t nl          = 0;      // list being filled
            uint32_t wait_mask   = 0;      // engines named in the current WAIT run's list
            bool     in_wait_run = false;  // the previous chunk began a round
            bool     list_open   = false;  // nl already holds a descriptor
            uint32_t nd          = 0;      // descriptors in the current merged list
            for (size_t i = 0; i < n; i++) {
                if ((chunks[i].flags & SCAL_PASS_CHUNK_BEGINS_ROUND) != 0) {
                    if (!in_wait_run) {
                        // a new segment opens a new list (unless this is chunk 0)
                        if (i != 0) {
                            nl++;
                        }
                        in_wait_run = true;
                        wait_mask   = 0;
                        list_open   = false;
                        nd          = 0;
                    }
                    const uint32_t bit = 1u << tpc[i];
                    if (list_open && (wait_mask & bit) != 0) {
                        nl++;  // today's repeat rule among the run's consecutive waits
                        wait_mask = 0;
                    }
                    list_of[i] = nl;
                    wait_mask |= bit;
                    list_open = true;
                } else {
                    if (in_wait_run) {
                        // the run ends: the segment's non-waits open their own list
                        nl++;
                        in_wait_run = false;
                        list_open   = false;
                        nd          = 0;
                    }
                    if (!list_open) {
                        list_open = true;
                        nd        = 0;
                    } else if (nd == kMaxDescsPerList) {
                        nl++;
                        nd = 0;
                    }
                    list_of[i] = nl;
                    nd++;
                }
            }
            n_lists = nl + 1;
        } else {
            uint32_t mask = 0;  // engines already named in the list being built
            uint32_t nl   = 0;
            for (size_t i = 0; i < n; i++) {
                const uint32_t bit = 1u << tpc[i];
                if ((mask & bit) != 0) {
                    nl++;
                    mask = 0;
                }
                list_of[i] = nl;
                mask |= bit;
            }
            n_lists = nl + 1;
        }

        // h1317 Item 26 / h1331: the bracket shape. `bracket` is the explicit
        // control and wins; `barrier_bracket` is the historical dispatch alias.
        // h1331: `launch` brackets the WHOLE program with ONE alloc/dispatch
        // barrier pair instead of bracketing every dispatch.
        const scal_pass_bracket bracket =
            o.bracket != scal_pass_bracket::none
                ? o.bracket
                : (o.barrier_bracket ? scal_pass_bracket::dispatch : scal_pass_bracket::none);
        const bool dispatch_bracket = bracket == scal_pass_bracket::dispatch;
        const bool launch_bracket   = bracket == scal_pass_bracket::launch;
        // With the dispatch bracket each dispatch carries an ALLOC_BARRIER_V2
        // before it and a DISPATCH_BARRIER after it (32 B per list); otherwise
        // the bare 12-B dispatch is the only per-list byte. The launch bracket
        // is paid once outside the dispatch loop (12 + 8 B).
        const uint32_t per_list_bytes =
            dispatch_bracket ? SCAL_PASS_BRACKET_BYTES : SCAL_PASS_DISPATCH_BYTES;
        const uint32_t launch_extra_bytes =
            launch_bracket ? (SCAL_PASS_ALLOC_BARRIER_BYTES + SCAL_PASS_DISPATCH_BARRIER_BYTES) : 0u;
        // h1331: skip_recipe_base_update drops the 16-byte UPDATE_RECIPE_BASE_V2
        // from every program; the 8-byte sched NOP that scal carries after it
        // stays. The caller contracts that the base is unchanged since the
        // previous program on this stream.
        const uint32_t update_bytes = o.skip_recipe_base_update ? 0u : SCAL_PASS_UPDATE_BYTES;
        const uint32_t header_bytes = update_bytes + SCAL_PASS_NOP_BYTES;
        const uint64_t area_bytes   = (uint64_t) n_lists * SCAL_PASS_LIST_PAIR_BYTES;

        // ---- 4. decide the program grouping BEFORE writing anything --------
        // h1317 Item 38. With split OFF this is the pre-Item-38 single program
        // and its refusal (byte for byte, including the check order). With split
        // ON the list indices are cut into consecutive groups whose program fits
        // one 256-B window: the largest group g is the one with
        // header + g * per_list + launch_extra <= 256 (19 barrier-less, 7
        // dispatch-bracketed, 17 launch-bracketed).
        uint32_t per_group        = n_lists;
        uint32_t n_programs       = 1;
        uint64_t total_prog_bytes =
            (uint64_t) header_bytes + (uint64_t) per_list_bytes * n_lists + launch_extra_bytes;
        if (!o.split) {
            if (total_prog_bytes > SCAL_PASS_PROGRAM_LIMIT) {
                return refusef(err,
                               "pass needs %u launches -> scheduler program %llu B exceeds one %u-B chunk (%s; at most "
                               "%u dispatches%s; a multi-chunk program faults the card)",
                               n_lists, (unsigned long long) total_prog_bytes, SCAL_PASS_PROGRAM_LIMIT,
                               dispatch_bracket ? "alloc+dispatch barrier per dispatch" :
                               launch_bracket   ? "one alloc+dispatch barrier pair per launch" :
                                                  "barrier-less",
                               (SCAL_PASS_PROGRAM_LIMIT - header_bytes - launch_extra_bytes) / per_list_bytes,
                               dispatch_bracket ? " with the barrier bracket" : "");
            }
            if (total_prog_bytes > program_capacity) {
                return refusef(err, "scheduler program %llu B does not fit the caller's %u-B buffer",
                               (unsigned long long) total_prog_bytes, program_capacity);
            }
            if (area_bytes > list_area_bytes) {
                return refusef(err,
                               "pass needs %u list pairs (%llu B) but the list area holds %u B (%u pairs) — no "
                               "truncation",
                               n_lists, (unsigned long long) area_bytes, list_area_bytes,
                               list_area_bytes / SCAL_PASS_LIST_PAIR_BYTES);
            }
        } else {
            const uint32_t group_max =
                (SCAL_PASS_PROGRAM_LIMIT - header_bytes - launch_extra_bytes) / per_list_bytes;
            // The LIST AREA is the ceiling now (both homes are 64 KiB = 128
            // pairs). Refuse before writing: a list may not be truncated or split
            // across the area, and a pass that needs more is out of contract.
            if (area_bytes > list_area_bytes) {
                return refusef(err,
                               "pass needs %u lists (%llu B of list pairs) but this pass's list area holds %u B "
                               "(%u pairs); a list cannot be truncated or split across the area — refusing",
                               n_lists, (unsigned long long) area_bytes, list_area_bytes,
                               list_area_bytes / SCAL_PASS_LIST_PAIR_BYTES);
            }
            per_group  = group_max;
            n_programs = (n_lists + group_max - 1) / group_max;
            if (n_programs > SCAL_PASS_MAX_PROGRAMS) {
                return refusef(err,
                               "pass needs %u lists -> %u scheduler programs, more than the %u-program plan "
                               "(list area %u B)",
                               n_lists, n_programs, SCAL_PASS_MAX_PROGRAMS, list_area_bytes);
            }
            total_prog_bytes =
                (uint64_t) n_programs * header_bytes + (uint64_t) per_list_bytes * n_lists + launch_extra_bytes;
            if (total_prog_bytes > program_capacity) {
                return refusef(err,
                               "pass needs %u scheduler programs (%llu B) but the caller's program buffer holds %u B",
                               n_programs, (unsigned long long) total_prog_bytes, program_capacity);
            }
        }

        // ---- 3. build every list pair (256-B dynamic + 256-B static) ------
        uint32_t desc_total = 0;
        for (uint32_t l = 0; l < n_lists; l++) {
            uint8_t * dyn  = list_area + (size_t) l * SCAL_PASS_LIST_PAIR_BYTES;
            uint8_t * stat = dyn + STATIC_COMPUTE_ECB_LIST_BUFF_SIZE;
            if (ecb::build_dynamic_ecb_list_2chunk(dyn, SCAL_PASS_LIST_PAIR_BYTES) == 0) {
                return refusef(err, "list %u: dynamic list build failed", l);
            }
            ecb::static_desc descs[kMaxDescsPerList];
            uint32_t         nd = 0;
            for (size_t i = 0; i < n; i++) {
                if (list_of[i] != l) {
                    continue;
                }
                if (nd == kMaxDescsPerList) {
                    return refusef(err, "list %u: more than %u descriptors (internal grouping fault)", l,
                                   kMaxDescsPerList);
                }
                // h1317 Item 29: CPU_INDEX_ALL when the knob asked for it AND
                // the pass names one engine; otherwise the group-local index.
                const uint32_t cpu = broadcast ? kCpuIndexAll : tpc[i];
                descs[nd++] = ecb::static_desc{ chunks[i].cb_size, kRecipeIndex, off[i], cpu };
            }
            // The end: Synapse's switch-CQ NOP + filler under the DEFAULT
            // (ecb::build_static_ecb_list_2chunk), or the padding-only NOP under
            // GGML_GAUDI_SCAL_PASS_LIST_END=pad (the A/B control). The switch-CQ
            // NOP at a static list's end stops a SECOND launch of it from
            // executing (§11.200, §11.203). NOTE: the scal-DRAM list home is ONE
            // fixed 64 KiB buffer re-staged from offset 0 on every pass, so the
            // same list addresses ARE reused pass to pass (the fresh addresses are
            // the vendor command buffer's, not the lists'). Read arm A against
            // §11.200.
            // The FW command nibble MUST be 5, not the vendored header's
            // ECB_CMD_STATIC_DESC_V2 (= 4): the card's firmware inserts
            // SCHED_DMA_V2 = 4 and shifts STATIC_DESC_V2 -> 5, so nibble 4 is
            // decoded as SCHED_DMA_V2 and no descriptor is fetched (§11.159,
            // §11.180). Every card-proven arm passes 5 (ecb::kStaticDescV2Fw).
            const uint32_t stat_bytes =
                o.list_end == scal_pass_list_end::switch_cq
                    ? ecb::build_static_ecb_list_2chunk(stat, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, descs, nd,
                                                        ecb::kStaticDescV2Fw)
                    : ecb::build_static_ecb_list_2chunk_padend(stat, STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, descs, nd,
                                                               ecb::kStaticDescV2Fw);
            if (stat_bytes == 0) {
                return refusef(err, "list %u: static list build failed (%u descriptors)", l, nd);
            }
            desc_total += nd;
        }

        // ---- 4. emit the scheduler program(s) ------------------------------
        // h1317 Item 38: every program starts at its OWN byte offset 0 and is at
        // most one 256-B window. The programs are written back to back into the
        // caller's buffer; the submit queues them in order on the same stream.
        // Cross-program order rests on each engine executing ITS OWN lists in
        // FIFO order (a list carries at most one descriptor per engine and the
        // groups are consecutive list ranges), so per-engine order is the array
        // order with NO barrier between programs. The publish, closer-wait and
        // closer-signal chunks are the last chunks of the array, and grouping
        // keeps list order, so they are in the LAST program by construction. A
        // program that would cross a 256-B window inside the stream's command
        // buffer is padded by the stream (submit_packet / submit_vendor_program),
        // never by this unit: each program here is one self-contained <=256-B
        // window.
        const uint64_t base = o.recipe_base_va;
        const uint8_t  idx[1] = { (uint8_t) kRecipeIndex };
        const uint8_t  grp[1] = { (uint8_t) SCHED_GROUP_TPC_COMPUTE };
        // h1331: the vendor's alloc/dispatch barrier packets, with the Gaudi2
        // field values production uses. Provenance:
        //   * recipe_launcher.cpp:1401-1403 calls
        //     addAllocBarrierForLaunch(/*allocSoSet=*/true, /*relSoSet=*/true,
        //     mcidInfo, false) with mcidInfo =
        //     {.mcidDegradeCount = recipe->max_used_mcid_degrade,
        //      .mcidDiscardCount = recipe->max_used_mcid_discard};
        //   * scal_stream_compute.cpp:124-130 passes
        //     resourcesInfo[COMPUTE].targetVal (:126, the stream's engine
        //     total) and engineGrpArr; addAllocBarrierV2
        //     (scal_stream_compute.cpp:145-165) fills comp_group_index =
        //     m_pScalCompletionGroup->getIndexInScheduler() (:147),
        //     num_engine_group_type = engineGrpArr.numEngineGroups,
        //     engineGrpArr.eng, mcidDegradeCount, mcidDiscardCount. It takes no
        //     b2b argument, so b2b_exec_with_no_fence stays 0.
        //   * recipe_launcher.cpp:1449 calls
        //     addDispatchBarrier(ResourceStreamType::COMPUTE, true, true,
        //     m_longSoCompute, nbExtTensors); scal_stream_compute.cpp:195-208
        //     emits num_engine_group_type = engineGrpArr.numEngineGroups,
        //     engineGrpArr.eng, and watchdogVal = tdr_enabled ? (1 +
        //     additionalTdrIncrement) : 0 (:203).
        // The packet layouts are qman_fw/engines-arc/include/
        // gaudi2_arc_sched_packets.h:588-627 and :669-689.
        // The values here are the SAME ones the dispatch bracket has carried
        // since h1317 (the card-proven production program): completion group 0,
        // target 25 = 24 TPC engines + force_order, alloc+release, one
        // SCHED_GROUP_TPC_COMPUTE group, mcid degrade 1 / discard 0, no b2b
        // fence, watchdog 0 (TDR off; Habana's 0 arm).
        const auto emit_alloc_barrier = [](uint8_t * dst, uint32_t capacity) -> uint32_t {
            ecb::alloc_barrier abar{};
            abar.comp_group_index       = 0;  // compute completion queue 0
            abar.target_value           = SCAL_PASS_TPC_BARRIER_TARGET;  // 25
            abar.rel_so_set             = 1;  // addAllocBarrierForLaunch relSoSet=true
            abar.allocate_so_set        = 1;  // addAllocBarrierForLaunch allocSoSet=true
            abar.b2b_exec_with_no_fence = 0;
            abar.num_engine_group_type  = 1;
            abar.engine_group_type[0]   = (uint8_t) SCHED_GROUP_TPC_COMPUTE;
            abar.degrade_mcid_count     = 1;  // recipe max_used_mcid_degrade
            abar.discard_mcid_count     = 0;  // recipe max_used_mcid_discard
            return ecb::build_alloc_barrier_v2(dst, capacity, abar);
        };
        const auto emit_dispatch_barrier = [](uint8_t * dst, uint32_t capacity) -> uint32_t {
            ecb::dispatch_barrier dbar{};
            dbar.watchdog              = 0;  // TDR off (scal_stream_compute.cpp:203)
            dbar.num_engine_group_type = 1;
            dbar.engine_group_type[0]  = (uint8_t) SCHED_GROUP_TPC_COMPUTE;
            return ecb::build_dispatch_barrier(dst, capacity, dbar);
        };
        uint32_t       l_begin = 0;
        uint64_t       prog_off = 0;
        uint32_t       max_prog = 0;
        for (uint32_t p = 0; p < n_programs; p++) {
            const uint32_t g = (l_begin + per_group <= n_lists) ? per_group : (n_lists - l_begin);
            // h1331: the launch bracket's one alloc barrier opens program 0 and
            // its one dispatch barrier closes the last program.
            const uint32_t p_alloc_bytes = (launch_bracket && p == 0) ? SCAL_PASS_ALLOC_BARRIER_BYTES : 0u;
            const uint32_t p_dbar_bytes =
                (launch_bracket && p + 1 == n_programs) ? SCAL_PASS_DISPATCH_BARRIER_BYTES : 0u;
            const uint64_t pbytes =
                (uint64_t) header_bytes + (uint64_t) per_list_bytes * g + p_alloc_bytes + p_dbar_bytes;
            if (prog_off + pbytes > program_capacity) {
                return refusef(err, "scheduler program %u (%llu B) does not fit the caller's %u-B buffer", p,
                               (unsigned long long) pbytes, program_capacity);
            }
            uint8_t * pp = program + prog_off;
            uint32_t  w  = 0;
            // h1331: the caller may contract that the recipe base is unchanged
            // since the previous program on this stream, in which case the
            // 16-byte UPDATE_RECIPE_BASE_V2 is omitted. The sched NOP stays.
            if (!o.skip_recipe_base_update) {
                w = sched_write_update_recipe_base(pp, &base, idx, 1, 1, grp);
                if (w != SCAL_PASS_UPDATE_BYTES) {
                    return refuse(err, "recipe-base update build failed");
                }
            }
            // The sched NOP scal carries after the recipe update (0x00000025).
            const uint32_t nop = sched_nop_word(1);
            std::memcpy(pp + w, &nop, 4);
            const uint32_t zero = 0;
            std::memcpy(pp + w + 4, &zero, 4);
            w += SCAL_PASS_NOP_BYTES;
            if (launch_bracket && p == 0) {
                const uint32_t na =
                    emit_alloc_barrier(pp + w, program_capacity - (uint32_t) (prog_off + w));
                if (na != SCAL_PASS_ALLOC_BARRIER_BYTES) {
                    return refuse(err, "launch alloc barrier build failed");
                }
                w += na;
            }
            for (uint32_t k = 0; k < g; k++) {
                const uint32_t l        = l_begin + k;
                const uint32_t dyn_core = list_area_core_addr + l * SCAL_PASS_LIST_PAIR_BYTES;
                // h1317 Item 26: the vendor's per-launch alloc barrier, IDENTICAL
                // in shape and value to the card-proven raw-dispatch builder
                // (gaudi-scal-stream.cpp:895-911 with a TPC qid: comp_group_index 0
                // = compute_completion_queue0, target 25 = 24 TPC engines +
                // force_order, alloc+release in the same packet, one group =
                // SCHED_GROUP_TPC_COMPUTE, no b2b fence, mcid degrade 1 / discard
                // 0 as production's captured program). OFF keeps every following
                // byte as before.
                if (dispatch_bracket) {
                    const uint32_t na =
                        emit_alloc_barrier(pp + w, program_capacity - (uint32_t) (prog_off + w));
                    if (na == 0) {
                        return refuse(err, "alloc barrier build failed");
                    }
                    w += na;
                }
                uint32_t * dw = reinterpret_cast<uint32_t *>(pp + w);
                dw[0] = sched_dispatch_ecb_list_word0(SCHED_GROUP_TPC_COMPUTE, /*single_static_chunk=*/true,
                                                      /*single_dynamic_chunk=*/true, /*cmpt_stream_index=*/0,
                                                      /*use_gc_nop=*/false);
                dw[1] = sched_dispatch_ecb_list_word1(STATIC_COMPUTE_ECB_LIST_BUFF_SIZE, /*eng_offset=*/0);
                // The E1/proven high-24 wire position of the 256-B dynamic address.
                dw[2] = sched_dispatch_ecb_list_word2_hi24(dyn_core);
                w += SCAL_PASS_DISPATCH_BYTES;
                // h1317 Item 26: the vendor's per-launch dispatch barrier, one
                // group (SCHED_GROUP_TPC_COMPUTE) and no watchdog (the production
                // TDR value is not ours; scal_stream_compute.cpp:203 emits 0 when
                // TDR is off).
                if (dispatch_bracket) {
                    const uint32_t nd =
                        emit_dispatch_barrier(pp + w, program_capacity - (uint32_t) (prog_off + w));
                    if (nd == 0) {
                        return refuse(err, "dispatch barrier build failed");
                    }
                    w += nd;
                }
            }
            // h1331: the launch bracket's closing DISPATCH_BARRIER, after the
            // last dispatch of the last program.
            if (launch_bracket && p + 1 == n_programs) {
                const uint32_t nd =
                    emit_dispatch_barrier(pp + w, program_capacity - (uint32_t) (prog_off + w));
                if (nd != SCAL_PASS_DISPATCH_BARRIER_BYTES) {
                    return refuse(err, "launch dispatch barrier build failed");
                }
                w += nd;
            }
            if ((uint64_t) w != pbytes) {
                return refusef(err, "scheduler program %u size mismatch (%u built, %llu planned)", p, w,
                               (unsigned long long) pbytes);
            }
            if (plan != nullptr) {
                plan->program_offset[p]     = (uint32_t) prog_off;
                plan->program_size[p]       = w;
                plan->program_dispatches[p] = g;
            }
            if (w > max_prog) {
                max_prog = w;
            }
            prog_off += pbytes;
            l_begin += g;
        }
        if (l_begin != n_lists) {
            return refusef(err, "scheduler program grouping fault (%u of %u lists covered)", l_begin, n_lists);
        }

        if (plan != nullptr) {
            plan->n_lists           = n_lists;
            plan->n_descriptors     = desc_total;
            // h1319 Item 0: the distinct engines this pass names (popcount of
            // the mask the validation loop built at chunk level).
            uint32_t n_engines = 0;
            for (uint32_t m = engines; m != 0; m &= m - 1) {
                n_engines++;
            }
            plan->n_engines         = n_engines;
            plan->program_bytes     = (uint32_t) prog_off;  // the SUM across programs
            plan->area_bytes        = (uint32_t) area_bytes;
            plan->n_programs        = n_programs;
            plan->max_program_bytes = max_prog;
            // The pure builder writes to the caller's buffer; report the home
            // the caller asked for. The submit path overrides this with the
            // effective home and the bytes it actually staged.
            plan->list_home         = o.list_home;
            plan->staged_bytes      = 0;
            // h1317 Item 31: report the end the build used so the per-pass trace
            // line can name it on every path.
            plan->list_end          = o.list_end;
            // h1331: what the program actually carries.
            plan->bracket                 = bracket;
            plan->skip_recipe_base_update = o.skip_recipe_base_update;
        }
    }
    return true;
}

bool scal_pass_timing_enabled() {
    return scal_pass_knobs::instance().timing();
}

// h1322 lever A: the per-pass trace line. The parse is the pure
// scal_pass_trace_value_on (unset/empty/exactly "0" = OFF); scal_pass_knobs
// reads it in its constructor.
bool scal_pass_trace_enabled() {
    return scal_pass_knobs::instance().trace();
}

// ---------------------------------------------------------------------------
// h1322 lever E2: the list-layer cache.
// ---------------------------------------------------------------------------
namespace {

// The 32-bit option words a built list/program depends on, kept in one place so
// the material and the on/off line agree. list_end / cpu_all / split change
// the bytes; barrier_bracket changes the program size.
void put_u32_bytes(std::vector<uint8_t> * m, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        m->push_back((uint8_t) (v >> (8 * i)));
    }
}
void put_u64_bytes(std::vector<uint8_t> * m, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        m->push_back((uint8_t) (v >> (8 * i)));
    }
}

// The effective bracket: the explicit enum wins over the historical
// barrier_bracket alias. Shared by the material builder and the fast key so
// both see the same field.
scal_pass_bracket effective_pass_bracket(const scal_pass_build_opts & o) {
    return o.bracket != scal_pass_bracket::none
               ? o.bracket
               : (o.barrier_bracket ? scal_pass_bracket::dispatch : scal_pass_bracket::none);
}

// The word-wise 64-bit list-cache key hash. The fields are packed
// injectively into 64-bit words (two u32 fields per word, one u64), so only the
// hash can collide; every lookup verifies the full material as the verdict.
constexpr uint64_t SCAL_LIST_FAST_KEY_BASIS = 0x6a09e667f3bcc909ull;

void scal_list_fast_word(uint64_t & h, uint64_t w) {
    h ^= w;
    h *= 0x9e3779b97f4a7c15ull;
    h ^= h >> 29;
}

uint64_t scal_list_fast_finish(uint64_t h) {
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31;
    return h;
}

bool material_is_u32(const std::vector<uint8_t> & m, size_t pos, uint32_t v) {
    return m[pos] == (uint8_t) v && m[pos + 1] == (uint8_t) (v >> 8) && m[pos + 2] == (uint8_t) (v >> 16) &&
           m[pos + 3] == (uint8_t) (v >> 24);
}

bool material_is_u64(const std::vector<uint8_t> & m, size_t pos, uint64_t v) {
    return material_is_u32(m, pos, (uint32_t) v) && material_is_u32(m, pos + 4, (uint32_t) (v >> 32));
}

// One registry for the process. A function-local static is destroyed at exit
// AFTER main, so its destructor prints the FINAL census from live counters. The
// launcher submits synchronously (one producer per fd), so no lock is needed.
//
// R8: the cache is keyed by (fd, list slot). Each slot owns its own half of the
// list home and its own cursor, so a miss/eviction in the slot of pass P+1 can
// never clear or overwrite an entry the still-pending pass P references in the
// other slot.
struct scal_list_cache_key_hash {
    size_t operator()(const std::pair<int, uint32_t> & k) const noexcept {
        return std::hash<uint64_t>{}(((uint64_t) (uint32_t) k.first << 32) | (uint64_t) k.second);
    }
};

struct scal_list_cache_registry {
    std::unordered_map<std::pair<int, uint32_t>, scal_list_cache, scal_list_cache_key_hash> by_fd_slot;
    bool                                                                                    engaged = false;

    ~scal_list_cache_registry() {
        uint64_t hits = 0, misses = 0, staged = 0;
        size_t   entries = 0;
        for (auto & kv : by_fd_slot) {
            hits += kv.second.hits();
            misses += kv.second.misses();
            staged += kv.second.staged_bytes();
            entries += kv.second.entries();
        }
        if (hits + misses == 0) {
            return;  // the cache never looked anything up
        }
        const double pct = 100.0 * (double) hits / (double) (hits + misses);
        // h1322 lever E2: the `[gaudi-scal-cache]` tag is load-bearing. The
        // census prints during context teardown (the Gaudi library's static
        // destructor runs inside llama_free), i.e. between llama-cli's prompt
        // echo and its `[ Prompt:` perf line, so an untagged line enters the
        // generated-text span and makes cli_text_diff read DIFFERENT on byte-
        // identical text. cli_text_diff strips from `[gaudi-` to end of line
        // (h1246/h1319), so the tag keeps the gate honest.
        std::fprintf(stderr,
                     "[gaudi-scal-cache] scal list cache FINAL: %llu hits, %llu misses (%.2f %% hit), %llu B "
                     "staged, %zu entries\n",
                     (unsigned long long) hits, (unsigned long long) misses, pct, (unsigned long long) staged,
                     entries);
    }
};

scal_list_cache_registry & cache_registry() {
    static scal_list_cache_registry r;
    return r;
}

}  // namespace

// h1464 A6: resolve the (fd, list_slot) cache entry once for a caller that
// submits repeatedly on the same launcher. The registry owns the entry and its
// map nodes are stable, so the returned reference stays valid for the process.
scal_list_cache & scal_list_cache_for(int fd, uint32_t list_slot) {
    return cache_registry().by_fd_slot[{ fd, list_slot }];
}

bool & scal_list_cache_engaged() {
    return cache_registry().engaged;
}

scal_list_cache_cfg scal_list_cache_parse(const char * v) {
    scal_list_cache_cfg cfg;
    if (v != nullptr && std::strcmp(v, "0") == 0) {
        cfg.on = false;  // exactly "0": OFF, the pre-cache path byte for byte
        return cfg;
    }
    if (v == nullptr || v[0] == '\0') {
        return cfg;  // unset / empty: ON with the default budget
    }
    cfg.on                = true;
    cfg.budget_is_default = false;
    char *                   end = nullptr;
    const unsigned long long n   = std::strtoull(v, &end, 0);
    if (end != v && end != nullptr && *end == '\0' && n >= SCAL_PASS_LIST_CACHE_MIN_BUDGET) {
        // round DOWN to a whole 256-byte list slot; the home is 256-aligned.
        cfg.budget = (uint32_t) (n & ~0xFFull);
    } else {
        cfg.budget            = SCAL_PASS_LIST_CACHE_DEFAULT_BUDGET;
        cfg.budget_is_default = true;
    }
    return cfg;
}

void scal_list_cache::configure(bool on, uint32_t budget_bytes) {
    if (on_ != on || budget_ != budget_bytes) {
        // A different home budget is a different cache: drop every entry and
        // restart the cursor. (The submit calls this every pass with the same
        // arguments, so the reset happens only on a real change.) The seen-once
        // admission set belongs to the cache instance, so it resets with it.
        entries_.clear();
        mme_seen_.clear();
        cursor_ = 0;
    }
    on_     = on;
    budget_ = budget_bytes;
}

bool scal_list_cache::mme_second_sighting(uint64_t key) {
    if (mme_seen_.find(key) != mme_seen_.end()) {
        return true;  // already seen once: admit
    }
    if (mme_seen_.size() >= SCAL_LIST_CACHE_MME_SEEN_CAP) {
        // Full: a generation wipe, like the cache's own all-or-nothing eviction.
        // Committed entries are untouched; the old seen-once keys must be seen
        // twice again before admission (the new key becomes the set's first).
        mme_seen_.clear();
    }
    mme_seen_.insert(key);
    return false;  // first sighting: stage plain, do not admit
}

const scal_list_cache_entry * scal_list_cache::find_fast(uint64_t key, const scal_pass_chunk * chunks, size_t n,
                                                          const scal_pass_build_opts & build_opts,
                                                          uint64_t recipe_base) {
    if (!on_) {
        return nullptr;
    }
    const auto it = entries_.find(key);
    if (it == entries_.end() ||
        !scal_list_cache_material_matches_fields(it->second.material, chunks, n, build_opts, recipe_base)) {
        return nullptr;  // absent, or a 64-bit collision the verdict rejects
    }
    hits_++;
    return &it->second;
}

bool scal_list_cache::reserve(uint32_t worst_bytes, uint32_t * off, bool * evicted) {
    if (evicted != nullptr) {
        *evicted = false;
    }
    if (worst_bytes == 0 || worst_bytes > budget_) {
        // Cannot fit an empty home: clear it so staging at 0 corrupts nothing,
        // and tell the caller to bypass the cache for this pass.
        entries_.clear();
        cursor_ = 0;
        if (off != nullptr) {
            *off = 0;
        }
        return false;
    }
    if (cursor_ + (uint64_t) worst_bytes > budget_) {
        entries_.clear();
        cursor_ = 0;
        if (evicted != nullptr) {
            *evicted = true;
        }
    }
    if (off != nullptr) {
        *off = cursor_;
    }
    return true;
}

void scal_list_cache::skip(uint32_t area_bytes) {
    // An uncached pass was staged at 0; leave the cursor after it so the next
    // entry does not overlap it within this generation.
    cursor_ = area_bytes;
}

void scal_list_cache::commit_keyed(uint64_t key, const std::vector<uint8_t> & material, uint32_t off,
                                   const scal_tpc_pass_plan & plan, const std::vector<uint8_t> & program) {
    if (!on_ || material.empty() || plan.area_bytes == 0) {
        return;
    }
    if (off != cursor_) {
        // The reservation and the cursor disagree (a logic fault): refuse to
        // record a slot that might overlap an earlier entry.
        return;
    }
    scal_list_cache_entry e;
    e.offset     = off;
    e.area_bytes = plan.area_bytes;
    e.plan       = plan;
    e.program    = program;
    e.material   = material;
    entries_[key] = std::move(e);
    staged_bytes_ += plan.area_bytes;
    cursor_ += plan.area_bytes;
}

void scal_list_cache::commit_fast(uint64_t key, const std::vector<uint8_t> & material, uint32_t off,
                                  const scal_tpc_pass_plan & plan, const std::vector<uint8_t> & program) {
    commit_keyed(key, material, off, plan, program);
}

void scal_list_cache_key_material_into(std::vector<uint8_t> & m, const scal_pass_chunk * chunks, size_t n,
                                       const scal_pass_build_opts & build_opts, uint64_t recipe_base) {
    if (chunks == nullptr) {
        n = 0;
    }
    // The chunk VAs are part of the material because the built LIST bytes embed
    // them (each dispatch names its CB's address); a cached list is only valid
    // for the exact addresses it was built from. A call site that rebuilds its
    // chunks each pass therefore only caches while those addresses are stable.
    // The launcher's CB arena is append-only and reset when full, so a rebuilt
    // multi-op pass moves its cb_va set whenever the arena churns; the prepared
    // pass (L10) is the layer that keeps a chunk list -- and hence this key --
    // fixed across tokens. This is why L10 OFF under the depth-2 queue measured
    // ~8 % list hits on the product carrier (cb_va churn) while L10 ON holds
    // (the stored chunk list is reused, so no arena append and no key change).
    const size_t k_mme = build_opts.mmes.size();
    m.reserve(m.size() + 8 + 8 + 28 + n * 20 + (k_mme != 0 ? 4 + k_mme * 200 : 0));
    put_u64_bytes(&m, (uint64_t) n);                                 // length first: mixed in
    put_u64_bytes(&m, recipe_base);
    put_u32_bytes(&m, (uint32_t) build_opts.list_end);
    // h1331: the effective bracket (explicit enum wins over the historical
    // barrier_bracket alias) and the recipe-update skip both change the bytes.
    const scal_pass_bracket bracket = effective_pass_bracket(build_opts);
    put_u32_bytes(&m, (uint32_t) bracket);
    put_u32_bytes(&m, build_opts.skip_recipe_base_update ? 1u : 0u);
    put_u32_bytes(&m, build_opts.cpu_all ? 1u : 0u);
    put_u32_bytes(&m, build_opts.split ? 1u : 0u);
    // h1331: the rounding and the chunk flags both change the built lists (a
    // merged and a split build of the same chunks must never alias), so both
    // are part of the material.
    put_u32_bytes(&m, (uint32_t) build_opts.rounding);
    for (size_t i = 0; i < n; i++) {
        put_u64_bytes(&m, chunks[i].cb_va);
        put_u32_bytes(&m, chunks[i].cb_size);
        put_u32_bytes(&m, chunks[i].qid);
        put_u32_bytes(&m, chunks[i].flags);
    }
    // h1457: nothing is appended for a pass with no MME record, so the
    // non-MME material is byte-identical to the pre-h1457 encoding. With
    // records, fold every field that can change the built list or program
    // bytes; arm_due and mon_arm_mask drive only the separate uncached arming
    // program and stay out.
    if (k_mme != 0) {
        put_u32_bytes(&m, (uint32_t) k_mme);
        for (const scal_pass_mme & mm : build_opts.mmes) {
            put_u64_bytes(&m, mm.recipe_base_va);
            put_u32_bytes(&m, mm.recipe_base_index);
            put_u32_bytes(&m, mm.cb_va_offset);
            put_u32_bytes(&m, mm.cb_size);
            put_u32_bytes(&m, mm.fenced ? 1u : 0u);
            put_u32_bytes(&m, mm.static_chunks);
            put_u32_bytes(&m, mm.eng_offset_chunks);
            put_u32_bytes(&m, mm.after_chunks);
            put_u32_bytes(&m, mm.target_value);
            put_u32_bytes(&m, mm.cmpt_group_index);
            put_u32_bytes(&m, mm.mme_req);
            put_u32_bytes(&m, mm.prog_first);
            put_u32_bytes(&m, mm.prog_last);
            put_u32_bytes(&m, mm.multi_bank ? 1u : 0u);
            put_u32_bytes(&m, mm.mon_bank_base);
            put_u32_bytes(&m, mm.n_reset);
            const uint32_t nr =
                mm.n_reset < scal_pass_mme::mme_max_lbw ? mm.n_reset : scal_pass_mme::mme_max_lbw;
            for (uint32_t i = 0; i < nr; i++) {
                put_u32_bytes(&m, mm.reset[i].addr);
                put_u32_bytes(&m, mm.reset[i].val);
            }
            put_u32_bytes(&m, mm.n_arm);
            const uint32_t na = mm.n_arm < scal_pass_mme::mme_max_lbw ? mm.n_arm : scal_pass_mme::mme_max_lbw;
            for (uint32_t i = 0; i < na; i++) {
                put_u32_bytes(&m, mm.arm[i].addr);
                put_u32_bytes(&m, mm.arm[i].val);
            }
        }
    }
}

std::vector<uint8_t> scal_list_cache_key_material(const scal_pass_chunk * chunks, size_t n,
                                                  const scal_pass_build_opts & o, uint64_t recipe_base) {
    std::vector<uint8_t> m;
    scal_list_cache_key_material_into(m, chunks, n, o, recipe_base);
    return m;
}

uint64_t scal_list_cache_key_fast_fields(const scal_pass_chunk * chunks, size_t n,
                                         const scal_pass_build_opts & build_opts, uint64_t recipe_base) {
    if (chunks == nullptr) {
        n = 0;
    }
    const scal_pass_bracket bracket = effective_pass_bracket(build_opts);
    uint64_t                h       = SCAL_LIST_FAST_KEY_BASIS;
    scal_list_fast_word(h, (uint64_t) n);
    scal_list_fast_word(h, recipe_base);
    scal_list_fast_word(h, ((uint64_t) (uint32_t) build_opts.list_end) |
                               ((uint64_t) (uint32_t) bracket << 32));
    scal_list_fast_word(h, ((uint64_t) (build_opts.skip_recipe_base_update ? 1u : 0u)) |
                               ((uint64_t) (build_opts.cpu_all ? 1u : 0u) << 32));
    scal_list_fast_word(h, ((uint64_t) (build_opts.split ? 1u : 0u)) |
                               ((uint64_t) (uint32_t) build_opts.rounding << 32));
    for (size_t i = 0; i < n; i++) {
        scal_list_fast_word(h, chunks[i].cb_va);
        scal_list_fast_word(h, ((uint64_t) chunks[i].cb_size) | ((uint64_t) chunks[i].qid << 32));
        scal_list_fast_word(h, (uint64_t) chunks[i].flags);
    }
    // h1457: the MME block is appended only when records exist, so a non-MME
    // pass hashes exactly as before. Words are packed injectively (two u32
    // fields per word, one u64), in the same field order as the material.
    if (!build_opts.mmes.empty()) {
        scal_list_fast_word(h, (uint64_t) build_opts.mmes.size());
        for (const scal_pass_mme & mm : build_opts.mmes) {
            scal_list_fast_word(h, mm.recipe_base_va);
            scal_list_fast_word(h, ((uint64_t) mm.recipe_base_index) | ((uint64_t) mm.cb_va_offset << 32));
            scal_list_fast_word(h, ((uint64_t) mm.cb_size) | ((uint64_t) (mm.fenced ? 1u : 0u) << 32));
            scal_list_fast_word(h, ((uint64_t) mm.static_chunks) | ((uint64_t) mm.eng_offset_chunks << 32));
            scal_list_fast_word(h, ((uint64_t) mm.after_chunks) | ((uint64_t) mm.target_value << 32));
            scal_list_fast_word(h, ((uint64_t) mm.cmpt_group_index) | ((uint64_t) mm.mme_req << 32));
            scal_list_fast_word(h, ((uint64_t) mm.prog_first) | ((uint64_t) mm.prog_last << 32));
            scal_list_fast_word(h, ((uint64_t) (mm.multi_bank ? 1u : 0u)) | ((uint64_t) mm.mon_bank_base << 32));
            scal_list_fast_word(h, ((uint64_t) mm.n_reset) | ((uint64_t) mm.n_arm << 32));
            const uint32_t nr =
                mm.n_reset < scal_pass_mme::mme_max_lbw ? mm.n_reset : scal_pass_mme::mme_max_lbw;
            for (uint32_t i = 0; i < nr; i++) {
                scal_list_fast_word(h, ((uint64_t) mm.reset[i].addr) | ((uint64_t) mm.reset[i].val << 32));
            }
            const uint32_t na = mm.n_arm < scal_pass_mme::mme_max_lbw ? mm.n_arm : scal_pass_mme::mme_max_lbw;
            for (uint32_t i = 0; i < na; i++) {
                scal_list_fast_word(h, ((uint64_t) mm.arm[i].addr) | ((uint64_t) mm.arm[i].val << 32));
            }
        }
    }
    return scal_list_fast_finish(h);
}

bool scal_list_cache_material_matches_fields(const std::vector<uint8_t> & material,
                                             const scal_pass_chunk * chunks, size_t n,
                                             const scal_pass_build_opts & build_opts, uint64_t recipe_base) {
    if (chunks == nullptr) {
        n = 0;
    }
    if (material.size() < 40u) {
        return false;
    }
    const size_t k_mme    = build_opts.mmes.size();
    const size_t chunk_end = 40u + n * 20u;
    if (material.size() < chunk_end) {
        return false;
    }
    if (k_mme == 0 && material.size() != chunk_end) {
        return false;  // a non-MME pass's material is exactly header + chunks
    }
    const scal_pass_bracket bracket = effective_pass_bracket(build_opts);
    if (!material_is_u64(material, 0, (uint64_t) n) || !material_is_u64(material, 8, recipe_base) ||
        !material_is_u32(material, 16, (uint32_t) build_opts.list_end) ||
        !material_is_u32(material, 20, (uint32_t) bracket) ||
        !material_is_u32(material, 24, build_opts.skip_recipe_base_update ? 1u : 0u) ||
        !material_is_u32(material, 28, build_opts.cpu_all ? 1u : 0u) ||
        !material_is_u32(material, 32, build_opts.split ? 1u : 0u) ||
        !material_is_u32(material, 36, (uint32_t) build_opts.rounding)) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        const size_t pos = 40u + i * 20u;
        if (!material_is_u64(material, pos, chunks[i].cb_va) ||
            !material_is_u32(material, pos + 8, chunks[i].cb_size) ||
            !material_is_u32(material, pos + 12, chunks[i].qid) ||
            !material_is_u32(material, pos + 16, chunks[i].flags)) {
            return false;
        }
    }
    if (k_mme == 0) {
        return true;
    }
    // h1457: the MME block the material must carry (header + chunks + records).
    size_t pos = chunk_end;
    auto   check_u32 = [&](uint32_t v) -> bool {
        if (pos + 4u > material.size() || !material_is_u32(material, pos, v)) {
            return false;
        }
        pos += 4u;
        return true;
    };
    if (pos + 4u > material.size() || !material_is_u32(material, pos, (uint32_t) k_mme)) {
        return false;
    }
    pos += 4u;
    for (const scal_pass_mme & mm : build_opts.mmes) {
        if (pos + 8u > material.size() || !material_is_u64(material, pos, mm.recipe_base_va)) {
            return false;
        }
        pos += 8u;
        if (!check_u32(mm.recipe_base_index) || !check_u32(mm.cb_va_offset) || !check_u32(mm.cb_size) ||
            !check_u32(mm.fenced ? 1u : 0u) || !check_u32(mm.static_chunks) ||
            !check_u32(mm.eng_offset_chunks) || !check_u32(mm.after_chunks) || !check_u32(mm.target_value) ||
            !check_u32(mm.cmpt_group_index) || !check_u32(mm.mme_req) || !check_u32(mm.prog_first) ||
            !check_u32(mm.prog_last) || !check_u32(mm.multi_bank ? 1u : 0u) || !check_u32(mm.mon_bank_base) ||
            !check_u32(mm.n_reset)) {
            return false;
        }
        const uint32_t nr = mm.n_reset < scal_pass_mme::mme_max_lbw ? mm.n_reset : scal_pass_mme::mme_max_lbw;
        for (uint32_t i = 0; i < nr; i++) {
            if (!check_u32(mm.reset[i].addr) || !check_u32(mm.reset[i].val)) {
                return false;
            }
        }
        if (!check_u32(mm.n_arm)) {
            return false;
        }
        const uint32_t na = mm.n_arm < scal_pass_mme::mme_max_lbw ? mm.n_arm : scal_pass_mme::mme_max_lbw;
        for (uint32_t i = 0; i < na; i++) {
            if (!check_u32(mm.arm[i].addr) || !check_u32(mm.arm[i].val)) {
                return false;
            }
        }
    }
    return pos == material.size();
}

bool scal_tpc_pass_cache_select(scal_list_cache & cache, const scal_pass_chunk * chunks, size_t n,
                                const scal_pass_build_opts & build_opts, uint64_t recipe_base, uint32_t plain_off,
                                scal_tpc_pass_plan * plan_out, const uint8_t ** program_ptr,
                                std::vector<uint8_t> * built_program, const scal_cache_build_stage_fn & build_stage,
                                std::string * err) {
    scal_tpc_pass_plan plan;

    if (!cache.enabled()) {
        // Today's path: build + stage at offset 0, never record.
        if (!build_stage(0, &plan, built_program, err)) {
            return false;
        }
        if (plan_out != nullptr) {
            *plan_out = plan;
        }
        if (program_ptr != nullptr) {
            *program_ptr = built_program->data();
        }
        return true;
    }

    // h1327: the key material goes into the cache's scratch, so a miss allocates
    // no vector; `material` is valid until the next call on this cache.
    // The key hashes the canonical fields directly and the stored material is
    // verified against the fields, so a hit never materialises the key bytes.
    // The material is built only on a miss, for the committed entry.
    std::vector<uint8_t> &       material = cache.key_scratch();
    const uint64_t               fast_key = scal_list_cache_key_fast_fields(chunks, n, build_opts, recipe_base);
    const scal_list_cache_entry * hit     = cache.find_fast(fast_key, chunks, n, build_opts, recipe_base);
    if (hit != nullptr) {
        scal_tpc_pass_plan p = hit->plan;
        p.staged_bytes       = 0;  // nothing was staged this pass
        if (plan_out != nullptr) {
            *plan_out = p;
        }
        if (program_ptr != nullptr) {
            *program_ptr = hit->program.data();
        }
        return true;  // build_stage NOT called: the build, clear and stage are saved
    }

    cache.note_miss();
    // h1457: second-sighting admission for MME-bearing passes. The first time an
    // eligible MME pass's key is seen it is NOT reserved or committed: it is
    // built and staged through the plain (uncached) region at `plain_off`,
    // exactly where an ineligible pass stages today, and the cache's cursor,
    // entries and staged bytes stay untouched. Only a key seen a second time is
    // admitted (reserve + commit below). A hit returned above, and every
    // TPC-only pass, never reach this check; the only new cost is this call's
    // hash lookup on a miss of an MME-bearing pass.
    if (scal_list_cache_mme_second_sighting_rule(build_opts, n) && !cache.mme_second_sighting(fast_key)) {
        if (!build_stage(plain_off, &plan, built_program, err)) {
            return false;
        }
        if (plan_out != nullptr) {
            *plan_out = plan;
        }
        if (program_ptr != nullptr) {
            *program_ptr = built_program->data();
        }
        return true;  // first sighting: staged plain, nothing committed
    }
    material.clear();
    scal_list_cache_key_material_into(material, chunks, n, build_opts, recipe_base);
    // The worst case for this pass's list area is one list pair per chunk plus
    // one 768-B MME pair per MME record (h1457); the builder never uses more
    // than n_lists (<= n) TPC pairs and k_mme MME pairs.
    uint32_t off     = 0;
    bool     evicted = false;
    const bool fits  = cache.reserve(scal_list_cache_worst_bytes(n, build_opts.mmes.size()), &off, &evicted);
    if (!build_stage(off, &plan, built_program, err)) {
        return false;
    }
    if (plan_out != nullptr) {
        *plan_out = plan;
    }
    if (fits) {
        // Store only the program bytes the builder produced, not the whole
        // scratch capacity; then point the caller at it.
        built_program->resize(plan.program_bytes);
        cache.commit_fast(fast_key, material, off, plan, *built_program);
    } else {
        cache.skip(plan.area_bytes);
    }
    if (program_ptr != nullptr) {
        *program_ptr = built_program->data();
    }
    return true;
}


void scal_pass_timing_add_build(double us) {
    g_scal_pass_timing.passes++;
    scal_pass_timing_add(&g_scal_pass_timing.build, us);
}

void scal_pass_timing_add_stage(double us) {
    scal_pass_timing_add(&g_scal_pass_timing.stage, us);
}

void scal_pass_timing_add_submit(double us, uint32_t programs) {
    g_scal_pass_timing.programs += programs;
    scal_pass_timing_add(&g_scal_pass_timing.submit, us);
}

void scal_pass_timing_add_wait_prev(double us) {
    scal_pass_timing_add(&g_scal_pass_timing.wait_prev, us);
}

void scal_pass_timing_add_prep(double us) {
    scal_pass_timing_add(&g_scal_pass_timing.prep, us);
}

void scal_pass_timing_add_unit(double us) {
    scal_pass_timing_add(&g_scal_pass_timing.unit, us);
}

void scal_pass_timing_add_tail(double us) {
    scal_pass_timing_add(&g_scal_pass_timing.tail, us);
}

void scal_pass_timing_dump() {
    if (!scal_pass_timing_enabled() || g_scal_pass_timing.passes == 0) {
        return;
    }
    const scal_pass_timing_state & t          = g_scal_pass_timing;
    const double                    exposed_us = t.stage.sum_us + t.submit.sum_us;
    std::fprintf(stderr,
                 "[scal-pass-timing] passes=%llu build_us=%.0f stage_us=%.0f submit_us=%.0f exposed_us=%.0f "
                 "wait_prev_us=%.0f | max: build=%.0f stage=%.0f submit=%.0f wait_prev=%.0f | programs=%llu "
                 "prep_us=%.0f unit_us=%.0f tail_us=%.0f prep_n=%llu unit_n=%llu tail_n=%llu "
                 "| max: prep=%.0f unit=%.0f tail=%.0f\n",
                 (unsigned long long) t.passes, t.build.sum_us, t.stage.sum_us, t.submit.sum_us, exposed_us,
                 t.wait_prev.sum_us, t.build.max_us, t.stage.max_us, t.submit.max_us, t.wait_prev.max_us,
                 (unsigned long long) t.programs, t.prep.sum_us, t.unit.sum_us, t.tail.sum_us,
                 (unsigned long long) t.prep.count, (unsigned long long) t.unit.count,
                 (unsigned long long) t.tail.count, t.prep.max_us, t.unit.max_us, t.tail.max_us);
}

uint32_t scal_tpc_pass_build_arm(const scal_pass_mme::mme_mon * mon, uint32_t n, uint8_t * out,
                                 uint32_t capacity) {
    if (out == nullptr || (reinterpret_cast<uintptr_t>(out) & 3u) != 0 || mon == nullptr || n == 0 ||
        n > scal_pass_mme::mme_max_mon) {
        return 0;
    }
    uint32_t w = 0;
    for (uint32_t i = 0; i < n; i++) {
        // scal's Monitor::configure order: config, payload addr lo, hi, data, arm.
        // h1403 (W8): the config word carries the fan-out group's wr_num (0 for
        // a single-write monitor, byte-identical to the pre-change value); a
        // payload-bank-only entry (arm_word == 0) writes config + address + data
        // and is NOT armed.
        const uint32_t addr[5] = {
            (uint32_t) (smsync::mon_addr(0, mon[i].id, smsync::mon_reg::config) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mon[i].id, smsync::mon_reg::pay_addrl) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mon[i].id, smsync::mon_reg::pay_addrh) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mon[i].id, smsync::mon_reg::pay_data) & 0xFFFFFFFFull),
            (uint32_t) (smsync::mon_addr(0, mon[i].id, smsync::mon_reg::arm) & 0xFFFFFFFFull),
        };
        const uint32_t val[5] = {
            mon[i].config,                          // config: long_sob 0, cq_en 0, lbw_en 0, wr_num
            (uint32_t) (mon[i].pay & 0xFFFFFFFFull),// payload address low
            (uint32_t) (mon[i].pay >> 32),          // payload address high
            1u,                                     // payload data: credit 1
            mon[i].arm_word,
        };
        const uint32_t nw = mon[i].arm_word != 0u ? 5u : 4u;
        for (uint32_t r = 0; r < nw; r++) {
            const uint32_t nb = ecb::sched_write_lbw(out + w, capacity - w, addr[r], val[r]);
            if (nb != SCAL_PASS_LBW_WRITE_BYTES) {
                return 0;
            }
            w += nb;
        }
    }
    return w;
}

bool scal_tpc_pass_submit(int fd, const scal_pass_chunk * chunks, size_t n, const scal_pass_opts & o,
                          std::string * err, scal_tpc_pass_plan * plan_out) {
    return scal_tpc_pass_submit(gaudi_session_for_fd(fd), chunks, n, o, err, plan_out);
}

bool scal_tpc_pass_submit(hlthunk_session & sess, const scal_pass_chunk * chunks, size_t n,
                          const scal_pass_opts & o, std::string * err, scal_tpc_pass_plan * plan_out) {
    const int fd = sess.fd();
    // h1464 A8: use the caller's resolved knob table when supplied.
    scal_pass_knobs & knobs = o.knobs != nullptr ? *o.knobs : scal_pass_knobs::instance();
    std::string acquire_err;
    // h1464 A6: the session overload takes the caller's already-resolved
    // session, so no per-pass session-cache mutex/map lookup.
    scal_stream *    ss   = sess.stream(true, &acquire_err);
    if (ss == nullptr) {
        return refusef(err, "scal stream acquire failed: %s",
                       acquire_err.empty() ? "(no reason reported)" : acquire_err.c_str());
    }
    // h1464 A6: resolve the scal copy transport at most once per pass.
    scal_copy * sc_cached  = nullptr;
    bool        sc_queried = false;
    const auto  scal_copy_cached = [&]() -> scal_copy * {
        if (!sc_queried) {
            sc_cached  = sess.scal_copy_transport();
            sc_queried = true;
        }
        return sc_cached;
    };

    // h1317 Item 2: the list home. scal_dram (the card-proven home) is the
    // default; the knob forces the pre-h1317 ECB area for the A/B control.
    const scal_pass_list_home home =
        knobs.uses_ecb_area() ? scal_pass_list_home::ecb_area : o.list_home;
    // h1317/h1332: the submit transport. `vendor` is the pass DEFAULT since
    // 2026-12-10 (the card-proven route for this program shape); the raw ccb
    // ring is the explicit opt-out (GGML_GAUDI_SCAL_PASS_ROUTE=0). The list
    // home and staging are common.
    const scal_pass_route route = knobs.submit_route();

    // h1322 lever E2: the list-layer cache is engaged only on the scal-DRAM home
    // (the ECB area is a fixed shared control, not sized for a cache). OFF is
    // today's path byte for byte.
    scal_list_cache_cfg cfg = knobs.list_cache_cfg();
    // h1326 Item 1: the cache stays ACTIVE under the vendor_init launch form.
    // The prefix layout is carried in every chunk's flags
    // (SCAL_PASS_CHUNK_PREFIXED, from tpc::program_layout::prefixed) and the key
    // material folds the whole flag word in, so a cached list is only served
    // when every CB it references has the same prefix layout. No form is
    // special-cased here: the launcher only sets the bit under form 5.
    //
    // h1457: GGML_GAUDI_MME_LIST_CACHE (default ON; "0" opts out) makes a dense
    // single-record MME pass cacheable. `cache_home` is the process-level
    // decision the list home's size is taken from; `cache_active` is this
    // pass's decision, which with the knob opted out is today's
    // `&& o.mmes.empty()` byte for byte. With the knob on (the default) an
    // ineligible MME pass still allocates the full home (cache_home true) so a
    // later eligible pass can use it.
    const bool mme_list_cache = knobs.mme_list_cache();
    bool       cache_home     = scal_list_cache_home_wanted(cfg.on, home, !o.mmes.empty(), mme_list_cache);
    bool       cache_active   = cache_home && (o.mmes.empty() || scal_list_cache_mme_eligible(o, n));
    // R8: the list home is split into one region per possible in-flight pass.
    // Depth 1 uses one slot at offset 0, so every address and staged byte is
    // exactly today's. Depth 2 alternates two slots by pass parity.
    const uint32_t list_slots = o.list_slots == 0 ? 1u : o.list_slots;
    const uint32_t list_slot  = o.list_slot % list_slots;
    if (cache_home && ((cfg.budget / list_slots) & ~0xFFu) < SCAL_PASS_LIST_CACHE_MIN_BUDGET) {
        GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: list cache budget %u B over %u pass slot(s) is below the "
                      "%u-B minimum; the list cache is NOT active for this process\n", cfg.budget, list_slots,
                      SCAL_PASS_LIST_CACHE_MIN_BUDGET);
        cache_home   = false;
        cache_active = false;
    }

    // Validate/build FIRST: a refused pass writes no list, stages nothing,
    // registers no ring, reads no sync object and submits nothing. For the
    // scal-DRAM home the lists are built into a heap stage sized to the home:
    // Item 38 raised that cap from the 19-pair single-program limit to the
    // home's SCAL_PASS_MAX_LISTS (128) pairs. The program stage holds every
    // split program back to back (SCAL_PASS_MAX_PROGRAM_STAGE).
    // h1327: the non-cache path builds into this and allocates/zeros it there;
    // the list-cache path uses `built_program` and leaves it empty.
    std::vector<uint8_t> program;
    std::vector<uint8_t> list_stage;

    uint8_t * list_area       = nullptr;
    uint32_t  list_area_bytes = 0;
    uint32_t  list_area_core  = 0;
    uint64_t  list_area_va    = 0;

    // R8: per-pass list slot geometry (see scal_pass_opts::list_slot). Filled
    // by whichever home below is selected.
    uint32_t slot_off        = 0;
    uint32_t slot_home_bytes = 0;
    uint64_t slot_va         = 0;  // list_area_va + slot_off (scal_dram)
    uint32_t slot_core       = 0;  // list_area_core + slot_off
    // h1457: the plain (uncached) staging region's offset in this slot when the
    // cache is active. Set only for passes that can reach the cache miss path
    // with an MME record (an eligible first-sighting pass stages there), so a
    // TPC-only pass executes none of this.
    uint32_t plain_off       = 0;

    if (home == scal_pass_list_home::ecb_area) {
        const uint32_t ecb_bytes = ss->ecb_area_size();
        // Depth 1 uses the whole area exactly (today's list_area_bytes).
        slot_home_bytes = list_slots > 1 ? (ecb_bytes / list_slots) & ~0xFFu : ecb_bytes;
        slot_off        = list_slot * slot_home_bytes;
        list_area       = ss->ecb_area() + slot_off;
        list_area_bytes = slot_home_bytes;
        list_area_core  = ss->ecb_area_core_addr();
        slot_core       = list_area_core + slot_off;
        slot_va         = 0;  // the ECB area is host-shared; no staging copy
    } else {
        // The operand shim (scal's hbm_shared pool, region 5) and the PDMA copy
        // transport are REFUSALS, never a silent fallback to the ECB area — the
        // card proved a TPC static list there is never executed (h1317 U1). Both
        // must be reachable before the build because the program carries the
        // buffer's core address.
        if (sess.scal() == nullptr) {
            return refusef(err,
                           "list home scal_dram needs the scal operand shim (GGML_GAUDI_SCAL_OPERANDS=1 so "
                           "scal_init runs); refusing rather than using the ECB area");
        }
        if (scal_copy_cached() == nullptr) {
            return refusef(err,
                           "list home scal_dram needs the scal copy transport (GGML_GAUDI_SCAL_COPY=1); "
                           "refusing rather than using the ECB area");
        }
        // Allocate ONCE per fd (later passes reuse the buffer); report the
        // staging destination VA and the dispatch's core address. The first ask
        // fixes the size: the cache reserves its whole budget up front, and a
        // refused budget falls back to the plain home (cache degraded, not the
        // pass refused). A home already fixed smaller than the budget keeps
        // the cache off (no repeated refuse-and-fallback). R8: the plain home
        // is `list_slots` 64 KiB regions, one per possible in-flight pass.
        // h1357: an active cache holds its budget AND one plain home, so an
        // uncached pass (e.g. one carrying an MME dispatch) has a region of its
        // own that the cache never writes; see scal_pass_plain_slot_off. The
        // sum must not wrap: a budget that large would fail the allocation
        // anyway, so degrade the cache rather than reserve a short home.
        const uint32_t plain_home    = (uint32_t) SCAL_PASS_DEFAULT_AREA * list_slots;
        bool           home_degraded = false;
        uint32_t       home_bytes    = scal_list_cache_home_bytes(cache_home, cfg.budget, list_slots, &home_degraded);
        if (home_degraded) {
            cache_home   = false;
            cache_active = false;
        }
        if (cache_home && ss->list_home_bytes() != 0 && ss->list_home_bytes() < home_bytes) {
            cache_home   = false;
            cache_active = false;
            home_bytes   = plain_home;
        }
        if (!ss->list_home(home_bytes, &list_area_va, &list_area_core, err)) {
            if (!cache_home) {
                return false;  // list_home named and logged the reason
            }
            GGML_LOG_WARN("ggml-gaudi: scal-tpc-pass: list cache home of %u B unavailable; falling back to "
                          "the %u-B home and disabling the list cache — the list cache is NOT active for "
                          "this process (with the cache on by default, this warning is the only sign)\n",
                          cfg.budget, plain_home);
            cache_home   = false;
            cache_active = false;
            if (!ss->list_home(plain_home, &list_area_va, &list_area_core, err)) {
                return false;
            }
        }
        // The slot geometry comes from the buffer actually held (a later,
        // smaller ask returns the larger first-ask buffer), so every pass
        // computes the same offsets.
        const uint32_t held = ss->list_home_bytes();
        slot_home_bytes = (held / list_slots) & ~0xFFu;
        slot_off        = list_slot * slot_home_bytes;
        slot_va         = list_area_va + slot_off;
        slot_core       = list_area_core + slot_off;
        if (!cache_active) {
            // h1357: never stage over the cache's region. When the held home
            // also reserves the cache's budget, the plain path takes the last
            // SCAL_PASS_DEFAULT_AREA bytes of this slot; with a plain-only home
            // the offset is 0 and today's addresses are unchanged.
            plain_off = scal_pass_plain_slot_off(held, list_slots);
            slot_va   += plain_off;
            slot_core += plain_off;
            // The plain path stages one pass's lists into its slot. Cap the host
            // stage at one 64 KiB area even if a larger buffer is held.
            const uint32_t stage_bytes = slot_home_bytes < SCAL_PASS_DEFAULT_AREA ? slot_home_bytes
                                                                                 : SCAL_PASS_DEFAULT_AREA;
            list_stage.assign(stage_bytes, 0);
            list_area       = list_stage.data();
            list_area_bytes = stage_bytes;
        } else if (!o.mmes.empty()) {
            // h1457: a first-sighting eligible MME pass stages through the same
            // plain region an ineligible pass uses (past the cache's entries).
            plain_off = scal_pass_plain_slot_off(held, list_slots);
        }
    }

    // h1317 Item 26 / Item 29 / Item 38: the program-shape knobs are per-pass
    // decisions read here, so the pure builder stays env-free and the caller's
    // opts are not mutated.
    const scal_pass_list_end list_end = knobs.list_end();
    const bool               cpu_all  = knobs.cpu_all();
    // h1464 A12: non-owning view of o with the per-pass scalar overrides; the
    // caller's mmes vector is bound by reference (no deep copy).
    scal_pass_build_opts build_opts(o);
    // h1331: GGML_GAUDI_SCAL_PASS_BARRIERS now parses to none/dispatch/launch;
    // unset/empty/"0" is none (today), "launch" is the per-launch pair, any
    // other value is the historical per-dispatch bracket.
    build_opts.bracket         = knobs.bracket();
    build_opts.barrier_bracket = knobs.adds_barriers();
    // R9: depth 2 queues the next program before the previous pass is retired.
    // A bracket-less program let two queued programs run out of order (the
    // second finished 2.8 us before the first), so a wait chunk could spin on
    // an engine ahead of the chunk that publishes its word. Force Synapse's
    // per-launch ALLOC_BARRIER_V2 + DISPATCH_BARRIER pair on every program.
    // Depth 1 is untouched.
    if (knobs.queue_depth() > 1) {
        build_opts.bracket         = scal_pass_bracket::launch;
        build_opts.barrier_bracket = false;
    }
    build_opts.list_end        = list_end;
    build_opts.cpu_all         = cpu_all;
    build_opts.split           = knobs.splits();
    // h1331: the grouping rule. split (the default) keeps today's lists byte
    // for byte, whatever the chunk flags say; merge honours them.
    build_opts.rounding        = knobs.rounding();
    // h1317 Item 29 / Item 31: engagement proof — ONE line at pass init when
    // either new knob is non-default. Nothing is printed on the default path.
    if (list_end != scal_pass_list_end::switch_cq || cpu_all) {
        GGML_LOG_INFO("[scal-pass] list_end=%s cpu_all=%d\n", scal_pass_list_end_name(list_end),
                      cpu_all ? 1 : 0);
    }

    scal_tpc_pass_plan plan;
    // h1320 Item 3: time the list build, the list staging and the submit loop
    // only when GGML_GAUDI_SCAL_PASS_TIMING is on. OFF = one cached flag check
    // and no clock read, so the submitted bytes and the pass's behaviour are
    // unchanged.
    const bool timing = knobs.timing();
    // The program the submit loop reads: `program` on today's path, or the
    // built/cached bytes under the list cache.
    const uint8_t * program_ptr = nullptr;

    if (cache_active) {
        // h1322 lever E2: build and stage only on a miss; a hit re-submits the
        // lists already resident in their slot and the program built for it.
        // R8: one cache per (fd, list slot); each owns its own half of the home.
        // h1464 A8: a caller supplying both pointers skips the registry access.
        scal_list_cache_registry * registry = nullptr;
        if (o.list_cache == nullptr || o.list_cache_engaged == nullptr) {
            registry = &cache_registry();
        }
        const uint32_t   per_slot_budget = (cfg.budget / list_slots) & ~0xFFu;
        scal_list_cache & cache =
            o.list_cache != nullptr ? *o.list_cache : registry->by_fd_slot[{ fd, list_slot }];
        bool & engaged = o.list_cache_engaged != nullptr ? *o.list_cache_engaged : registry->engaged;
        // h1464 A13: reuse the cache's program/builder scratch across misses.
        std::vector<uint8_t> & built_program = cache.program_scratch();
        built_program.clear();
        build_opts.scratch = &cache.build_scratch();
        cache.configure(true, per_slot_budget);
        if (!engaged) {
            engaged = true;
            // Depth 1 prints the shipped line byte for byte.
            if (list_slots > 1) {
                GGML_LOG_INFO("[gaudi-scal-cache] scal list cache: on, budget %u B (%s), %u pass slot(s)\n",
                              cfg.budget, cfg.budget_is_default ? "default" : "set", list_slots);
            } else {
                GGML_LOG_INFO("[gaudi-scal-cache] scal list cache: on, budget %u B (%s)\n", cfg.budget,
                              cfg.budget_is_default ? "default" : "set");
            }
            // The fast key path is the only key path; named once at engagement
            // (never per pass).
            GGML_LOG_INFO("[gaudi-scal-cache] scal list cache: fast key path on\n");
        }
        scal_copy * sc = scal_copy_cached();
        if (sc == nullptr) {  // the check above passed; this is unreachable
            return refusef(err, "list home scal_dram: the scal copy transport is unavailable at the stage");
        }
        auto build_stage = [&](uint32_t off, scal_tpc_pass_plan * p, std::vector<uint8_t> * prog,
                               std::string * e) -> bool {
            // Worst case for this pass's list area: one pair per chunk plus
            // one 768-B pair per MME record (h1457).
            const uint32_t worst = scal_list_cache_worst_bytes(n, build_opts.mmes.size());
            // h1457: a first-sighting eligible MME pass is built and staged in
            // the plain region (off == plain_off, past the cache), with the plain
            // path's 64 KiB area ceiling; a cached pass stages inside the cache
            // region with its own worst-case stage. The destination VA and core
            // address are slot_va/slot_core + off in both cases.
            const uint32_t plain_cap = slot_home_bytes < SCAL_PASS_DEFAULT_AREA ? slot_home_bytes
                                                                                 : SCAL_PASS_DEFAULT_AREA;
            const uint32_t stage_cap =
                (plain_off != 0 && off == plain_off) ? (worst < plain_cap ? worst : plain_cap) : worst;
            std::vector<uint8_t> & stage = cache.stage_scratch();
            stage.assign(stage_cap, 0);
            prog->assign(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
            std::chrono::steady_clock::time_point b0;
            if (timing) {
                b0 = std::chrono::steady_clock::now();
            }
            const bool ok = scal_tpc_pass_build(chunks, n, build_opts, stage.data(), (uint32_t) stage.size(),
                                                slot_core + off, prog->data(), (uint32_t) prog->size(), p, e);
            if (timing) {
                scal_pass_timing_add_build(scal_pass_elapsed_us(b0, std::chrono::steady_clock::now()));
            }
            if (!ok) {
                return false;
            }
            std::chrono::steady_clock::time_point s0;
            if (timing) {
                s0 = std::chrono::steady_clock::now();
            }
            const uint64_t dst = slot_va + off;
            const bool     staged = sc->h2d(dst, stage.data(), p->area_bytes);
            if (timing) {
                scal_pass_timing_add_stage(scal_pass_elapsed_us(s0, std::chrono::steady_clock::now()));
            }
            if (!staged) {
                if (e != nullptr) {
                    char msg[192];
                    std::snprintf(msg, sizeof(msg), "list home scal_dram: staging %u B to va 0x%llx failed",
                                  p->area_bytes, (unsigned long long) dst);
                    *e = msg;
                }
                return false;
            }
            p->staged_bytes = p->area_bytes;
            return true;
        };
        if (!scal_tpc_pass_cache_select(cache, chunks, n, build_opts, build_opts.recipe_base_va, plain_off, &plan,
                                        &program_ptr, &built_program, build_stage, err)) {
            return false;
        }
    } else {
        // Today's path: build into the host stage/ECB area and, for the scal-DRAM
        // home, stage the used prefix to the base.
        std::chrono::steady_clock::time_point build_t0;
        if (timing) {
            build_t0 = std::chrono::steady_clock::now();
        }
        if (o.list_cache != nullptr) {
            build_opts.scratch = &o.list_cache->build_scratch();
        }
        program.assign(SCAL_PASS_MAX_PROGRAM_STAGE, 0);
        const bool built = scal_tpc_pass_build(chunks, n, build_opts, list_area, list_area_bytes, slot_core,
                                               program.data(), (uint32_t) program.size(), &plan, err);
        if (timing) {
            scal_pass_timing_add_build(scal_pass_elapsed_us(build_t0, std::chrono::steady_clock::now()));
        }
        if (!built) {
            return false;
        }
        // Stage the lists into the scal-DRAM home over the PDMA transport. h2d
        // waits its own completion group, so the bytes are in DRAM before the
        // scheduler program is submitted.
        if (home == scal_pass_list_home::scal_dram) {
            scal_copy * sc = scal_copy_cached();
            if (sc == nullptr) {  // the check above passed; this is unreachable
                return refusef(err, "list home scal_dram: the scal copy transport is unavailable at the stage");
            }
            // h1320 Item 3: h2d waits its own completion group, so this bucket is
            // the exposed list staging (the copy AND its completion wait).
            std::chrono::steady_clock::time_point stage_t0;
            if (timing) {
                stage_t0 = std::chrono::steady_clock::now();
            }
            const bool staged = sc->h2d(slot_va, list_stage.data(), plan.area_bytes);
            if (timing) {
                scal_pass_timing_add_stage(scal_pass_elapsed_us(stage_t0, std::chrono::steady_clock::now()));
            }
            if (!staged) {
                return refusef(err, "list home scal_dram: staging %u B to va 0x%llx failed", plan.area_bytes,
                               (unsigned long long) slot_va);
            }
            plan.staged_bytes = plan.area_bytes;
        }
        program_ptr = program.data();
    }
    plan.list_home = home;
    // h1317 Item 3: the ring's stream id. compute0's firmware index is 0; the
    // raw ring's default (31) is outside every configured compute set. The
    // knob lets the ring follow a configured compute stream.
    plan.stream_id = knobs.ring_stream_id();
    // h1317: the route the submit used. The vendor route submits on scal's
    // named compute0 stream, so it reports that name; the raw ring has no
    // named scal stream and leaves it empty.
    plan.route       = route;
    plan.stream_name = route == scal_pass_route::vendor ? "compute0" : "";

    if (plan_out != nullptr) {
        *plan_out = plan;
    }

    // The raw ccb ring is registered only for the raw_ring route. In vendor
    // mode the vendor's own stream API fetches the program; registering our
    // ring would change the stream the FW polls and is exactly the route the
    // card proved dead (§11.213).
    if (route == scal_pass_route::raw_ring) {
        if (!ss->registered() || ss->stream_id() != plan.stream_id) {
            if (ss->registered()) {
                ss->unregister_ring();  // the old ccb entry must not stay pointing at our ring
            }
            std::string reg_err;
            if (!ss->register_ring(plan.stream_id, &reg_err)) {
                return refusef(err, "scal ring registration at stream %u failed: %s", plan.stream_id,
                               reg_err.empty() ? "(no reason reported)" : reg_err.c_str());
            }
        }
        GGML_LOG_DEBUG("ggml-gaudi: scal-tpc-pass: ring stream %u\n", plan.stream_id);
    }

    // The completion seed MUST be read before the submit: an increment that
    // lands first is already counted by the seed, and seed + delta would then
    // wait for an increment that can never arrive (the scal_cg_seed_compute
    // rule). expected_delta == 0 means "submit, do not wait".
    uint32_t seed = 0;
    if (o.expected_delta != 0) {
        if (!detail::mme_sob_read(fd, o.sob_addr, &seed, session_knobs::instance().arc_debug())) {
            return refusef(err, "cannot read sync object 0x%08x before the submit", o.sob_addr);
        }
    }

    // h1317 Item 38: queue every program of the pass on the same stream, in
    // order, with no wait and no other operation between them (the completion
    // seed above was read ONCE, before the first). The list area was staged once,
    // above; each program is self-contained (<=256 B, its own recipe update), and
    // a program that would straddle a 256-B window in the stream's command buffer
    // is padded by the STREAM, never here. A failure after an earlier program was
    // accepted leaves a PARTLY submitted pass; report that by name.
    // h1320 Item 3: the submit loop (all programs) is one bucket — the exposed
    // per-program submit work on the host.
    std::chrono::steady_clock::time_point submit_t0;
    if (timing) {
        submit_t0 = std::chrono::steady_clock::now();
    }
    // h1337 Item 3: the ONE-TIME monitor arming program, on the same stream and
    // BEFORE the first merged pass's program (program order). It writes config,
    // payload address and data (and the arm) once; each per-op program re-writes
    // the arm word for every monitor (an armed monitor is not assumed to stay
    // armed). A build/submit failure refuses the pass by name. h1391: one
    // arming program per MME record that is due (each record owns its monitor
    // triple; a K=1 pass emits exactly one). The `scal_tpc_pass_build_arm`
    // bytes are unchanged; only the submit prepends the resets below.
    //
    // h1394: a monitor is LEVEL-TRIGGERED AT ARM (the arm write fires it at
    // once when the watched SOB already satisfies its `>=` target). This
    // program runs before the pass program's own resets, so a monitor armed
    // after an earlier pass that left the shared objects high (a K=2 cumulative
    // pass ends at 0x401=48 / 0x400=4; a K=1 pass at 0x401=24 / 0x400=2) fired
    // at arm, credited its consumer fence early (the next pass's MME ran before
    // its dequant), and the per-op re-arm then fired it a second time at target
    // with no consumer left, leaking a fence credit into every later pass. The
    // per-op program's reset-before-arm order is proven by the K=1 serial tail;
    // this program had no resets. Prepend the pass's object resets (the same
    // writes the per-op program emits at its head) so every watched SOB is 0
    // when the monitors arm, and the first fire is the real producer's target.
    for (size_t r = 0; r < o.mmes.size(); r++) {
        const scal_pass_mme & m = o.mmes[r];
        if (!m.arm_due) {
            continue;
        }
        // Deduplicated reset writes, emitted at the head of the first arming
        // program (a watched SOB must be 0 before any monitor is armed, h1394).
        std::vector<scal_pass_mme::mme_lbw> resets;
        for (size_t rr = 0; rr < o.mmes.size(); rr++) {
            // h1410: a multi-bank record owns its SOB pair (disjoint per
            // record), so its arming program resets only its own pair; the
            // shared K=2 cumulative / legacy records keep the all-record set.
            if (m.multi_bank && rr != r) {
                continue;
            }
            const scal_pass_mme & mr = o.mmes[rr];
            for (uint32_t i = 0; i < mr.n_reset; i++) {
                bool dup = false;
                for (const scal_pass_mme::mme_lbw & e : resets) {
                    if (e.addr == mr.reset[i].addr) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    resets.push_back(mr.reset[i]);
                }
            }
        }
        // h1412: a cast-chain record's arming program also resets the previous
        // record's cast SOB before arming its chain monitor (the monitor is
        // level-triggered at arm; a stale value would credit the fence early).
        if (m.has_arm_reset) {
            bool dup = false;
            for (const scal_pass_mme::mme_lbw & e : resets) {
                if (e.addr == m.arm_reset.addr) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                resets.push_back(m.arm_reset);
            }
        }
        // h1403 (W8): the arming writes may not fit ONE 256-B program once the
        // fan-out payload banks are included (an armed slot is 5 LBW = 60 B, a
        // payload bank 4 LBW = 48 B; a 4-destination group is 17 LBW = 204 B).
        // Split into consecutive programs on the same stream, resets first and
        // before every arm; a group is never split (its payload banks must be
        // configured before its armed monitor can fire).
        std::string aerr;
        bool        submit_failed = false;
        auto        submit_arm_prog = [&](const uint8_t * buf, uint32_t len) -> bool {
            const bool aok = route == scal_pass_route::vendor ? ss->submit_vendor_program(buf, len, &aerr) :
                                                                 ss->submit_packet(buf, len, &aerr);
            if (!aok) {
                submit_failed = true;
            }
            return aok;
        };
        uint8_t  arm_prog[256] = {};
        uint32_t w             = 0;
        bool     ok            = true;
        auto     flush_prog    = [&]() -> bool {
            if (w == 0) {
                return true;
            }
            if (!submit_arm_prog(arm_prog, w)) {
                return false;
            }
            std::memset(arm_prog, 0, sizeof(arm_prog));
            w = 0;
            return true;
        };
        for (const scal_pass_mme::mme_lbw & rs : resets) {
            if (ecb::sched_write_lbw(arm_prog + w, (uint32_t) (sizeof(arm_prog) - w), rs.addr, rs.val) !=
                SCAL_PASS_LBW_WRITE_BYTES) {
                ok = false;
                break;
            }
            w += SCAL_PASS_LBW_WRITE_BYTES;
        }
        uint32_t gi = 0;
        while (ok && gi < m.n_mon) {
            uint32_t gj = gi + 1;
            if (m.mon[gi].arm_word != 0u) {
                while (gj < m.n_mon && m.mon[gj].arm_word == 0u) {
                    gj++;
                }
            }
            // h1403 (W8): a non-zero mask selects whole groups only (all slots
            // of a group share the armed monitor's config write and payload
            // banks); a group is never split across programs.
            if (m.mon_arm_mask != 0u) {
                const uint32_t gmask = ((1u << (gj - gi)) - 1u) << gi;
                if ((m.mon_arm_mask & gmask) == 0u) {
                    gi = gj;
                    continue;
                }
            }
            uint32_t g_need = 0;
            for (uint32_t t = gi; t < gj; t++) {
                g_need += (m.mon[t].arm_word != 0u ? 5u : 4u) * SCAL_PASS_LBW_WRITE_BYTES;
            }
            if (w > 0 && w + g_need > sizeof(arm_prog)) {
                if (!flush_prog()) {
                    ok = false;
                    break;
                }
            }
            const uint32_t an = scal_tpc_pass_build_arm(m.mon + gi, gj - gi, arm_prog + w,
                                                         (uint32_t) (sizeof(arm_prog) - w));
            if (an == 0) {
                ok = false;
                break;
            }
            w += an;
            gi = gj;
        }
        if (ok && !flush_prog()) {
            ok = false;
        }
        if (!ok) {
            if (submit_failed) {
                if (o.mmes.size() == 1) {
                    return refusef(err, "mme list: one-time arming submit failed: %s",
                                   aerr.empty() ? "(no reason reported)" : aerr.c_str());
                }
                return refusef(err, "mme list %zu: one-time arming submit failed: %s", r,
                               aerr.empty() ? "(no reason reported)" : aerr.c_str());
            }
            if (o.mmes.size() == 1) {
                return refuse(err, "mme list: one-time arming program build failed");
            }
            return refusef(err, "mme list %zu: one-time arming program build failed", r);
        }
    }
    for (uint32_t p = 0; p < plan.n_programs; p++) {
        const uint8_t * prog      = program_ptr + plan.program_offset[p];
        const uint32_t  prog_bytes = plan.program_size[p];
        if (route == scal_pass_route::vendor) {
            // The vendor route: lay the program at the compute0 command buffer's
            // cumulative pi and call scal_stream_submit (SCAL_STREAM's own API).
            // It neither registers the raw ring nor rings the ACP PI doorbell.
            std::string vendor_err;
            if (!ss->submit_vendor_program(prog, prog_bytes, &vendor_err)) {
                if (p == 0) {
                    return refusef(err, "vendor compute0 submit failed: %s",
                                   vendor_err.empty() ? "(no reason reported)" : vendor_err.c_str());
                }
                return refusef(err,
                               "vendor compute0 submit failed at program %u of %u — the pass is PARTLY "
                               "SUBMITTED (%u of %u programs queued): %s",
                               p, plan.n_programs, p, plan.n_programs,
                               vendor_err.empty() ? "(no reason reported)" : vendor_err.c_str());
            }
        } else {
            std::string submit_err;
            if (!ss->submit_packet(prog, prog_bytes, &submit_err)) {
                if (p == 0) {
                    return refusef(err, "scal submit failed: %s",
                                   submit_err.empty() ? "(no reason reported)" : submit_err.c_str());
                }
                return refusef(err,
                               "scal submit failed at program %u of %u — the pass is PARTLY SUBMITTED "
                               "(%u of %u programs queued): %s",
                               p, plan.n_programs, p, plan.n_programs,
                               submit_err.empty() ? "(no reason reported)" : submit_err.c_str());
            }
        }
    }
    if (timing) {
        scal_pass_timing_add_submit(scal_pass_elapsed_us(submit_t0, std::chrono::steady_clock::now()),
                                    plan.n_programs);
    }
    // h1338: this was an unconditional GGML_LOG_DEBUG, and ggml's default
    // callback prints every level, so a release test-backend-ops run wrote one
    // line per pass (71,564 lines in one perf log). It now shares the launcher's
    // per-pass trace flag (GGML_GAUDI_SCAL_PASS_TRACE, h1322 lever A): OFF by
    // default, one cached flag, and the arguments are not evaluated when off.
    if (knobs.trace()) {
        GGML_LOG_DEBUG("ggml-gaudi: scal-tpc-pass: submitted %u launches in %u program(s), %u B total, lists %u B "
                       "home=%s staged=%u B via %s%s%s\n",
                       plan.n_lists, plan.n_programs, plan.program_bytes, plan.area_bytes,
                       scal_pass_list_home_name(plan.list_home), plan.staged_bytes,
                       scal_pass_route_name(plan.route), plan.stream_name[0] != '\0' ? " " : "", plan.stream_name);
    }

    if (o.expected_delta == 0) {
        return true;
    }

    const auto t0       = std::chrono::steady_clock::now();
    const auto deadline = t0 + std::chrono::microseconds(o.timeout_us);
    uint32_t   now      = seed;
    while ((uint32_t) (now - seed) < o.expected_delta) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return refusef(err,
                           "sync object 0x%08x gained +%u of the expected +%u within %u us — completion did "
                           "not arrive",
                           o.sob_addr, (uint32_t) (now - seed), o.expected_delta, o.timeout_us);
        }
        if (!detail::mme_sob_read(fd, o.sob_addr, &now, session_knobs::instance().arc_debug())) {
            return refusef(err, "cannot read sync object 0x%08x during the wait", o.sob_addr);
        }
        if ((uint32_t) (now - seed) < o.expected_delta) {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    GGML_LOG_DEBUG("ggml-gaudi: scal-tpc-pass: retired sob 0x%08x %u -> %u (+%u) in %lld us\n", o.sob_addr, seed,
                   now, (uint32_t) (now - seed),
                   (long long) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    return true;
}

}  // namespace ggml::gaudi
