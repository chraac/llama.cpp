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

// gaudi-launch-hlthunk.cpp — the real launcher.
//
// H4 form (h3-oracle-notes §24): a TPC *descriptor* launch. The kernel's .text
// is uploaded once into device DRAM (kernel_loader); each op builds a
// `Gaudi2TpcDesc` pointing at the operand buffers, wraps it in the launch
// program (gaudi-tpc-desc.h), stages that command buffer in SRAM and submits it
// on the TPC queue. The execute packet carries an engine barrier, so the CS
// completing means the TPC finished. `launch()` waits by default; pipeline
// mode (`set_pipeline`, S8/S11-lite) submits without waiting and
// `synchronize()` drains, so a decode graph pays one wait instead of one per
// op. Each in-flight launch gets its own ring slot in SRAM.
//
// GNU/Clang only (cb/session layer); the factory falls back to the mock on
// other toolchains. The launcher owns its device fd (a second hlthunk_open —
// clean isolation from the buffer path; hlthunk handles multi-fd clients).

#include "gaudi-arc-cmds.h"  // S26: qid -> QMAN ARC (the fence's DCCM window)
#include "gaudi-backend-knobs.h"    // h1377: GGML_GAUDI_WAIT_CLOCK_THROTTLE (read once, via the backend knob table)
#include "gaudi-cb.h"
#include "gaudi-closer-plan.h"  // h1372 C1: the fused closer's chunk plan / wait indices
#include "gaudi-hlthunk-shim.h"
#include "gaudi-host-map.h"
#include "gaudi-kernel-loader.h"
#include "gaudi-launch.h"
#include "gaudi-mme-desc.h"         // h1337 Item 1: the launcher bridge declarations + mme_prepare_fp16_abt
#include "gaudi-ops.h"              // h1256: knob_getenv (the registry wrapper)
#include "gaudi-pass-queue.h"       // the pending-pass bookkeeping (depth 2 launch queue)
#include "gaudi-pass-table.h"       // h1357: L10's table (+ the merged MME record and replay apply)
#include "gaudi-prof.h"
#include "gaudi-repack.h"           // L10: gaudi_repack_generation() (repack side-effect stamp)
#include "gaudi-scal-init.h"        // S26: the QMAN DCCM window the fence lives in
#include "gaudi-scal-operands.h"    // h700: seam-on scratch allocations from global_hbm
#include "gaudi-scal-pass-knobs.h"  // h1327: the scal-pass knobs, loaded at init
#include "gaudi-scal-sync.h"        // S26: monitor programming (msg_long at absolute OBJS)
#include "gaudi-scal-tpc-pass.h"    // h1313: the h1311 scal TPC-pass submit unit
#include "gaudi-session-knobs.h"    // h1327: every session knob, read once at init
#include "gaudi-timing.h"
#include "gaudi-tpc-desc.h"
#include "ggml-impl.h"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

// ---------------------------------------------------------------------------
// h579: the l_pre internal split. Self-contained host timer (inert unless
// GGML_GAUDI_LPRE_SPLIT is set: "1"/"csv" -> stderr, any other value -> that
// file). It partitions the launcher's l_pre interval -- from the end of the
// pass setup/flush block to the start of the CB build -- into its three
// segments (the batch_writers_ deps scan, the dep-index build, and the
// partition-plan part_list build) and also times the whole interval, so the
// three can be checked against the total on the same launch. One ALL row at
// process exit. Instrumentation only: the timer build's level is never a
// cell, only its shares (h558's rule).
// ---------------------------------------------------------------------------
namespace ggml::gaudi::h579 {

#if defined(__x86_64__) || defined(__i386__)
#    define H579_TSCOUNT() ((uint64_t) __builtin_ia32_rdtsc())
#else
#    define H579_TSCOUNT()                                                \
        ((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>( \
             std::chrono::steady_clock::now().time_since_epoch())         \
             .count())
#endif

enum seg : int {
    l_pre_deps = 0,  // launcher: pass start + the batch_writers_ dependency scan
    l_pre_idx,       // launcher: oseq + group_cs + the dep-index build (batch_push_data)
    l_pre_plan,      // launcher: the partition-plan build (the part_list loop)
    l_pre_emit,      // launcher: arena_key_desc + the cache lookup + build_program + align
    l_pre_parts,     // launcher: the per-partition copy/patch/arena-push/publish loop
    l_pre_total,     // start -> the CB build (kept for continuity with the h579 record)
    nseg
};

namespace {

struct state {
    bool     on         = false;
    FILE *   out        = nullptr;
    double   cyc_per_us = 1.0;
    uint64_t n          = 0;
    uint64_t c[nseg]    = {};
};

void emit();

state & st() {
    // Heap-allocated and never freed: atexit(emit) is registered during this
    // initializer, so it runs before the static's destructor would, and an
    // emit over a destroyed static reads freed memory (h558 measured this).
    static state * s = [] {
        state *      x = new state();
        const char * v = ggml::gaudi::session_knobs::instance().lpre_split();
        if (v == nullptr || v[0] == '\0') {
            return x;
        }
        x->on = true;
        if (strcmp(v, "csv") == 0 || strcmp(v, "1") == 0) {
            x->out = stderr;
        } else {
            x->out = fopen(v, "w");
            if (x->out == nullptr) {
                x->out = stderr;
            }
        }
        // The runtime clock is not guaranteed to be the TSC; calibrate once
        // over ~20 ms instead of reading /proc/cpuinfo (h558's form).
        {
            using clock       = std::chrono::steady_clock;
            const auto     t0 = clock::now();
            const uint64_t c0 = H579_TSCOUNT();
            while (clock::now() - t0 < std::chrono::milliseconds(20)) {
            }
            const uint64_t c1 = H579_TSCOUNT();
            const double   us = std::chrono::duration<double, std::micro>(clock::now() - t0).count();
            x->cyc_per_us     = us > 0.0 ? (double) (c1 - c0) / us : 1.0;
        }
        atexit(emit);
        return x;
    }();
    return *s;
}

void emit() {
    state & s = st();
    if (!s.on || s.out == nullptr || s.n == 0) {
        return;
    }
    static const char * names[nseg] = { "l_pre_deps", "l_pre_idx",   "l_pre_plan",
                                        "l_pre_emit", "l_pre_parts", "l_pre_total" };
    FILE *              f           = s.out;
    fprintf(f, "#h579 l_pre internal split, cyc/us %.3f\n", s.cyc_per_us);
    fprintf(f, "seg,op,n");
    for (int i = 0; i < nseg; i++) {
        fprintf(f, ",%s_us", names[i]);
    }
    fprintf(f, "\n");
    fprintf(f, "seg,ALL,%llu", (unsigned long long) s.n);
    const double inv = s.n != 0 ? 1.0 / (s.cyc_per_us * (double) s.n) : 0.0;
    for (int i = 0; i < nseg; i++) {
        fprintf(f, ",%.3f", (double) s.c[i] * inv);
    }
    fprintf(f, "\n");
    fflush(f);
}

}  // namespace

// h911: internal linkage -- every use of these is in this TU (the qualified
// h579:: form resolves through the namespace either way), and without it each
// one is an external symbol with no declaration in any header.
static bool on() {
    return st().on;
}

static uint64_t tsc() {
    return H579_TSCOUNT();
}

static void begin() {
    st().n++;
}

static void add(int seg, uint64_t cycles) {
    state & s = st();
    if (seg >= 0 && seg < nseg) {
        s.c[seg] += cycles;
    }
}

}  // namespace ggml::gaudi::h579

namespace {

// L10 census, file scope so an atexit can print it: the launcher's report lives
// in debug_dump(), which llama-cli and llama-bench never call (h162's trap), and
// this is exactly the number those runs must show.
struct l10_census {
    uint64_t graphs = 0, chunks = 0, ops = 0, flushes = 0;
    uint64_t holds = 0, repack = 0, midgraph = 0, caps = 0;
    // h1406: graphs refused by the MoE rule (a MUL_MAT_ID launch list depends
    // on the ids values; the key fold is content-blind).
    uint64_t moe_ids = 0;
    // h1446: graphs refused because their build read the per-token cast cache
    // (the pass has no cast chunk, so a replay on a later token would multiply
    // the weights with the old token's activation plane).
    uint64_t token_cache = 0;
    // L10 multi-pass (h1186): `xgen` counts graphs refused because an arena
    // reset mid-build made their passes span two generations. `multi_stores` /
    // `multi_hits` count entries with >1 pass, stored and replayed.
    uint64_t xgen = 0, multi_stores = 0, multi_hits = 0;
    // h1188: host fills the build recorded and a replay re-issues (the
    // recurrent-state zero-init). Counted at note time; a replay is the only
    // consumer. Should equal the number of FILL nodes built.
    uint64_t fills   = 0;
    // h878: the pass cache's FINAL totals. Before this, hits/misses were only
    // printed under GGML_GAUDI_LAUNCH_TIMING, and the `[gaudi-pass-cache]`
    // store lines were periodic snapshots. A record that read one of those
    // reported a fraction of the run as its hit rate -- that is where the h878
    // plan's "74 hits in 13,955 graphs = 0.5 %" came from. h1256 moved the last
    // of those periodic prints to teardown (they interleaved with token text).
    uint64_t pc_hits = 0, pc_misses = 0, pc_stores = 0, pc_keys = 0;
};

l10_census g_l10;

// h913: the WAR census. One bucket per (consumer writes its dst, the producer
// wrote its dst, the producer's dst is arena scratch), plus the prevdep
// fallback edges. The deps line prints the aggregate; this prints what the
// aggregate cannot separate, and it is the number a per-activation scratch slot
// has to beat (h906). A pure increment on the hot loop.
uint64_t g_war[8]      = { 0, 0, 0, 0, 0, 0, 0, 0 };
uint64_t g_war_prevdep = 0;

void l10_census_emit() {
    // Printed whenever any pass was flushed, so the cache-OFF arm gets the same
    // chunk/op/flush totals and the two arms can be compared chunk-for-chunk.
    if (g_l10.flushes == 0) {
        return;
    }
    fprintf(stderr,
            "[gaudi-timing] --- L10 census: %llu graphs, submitted %llu chunks, %llu ops over"
            " %llu flushes, %llu host fills; refused: %llu holds, %llu repack-gen, %llu xgen,"
            " %llu caps, %llu moe-ids, %llu token-cache ---\n",
            (unsigned long long) g_l10.graphs, (unsigned long long) g_l10.chunks, (unsigned long long) g_l10.ops,
            (unsigned long long) g_l10.flushes, (unsigned long long) g_l10.fills, (unsigned long long) g_l10.holds,
            (unsigned long long) g_l10.repack, (unsigned long long) g_l10.xgen, (unsigned long long) g_l10.caps,
            (unsigned long long) g_l10.moe_ids, (unsigned long long) g_l10.token_cache);
    // h1186: passes per graph (the quantity this session made cacheable) and how
    // many of the stored/replayed entries actually held more than one pass.
    {
        const double ppg = g_l10.graphs != 0 ? (double) g_l10.flushes / (double) g_l10.graphs : 0.0;
        fprintf(stderr,
                "[gaudi-timing] --- L10 multicache: %.3f passes/graph, %llu multi-pass stored,"
                " %llu multi-pass hit ---\n",
                ppg, (unsigned long long) g_l10.multi_stores, (unsigned long long) g_l10.multi_hits);
    }
    if (g_l10.pc_hits + g_l10.pc_misses != 0) {
        const double hr = 100.0 * (double) g_l10.pc_hits / (double) (g_l10.pc_hits + g_l10.pc_misses);
        fprintf(stderr,
                "[gaudi-timing] --- L10 pass cache FINAL: %llu hits, %llu misses (%.2f %% hit),"
                " %llu stored, %llu keys ---\n",
                (unsigned long long) g_l10.pc_hits, (unsigned long long) g_l10.pc_misses, hr,
                (unsigned long long) g_l10.pc_stores, (unsigned long long) g_l10.pc_keys);
    }
    // h1320 Item 3: the scal pass's own host-cost summary, beside the census.
    // A no-op unless GGML_GAUDI_SCAL_PASS_TIMING is on and a pass was timed.
    ggml::gaudi::scal_pass_timing_dump();
}

struct l10_census_atexit {
    l10_census_atexit() { atexit(l10_census_emit); }
} g_l10_census_atexit;

}  // namespace

namespace ggml::gaudi {

// h1357: gaudi-pass-table.h carries the MME stride/size literals so that header
// stays free of the vendored mme headers. Pin them to the real values here.
static_assert(prepared_mme_engine_stride == mme::seam_engine_stride,
              "gaudi-pass-table.h: MME engine stride drifted from gaudi-mme-desc.h");
static_assert(prepared_mme_cb_bytes == mme::mme_cb_bytes,
              "gaudi-pass-table.h: MME CB size drifted from gaudi-mme-desc.h");
static_assert(prepared_mme_fenced_bytes == mme::mme_fenced_cb_bytes,
              "gaudi-pass-table.h: fenced MME CB size drifted from gaudi-mme-desc.h");

// compose forwards unset knobs as EMPTY STRINGS, so a presence check is not an
// "is enabled" check (same helper as gaudi-ops.cpp)
static bool env_on(const char * name) {
    const char * v = ggml::gaudi::knob_getenv(name);
    return v != nullptr && v[0] != '\0';
}

// "on unless exactly 0" (the CS_SINGLE / SO_PER_PART shape); init-time only
static bool env_not_zero(const char * name) {
    const char * v = ggml::gaudi::knob_getenv(name);
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

// h1191: default-ON bisect knob for the host-KV L10 fault. MULTI=0 refuses any
// prepared-pass entry with more than one pass (single-pass entries still cache).
// Inert when unset/empty.
static bool pass_cache_multi_on() {
    return session_knobs::instance().pass_cache_multi();
}

// h838/R1 — defined in gaudi-hlthunk-session.cpp (declared in the header):
// prints the live (un-retired) driver-CS list at a drain. Environment-gated
// inside (GGML_GAUDI_CS_TRACE): a no-op unless that variable is set.

namespace {

// S20's operand range (`byte_range`) and h1294's one published completion word
// (`batch_word`) now live in gaudi-pass-queue.h, beside the pending-pass queue
// that owns one entry per submitted-but-not-retired pass, and h1357's
// prepared-pass table lives in gaudi-pass-table.h. Hoisted so the launcher and
// the device-free host tests share the definitions.

}  // namespace

class hlthunk_launcher final : public launcher {
  public:
    explicit hlthunk_launcher(int fd = -1) {
        // h1327: build the session knob table now, before any launch method runs.
        (void) session_knobs::instance();
        if (fd >= 0) {
            // share the backend's device: this driver allows one hlthunk_open
            // per device per process (a second attempt returns -1)
            session_ = &gaudi_session_for_fd(fd);
            // h298: the raw-dispatch branch submits with fd_, not session_, so a
            // shared-fd launcher must alias it. Without this the raw form hands
            // -1 to every hlthunk ioctl (EBADF); only the raw branch reads fd_,
            // which is why the defect stayed invisible until that branch existed.
            fd_      = fd;
        } else {
            // standalone (tests, bring-up rungs): open our own, retrying through
            // a recovery window (EBUSY right after a faulting run)
            for (int attempt = 0; attempt < 120 && fd_ < 0; attempt++) {
                fd_ = hlthunk_open(HLTHUNK_DEVICE_DONT_CARE, /*busid*/ nullptr);
                if (fd_ < 0) {
                    usleep(250 * 1000);
                }
            }
            if (fd_ >= 0) {
                session_ = &gaudi_session_for_fd(fd_);
                owns_fd_ = true;
            }
        }
        if (session_ == nullptr || !session_->ok()) {
            GGML_LOG_ERROR("ggml-gaudi: hlthunk launcher: no usable device (fd=%d)\n", fd);
            if (owns_fd_ && fd_ >= 0) {
                hlthunk_close(fd_);
            }
            fd_      = -1;
            session_ = nullptr;
            return;
        }
        // h455 item 1: every launcher on one device fd shares the kernel-ELF +
        // LUT-arena cache. Each launcher used to upload its own 13 ELFs and
        // LUT arena — 14 pool pages of 768 MiB — and five launchers plus the
        // model and the repack arena exhausted the 126-page pool before the
        // fifth could load its kernels. The uploads are read-only and the fd
        // is process-lifetime, so the shared VAs are valid for every CB this
        // launcher submits. GGML_GAUDI_KERNEL_CACHE=0 restores the
        // per-launcher cache (the same-binary page-count A/B).
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_KERNEL_CACHE"); v != nullptr && strcmp(v, "0") == 0) {
            own_kernels_ = std::make_unique<kernel_loader>(*session_);
            kernels_     = own_kernels_.get();
        } else {
            kernels_ = &gaudi_kernel_loader_for(*session_);
        }
        // the launch path is direct-CS by construction (SRAM CBs, device-VA
        // chunks, per-op waits); the group form (S1) is legacy-only, so make
        // legacy the transport when the caller did not pick one explicitly
        if (const char * t = ggml::gaudi::knob_getenv("GAUDI_SUBMIT"); t == nullptr || t[0] == '\0') {
            setenv("GAUDI_SUBMIT", "legacy", 1);
            // h1327: a libc setenv on purpose. The session reads GAUDI_SUBMIT with
            // libc getenv; nothing reads it through gaudi-env.h's map.
        }
        // S11: one CS per graph pass. Needs the legacy group submit and the
        // ordering chunks, so it supersedes the S8 pipeline knob. ON by default
        // (2026-10-28): coherent, op gate 380/380 with and without it, and 12 %
        // ahead of the per-op path on decode. GGML_GAUDI_BATCH=0 keeps the
        // per-op CS path.
        batch_ = true;
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH"); v != nullptr && v[0] != '\0') {
            batch_ = strcmp(v, "0") != 0;
        }
        // h1358/h1385: the decode-only op-count cut (GGML_GAUDI_BATCH_CUT_OPS).
        // Read once, here, in the constructor; the per-launch test reads the
        // member and no environment. Default ON since h1385 at 7; exactly "0"
        // opts out (batch_cut_ops_ = 0); an explicit value in 1..batch_max_ops
        // overrides the threshold; unset, empty or any other value keeps 7.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_CUT_OPS"); v != nullptr && v[0] != '\0') {
            if (v[0] == '0' && v[1] == '\0') {
                batch_cut_ops_ = 0;
            } else {
                const unsigned long n = strtoul(v, nullptr, 0);
                if (n >= 1 && n <= batch_max_ops) {
                    batch_cut_ops_ = (uint32_t) n;
                }
            }
        }
        // h1452: the op-count cut's tail merge (GGML_GAUDI_BATCH_CUT_TAIL_MERGE,
        // default ON, exactly "0" off). Constructor-read through backend_knobs;
        // the per-launch path reads the member and no environment.
        batch_cut_tail_merge_ = ggml::gaudi::backend_knobs::instance().batch_cut_tail_merge();
        // h1312: fold each partition's wait chunk into its op chunk, so a pass
        // submits one CB per partition instead of two. Default ON (2026-12-06);
        // with the knob unset or empty the chunk list is the merged one, and
        // only the literal "0" restores the pre-change (unfolded) list. Read
        // once, in this per-launcher constructor.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_MERGE_WAIT"); v != nullptr && v[0] != '\0') {
            merge_wait_ = strcmp(v, "0") != 0;
        }
        // h1313/h1332: route a batch pass's TPC command buffers through the
        // h1311 scal submit unit (per-launch static lists, program order,
        // compute0). The DEFAULT route since 2026-12-10: the pass is ON unless
        // GGML_GAUDI_SCAL_PASS is exactly "0", the explicit opt-out that leaves
        // the legacy submit path byte-identical to the pre-change backend. Read
        // once, in this per-launcher constructor.
        scal_pass_on_ = !ggml::gaudi::scal_pass_knob_off();
        // h1337 Item 1: the claim's MME dispatch rides the pass's scheduler
        // program instead of its own transport. h1357: DEFAULT ON — unset or
        // empty (and any value but exactly "0") engages it; the literal "0"
        // is the opt-out. Read once, here, in the per-launcher constructor.
        // h1357: the L10 prepared-pass cache is NO LONGER disabled under this
        // knob: a pass that carries a merged MME stores the dispatch and its two
        // CB images with the chunk list, and a replay re-publishes them (see
        // pass_cache_on() and pass_cache_replay()).
        {
            const char * v     = ggml::gaudi::knob_getenv("GGML_GAUDI_MME_IN_PASS");
            claim_mme_in_pass_ = v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
        }
        // h1337 diagnostic bisect: GGML_GAUDI_MME_IN_PASS_DIAG is a bitmask,
        // meaningful only under MME_IN_PASS, read ONCE here. 1: no widen fence;
        // 2: no cast->MME fence (MME buffers unfenced, mons 1300/1301 off);
        // 4: no per-op object resets; 8: no per-op re-arm words; 16: print
        // dcore0 SOB 0x401/0x400 before each merged program and when its pass's
        // words are reached or time out. It changes only the mechanism's
        // packets; with it unset the knob path is byte-identical.
        if (claim_mme_in_pass_) {
            if (const char * d = ggml::gaudi::knob_getenv("GGML_GAUDI_MME_IN_PASS_DIAG");
                d != nullptr && d[0] != '\0') {
                mme_diag_ = (uint32_t) std::strtoul(d, nullptr, 0);
            }
        }
        // h1317 Item 36: when the scal pass is engaged — the flag above AND the
        // scal session the device constructor brought up — Synapse's launch
        // form becomes the process default. Armed HERE, in the per-launcher
        // constructor: no build_program call exists in this constructor and the
        // launcher is fully constructed before any launch method runs, so the
        // default is in force before this process builds its first program (the
        // wait/signal CBs, the pass cache and the per-op CBs are all built from
        // launch methods, never the constructor). GGML_GAUDI_TPC_LAUNCH_FORM=
        // default restores our form under the scal pass.
        if (scal_pass_on_ && session_->scal() != nullptr) {
            tpc::tpc_arm_scal_pass_default(true);
        }
        // h1326 Item 1 / h1464 P11: resolve the launch form and the op tpc_cmd
        // state ONCE here, after the default is armed (the first
        // tpc_launch_form() call prints the engagement line). The build path
        // passes both resolved states into op_program_prefetch / build_program
        // and the cache-key variant instead of re-reading the process slots.
        tpc_launch_form_state_ = tpc::tpc_launch_form();
        tpc_cmd_op_state_      = tpc::tpc_cmd_op_state();
        launch_form_           = tpc_launch_form_state_.form;
        // R2/R9/R10: the scal pass's launch-queue depth, read ONCE here (the
        // scal-pass knob class's constructor). `1` is today's behaviour; `2`
        // submits pass N before retiring N-1 on the scal route. The queue only
        // exists once scal_init has run: without it, keep depth 1 by name.
        queue_depth_ = ggml::gaudi::scal_pass_knobs::instance().queue_depth();
        if (queue_depth_ > 1 && !(scal_pass_on_ && session_ != nullptr && session_->scal() != nullptr)) {
            GGML_LOG_WARN(
                "ggml-gaudi: scal-pass: GGML_GAUDI_SCAL_PASS_QUEUE=2 needs the scal pass (on unless "
                "GGML_GAUDI_SCAL_PASS=0) and the scal session; keeping depth 1\n");
            queue_depth_ = 1;
        }
        batch_pending_ = pending_pass_queue(queue_depth_);
        // h38 item 0: opt-in CB dump. Read once here, not per partition: this
        // sits on the build path every op takes, and three getenv scans per
        // partition CB would show up in the host term.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_CB_DUMP"); v != nullptr && v[0] != '\0') {
            cb_dump_dir_ = v;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_CB_DUMP_KERNEL"); v != nullptr && v[0] != '\0') {
            cb_dump_filter_ = v;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_CB_DUMP_MAX"); v != nullptr && v[0] != '\0') {
            cb_dump_max_ = (uint64_t) strtoull(v, nullptr, 0);
        }
        // S13-B/S21: keep the pass image durable. The completion mailbox loses
        // its ring (a per-pass sequence value replaces it) and the command
        // buffers live in a session-resident, content-addressed SRAM arena, so
        // a pass stages only the bytes it has never built before. =0 restores
        // the pre-S13-B per-pass image (ring, constant target 1, every byte
        // re-staged each pass) — the same-binary A/B.
        img_arena_ = true;
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_IMG_ARENA"); v != nullptr && v[0] != '\0') {
            img_arena_ = strcmp(v, "0") != 0;
        }
        // h34 item 0: a collision probe for the arena's content key — a
        // different seed cannot reproduce a specific 64-bit key, so a defect
        // that moves or disappears with the seed is a key collision.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ARENA_SEED"); v != nullptr && v[0] != '\0') {
            arena_seed_ = strtoull(v, nullptr, 0);
        }
        // ceiling probe: emit no ordering chunks at all (no publish, no wait).
        // Incoherent by design — it answers "what would removing every ordering
        // chunk buy", which is the budget for a kernel-side publish/wait.
        batch_noorder_ = env_on("GGML_GAUDI_BATCH_NOORDER");
        // h28 probe A: the wait chunk's dispatch cost without its dependency.
        // Explicit "0" must be an OFF arm here (env_on treats "0" as ON), and
        // docker compose forwards unset knobs as an empty string.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_NOSPIN"); v != nullptr && v[0] != '\0') {
            order_nospin_ = strcmp(v, "0") != 0;
        }
        // S26: replace the consumer-side wait chunk (a TPC spin on DRAM
        // completion words) with the hardware fence gate card-proven on
        // 2026-11-04. Every launch carries the pass sequence in its TPC
        // descriptor's completion sync object (desc.so.message = seq writes the
        // value, no add, no reset, no overflow bookkeeping), and the consumer's
        // chunk arms one monitor per producer queue (>= seq, level-triggered at
        // arm so submission order does not matter) writing its own QMAN's
        // CP_FENCE<i>_RDATA_<stream>, then packet_fence. Only same-dcore
        // dependencies qualify: an SM monitor watches its own dcore's SOBs.
        order_fence_        = env_on("GGML_GAUDI_ORDER_FENCE");
        // h69: cached, because the per-chunk kind census asks once per chunk
        order_trace_        = env_on("GGML_GAUDI_ORDER_FENCE_TRACE");
        // one-variable probe (§16): move ONLY the descriptor's SO address and
        // keep so.message = 0, i.e. no ordering signal at all. If the plain path
        // stays coherent the address is free and the carrier's breakage is the
        // value it writes; if it corrupts, the SO address is the launcher's CS
        // completion signal and the carrier cannot borrow the field.
        order_so_move_      = env_on("GGML_GAUDI_ORDER_SO_ADDR");
        // arm-only probe: emit the monitors but no packet_fence, so the pass
        // retires (unordered) and the SOBs can be read back afterwards
        order_fence_nowait_ = env_on("GGML_GAUDI_ORDER_FENCE_NOWAIT");
        order_reset_pass_   = env_on("GGML_GAUDI_ORDER_RESET");
        order_arm_early_    = env_on("GGML_GAUDI_ORDER_ARM_EARLY");
        order_signal_qman_  = env_on("GGML_GAUDI_ORDER_SIGNAL");
        if (ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_MON") != nullptr &&
            ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_MON")[0] != '\0') {
            order_sig_ = strcmp(ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_MON"), "1") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_LBW"); v != nullptr && v[0] != '\0') {
            order_lbw_ = strcmp(v, "0") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_PROBE"); v != nullptr && v[0] != '\0') {
            order_fence_probe_ = (uint32_t) strtoul(v, nullptr, 0) & 0x7u;
        }
        // item 1 note / item 2 knob: the vendor's fence CB carries
        // REGISTER|MESSAGE on every packet (eng_msg); ours are `none` on the
        // msg_longs and `eng` on the packet_fence. =1 switches the arm CB to
        // the vendor's barrier, so a regression can be attributed to it.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_BARRIERS");
            v != nullptr && v[0] != '\0') {
            order_bar_ = strcmp(v, "0") != 0 ? cb::barrier::eng_msg : cb::barrier::none;
        }
        // S26 isolation (h66): drop the descriptor's completion SO WRITE and
        // nothing else. The TPC's LBW write into its dcore's SM is the only
        // TPC-side memory access this carrier adds, and `tpc_lbw_bresp_err` on
        // DCORE0_TPC0 is a fault on exactly that path — but it cannot be
        // isolated by NOWAIT, because NOWAIT keeps the write (it only omits the
        // packet_fence). With the write off the fences can never open, so this
        // knob implies NOWAIT; every arm is still emitted, the monitors still
        // arm, and the pass retires unordered.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_SO_WRITE");
            v != nullptr && v[0] != '\0') {
            order_so_write_ = strcmp(v, "0") != 0;
            if (!order_so_write_) {
                order_fence_nowait_ = true;  // a fence with no producer write only stalls
            }
        }
        order_vendor_arm_ = env_on("GGML_GAUDI_ORDER_VENDOR_ARM");
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_DRVWAIT"); v != nullptr && v[0] != '\0') {
            // "cross" puts the driver wait only where the spin is ALREADY the
            // fallback (a producer on another dcore, which a monitor cannot
            // see). There the driver cost replaces an existing one instead of
            // adding to a fast path — the only shape the A/B left open.
            order_drv_cross_only_ = strcmp(v, "cross") == 0;
            order_drv_wait_       = strcmp(v, "0") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_TARGET"); v != nullptr && v[0] != '\0') {
            order_target_live_ = strcmp(v, "live") == 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_MAXPROD"); v != nullptr && v[0] != '\0') {
            order_max_prod_ = (uint32_t) strtoul(v, nullptr, 0) & 0x7u;
            if (order_max_prod_ == 0) {
                order_max_prod_ = 4;
            }
        }
        if (order_fence_) {
            fprintf(stderr,
                    "[s26-cfg] fence=%d nowait=%d arm=spec bar=%d so_write=%d so_base=%u "
                    "vendor_arm=%d maxprod=%u drvwait=%d\n",
                    (int) order_fence_, (int) order_fence_nowait_, (int) order_bar_, (int) order_so_write_,
                    order_so_slot_base, (int) order_vendor_arm_, order_max_prod_, (int) order_drv_wait_);
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_POLL"); v != nullptr && v[0] != 0) {
            order_poll_ms_ = (long) strtol(v, nullptr, 0);
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_READ_QID"); v != nullptr && v[0] != 0) {
            order_dbg_qid_ = (uint32_t) strtoul(v, nullptr, 0);
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_SO_SLOT"); v != nullptr && v[0] != '\0') {
            order_so_slot_base = (uint32_t) strtoul(v, nullptr, 0) & 0x3FFu;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ORDER_FENCE_MON_BASE");
            v != nullptr && v[0] != '\0') {
            order_mon_base_   = (uint32_t) strtoul(v, nullptr, 0) & 0x7FF;
            order_mon_forced_ = true;  // an explicit base wins over the pool
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_SYNC"); v != nullptr && v[0] != '\0') {
            // Default is the chunk carrier: it is the only one that is sound on
            // this part (card, 2026-10-29 — one TPC is 5/5 CPU-exact, many TPCs
            // are not with the in-kernel spin, while the chunk carrier is 5/5
            // either way). "kernel" opts into kernels/sync_gaudi2.h for
            // measurement only — it is fast and NOT deterministic.
            batch_sync_kernel_ = strcmp(v, "kernel") == 0;
        }
        // measurement knobs (see h4-next-plan §2, S11 open bug):
        //  _FLUSH_EACH   submit+wait after every op, so a pass holds one op.
        //                Splits "the intra-pass chunk form is wrong" from "the
        //                intra-pass ordering is wrong": everything else (image,
        //                publish, SO reset, group submit) stays identical.
        //  _OP_DELAY     QMAN delay cycles before each non-first op's chunks,
        //                i.e. a gap *between* ops inside the pass (the pass-end
        //                delay knob cannot test producer->consumer visibility).
        batch_flush_each_ = env_on("GGML_GAUDI_BATCH_FLUSH_EACH");
        // WAR ordering (record inputs as writers too) is ON in batch mode: a
        // pass queues many ops, so a buffer an earlier op still reads can be
        // rewritten by a later one, and the shared scratch buffers make that
        // reachable without any unusual aliasing. =0 restores the old default.
        batch_war_        = batch_;
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_WAR"); v != nullptr && v[0] != '\0') {
            batch_war_ = strcmp(v, "0") != 0;
        }
        // h150: a consumer's INPUT waits only on producers that actually WROTE
        // the range (RAW). The default; =0 is the old rule (every overlapping
        // record, which ordered reader->reader pairs such as ffn gate->up for
        // nothing). Kept as the same-binary A/B control.
        batch_input_raw_ = true;
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_RAWIN"); v != nullptr && v[0] != '\0') {
            batch_input_raw_ = strcmp(v, "0") != 0;
        }
        // default ON (see the fallback in launch()); only an explicit =0 disables
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_PREVDEP"); v != nullptr && v[0] != '\0') {
            batch_prevdep_ = strcmp(v, "0") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_OP_DELAY"); v != nullptr && v[0] != '\0') {
            batch_op_delay_ = (uint32_t) strtoul(v, nullptr, 0);
        }
        // S13 chunk diet: work items a partition must have before an elementwise
        // (non-GEMV) decode launch is allowed to take that partition; the cap
        // never drops below 4 partitions. 0 disables the diet outright.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_MIN_ITEMS_PER_PART"); v != nullptr && v[0] != '\0') {
            min_items_per_part_ = (uint32_t) strtoul(v, nullptr, 0);
        }
        // S13 item 2: defer each batch pass's wait to the next flush so the
        // host build and the staging DMA of pass N+1 overlap the device's
        // execution of pass N. =0 restores "submit then wait" (the A/B).
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_PIPE"); v != nullptr && v[0] != '\0') {
            batch_pipe_ = strcmp(v, "0") != 0;
        }
        // h1327: everything batch_flush() used to ask the environment, asked
        // here once. The flush path reads no knob.
        batch_trace_    = env_on("GGML_GAUDI_BATCH_TRACE");
        op_trace_       = env_on("GGML_GAUDI_OP_TRACE");
        img_hash_path_  = ggml::gaudi::knob_getenv("GGML_GAUDI_IMG_HASH");
        img_dump_dir_   = ggml::gaudi::knob_getenv("GGML_GAUDI_IMG_DUMP");
        img_dump_range_ = ggml::gaudi::knob_getenv("GGML_GAUDI_IMG_DUMP_RANGE");
        // and the scal pass's own knobs are loaded now, not on the first pass
        (void) ggml::gaudi::scal_pass_knobs::instance();
        // h1455: dense MME claim command-block residency, default ON
        // (GGML_GAUDI_MME_CB_RESIDENT=0 opts out), read ONCE here; the
        // per-claim path reads the member.
        mme_cb_resident_on_ =
            ggml::gaudi::mme_cb_resident_knob_on(ggml::gaudi::knob_getenv("GGML_GAUDI_MME_CB_RESIDENT"));
        // h1327: and everything launch() / scratch() asked on every op.
        q8_trace_            = env_on("GGML_GAUDI_Q8_TRACE");
        dump_desc_           = ggml::gaudi::knob_getenv("GGML_GAUDI_DUMP_DESC");
        batch_alldeps_       = env_on("GGML_GAUDI_BATCH_ALLDEPS");
        pub_chunk_forced_    = env_on("GGML_GAUDI_BATCH_PUB_CHUNK");
        batch_scratch_epoch_ = env_on("GGML_GAUDI_BATCH_SCRATCH_EPOCH");
        cs_single_           = env_not_zero("GGML_GAUDI_CS_SINGLE");
        so_per_part_         = env_not_zero("GGML_GAUDI_SO_PER_PART");
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_DECODE_PARTS"); v != nullptr && v[0] != '\0') {
            decode_parts_knob_ = (int64_t) strtoul(v, nullptr, 0);
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_TPC_PARTS"); v != nullptr && v[0] != '\0') {
            tpc_parts_knob_ = (int64_t) strtoul(v, nullptr, 0);
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_SO_FIXED"); v != nullptr && v[0] != '\0') {
            so_fixed_knob_ = strtoull(v, nullptr, 0) & 0xFFFFFFFFu;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_DELAY_US"); v != nullptr && v[0] != '\0') {
            batch_delay_us_ = (useconds_t) strtoul(v, nullptr, 0);
        }
        // S20: the graph boundary is not a barrier. graph_compute() ends with
        // end_graph(), which closes the pass without draining it, so the host
        // runs the next graph's splits while this one executes. =0 restores the
        // drain-at-every-graph contract (the same-binary A/B).
        cross_graph_ = true;
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_CROSS_GRAPH"); v != nullptr && v[0] != '\0') {
            cross_graph_ = strcmp(v, "0") != 0;
        }
        // h1464 A8: session-knob booleans read once here (no function-local
        // static access per partition); need_pq_ depends on the order flags
        // resolved above.
        {
            const session_knobs & sk = session_knobs::instance();
            l9_off_                  = sk.l9_off();
            order_wdump_             = sk.order_wdump();
            require_luts_            = sk.require_luts();
            need_pq_                 = l9_off_ || order_fence_ || order_drv_wait_ || order_wdump_;
            pass_timing_             = scal_knobs_->timing();
            pass_trace_              = scal_knobs_->trace();
        }
        if (batch_) {
            GGML_LOG_INFO("ggml-gaudi: batch: flush_each %d op_delay %u cycles\n", (int) batch_flush_each_,
                          batch_op_delay_);
        }
        GGML_LOG_INFO("ggml-gaudi: hlthunk launcher ready (copy qid %u, launch qid %u)\n", session_->copy_qid(),
                      session_->launch_qid());
        // Device attestation, on stderr and unconditionally: a correctness gate
        // must be able to prove the numbers came from the Gaudi2 and not from
        // the mock's CPU path (which produces *identical* text — the h30 text
        // gate would pass on a silent fallback). See GGML_GAUDI_REQUIRE_DEVICE.
        {
            const auto & hw = session_->hw_ip();
            std::string  name(reinterpret_cast<const char *>(hw.card_name),
                              strnlen(reinterpret_cast<const char *>(hw.card_name), GAUDI_HL_INFO_CARD_NAME_MAX_LEN));
            fprintf(stderr,
                    "[gaudi-device] hlthunk launcher: card \"%s\", device_id 0x%x, fd %d, %.1f GiB HBM, "
                    "SRAM %u KiB, TPC mask 0x%llx\n",
                    name.c_str(), hw.device_id, session_->fd(), (double) hw.dram_size / (1024.0 * 1024 * 1024),
                    hw.sram_size / 1024, (unsigned long long) hw.tpc_enabled_mask_ext);
        }
        launcher_register(this);
        // h31 item 0: the earliest possible extra allocation — before any
        // graph exists, so nothing can be in flight. If THIS hangs under
        // -nkvo 1, then the trap is the allocation itself, not its timing.
        // "construct2" allocates two pages, etc. (the placement sweep).
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ALLOC_PROBE");
            v != nullptr && strncmp(v, "construct", 9) == 0) {
            const int n = v[9] != '\0' ? atoi(v + 9) : 1;
            for (int i = 0; i < (n > 0 ? n : 1); i++) {
                const uint64_t va = probe_scratch((uint32_t) i);
                fprintf(stderr, "[gaudi-probe] extra 1 MiB alloc #%d at construct: va 0x%llx\n", i,
                        (unsigned long long) va);
            }
            probe_done_ = true;
        }
    }

    ~hlthunk_launcher() override {
        launcher_unregister(this);
        // S20: a deferred pass may still be executing out of SRAM/DRAM that the
        // teardown below frees. Drain every pending pass before the buffers go
        // away (depth 1: the one; depth 2: at most one after each flush, and
        // any left by a failed submit).
        if (batch_ready_) {
            batch_wait_all();
        }
        // h1256: the pass cache's chatter prints HERE, at teardown, never on the
        // launch path. The periodic stored/hits snapshot rides LAUNCH_TIMING (it
        // is diagnostic); the first-hit line stays unconditional -- it is the
        // engagement proof a no-knob gate reads, and teardown cannot interleave.
        if (pass_cache_announced_) {
            fprintf(stderr,
                    "[gaudi-pass-cache] first hit: %zu pass(es), %zu chunks,"
                    " %zu-word record, %zu fill(s), at pass %llu\n",
                    pc_first_npass_, pc_first_nchunks_, pc_first_words_, pc_first_fills_,
                    (unsigned long long) pc_first_pass_no_);
        }
        if (timing_on_ && (pass_cache_stores_ != 0 || pass_cache_hits_ != 0)) {
            fprintf(stderr,
                    "[gaudi-pass-cache] %llu graph(s) stored, %llu hits, %llu misses,"
                    " %zu keys\n",
                    (unsigned long long) pass_cache_stores_, (unsigned long long) pass_cache_hits_,
                    (unsigned long long) pass_cache_misses_, pass_cache_.keys());
        }
        // h1381/h1382: the closer-knob run census, printed once at teardown
        // (never on the launch path; the [gaudi- tag keeps text gates honest).
        // Early/tailfold counts are built passes; fallback is a pass the knob
        // did not apply to.
        if (batch_closer_early_ || batch_closer_tailfold_) {
            fprintf(stderr,
                    "[gaudi-batch-closer] early: %llu early / %llu fallback; tailfold: %llu folded / %llu fallback\n",
                    (unsigned long long) closer_early_passes_, (unsigned long long) closer_early_fallbacks_,
                    (unsigned long long) closer_tailfold_passes_, (unsigned long long) closer_tailfold_fallbacks_);
        }
        timing_->dump("hlthunk launcher");
        if (timing_on_) {
            fprintf(stderr, "[gaudi-timing] --- S20: %llu graphs deferred, host copies %llu, drains %llu ---\n",
                    (unsigned long long) defer_graphs_, (unsigned long long) drain_queries_,
                    (unsigned long long) drain_hits_);
            // h28 chunk census: op chunks are the remainder, so this is the
            // direct measure of what a carrier redesign can remove.
            // h29 adds the two halves of publish-on-behalf: `carried` counts
            // chunks that published a predecessor's word (they cost nothing),
            // and publish chunks are then only the per-queue tail signals.
            // h1312: `merged` counts op chunks that carry their own wait (the
            // folded waits); those are op chunks, not wait chunks, so `total`
            // and `wait` fall by the same number and `op` is unchanged.
            fprintf(
                stderr, "[gaudi-timing] --- chunks: %llu total, %llu publish, %llu wait, %llu op, %llu merged ---\n",
                (unsigned long long) chunks_all_, (unsigned long long) pub_chunks_, (unsigned long long) wait_chunks_,
                (unsigned long long) (chunks_all_ - pub_chunks_ - wait_chunks_), (unsigned long long) merged_chunks_);
            fprintf(stderr, "[gaudi-timing] --- publish-on-behalf: %d%s, %llu carried, %llu tail signals ---\n",
                    (int) pub_behalf_, pub_op_ ? "+op" : " (wait chunks only)", (unsigned long long) behalf_chunks_,
                    (unsigned long long) sig_tail_chunks_);
            // h29 item 2: the dependency graph's shape. An EDGE is one (op ->
            // producer op) dependency; a WORD is one completion word a queue
            // actually spins on (edges x partitions, minus the same-queue and
            // already-waited ones). Edges/pass and words/pass are what a
            // "fewer dependent steps" or a "cheaper wait" change has to move.
            fprintf(stderr,
                    "[gaudi-timing] --- deps: %llu edges, %llu wait words over %llu passes"
                    " (%.1f edges/pass, %.1f words/pass) ---\n",
                    (unsigned long long) dep_edges_, (unsigned long long) dep_wait_words_,
                    (unsigned long long) batch_passes_,
                    batch_passes_ != 0 ? (double) dep_edges_ / (double) batch_passes_ : 0.0,
                    batch_passes_ != 0 ? (double) dep_wait_words_ / (double) batch_passes_ : 0.0);
            // h913: the WAR census, in one line. Buckets are
            // (consumer_writes<<2 | producer_wrote<<1 | producer_dst_in_arena),
            // so bucket 5 (consumer writes, producer wrote, in arena) plus
            // bucket 7 are the "WAR on scratch" population; the prevdep edges
            // are counted apart because they carry no address at all.
            {
                // bucket = (consumer_writes<<2) | (producer_wrote<<1) | in_arena.
                // The anti-dependency on scratch is b5: the consumer writes, the
                // producer only read, and the producer's range is arena scratch.
                const uint64_t war = g_war[5];
                fprintf(stderr,
                        "[gaudi-timing] --- WAR: %llu edges (b5) of %llu, %llu prevdep;"
                        " buckets b0..b7 %llu %llu %llu %llu %llu %llu %llu %llu ---\n",
                        (unsigned long long) war, (unsigned long long) dep_edges_, (unsigned long long) g_war_prevdep,
                        (unsigned long long) g_war[0], (unsigned long long) g_war[1], (unsigned long long) g_war[2],
                        (unsigned long long) g_war[3], (unsigned long long) g_war[4], (unsigned long long) g_war[5],
                        (unsigned long long) g_war[6], (unsigned long long) g_war[7]);
            }
            // S26 item 1 (L3): arms/pass is what the split's price scales with
            // (segments are ~2*arms+1, not one CS), and CSs/pass is what the
            // split actually submitted (1.0 on the unsplit pass). The sweep
            // count is item 0's generation-wrap reset (one CS per 127 passes).
            if (order_fence_ || fence_arms_ != 0) {
                fprintf(stderr,
                        "[gaudi-timing] --- S26 fence: %llu arms, %llu skips, %llu CS,"
                        " %llu reset sweeps over %llu passes (%.1f arms/pass, %.2f CS/pass) ---\n",
                        (unsigned long long) fence_arms_, (unsigned long long) fence_skips_,
                        (unsigned long long) fence_splits_, (unsigned long long) order_reset_sweeps_,
                        (unsigned long long) batch_passes_,
                        batch_passes_ != 0 ? (double) fence_arms_ / (double) batch_passes_ : 0.0,
                        batch_passes_ != 0 ? (double) fence_splits_ / (double) batch_passes_ : 0.0);
            }
            // h1297: the host-page word wait. One line at exit; a hit is
            // silent (there is no per-pass or per-word trace).
            if (batch_mailbox_host_) {
                fprintf(stderr,
                        "[gaudi-timing] --- mailbox host: %zu hits, %zu fallbacks, %zu polls over %llu passes ---\n",
                        mirror_host_success_, mirror_host_fallbacks_, mirror_host_polls_,
                        (unsigned long long) batch_passes_);
            }
            // P1a: the host ranges pinned into the device MMU. A foreign
            // buffer (-nkvo 1's KV cache) is unmapped only when its host
            // address is re-mapped for a different buffer, so this line is how
            // a host-side leak becomes visible instead of a wedged 16 GB box.
            fprintf(stderr, "[gaudi-timing] --- host maps: %zu ranges, %.1f MiB pinned ---\n",
                    ::ggml::gaudi::gaudi_host_map_count(),
                    (double) ::ggml::gaudi::gaudi_host_map_bytes() / (1024.0 * 1024.0));
            // L10: the prepared-pass cache's own census. A hit skips the whole
            // node loop, so these are the graphs that never entered l_pre.
            if (pass_cache_on_) {
                fprintf(stderr,
                        "[gaudi-timing] --- L10 pass cache: %llu hits, %llu misses,"
                        " %llu stored, %zu keys ---\n",
                        (unsigned long long) pass_cache_hits_, (unsigned long long) pass_cache_misses_,
                        (unsigned long long) pass_cache_stores_, pass_cache_.keys());
                // L10 v2: what the OFF and ON arms actually submit, and why a
                // store was refused. The +20.5 % at a 0.1 % hit rate cannot be
                // replay, so `submitted` is the discriminator: if ON submits
                // fewer chunks for the same tokens the speed-up is skipped
                // work; if it submits the same, the gain came from elsewhere.
                // `graphs` is the denominator (pass_cache_graph_begin calls).
                fprintf(stderr,
                        "[gaudi-timing] --- L10 pass cache v2: %llu graphs, submitted %llu chunks,"
                        " %llu ops over %llu flushes; refused: %llu holds, %llu repack-gen,"
                        " %llu xgen, %llu caps, %llu moe-ids, %llu token-cache ---\n",
                        (unsigned long long) g_l10.graphs, (unsigned long long) g_l10.chunks,
                        (unsigned long long) g_l10.ops, (unsigned long long) g_l10.flushes,
                        (unsigned long long) g_l10.holds, (unsigned long long) g_l10.repack,
                        (unsigned long long) g_l10.xgen, (unsigned long long) g_l10.caps,
                        (unsigned long long) g_l10.moe_ids, (unsigned long long) g_l10.token_cache);
                {
                    const double ppg = g_l10.graphs != 0 ? (double) g_l10.flushes / (double) g_l10.graphs : 0.0;
                    fprintf(stderr,
                            "[gaudi-timing] --- L10 multicache: %.3f passes/graph,"
                            " %llu multi-pass stored, %llu multi-pass hit ---\n",
                            ppg, (unsigned long long) g_l10.multi_stores, (unsigned long long) g_l10.multi_hits);
                }
            }
        }
        if (op_trace_) {
            for (const auto & [k, s] : scratch_) {
                fprintf(stderr, "[gaudi-scratch] key 0x%llx bytes %llu va 0x%llx\n", (unsigned long long) k,
                        (unsigned long long) (k & 0xFFFFFFFFFFull), (unsigned long long) s.va);
            }
        }
        if (session_ != nullptr) {
            session_->free_cb(order_reset_cb_);  // item 0: only allocated on a wrap
            session_->staging_free(stage_buf_);
            // h1297: the host completion page (mapped once at init).
            if (mirror_ready_) {
                session_->staging_free(mirror_page_);
                mirror_ready_ = false;
            }
            // h738: seam-on scratch/mailbox entries come from a scal pool, freed
            // via scal; seam-off entries (scal_buff null) take the old
            // unmap/free. One lookup here serves every free below.
            ggml::gaudi::scal_operands * scal = session_->scal();
            if (batch_ready_) {
                session_->staging_free(batch_stage_);
                if (args_ready_) {
                    session_->staging_free(args_page_);
                    args_ready_ = false;
                }
                if (zero_ready_) {
                    session_->staging_free(zero_buf_);
                }
                if (mail_scal_buff_ != nullptr) {
                    if (scal != nullptr) {
                        scal->free(mail_scal_buff_);
                    }
                } else if (mail_va_ != 0) {
                    hlthunk_memory_unmap(session_->fd(), mail_va_);
                    hlthunk_device_memory_free(session_->fd(), mail_handle_);
                }
                if (one_scal_buff_ != nullptr) {
                    if (scal != nullptr) {
                        scal->free(one_scal_buff_);
                    }
                } else if (one_va_ != 0) {
                    hlthunk_memory_unmap(session_->fd(), one_va_);
                    hlthunk_device_memory_free(session_->fd(), one_handle_);
                }
                if (batch_seq_scal_buff_ != nullptr && scal != nullptr) {
                    scal->free(batch_seq_scal_buff_);  // h1317 Item 6
                }
            }
            // h900: free the arenas, not the entries -- an entry's VA is a
            // sub-range of one, and unmapping it would unmap the whole block.
            // h700: seam-on arenas are global_hbm buffers, freed via scal;
            // seam-off ones (scal_buff null) take the old unmap/free.
            for (auto & a : scratch_arenas_) {
                if (a.scal_buff != nullptr) {
                    if (scal != nullptr) {
                        scal->free(a.scal_buff);
                    }
                    continue;
                }
                hlthunk_memory_unmap(session_->fd(), a.va);
                hlthunk_device_memory_free(session_->fd(), a.handle);
            }
            // h1455: the resident CB page arena (one dedicated global_hbm
            // allocation, freed once at teardown beside the scratch arenas).
            if (mme_cb_resident_buff_ != nullptr) {
                if (scal != nullptr) {
                    scal->free(mme_cb_resident_buff_);
                }
                mme_cb_resident_buff_ = nullptr;
            }
        }
        if (owns_fd_ && fd_ >= 0) {
            hlthunk_close(fd_);
        }
        if (img_hash_f_ != nullptr) {
            fclose(img_hash_f_);
            img_hash_f_ = nullptr;
        }
    }

    bool ready() const { return kernels_ != nullptr; }

    // h1464 A11: one launch partition record; part_list_ is reused across
    // launches so the partition scratch keeps its capacity.
    struct partition {
        uint32_t qid;
        uint32_t tid_base;
        uint32_t tid_size;
        uint32_t so_addr;
        uint32_t so_msg;  // S26: this partition's completion value
    };

    int launch(const gaudi_launch_desc & d) override {
        if (!ready()) {
            return -1;
        }
        // h579: the l_pre internal split (inert unless GGML_GAUDI_LPRE_SPLIT).
        // The marks partition the l_pre interval; h579_start also times the
        // whole interval so the three sum can be checked against it.
        const bool h579_on    = ggml::gaudi::h579::on();
        uint64_t   h579_t     = 0;
        uint64_t   h579_start = 0;
        auto       h579_mark  = [&](int seg) {
            if (!h579_on) {
                return;
            }
            const uint64_t n = ggml::gaudi::h579::tsc();
            ggml::gaudi::h579::add(seg, n - h579_t);
            h579_t = n;
        };
        // h292: the raw-dispatch form, reached through the same launcher entry
        // a MUL_MAT uses. All-zero raw (present 0) is the TPC path below and
        // builds exactly the same CB/program as before this form existed. The
        // seam is opt-in: with $GGML_GAUDI_RAW_DISPATCH off a raw descriptor is
        // refused here, before any device access, so the MME branch is
        // unreachable from the shipped default.
        if (d.raw.present != 0) {
            if (!gaudi_raw_dispatch_enabled()) {
                GGML_LOG_ERROR("ggml-gaudi: %s: raw dispatch present but GGML_GAUDI_RAW_DISPATCH is off\n",
                               d.kernel_name != nullptr ? d.kernel_name : "(raw)");
                return -1;
            }
            const bool ok = gaudi_dispatch_ecb_raw(fd_, d.raw);
            GGML_LOG_INFO("ggml-gaudi: raw dispatch group %u qid %u target %u cb 0x%llx/%u B -> %s\n",
                          d.raw.engine_group, d.raw.qid, d.raw.target_value, (unsigned long long) d.raw.cb_dev_va,
                          d.raw.cb_bytes, ok ? "submitted" : "FAILED");
            return ok ? 0 : -1;
        }
        const bool trace = q8_trace_;
        if (trace) {
            // h1256: fprintf, not GGML_LOG_INFO -- a trace line a gate reads must
            // survive a run WITHOUT -v (the `[gaudi-op]` precedent).
            fprintf(stderr, "ggml-gaudi: launch trace: %s entry\n", d.kernel_name);
        }

        const loaded_kernel * kernel = kernels_->get(d.kernel_name);
        if (kernel == nullptr) {
            return -1;
        }
        if (trace) {
            fprintf(stderr, "ggml-gaudi: launch trace: %s loaded at 0x%llx\n", d.kernel_name,
                    (unsigned long long) kernel->device_addr);
        }

        // ---- descriptor: operand buffers, kernel entry, index space ----
        tpc::desc      desc      = {};
        const uint32_t n_tensors = d.n_inputs + d.n_outputs;
        // h243: the cap is the CALLER's array, not the hardware's. The copy
        // below reads d.tensors[0..n_tensors) from a GAUDI_MAX_TENSORS (12)
        // entry gaudi_launch_desc array, so 13..16 are an out-of-bounds read
        // on the caller's struct; and the mail/tag path writes
        // pd.tensors[n_tensors + 2] while the dump walks n_tensors + 3
        // records -- past the 16-entry tpc::desc at n_tensors >= 14. The old
        // `> 16` check admitted all of that. gaudi_build()'s static_assert
        // caps a variadic pack at 12 and the largest hand-built production
        // descriptor is 11 operands (d4_launch_fused_q4k, gaudi-ops.cpp), so
        // this rejects nothing legitimate.
        if (n_tensors == 0 || n_tensors > GAUDI_MAX_TENSORS) {
            GGML_LOG_ERROR("ggml-gaudi: %s: %u tensors (max %d)\n", d.kernel_name, n_tensors, (int) GAUDI_MAX_TENSORS);
            return -1;
        }
        for (uint32_t i = 0; i < n_tensors; i++) {
            const gaudi_tensor_view & v = d.tensors[i];
            // explicit strides (K5 lanes=rows) override the FCD-derived walk
            const bool                strided =
                v.strides[0] != 0 || v.strides[1] != 0 || v.strides[2] != 0 || v.strides[3] != 0 || v.strides[4] != 0;
            desc.tensors[i] = strided ? tpc::make_tensor_strided(v.device_addr, v.dims, v.strides, v.element_size) :
                                        tpc::make_tensor(v.device_addr, v.dims, v.element_size, v.padding_value);
        }
        // Completion: the TPC adds 1 to its dcore's SOB when the descriptor
        // retires. The address is the 32-bit SM offset the captured reference
        // uses; zero faults the device (§24), so it is not optional.
        //
        // S9: the SM a QMAN can message is its OWN dcore's (§17.2), so the
        // address is per-dcore, not global — building every partition
        // against dcore0's SOB makes dcore1-3 QMANs write across dcores and
        // the SM answers with an AXI error ("calculated SO value
        // overflow/underflow") that resets the device (h4-oracle-notes §7).
        // objs_base(dcore) = 0x1000007FFC100000 + dcore*0x200000, and the SO
        // lives at +0x6D8, so the low-32 offset steps by 0x200000 per dcore.
        //
        // N1: every partition of a launch also gets its OWN SOB slot
        // (gaudi_so_addr): six partitions incrementing one shared address is
        // the sustained-load hazard that the perf suite still hits on dcore0
        // (h4-notes §7). GGML_GAUDI_SO_PER_PART=0 restores the shared address
        // for A/B on the card; GGML_GAUDI_SO_FIXED=<hex> pins one address for
        // probing and overrides both.
        // The descriptor's SO write is NOT this launcher's completion signal:
        // every wait here is a CS wait (per-op) or a memory word (batch), so
        // the SO object only has to be a valid address. It must not
        // ACCUMULATE either. The word written into reg_sob_obj is
        // `val:15 | long@24 | inc@31`; 0x80000001 ("add 1") grows the object
        // by one per partition per launch, and an SO value is 15 bits
        // (0x7FFF). Per-op mode reuses slots 0..5 on every launch, so the
        // object saturates after 32,768 launches — measured 2026-10-30: the
        // device death lands exactly on launch 32,768, and with
        // GGML_GAUDI_SO_PER_PART=0 (six partitions sharing one slot) it
        // lands at 1/6 the launches. The SM then reports
        // `SM1_AXI_ERROR_RESPONSE: calculated SO value overflow/underflow`
        // and RESETS the device; the next submit returns EBUSY, which is
        // what BATCH=0 was dying of. Writing 0 is idempotent under either
        // update semantic (set-to-0 or add-0), so the value can never grow.
        //
        // The QMAN-side `msg_short_sob(.., set)` prefix that used to "reset"
        // the object did nothing (mode 0 is not set; measured by the same
        // experiment), so it is gone rather than kept as a false comfort.
        desc.so.message       = 0u;
        desc.so.addr          = gaudi_so_addr(0, 0);  // default: dcore0 slot 0; per-part below
        desc.k.kernel_base_lo = (uint32_t) (kernel->device_addr & 0xFFFFFFFFu);
        desc.k.kernel_base_hi = (uint32_t) (kernel->device_addr >> 32);
        for (uint32_t i = 0; i < 5; i++) {
            desc.k.tid[i][0] = 0;
            desc.k.tid[i][1] = d.index_space[i];  // work items per dim
        }
        desc.k.kernel_config = tpc::default_kernel_config(0);
        desc.k.kernel_id     = 0;

        // descriptor evidence (§27.1): dump the built descriptor next to
        // the reference conventions so field-level diffs are possible in logs.
        // Empty-string check: compose forwards unset knobs as "" (§16 gotcha).
        if (const char * dump = dump_desc_; dump != nullptr && dump[0] != '\0') {
            GGML_LOG_INFO("[gaudi-desc] hdr kernel=%s n_in=%u n_out=%u parts=%u\n", d.kernel_name, d.n_inputs,
                          d.n_outputs, d.parts_hint);
            GGML_LOG_INFO("%s", tpc::desc_dump(desc, n_tensors, d.kernel_name).c_str());
        }

        // §27: kernels lowered with lookup_1c/2c (any cross-lane reduction,
        // e.g. v_f32_reduce_add) read the four function tables through the
        // lut_func* base registers. The HCK test core stages real LUT content
        // and programs the bases; without that the lookup reads garbage and
        // faults the device (tpc_hbw_rresp_err + PMMU page fault). ADD never
        // reaches a lookup, so it passed without this.
        const uint64_t * luts = kernels_->func_luts();
        if (luts == nullptr && require_luts_) {
            GGML_LOG_ERROR("ggml-gaudi: %s needs a TPC LUT payload (not found)\n", d.kernel_name);
            return -1;
        }

        if (!ensure_sram_cb()) {
            return -1;
        }

        // ---- dim0 partitioning across the enabled TPCs (§27.5) ----
        // The HCK test core divides the index space like this (DivideIndexSpace:
        // one CB per TPC, tid0 = rows/n, tid_base = the slice start), and both
        // our kernels honour get_index_space_offset()/size(). Submitting to
        // several TPCs concurrently is what turns a single-TPC GEMV into a
        // bandwidth-bound one. GGML_GAUDI_TPC_PARTS=1 restores single-CTA.
        //
        // S7b: the partition count is per *phase*, because the two phases price
        // a partition differently (h4-notes §22.7/§22.9, e2e on 1B Q8_0):
        //
        //   prefill (columns > 1)  24 parts -> pp32 219 t/s   (linear in TPCs)
        //   decode  (one column)    6 -> 39.10, 12 -> 39.09, 24 -> 34.15 t/s
        //
        // Prefill wants every TPC; decode is flat from 6 to 12 and falls past
        // that, because a partition is a chunk plus its sync/publish and decode
        // is chunk-bound (§22.2) -- nothing runs out (the launch ring keeps its
        // 64-slot cap at every mask; user SRAM is 48 MiB). So decode stops at
        // the middle of the measured flat region.
        const uint32_t items        = d.index_space[0];
        const uint32_t cols         = d.index_space[1];  // token/column axis (>=1)
        // L2 (decode-optimizations.md §3): 8, not 12. Two in-container runs on the
        // 27B put 8 ahead (+2.3 % with the two 12 arms agreeing to 0.8 %; +1.3 %
        // inside a 1.74 % spread on the L9 build), the mechanism is the per-partition
        // plan+patch cost (-0.56 us/launch measured), and 8 is the only value that is
        // not a loss on any of the three models measured. 6 was refuted on the 1B Q8_0.
        //
        // h935: that constant is a 1B number. The optimum is model-dependent (h910:
        // 27B peaks at 16 under -nkvo 1 / 12 under -nkvo 0; the 1B is flat-negative
        // at 12). The first cut of this rule claimed the two models' graph sizes
        // "separate completely" -- 27B <= 15 ops, the 1B one 310-op graph. That was
        // a misread (one graph's last split, not the census): measured over all
        // graphs the 1B is 113 device splits of {10x6, 14x6, 18x90, 310x11}, so 102
        // of 113 are <= 64 and DO take 16 parts; only its 6 fragmented graphs and
        // its big graph take 8. The rule therefore fires on the 1B too, and it is
        // safe because the 1B does not care (measured +0.09 % Q4_K_M / +0.10 % Q8_0,
        // inside the 0.4 % bar), NOT because its graphs are large. The 27B gains
        // +1.65 % (-nkvo 1) / +1.56 % (-nkvo 0) at 1057/1057 on the op battery.
        // Consequence for the threshold: there is no measured margin for a model
        // whose graphs land in 16..300 -- re-measure before trusting it there.
        // GGML_GAUDI_DECODE_PARTS still overrides both arms.
        uint32_t       decode_parts = decode_parts_for_graph();
        if (decode_parts_knob_ >= 0) {
            decode_parts = (uint32_t) decode_parts_knob_;
        }
        uint32_t parts = cols > 1 ? sram_parts_ : std::min(sram_parts_, decode_parts);
        if (d.parts_hint != 0) {
            parts = d.parts_hint;  // K22: split-K launches fill every TPC
        }
        if (tpc_parts_knob_ >= 0) {
            parts = (uint32_t) tpc_parts_knob_;  // experiment override
        }
        if (parts > sram_parts_) {
            parts = sram_parts_;
        }
        if (parts > items) {
            parts = items;
        }
        if (parts == 0) {
            parts = 1;
        }
        // S13 chunk diet: every partition costs a CB (a 0x5DC descriptor plus
        // packets, ~1.7 KiB) and a chunk in the pass image, and the 27B stages
        // ~132 KiB per pass over ~80 of them. An elementwise op whose items
        // divide badly pays that for nothing.
        //
        // The rule is "at least GGML_GAUDI_MIN_ITEMS_PER_PART (default 8) work
        // items per partition" (qwen35-27B and Llama-1B, decode, measured):
        //   * 27B, min 16: tg8 5.61 -> 5.99 (+6.8 %), pp8 23.19 -> 22.39;
        //   * 27B, min 8:  tg8 5.75 (+2.5 %), pp8 23.04 (neutral);
        //   * 1B,  min 16: tg16 47.31 -> 41.08 (-13 %) — its 2048-wide
        //     activations are 32 items, so the cap left 2 partitions and each
        //     op's device time grew ~5x;
        //   * 1B,  min 8:  tg16 47.31 -> 48.09 (+1.6 %).
        // 8 is the default because it is the only value that helps both (16 is
        // still there for big-tensor models). A floor of 4 partitions was
        // tried and is worse: it costs the 1B 1.3 %.
        //
        // Decode only: prefill wants every TPC (S7/S22.7 — 24 parts is 2.1x on
        // pp32) and measured -13 % there. GEMV is exempt on purpose: its items
        // are long dependent streams and the item-count curve (K22: 16 items
        // 311 GB/s, 64 -> 467, 256 -> 576) is exactly why a wide fan-out pays.
        // h1365: so is any launch that declares its items streams
        // (gaudi_launch_desc::items_are_streams — the FA decode dispatch, whose
        // 24 heads would otherwise be cut 24 -> 3 partitions by this floor).
        if (min_items_per_part_ > 1 && cols <= 1 && !d.items_are_streams &&
            strncmp(d.kernel_name, "ggml_gemv", 9) != 0) {
            const uint32_t fit = items / min_items_per_part_;
            if (fit < parts) {
                parts = fit > 0 ? fit : 1;
            }
        }
        const uint32_t rows_per = (items + parts - 1) / parts;

        // ---- S11 batch: this op becomes chunks of the pass, not a CS ----
        if (batch_ && !ensure_batch()) {
            // No room for a pass image (the CI stub has 1 MiB of SRAM), or the
            // signal/wait kernels are missing: fall back to the per-op path for
            // the rest of the session instead of failing the graph. The reason
            // is already logged by ensure_batch().
            batch_    = false;
            pipeline_ = false;
        }
        // diagnostic: one op per pass (everything else about the chunk form,
        // the publish and the group submit is unchanged)
        if (batch_ && batch_flush_each_ && batch_ops_ > 0 && batch_flush() != 0) {
            return -1;
        }
        // S13-B: the arena is append-only, so a pass that would not fit must be
        // flushed (a pass boundary is a full barrier) and the arena reset while
        // the device is idle. Reset costs one cold pass; the resident CBs are
        // rebuilt as they recur, which is exactly the pre-S13-B behaviour.
        const bool arena_full = batch_ && img_arena_ && arena_used_ + arena_op_bytes(parts) > arena_bytes_;
        // h1452: consume the graph loop's tail-merge lookahead for this launch.
        // The hint counts the launches from the current node through the burst
        // end; clearing it here makes a second launch of the same node
        // uncertain, so only a plain one-launch node can merge its tail.
        const uint32_t tail_left    = cut_tail_launches_;
        const bool     tail_certain = cut_tail_certain_;
        cut_tail_launches_          = 0;
        cut_tail_certain_           = false;
        const bool cut_would_fire   = op_cut_fires(batch_, batch_cut_ops_ != 0, moe_batch_, d.n_tok, batch_ops_,
                                                   batch_cut_ops_, decode_small_graph(), cut_exempt_graph_,
                                                   cut_tail_merged_);
        if (cut_would_fire && cut_tail_merge_skip(batch_cut_tail_merge_, false, tail_left, tail_certain)) {
            cut_tail_merged_ = true;
        }
        const bool op_cut = cut_would_fire && !cut_tail_merged_;
        if (batch_ &&
            (batch_ops_ >= batch_max_ops ||
             batch_chunks_.size() >= (moe_batch_ ? 448u : batch_max_chunks_) ||
             (arena_full && batch_ops_ > 0) ||
             // h1358/h1361/h1385: the op-count cut, decode only and guarded to
             // the small announced graph shape (decode_small_graph:
             // graph_nodes_ != 0 && <= kSmallGraphMax, set by graph_begin()
             // from ggml-gaudi.cpp:1336). Default ON since h1385 at 7; exactly
             // "0" opts out (batch_cut_ops_ == 0 never cuts), and a launch of
             // unknown width (d.n_tok == 0) never triggers it. The 27B decode
             // graphs are small (1..28 nodes on the current logs), the 1B's
             // main decode graph is 310 ops; an unannounced graph (0) and a
             // large one both keep their pass uncut.
             // h1410: a batched MoE op owns its pass sizing (explicit chunk-
             // boundary flushes), so the decode op-count cut must not split it.
             // h1452: a graph with a merged route-C MoE op is exempt
             // (cut_exempt_graph_, reset at graph_begin() and set by the merged
             // dispatch), and a decided tail merge keeps the cut off for the
             // rest of the burst (op_cut, op_cut_fires + cut_tail_merge_skip).
             op_cut) &&
            batch_flush() != 0) {
            return -1;  // soft cap: flushing mid-graph is still correct
        }
        if (arena_full && !arena_reset()) {
            return -1;
        }
        // h579: l_pre starts here (a pass boundary; the flush above is a device
        // wait when it submits, so it is not host plan time).
        if (h579_on) {
            h579_t = h579_start = ggml::gaudi::h579::tsc();
            ggml::gaudi::h579::begin();
        }
        // A pass starts here: pick its image region. The chunks (and the dep
        // index blocks) carry absolute VAs, so the region has to be known
        // before the first byte of the pass is built, not at flush time.
        if (batch_ && batch_ops_ == 0) {
            batch_pass_sram_ =
                img_arena_ ? arena_sram_va_ :
                             batch_sram_va_ + (batch_pipe_ ? (uint64_t) (batch_region_ & 1u) * batch_sram_max : 0);
            arena_pass0_ = arena_used_;
            batch_build_words_.clear();  // h667: this pass publishes its own words
            batch_last_word_.clear();    // h1298: ... and its own per-queue tail words
            // h1331: the sequence word is the single flat word, chosen once at
            // init (the args page's [0] or the BATCH_SEQ_DEVICE buffer). Depth 2
            // advances its VALUE on the device; the ADDRESS never moves, so the
            // chunks of a graph are identical for every pass (L10, one entry).
            // h1326 Item 1: a pass starts here, so the per-engine "already
            // prefetched" set is cleared before the first program is built.
            if (launch_form_ == 5) {
                prefetch_pass_.clear();
            }
        }
        const uint32_t batch_op = batch_ ? batch_ops_++ : 0;
        const uint64_t slot_base =
            batch_ ? mail_va_ + (uint64_t) (mail_pos() * batch_max_ops + batch_op) * batch_max_slots * sizeof(int32_t) :
                     0;

        // Which earlier ops in this pass touched the buffers this op touches?
        // RAW alone is not enough: the launcher's `scratch()` buffers are
        // shared by SIZE, so a later writer can clobber one an earlier consumer
        // has not read yet (WAR). Non-batch mode never sees that because every
        // op is submitted and waited one at a time; in a pass it must be
        // ordered, so an op depends on everyone that read OR wrote its ranges.
        std::vector<uint32_t> deps;
        // h1394: a launch that declares its ordering (deps_declared: the KxN
        // strip chain's dequant and strided strip store) feeds on no automatic
        // range dependency and gets no previous-op fallback. Its operand ranges
        // are still recorded below as a producer for later ops.
        if (batch_ && batch_op > 0 && !batch_noorder_ && !d.deps_declared) {
            const uint32_t n_touch = d.n_inputs + d.n_outputs;
            for (uint32_t t = 0; t < n_touch; t++) {
                const uint64_t lo              = d.tensors[t].device_addr;
                const uint64_t hi              = lo + view_bytes(d.tensors[t]);
                // h150: an INPUT only needs a true RAW edge (the producer
                // actually wrote the range). The batch_war_ input records
                // exist for WAR ordering of later WRITERS; letting them order
                // a later READER made q->k / gate->up wait on each other for
                // nothing. An OUTPUT keeps the old rule: WAR/WAW against every
                // earlier reader or writer (shared scratch by size).
                const bool     consumer_writes = t >= d.n_inputs;
                // Newest writer per operand, walking the list backwards. An op
                // that rewrites a buffer it also read leaves several
                // overlapping writers; waiting for all of them costs a wait
                // chunk each (a fused 16-op graph reached 755 chunks and the
                // driver rejected the CS) and is redundant — the newest writer
                // already waited for what it depends on. A writer whose every
                // byte a newer one already covers is skipped; in practice
                // overlapping writers are in-place ops with identical ranges,
                // so this collapses to one dep per operand.
                uint64_t       c_lo = 0, c_hi = 0;
                bool           have = false;
                for (auto it = batch_writers_.rbegin(); it != batch_writers_.rend(); ++it) {
                    if (it->lo >= hi || lo >= it->hi) {
                        continue;  // no overlap with this operand
                    }
                    if (batch_input_raw_ && !consumer_writes && !it->wrote) {
                        continue;  // h150: a read-only record is not a RAW producer
                    }
                    if (have && it->lo >= c_lo && it->hi <= c_hi) {
                        continue;  // every byte of it is overwritten later
                    }
                    if (std::find(deps.begin(), deps.end(), it->op) == deps.end()) {
                        deps.push_back(it->op);
                        // h913: the WAR census. Each pushed edge is classed by
                        // (the consumer writes its own dst, the producer wrote
                        // its dst, the producer's dst is arena scratch). A pure
                        // increment: no allocation, no formatting, no address.
                        const bool in_arena = arena_sram_va_ != 0 && it->lo < arena_sram_va_ + (uint64_t) arena_used_ &&
                                              it->hi > arena_sram_va_;
                        g_war[((consumer_writes ? 4u : 0u) | (it->wrote ? 2u : 0u) | (in_arena ? 1u : 0u)) & 7u]++;
                    }
                    c_lo = have ? std::min(c_lo, it->lo) : it->lo;
                    c_hi = have ? std::max(c_hi, it->hi) : it->hi;
                    have = true;
                }
            }
            if (deps.empty() && batch_trace_) {
                // the range check found no writer for any operand. Print the
                // operand ranges, and (for the first few) everything the pass
                // has written, so the missed edge can be read off the log.
                static int dep_dumps = 0;
                char       line[512];
                int n = snprintf(line, sizeof(line), "ggml-gaudi: no dep for op %u (%s):", batch_op, d.kernel_name);
                for (uint32_t t = 0; t < n_touch && n > 0 && (size_t) n + 40 < sizeof(line); t++) {
                    n += snprintf(line + n, sizeof(line) - n, " 0x%llx+%llu",
                                  (unsigned long long) d.tensors[t].device_addr,
                                  (unsigned long long) view_bytes(d.tensors[t]));
                }
                GGML_LOG_INFO("%s\n", line);
                if (dep_dumps < 4 && batch_op > 0) {
                    dep_dumps++;
                    for (const batch_writer & w : batch_writers_) {
                        GGML_LOG_INFO("ggml-gaudi:   writer op %u 0x%llx..0x%llx\n", w.op, (unsigned long long) w.lo,
                                      (unsigned long long) w.hi);
                    }
                }
            }
            if (deps.empty() && batch_prevdep_ && !moe_drop_prevdep_) {
                // h1410: a batched MoE op tracks every intra-op edge by range
                // (per-chunk scratch + gather/scatter/route ranges), so the
                // conservative previous-op fallback would only serialize the
                // rotated chunks behind one another.
                // Conservative "wait for the previous op". ON by default even
                // though the range tracking above normally finds every edge:
                // measured 2026-10-28, disabling it turns the output to salad,
                // and the ops that lose their dependency are `ggml_add_f32`
                // and `ggml_quantize_q8_1` in passes whose op 0 wrote their
                // input — i.e. the range containment misses an edge the
                // previous-op order happens to cover. Fix the range check
                // before trusting GGML_GAUDI_BATCH_PREVDEP=0.
                deps.push_back(batch_op - 1);
                g_war_prevdep++;  // h913: the fallback's population, counted apart
            }
            if (batch_alldeps_) {
                // measurement knob: order against every earlier op in the pass
                // (the "did we miss a writer?" falsifier)
                deps.clear();
                for (uint32_t i = 0; i < batch_op; i++) {
                    deps.push_back(i);
                }
            }
            // h29 item 2 census: the pass's dependency graph, as the launcher
            // orders it (see the teardown line)
            dep_edges_ += deps.size();
        }
        h579_mark(ggml::gaudi::h579::l_pre_deps);

        // S26: this pass's generation in the SOB write (1..127, one step per
        // pass). It is a property of the pass, not of the op, so every chunk
        // agrees; 7 bits keep it inside packet_fence's 8-bit target, and the
        // wrap at 127 is covered by item 0's ordering-SOB reset.
        // smsync::fence_generation is the same expression the host test pins
        // (gaudi-scal-sync.h).
        const uint32_t oseq = smsync::fence_generation(batch_passes_);

        // ---- one staging image + one CS (H4 Phase 1: S1 + S3) ----
        // Every partition program is built into one contiguous image (slot i
        // at sram_cb_va_ + i*0x2000), staged by ONE DMA, then executed as ONE
        // CS with one chunk per TPC (S1: the HCK test core's form, notes §23 —
        // the 1.46x six-TPC wall was per-partition CS serialization, §27.6.1).
        //
        // S4/S5: the image is built into the launcher's *persistent* mapped
        // staging buffer. The historic form mapped the source and a scratch CB
        // per launch and unmapped both; each hlthunk_memory_unmap costs ~190 us
        // on this driver, i.e. 384 us of a 700 us launch at N=K=4096
        // (h4-oracle-notes §9). Keep the one-shot form only as a fallback.
        // GGML_GAUDI_CS_SINGLE=0 restores the per-partition submit/wait form.
        const bool group_cs = cs_single_;

        // ---- S11 in-kernel ordering (batch mode): the op's chunks carry the
        // pass's completion ring, the indices of the producer words they must
        // wait for, and their own publish word as three extra descriptors
        // (kernels/sync_gaudi2.h). This replaces the per-partition `signal`
        // chunk and the per-dependency `wait_so` chunks, which measured 38 % of
        // decode time; with GGML_GAUDI_BATCH_SYNC=chunk the old chunks are used.
        uint64_t dep_idx_va = 0;
        uint32_t dep_idx_n  = 0;
        if (batch_ && batch_sync_kernel_ && !batch_noorder_) {
            std::vector<uint32_t> idx;
            for (uint32_t dep : deps) {
                const batch_op_rec & rec  = batch_op_recs_[dep];
                const uint32_t       base = mail_pos() * batch_max_ops * batch_max_slots + dep * batch_max_slots;
                for (uint32_t p = 0; p < rec.parts; p++) {
                    // 1-based: sync_wait treats 0 as "nothing to wait for"
                    // (the sim harness binds dep_idx {0}, and a zeroed record
                    // must stay free). Raw index 0 is a real dependency — op 0
                    // / partition 0 of ring slot 0 — so storing it raw let
                    // every pass in ring slot 0 skip that wait, which was the
                    // batch-mode nondeterminism.
                    idx.push_back(base + p + 1);
                }
            }
            if (!idx.empty()) {
                dep_idx_n  = (uint32_t) idx.size();
                dep_idx_va = batch_push_data(idx.data(), idx.size() * sizeof(uint32_t));
                if (dep_idx_va == 0) {
                    return -1;
                }
            }
        }
        h579_mark(ggml::gaudi::h579::l_pre_idx);

        std::vector<uint8_t>                fallback_stage;
        std::vector<hlthunk_session::cb_at> chunks;
        if (!batch_) {
            chunks.reserve(parts);  // h1464 A11: the batch route never pushes chunks
        }
        uint32_t                            built = 0;  // partitions actually built
        std::vector<uint32_t>               cur_qids;   // this op's partition queues
        cur_qids.reserve(parts);                        // h1464 A11: one allocation per op, not log2(parts)
        // h861: this op's partition SO slots, captured alongside cur_qids because
        // the local part_list goes out of scope when the build block closes (the
        // batch_word push below runs after it). Same index as cur_qids — both are
        // pushed once per part_list entry, in order — so cur_so_addrs[p] is the SO
        // slot of the partition that cur_qids[p] names. Only filled under
        // PUBLISH_WITNESS; empty (and never read) otherwise.
        std::vector<uint32_t>               cur_so_addrs;

        // Publish each dependency we are about to wait on. This is the first
        // moment the pass knows the edge exists, and the producer's chunks are
        // already in the list while none of ours are, so appending the signal
        // chunks here still lands them between the producer's chunk and our
        // wait chunk on every queue. Producers nobody consumes get no signal
        // chunk at all.
        // Which half of the ordering is broken? The two carriers are all-or-
        // Publish carrier: per-partition signal chunks by default. The
        // in-epilogue kernel publish (PUB=kernel) was FALSIFIED on the card
        // (2026-10-29): with kernel publish + chunk waits the greedy race
        // script returns a different text on every run, i.e. the completion
        // word becomes observable before the producer's data is — the
        // epilogue's flush-before-word is not enough from another TPC's
        // point of view. The signal chunk is a separate kernel launch that
        // runs after the producer retires, and that kernel boundary is what
        // makes the publish safe. (PUB=msg stays the measured-dead-end A/B.)
        const bool pub_chunk_forced = pub_chunk_forced_;  // old bisector knob
        const bool pub_kernel       = !batch_pub_signal_ && !pub_chunk_forced && !batch_noorder_;
        // h29 publish-on-behalf replaces this whole loop: a producer's word is
        // carried by the next chunk on its own queue, so an op nobody consumes
        // still costs nothing and a consumed one costs no chunk of its own.
        if (batch_ && !batch_sync_kernel_ && !pub_kernel && !pub_behalf_ && !batch_noorder_) {
            for (uint32_t dep : deps) {
                if (!batch_publish_op(dep)) {
                    return -1;
                }
            }
        }

        const uint64_t so_fixed = so_fixed_knob_;

        // N1: one SOB slot per partition within its dcore group. The address
        // only has to be valid now that the descriptor writes 0 (see
        // desc.so.message above), but keeping the slots distinct costs
        // nothing and keeps GGML_GAUDI_SO_FIXED/SO_PER_PART meaningful probes.
        const bool so_per_part = so_per_part_;
        uint32_t   so_slot[4]  = { 0, 0, 0, 0 };

        // S8/S11-lite: pick the next launch image slot. In pipeline mode a
        // slot is only reused after the CS that used it has retired.
        uint32_t ring_slot = 0;
        if (pipeline_) {
            while (pending_.size() >= sram_ring_) {
                uint32_t st = 0;
                if (!session_->wait(pending_.front(), hlthunk_session::default_timeout_us, &st)) {
                    GGML_LOG_ERROR("ggml-gaudi: pipelined CS %llu not completed (status %u)\n",
                                   (unsigned long long) pending_.front(), st);
                    return -1;
                }
                pending_.pop_front();
            }
            ring_slot = sram_ring_next_;
        }
        const uint64_t sram_base = sram_cb_va_ + (uint64_t) ring_slot * sram_parts_ * 0x2000;

        uint8_t * stage_image = nullptr;
        // packed image extent: chunks go at round_up(cb_size, img_slot_), so
        // only the bytes that actually exist are staged (see the granule's
        // comment in init(); the ring-slot stride above stays 0x2000-based so
        // ring slots can never overlap whatever the packing achieves).
        uint32_t  stage_off   = 0;
        {
            scoped_timing t(timing_->build, timing_on_);
            if (staging_ready_) {
                stage_image = static_cast<uint8_t *>(stage_buf_.host);
            } else {
                fallback_stage.assign((size_t) parts * 0x2000, 0);
                stage_image = fallback_stage.data();
            }

            // Two passes, because a partition's program is not unique but the
            // work to emit it is: the descriptor, the kernel address and the
            // packet sequence are identical for every partition of a launch —
            // only the index space, the SO slot and (in batch mode) the
            // partition's mailbox word move. Building per partition re-emitted
            // ~1.7 KiB of identical bytes 12-24 times (5.8 us/op under
            // GGML_GAUDI_LAUNCH_TIMING, h10 item 0), so the first pass resolves
            // what differs and the second builds ONE program and re-points it.
            // h1464 A11: reuse the launcher's partition scratch vector.
            std::vector<partition> & part_list = part_list_;
            part_list.clear();
            part_list.reserve(parts);
            // h1337 Item 3 fix: is THIS launch the armed cast? Captured for the
            // per-partition so_msg patch below (the flag is cleared after the
            // partition build, but the patch runs later).
            const bool mme_cast_launch = mme_cast_armed_;
            // h1412: is THIS launch the armed cast-chain consumer? Its CB heads
            // with packet_fence{id 2, target 1, dec 1} on its own TPC's fence 2.
            const bool mme_cast_chain_launch = mme_cast_chain_next_;
            mme_cast_chain_next_             = false;

            // h1312: when the wait fold is active, each partition's wait chunk
            // bytes and its O(1) content key are captured here (indexed like
            // part_list -- the early `continue` skips both) and pushed together
            // with that partition's op chunk in the second loop. Empty unless
            // the knob is on and the default wait_idx regime is the one running.
            // Round 2: the fold is decode-only -- `d.n_tok == 1` (0 = unknown
            // never folds), so prefill keeps the product two-chunk list.
            // h1410: a batched MoE op folds its waits for every token count so
            // a chunk's launches stay one chunk per partition and its grouped
            // program fits the 256-B window.
            const bool merge_wait_ctx = merge_wait_ && (d.n_tok == 1 || moe_batch_) && batch_ &&
                                        wait_idx_kernel_ != nullptr && !order_fence_ && !order_drv_wait_ &&
                                        !order_nospin_ && !batch_sync_kernel_ && !batch_noorder_;
            // h1464 A3: reusable capture/merge scratch (capacity retained across
            // launches; sized/cleared per launch).
            std::vector<std::vector<uint8_t>> & wait_by_part        = wait_by_part_;
            std::vector<uint64_t> &             wait_key_by_part   = wait_key_by_part_;
            // h1326 Item 1: whether each captured wait program was built with
            // the vendor prefix. The folded chunk's head is the wait program, so
            // its prefix layout is part of that chunk's list-cache identity.
            std::vector<uint8_t> &              wait_prefixed_by_part = wait_prefixed_by_part_;
            if (merge_wait_ctx) {
                if (wait_by_part.size() < parts) {
                    wait_by_part.resize(parts);
                }
                if (wait_key_by_part.size() < parts) {
                    wait_key_by_part.resize(parts);
                }
                if (wait_prefixed_by_part.size() < parts) {
                    wait_prefixed_by_part.resize(parts);
                }
            }
            for (auto & w : wait_by_part) {
                w.clear();
            }
            std::fill(wait_key_by_part.begin(), wait_key_by_part.end(), 0);
            std::fill(wait_prefixed_by_part.begin(), wait_prefixed_by_part.end(), 0);

            for (uint32_t part = 0; part < parts; part++) {
                // h1410: rotate the partition onto enabled TPC (tpc_offset +
                // part) % n_tpc; 0 keeps the shipped TPC 0..parts-1 order.
                const uint32_t tpc_i = sram_parts_ != 0 ? (uint32_t) ((d.tpc_offset + part) % sram_parts_) : part;
                const uint32_t qid   = gaudi2_tpc_qid(tpc_ids_[tpc_i], 0);
                const uint32_t dcore = gaudi2_qid_dcore(qid);

                const uint32_t tid_base = part * rows_per;
                const uint32_t tid_size = tid_base >= items ? 0 : std::min(rows_per, items - tid_base);
                if (tid_size == 0) {
                    continue;
                }
                // S9 + N1: the completion SO lives in the submitting QMAN's
                // own dcore (S9) and in that partition's own slot (N1), so a
                // launch never writes one SOB from six QMANs. Batch mode draws
                // from one per-pass counter (one slot per chunk); the value only
                // ever goes 0 -> 1 because every chunk resets its own slot first.
                const uint32_t dslot = dcore < 4 ? dcore : 0;
                uint32_t       slot  = 0;
                if (so_per_part) {
                    if (order_fence_) {
                        // S26: the ordering SOB is per QUEUE, not per partition,
                        // and it lives in the launcher's slot space (see
                        // next_so_slot's pool comment — an object id outside it
                        // is silently dropped by the SM). No per-partition slot
                        // is drawn at all, so a pass never walks the budget.
                        slot = 0;
                    } else if (batch_ && !img_arena_) {
                        if (!next_so_slot(dcore, slot)) {
                            return -1;
                        }
                    } else if (!batch_) {
                        slot = so_slot[dslot]++;
                        if (slot >= so_slots_max) {
                            GGML_LOG_ERROR(
                                "ggml-gaudi: SO slot %u on dcore %u is past the %u-slot "
                                "budget; refusing the launch\n",
                                slot, dslot, so_slots_max);
                            return -1;
                        }
                    }
                    // S13-B: batch mode with the arena keeps slot 0. The
                    // descriptor writes 0 (it never increments the SO), so a
                    // fixed slot per dcore is safe, and the per-pass slot
                    // counter was one of the words that made every pass image
                    // different — dropping it is what lets a CB be reused.
                }
                const uint32_t so_addr =
                    (order_fence_ || order_so_move_) ?
                        order_so_off(dcore, qid) :
                        (so_fixed != 0 ? (uint32_t) so_fixed : (uint32_t) gaudi_so_addr(dcore, slot));
                if (!batch_sync_kernel_ && !deps.empty()) {
                    // One wait chunk per queue, not one per (partition, dep).
                    // Three filters, all sound within a pass:
                    //  1. a dep partition that ran on THIS queue is already
                    //     ordered — a TPC runs its queue's chunks one at a
                    //     time and the data cache is per-TPC, so same-queue
                    //     store->load needs no fence;
                    //  2. a dep this queue already waited on stays satisfied —
                    //     words go 0 -> 1 exactly once per pass and the ring is
                    //     re-zeroed only after the pass retires;
                    //  3. what survives is merged into ONE wait_idx chunk (the
                    //     old per-dep wait_so chunks each spanned a contiguous
                    //     word run, which is what forced one per dep).
                    // This is the chunk-count diet: a decode pass was 300+
                    //    chunks and flushed at the 256 cap.
                    if (wait_idx_kernel_ != nullptr) {
                        // L9: the producer-QUEUE analysis below (pq, pq_end,
                        // pq_all, cross) is read only by the S26 fence gate and
                        // the h73 driver carrier, and both are off unless their
                        // knobs say otherwise -- gate_ok and order_forward_arm
                        // require order_fence_, the carrier requires
                        // order_drv_wait_. On the shipped path none of it is
                        // used, yet it cost two order_op_end_ probes plus two
                        // order_launch_idx_ probes per (dep, dep-partition),
                        // re-run for every consuming partition. Measured: the
                        // plan segment was 7.36 us/launch, 67 % of the build row
                        // (decode-optimizations.md 2.6.1). widx and carry are
                        // all the spin path needs.
                        const bool need_pq           = need_pq_;
                        std::vector<uint32_t> & widx = dep_widx_;
                        std::vector<uint32_t> & pq   = dep_pq_;
                        std::vector<uint32_t> & pq_end = dep_pq_end_;
                        std::vector<uint32_t> & pq_all = dep_pq_all_;
                        widx.clear();
                        pq.clear();
                        pq_end.clear();
                        pq_all.clear();
                        bool                 cross  = false;
                        // one probe for the whole partition (was two per dep)
                        std::unordered_set<uint32_t> * waited = nullptr;
                        {
                            const auto itw = batch_waited_.find(qid);
                            if (itw != batch_waited_.end()) {
                                waited = &itw->second;
                            }
                        }
                        for (uint32_t dep : deps) {
                            if (waited != nullptr && waited->count(dep) != 0) {
                                continue;
                            }
                            const batch_op_rec & rec = batch_op_recs_[dep];
                            const uint32_t base = (uint32_t) ((mail_pos() * batch_max_ops + dep) * batch_max_slots);
                            for (uint32_t p = 0; p < rec.parts && p < rec.qids.size(); p++) {
                                if (rec.qids[p] == qid) {
                                    continue;  // same queue: FIFO already orders it
                                }
                                widx.push_back(base + p);
                                if (!need_pq) {
                                    continue;
                                }
                                {
                                    const uint32_t qa = rec.qids[p];
                                    if (std::find(pq_all.begin(), pq_all.end(), qa) == pq_all.end()) {
                                        pq_all.push_back(qa);
                                    }
                                }
                                if (gaudi2_qid_dcore(rec.qids[p]) != dcore) {
                                    cross = true;
                                } else {
                                    const uint32_t q   = rec.qids[p];
                                    const uint32_t oec = order_op_end_count(dep, q);
                                    const uint32_t end =
                                        oec != 0 ? oec : (order_launch_idx_.count(q) ? order_launch_idx_[q] : 1u);
                                    const auto it = std::find(pq.begin(), pq.end(), q);
                                    if (it == pq.end()) {
                                        pq.push_back(q);
                                        pq_end.push_back(end);
                                    } else {
                                        const size_t k = (size_t) (it - pq.begin());
                                        pq_end[k]      = std::max(pq_end[k], end);
                                    }
                                }
                            }
                            if (waited == nullptr) {
                                waited = &batch_waited_[qid];  // std::unordered_map: refs stay valid
                            }
                            waited->insert(dep);
                        }
                        // h29: this chunk publishes whatever the last chunk on
                        // this queue left pending, BEFORE it spins — a queue
                        // that blocks here has already published its
                        // predecessor, so publish-on-behalf can never form a
                        // wait cycle.
                        const uint64_t carry = pub_behalf_ ? pub_take(qid) : 0;
                        dep_wait_words_ += widx.size();  // h29 item 2 census
                        // h73: the last live question (§27.34/§27.35) — does a W
                        // chunk depend on a launch placed AFTER it, or on a
                        // *publish* a later chunk carries? Host-side data: print
                        // the W's position and each producer queue's last launch
                        // chunk, so the reading needs no card state.
                        if (order_wdump_) {
                            fprintf(stderr, "[s26-w] W@%u cq%u n=%zu", (uint32_t) batch_chunks_.size(), qid, pq.size());
                            for (size_t k = 0; k < pq.size(); k++) {
                                const auto lc = order_launch_chunk_.find(pq[k]);
                                fprintf(stderr, " (q%u end@%u n=%zu)", pq[k],
                                        lc == order_launch_chunk_.end() || lc->second.empty() ? 0u : lc->second.back(),
                                        lc == order_launch_chunk_.end() ? 0u : lc->second.size());
                            }
                            fprintf(stderr, " carry=%d\n", carry != 0 ? 1 : 0);
                        }
                        // item 0: the arm target is `(generation << 8) | (last
                        // launch index)`, and the index is 8 bits — a producer
                        // queue that pushed more than 256 launches wraps its
                        // index inside the same generation, so an earlier
                        // launch would satisfy the consumer. Fall back to the
                        // spin (never clamp: a clamp aliases).
                        //
                        // h68: a dependency is signalled as "queue q has reached
                        // launch k", which is queue-GRANULAR — it cannot say
                        // "op D is done". That is only sound when the wait does
                        // not point FORWARD: a producer launch sitting behind
                        // its own queue's gate can never run, and the gate would
                        // never open (rung `fence_cycle` deadlocks on exactly
                        // that shape with an acyclic graph, FINDINGS §27.30).
                        const bool gate_ok = order_fence_ && !widx.empty() && !cross && pq.size() <= order_max_prod_ &&
                                             order_fence_index_ok(pq) && order_pass_edge_ < 250u;
                        const bool forward = gate_ok && order_forward_arm(pq, pq_end);
                        if (forward) {
                            order_fwd_skips_++;
                            if (order_fwd_skips_ == 1) {
                                fprintf(stderr,
                                        "[s26-fwd] qid %u: a producer launch sits behind its queue's "
                                        "gate; using the spin\n",
                                        qid);
                            }
                        }
                        if (order_drv_wait_ && !widx.empty() && (!order_drv_cross_only_ || cross)) {
                            // h73: the DRIVER carrier. A wait is its own command
                            // submission, so no chunk is pushed: the pass is cut
                            // here and the submit path emits
                            // signal(producer) + wait(consumer) between the
                            // segments (FINDINGS §27.39).
                            order_drv_waits_.push_back({ (uint32_t) batch_chunks_.size(), qid, pq_all });
                            drv_wait_points_++;
                        } else if (gate_ok && !forward) {
                            // S26: the gate. No launch, no spin, no cache traffic.
                            if (!batch_push_arm_fence(qid, dcore, pq, pq_end, oseq, carry, deps)) {
                                return -1;
                            }
                        } else {
                            if (order_fence_ && !widx.empty()) {
                                fence_skips_++;  // cross-dcore / >4 producers / index overflow
                            }
                            if ((!widx.empty() || (pub_behalf_ && carry != 0)) &&
                                !batch_push_wait_idx(
                                    qid, dcore, widx, carry, merge_wait_ctx ? &wait_by_part[part_list.size()] : nullptr,
                                    merge_wait_ctx ? &wait_key_by_part[part_list.size()] : nullptr,
                                    merge_wait_ctx ? &wait_prefixed_by_part[part_list.size()] : nullptr)) {
                                return -1;
                            }
                        }
                    } else {
                        for (uint32_t dep : deps) {
                            if (!batch_push_wait(qid, dcore, dep)) {
                                return -1;  // consumer-side ordering chunk, on this queue
                            }
                        }
                    }
                }
                // S26: the completion value must distinguish partitions, or a
                // consumer's fence opens on the FIRST retirement instead of the
                // last (measured: coherent text only with one partition per
                // queue). Value = (pass generation << 8) | index-on-queue. It
                // rises across passes *within* a generation; across the 127-pass
                // wrap the previous cycle's value is larger, so the ordering
                // SOBs are reset before the cycle's first pass (item 0).
                const uint32_t lidx         = order_fence_ ? order_launch_idx_[qid]++ : 0u;
                const uint32_t lmsg         = order_fence_ ? smsync::fence_so_value(oseq, lidx) : 0u;
                // h1337 Item 3: under MME_IN_PASS the claim's cast launch makes
                // every partition add 1 into the cast object (0x401) instead of
                // writing 0 into its per-partition slot — the producer signal the
                // cast->MME monitors watch. One-shot per launch.
                const uint32_t part_so_addr = mme_cast_armed_ ? mme_cast_sob_ : so_addr;
                const uint32_t part_so_msg  = mme_cast_armed_ ? 0x80000001u : lmsg;  // SOB add 1
                part_list.push_back({ qid, tid_base, tid_size, part_so_addr, part_so_msg });
            }
            if (mme_cast_armed_) {
                // h1391 gap B: the armed cast adds +1 into its cast SOB once
                // per partition CB. Remember the ACTUAL partition count this
                // launch runs (part_list holds exactly the per-partition CBs)
                // so the next queued MME arms its cast monitor at that target.
                mme_cast_sod_   = gaudi_mme_cast_sod_for_parts((uint32_t) part_list.size());
                if (moe_batch_) {
                    // h1417: the hoisted F8 MoE op's single cast sets the
                    // shared target every record's cast monitor arms at.
                    moe_shared_cast_sod_ = mme_cast_sod_;
                }
                mme_cast_armed_ = false;  // consumed by this launch's partitions
            }
            // h1403 (W8): the MME -> TPC fence fan-out capture. The armed
            // launch's ACTIVE partitions (part_list already drops zero-item
            // tails) name the TPCs whose QMAN fence registers the MME monitors
            // must credit. Captured before the build block so a build-cache hit
            // cannot skip it; the head fence packet is emitted on the same flag.
            const bool mme_fence_fanout_this = mme_fence_next_fanout_;
            const bool mme_fence_launch = mme_fence_next_tpc_ || mme_fence_next_fanout_;
            if (mme_fence_next_fanout_) {
                mme_fence_tpcs_.clear();
                for (const partition & pp : part_list) {
                    const uint32_t t = gaudi2_tpc_index_for_qid(pp.qid);
                    if (t != GAUDI2_TPC_INDEX_INVALID && t < gaudi_mme_fanout_max_tpc) {
                        mme_fence_tpcs_.push_back((uint8_t) t);
                    }
                }
                mme_fence_next_fanout_ = false;
                // h1410: attach the destinations to the record this launch
                // fences immediately (the record queued just before it), so a
                // grouped pass of several MME records keeps one fence list per
                // record instead of only the pass's last one.
                if (batch_ && !pending_mme_.empty() && !mme_fence_tpcs_.empty()) {
                    auto & rec = pending_mme_.back();
                    rec.mme_req |= GAUDI_MME_REQ_TPC_FANOUT;
                    rec.fence_tpc = mme_fence_tpcs_;
                }
                mme_fence_fanout_done_ = false;
            }

            h579_mark(ggml::gaudi::h579::l_pre_plan);
            if (h579_on) {
                ggml::gaudi::h579::add(ggml::gaudi::h579::l_pre_total, ggml::gaudi::h579::tsc() - h579_start);
            }

            if (!part_list.empty()) {
                // One program for every partition of this launch. What the
                // partitions disagree on is the four words program_layout
                // names, plus the mailbox word (batch) and the publish address
                // (msg_long A/B carrier); this is partition 0's form of each.
                const partition & p0 = part_list[0];
                tpc::desc         pd = desc;
                pd.k.tid[0][0]       = p0.tid_base;
                pd.k.tid[0][1]       = p0.tid_size;
                pd.so.addr           = p0.so_addr;
                // S26: the engine WRITES this launch's value into the queue's
                // SOB when the launch retires (card: so.message = a value writes
                // it; bit 31 turns the same word into add-1). Every partition
                // writes (generation << 8) | its own index, so the arm can wait
                // for the LAST partition with a `>=` compare; the wrap from
                // generation 127 back to 1 is handled by the SOB reset (item 0).
                pd.so.message        = (order_fence_ && order_so_write_ && !order_signal_qman_) ? oseq : 0u;
                // in-kernel ordering tensors. h29 publish-on-behalf binds all
                // three: dep_idx carries the pass SEQUENCE to publish and word
                // the previous chunk's completion word (patched per partition
                // below). The retired in-kernel wait bound dep_idx to an index
                // list; the in-epilogue publish bound word to the op's own word.
                // The chunk carrier (GGML_GAUDI_BATCH_PUB=signal) binds none.
                // h234: an explicit sync() tag replaces the policy outright
                // (mode 0 is the launcher default, today's expression verbatim).
                const bool tag_sync  = d.sync.mode != 0;
                const bool kernel_mail =
                    tag_sync ? d.sync.n_records != 0 :
                               (batch_ && !batch_noorder_ &&
                                (pub_behalf_ || batch_sync_kernel_ || (!batch_pub_signal_ && !pub_chunk_forced)));
                if (kernel_mail && tag_sync) {
                    for (uint32_t r = 0; r < 3; r++) {
                        const gaudi_sync_rec & s  = d.sync.rec[r];
                        pd.tensors[n_tensors + r] = (r < d.sync.n_records && s.va != 0) ?
                                                        tpc::make_tensor_1d(s.va, s.elems, s.es) :
                                                        tpc::tensor_desc{};
                    }
                }
                if (kernel_mail && !tag_sync) {
                    const uint64_t words  = batch_mail_words_;
                    pd.tensors[n_tensors] = tpc::make_tensor_1d(mail_va_, words, 4);
                    if (pub_behalf_) {
                        pd.tensors[n_tensors + 1] = tpc::make_tensor_1d(batch_wait_va_, 1, 4);
                        // EMPTY record = "this chunk carries no publish"; the
                        // prologue helper returns after one get_dim_size, which
                        // is the same skip the per-op path takes. (Binding a
                        // scratch address instead measured a 1.7 % decode LOSS:
                        // 46 % of chunks carry nothing and each paid two
                        // cache_flush()es.)
                        pd.tensors[n_tensors + 2] = tpc::tensor_desc{};
                    } else {
                        pd.tensors[n_tensors + 1] = (batch_sync_kernel_ && dep_idx_va != 0) ?
                                                        tpc::make_tensor_1d(dep_idx_va, dep_idx_n, 4) :
                                                        tpc::tensor_desc{};
                        pd.tensors[n_tensors + 2] = tpc::make_tensor_1d(slot_base, 1, 4);
                    }
                }
                // S25(a): key the command buffer BEFORE emitting it. Hashing the
                // finished CB was the last per-op cost left in the build bucket
                // (~400 KB per 27B pass, once per op). The emitted bytes are a
                // pure function of the kernel VA, the LUT bases, the packet
                // flags and this descriptor, so keying on those discriminates
                // exactly as well for ~1/10th the bytes. It is deliberately not
                // injective: arena_push_keyed compares the resident bytes on
                // every hit and appends on a mismatch, so a weak key costs a
                // cache miss, never a wrong CB (the h38 rule).
                // GGML_GAUDI_ARENA_KEY=cb selects the old post-build byte hash
                // (the same-binary A/B for the build bucket).
                const uint32_t   key_nt   = kernel_mail ? n_tensors + 3 : n_tensors;
                uint64_t         tmpl_key = img_arena_ && arena_key_desc_on ?
                                                arena_key_desc(pd, key_nt, kernel->device_addr, luts, batch_op_delay_ != 0) :
                                                0;
                cb::builder      prog;  // filled on a miss only (h862: a reserve+8 KiB
                                        // allocation on a hit was pure waste)
                const bool       msg_long = batch_ && !batch_pub_tpc_;
                // h162 item 1: skip the emission when this exact descriptor
                // already produced a CB. The build is 9.5 us/call and 342 calls
                // per decode token, and decode descriptors repeat byte-for-byte
                // across tokens (h162 item 0), so the cache pays the emission
                // once per distinct descriptor. batch_op_delay_ is a diagnostic
                // that emits a leading wait packet, so it opts out.
                //
                // h862: the key is a 13-word FNV fold over the kernel VA and the
                // BOUND OPERAND ADDRESSES, and a hit is verified by comparing
                // the descriptor record (tensors + so + k). The pre-h862 form
                // serialized the whole record with 748 single-byte push_backs
                // and hashed that: 1.14 us/hit against 0.091 us for this form
                // (same x86, -O2), with the same guarantee -- the COMPARE is
                // what makes a collision a miss, never the key (the h38 rule).
                // Address keys alias on shape in prefill (one buffer at
                // ne1 = 2/4/7/42) and do not in decode; either way an aliased
                // key costs this compare, then a miss.
                // h1326 Item 1: the build-skip cache used to store bytes that
                // did not depend on the per-engine prefix decision, so under
                // vendor_init a hit could return a prefixed program where a
                // plain one (or vice versa) is required. h1414 keys the record
                // on that decision and on the CB head fence packet(s), so the
                // cache is usable under every launch form and for fence launches.
                // batch_op_delay_ is a diagnostic that emits a leading wait
                // packet, so it still opts out.
                //
                // h1414: the template's remaining build inputs, known before the
                // lookup: the vendor_init prefix decision and the fence head(s).
                // The prefix rule mirrors build_program's (same predicate in
                // gaudi-tpc-desc.h): under form 5 with per-engine tracking the
                // template carries the prefix iff some partition engine is still
                // unseen this pass (op_engine = the first unseen qid, else
                // part_list[0]); every other form names no engine and prefixes
                // per the form.
                const bool per_engine_prefix = per_engine_prefix_active();
                uint32_t   op_engine         = tpc::tpc_engine_none;
                bool       op_engine_first   = false;
                if (per_engine_prefix) {
                    for (const partition & pp : part_list) {
                        if (!prefetch_pass_.contains(pp.qid)) {
                            op_engine       = pp.qid;  // build_program claims it -> prefix
                            op_engine_first = true;
                            break;
                        }
                    }
                    if (op_engine == tpc::tpc_engine_none) {
                        op_engine = part_list[0].qid;  // all seen -> no prefix
                    }
                }
                const uint8_t prefix_state =
                    tpc::op_program_prefetch(tpc_cmd_op_state_, tpc_launch_form_state_, per_engine_prefix,
                                             op_engine_first) ?
                        1u :
                        0u;
                // h1337 Item 3: the widen head is packet_fence{id 3, target 1,
                // dec 1} (the engine the MME monitors credit). h1412: the
                // cast-chain head is packet_fence{id 2, target 1, dec 1} on the
                // TPC's fence 2. Both are part of the bytes, so both are keyed.
                uint8_t head_n               = 0;
                uint8_t head_id[2]           = { 0, 0 };
                uint8_t head_dec[2]          = { 0, 0 };
                uint8_t head_target[2]       = { 0, 0 };
                if (mme_cast_chain_launch) {
                    head_id[0]     = 2;
                    head_dec[0]    = mme_cast_chain_dec_;
                    head_target[0] = mme_cast_chain_target_;
                    head_n         = 1;
                }
                if (mme_fence_launch) {
                    head_id[head_n]     = 3;
                    head_dec[head_n]    = mme_fence_tpc_dec_;
                    head_target[head_n] = mme_fence_tpc_target_;
                    head_n++;
                    mme_fence_next_tpc_ = false;  // consumed by this launch (hit or miss)
                }
                const bool       cache_on = build_cache_enabled_ && batch_op_delay_ == 0;
                cb_key_rec       key_rec;
                uint64_t         key = 0;
                const built_cb * hit = nullptr;
                if (cache_on) {
                    key_rec.build(pd, key_nt);
                    key_rec.set_variant(prefix_state, (uint8_t) tpc_launch_form_state_.form,
                                        (uint8_t) tpc_cmd_op_state_.value, head_n, head_id, head_dec, head_target,
                                        msg_long, luts);
                    key           = key_rec.hash(kernel->device_addr, luts, msg_long);
                    const auto it = build_cache_.find(key);
                    if (it != build_cache_.end()) {
                        for (const built_cb & c : it->second) {
                            if (c.key == key_rec) {
                                hit = &c;
                                break;
                            }
                        }
                    }
                }
                tpc::program_layout lay;
                uint32_t            msg_pub_off = 0;
                if (cache_on) {
                    const uint64_t lookups = build_cache_hits_ + build_cache_misses_;
                    if (lookups != 0 && (lookups & 1023) == 0) {
                        fprintf(stderr, "[gaudi-build-cache] %llu lookups: %llu hits, %llu misses\n",
                                (unsigned long long) lookups, (unsigned long long) build_cache_hits_,
                                (unsigned long long) build_cache_misses_);
                    }
                }
                if (hit != nullptr) {
                    lay         = hit->lay;
                    msg_pub_off = hit->msg_pub_off;
                    build_cache_hits_++;
                    // the launcher's free-path report is not reached in every
                    // front-end, so the first hit announces itself: an A/B with
                    // zero hits measured the control twice.
                    if (!build_cache_announced_) {
                        build_cache_announced_ = true;
                        fprintf(stderr, "[gaudi-build-cache] first hit: %u B CB, record %zu B\n",
                                (unsigned) hit->bytes.size(), hit->key.bytes());
                    }
                } else {
                    if (cache_on) {
                        build_cache_misses_++;  // lookups only: the counters stay 0 with the cache off
                    }
                    // (no SOB reset packet here: the descriptor writes 0, so the
                    // object is never incremented and needs no per-launch reset —
                    // see desc.so.message. The old msg_short "set" was a no-op.)
                    // diagnostic: a QMAN delay on this queue before the op runs.
                    // MEASURED DEAD END (2026-10-28): the packet is emitted but the
                    // pass time does not move (prompt t/s unchanged at 20k and 200k
                    // cycles), so the QMAN `wait` does not actually delay. Kept only
                    // so nobody re-derives it; do not use it as an inter-op gap.
                    prog.reserve(0x2000);
                    if (batch_ && batch_op > 0 && batch_op_delay_ != 0) {
                        prog.wait(batch_op_delay_, 0, 0, cb::barrier::none);
                    }
                    // h1326 Item 1 (vendor_init): the prefix was decided above
                    // (op_engine) before the cache lookup; build_program claims
                    // it here. A non-batch launch keeps the per-program prefix.
                    // h1414: the head fence packet(s) were captured above too;
                    // build_program's layout offsets include the 8-B head(s),
                    // so the per-partition patches stay right. One-shot per
                    // launch.
                    for (uint8_t hi = 0; hi < head_n; hi++) {
                        prog.fence(head_id[hi], head_dec[hi], head_target[hi], cb::barrier::msg);
                    }
                    lay = tpc::build_program(prog, pd, kernel->device_addr, luts, /*pulses*/ 0,
                                             /*exec_eng_barrier*/ true, tpc::tpc_cmd_from_knob, tpc::program_role::op,
                                             op_engine, &prefetch_pass_, &tpc_cmd_op_state_,
                                             &tpc_launch_form_state_);
                    if (msg_long) {
                        // QMAN publish (the pre-2026-10-28 form): a msg_long packet
                        // after the execute. Kept for A/B only — a queue is FIFO for
                        // dispatch, not for the *write*: see batch_push_publish().
                        msg_pub_off = (uint32_t) prog.bytes().size() + tpc::cb_msg_long_addr_off;
                        prog.msg_long(slot_base, 1, cb::barrier::none);
                    }
                    prog.align_to(64);
                    if (cache_on) {
                        // bounded: a long session sees a fixed descriptor set, but
                        // a mis-keyed client could grow it without limit. h1414:
                        // 16,384 entries ~ 55 MiB (1,552 B key record + typical
                        // 1,664 B CB + vector/map/allocator overhead ~ 3.4 KiB),
                        // sized against a full-F8 MoE token's ~4,800 distinct
                        // launches (120 ops x 40) and the Q4 op's 1,920 (120 x 16).
                        if (build_cache_.size() >= build_cache_max_entries_) {
                            build_cache_.clear();
                            build_cache_clears_++;
                        }
                        built_cb c;
                        c.key = key_rec;
                        c.bytes.assign(prog.bytes().begin(), prog.bytes().end());
                        c.lay         = lay;
                        c.msg_pub_off = msg_pub_off;
                        build_cache_[key].push_back(std::move(c));
                    }
                }
                // h1326 Item 1: under vendor_init the per-engine pass set must
                // advance on a cache hit exactly as it does on a miss (the
                // build_program claim is skipped on a hit, so the mark runs for
                // both here).
                if (per_engine_prefix) {
                    for (const partition & p : part_list) {
                        prefetch_pass_.mark(p.qid);
                    }
                }
                h579_mark(ggml::gaudi::h579::l_pre_emit);
                const uint32_t cb_size = hit != nullptr ? (uint32_t) hit->bytes.size() : (uint32_t) prog.bytes().size();
                const uint32_t slot_bytes = (uint32_t) ((cb_size + img_slot_ - 1) & ~(img_slot_ - 1u));
                const uint32_t pub_off    = kernel_mail ? tpc::program_layout::tensor_off(n_tensors + 2) : 0;
                const uint8_t * tmpl      = hit != nullptr ? hit->bytes.data() : prog.bytes().data();
                if (cb_size > 0x2000) {
                    GGML_LOG_ERROR("ggml-gaudi: %s: partition CB %u B overflows the 0x2000 slot\n", d.kernel_name,
                                   cb_size);
                    return -1;
                }
                uint8_t part_cb[0x2000];
                // the per-op key was computed from the descriptor above, before
                // the build; a partition's CB differs from the template only in
                // the three padded words below, so folding those in is O(1).
                if (img_arena_ && !arena_key_desc_on) {
                    tmpl_key = arena_hash(tmpl, cb_size);  // the pre-h39 form (A/B)
                }
                for (uint32_t i = 0; i < (uint32_t) part_list.size(); i++) {
                    const partition & p      = part_list[i];
                    const uint64_t    pub_va = slot_base + (uint64_t) i * sizeof(int32_t);
                    // h29: what this op chunk publishes — the completion word of
                    // the previous chunk on THIS partition's queue, 0 if none
                    // (the first chunk on the queue in this pass). Taken before
                    // the push so the per-queue order is the chunk order.
                    uint64_t          carry  = (pub_behalf_ && pub_op_) ? pub_take(p.qid) : 0;
                    // h1403 (W8): a fan-out-fenced CB stalls at its head
                    // packet_fence until the MME completes, so its kernel
                    // prologue cannot publish the predecessor's word. A carry
                    // from an op OTHER than the immediately preceding launch may
                    // be awaited by an earlier op (the activation quant waits on
                    // amax's partitions; on a TPC the epilogue shares with amax
                    // but quant does not, amax's word is otherwise publishable
                    // only here -> deadlock). Capture an empty wait_idx program
                    // that publishes it BEFORE the fenced CB; it folds into the
                    // same CB as the head program (the separate-chunk form would
                    // split the TPC's list and blow the 256-B scheduler budget).
                    // A carry from the immediately preceding op cannot be awaited
                    // by an earlier op (deps are backward-only), so the shipped
                    // one-part widen paths keep their exact chunk bytes.
                    std::vector<uint8_t> fence_pub_cb;
                    uint64_t             fence_pub_key  = 0;
                    uint8_t              fence_pub_pref = 0;
                    if (batch_ && mme_fence_fanout_this && carry != 0 && wait_idx_kernel_ != nullptr) {
                        uint32_t pend_op = UINT32_MAX;
                        const auto itp   = batch_pub_op_.find(p.qid);
                        if (itp != batch_pub_op_.end()) {
                            pend_op = itp->second;
                        }
                        if (pend_op + 1u != batch_op) {
                            std::vector<uint32_t> no_idx;
                            if (!batch_push_wait_idx(p.qid, gaudi2_qid_dcore(p.qid), no_idx, carry, &fence_pub_cb,
                                                     &fence_pub_key, &fence_pub_pref)) {
                                return -1;
                            }
                            carry = 0;
                        }
                    }
                    uint8_t *         dst    = nullptr;
                    if (batch_) {
                        // build into scratch so the bytes can be hashed for the
                        // arena before they are placed (a hit stages nothing)
                        dst = part_cb;
                    } else if (stage_off + slot_bytes <= (uint32_t) parts * 0x2000) {
                        dst = stage_image + stage_off;
                        memset(dst, 0, slot_bytes);
                        // Phase 3: the partition's qid comes from the enabled-TPC list, so
                        // partitions fan across dcore0-3 instead of looping over dcore0
                        chunks.push_back({ sram_base + stage_off, cb_size, p.qid });
                        stage_off += slot_bytes;
                    } else {
                        GGML_LOG_ERROR("ggml-gaudi: %s: packed image %u B overflows the ring slot\n", d.kernel_name,
                                       stage_off + slot_bytes);
                        return -1;
                    }
                    if (dst == nullptr) {
                        return -1;
                    }
                    memcpy(dst, tmpl, cb_size);
                    const auto put = [dst](uint32_t off, uint32_t v) {
                        memcpy(dst + off, &v, sizeof(v));
                    };
                    put(lay.at(tpc::program_layout::so_addr), p.so_addr);
                    // h1337 Item 3 fix: the armed cast's so.message (0x80000001,
                    // SOB add 1) must reach the CB even without the S26 ordering
                    // fence. The order-fence path keeps its own condition (the OR);
                    // the default path (neither) writes nothing, unchanged.
                    if (tpc::tpc_so_msg_written(order_fence_, order_so_write_, order_signal_qman_, mme_cast_launch)) {
                        put(lay.at(tpc::program_layout::so_msg), p.so_msg);
                    }
                    put(lay.at(tpc::program_layout::tid0_base), p.tid_base);
                    put(lay.at(tpc::program_layout::tid0_size), p.tid_size);
                    // h234: an explicit sync tag keeps the carry patch only on
                    // request (patch_carry); the launcher default keeps it.
                    if (kernel_mail && (!tag_sync || d.sync.patch_carry)) {
                        if (pub_behalf_) {
                            // patch the whole 1-word descriptor only when this
                            // chunk actually publishes; otherwise the empty
                            // record from the template stands and the kernel
                            // returns on get_dim_size
                            if (carry != 0) {
                                const tpc::tensor_desc td = tpc::make_tensor_1d(carry, 1, 4);
                                memcpy(dst + lay.at(tpc::program_layout::tensor_off(n_tensors + 2)), &td, sizeof(td));
                                behalf_chunks_++;
                            }
                        } else {
                            put(lay.at(pub_off), (uint32_t) pub_va);
                            put(lay.at(pub_off + 4), (uint32_t) (pub_va >> 32));
                        }
                    }
                    if (msg_pub_off != 0) {
                        put(msg_pub_off, (uint32_t) pub_va);
                        put(msg_pub_off + 4, (uint32_t) (pub_va >> 32));
                    }
                    // h38 item 0: this CB is final now (every per-partition word
                    // is in it) -- the per-op vs batch diff target.
                    cb_dump(d.kernel_name, i, (uint32_t) part_list.size(), p.qid, dst, cb_size, pd,
                            kernel_mail ? n_tensors + 3 : n_tensors, d.n_inputs, d.n_outputs, lay, pub_va, carry);
                    if (batch_) {
                        // h1312: a wait chunk captured for this partition (same
                        // index as part_list) is folded into the op chunk here:
                        // one CB of wait program + this partition's patched op
                        // program, both 64-B aligned, wait first. The queue is a
                        // FIFO and the merged chunk keeps wait -> op, so the
                        // per-queue order is unchanged. A total that does not
                        // fit the 0x2000 CB slot falls back to the two chunks.
                        const std::vector<uint8_t> * wait_cb =
                            (!wait_by_part.empty() && i < wait_by_part.size() && !wait_by_part[i].empty()) ?
                                &wait_by_part[i] :
                                nullptr;
                        uint64_t wait_key =
                            wait_cb != nullptr && i < wait_key_by_part.size() ? wait_key_by_part[i] : 0;
                        bool wait_pref =
                            wait_cb != nullptr && i < wait_prefixed_by_part.size() && wait_prefixed_by_part[i] != 0;
                        if (wait_cb == nullptr && !fence_pub_cb.empty()) {
                            wait_cb   = &fence_pub_cb;
                            wait_key  = fence_pub_key;
                            wait_pref = fence_pub_pref != 0;
                        }
                        const bool fold = wait_cb != nullptr && (uint32_t) (wait_cb->size() + cb_size) <= 0x2000;
                        uint64_t   pkey = tmpl_key;
                        if (img_arena_) {
                            pkey = arena_mix(pkey, p.so_addr);
                            pkey = arena_mix(pkey, p.tid_base);
                            pkey = arena_mix(pkey, p.tid_size);
                            // the CB embeds what it publishes (the carry), not
                            // its own word — fold the bytes that are in it
                            pkey = arena_mix(pkey, pub_behalf_ ? carry : pub_va);
                            if (fold) {
                                // the folded CB also embeds the wait program, so
                                // its content key carries the wait's O(1) key
                                // (the merged bytes are still verified on a hit)
                                pkey = arena_mix(pkey, wait_key);
                            }
                        }
                        // h34: perturb the key (collision probe)
                        pkey = arena_mix(pkey, arena_seed_);
                        if (arena_key_bits < 64) {  // forced-collision probe
                            pkey &= (1ull << arena_key_bits) - 1;
                        }
                        if (order_fence_) {
                            // h68: where this launch lands in the pass, so the
                            // flush trace can compare it with the fence chunks
                            order_launch_chunk_[p.qid].push_back((uint32_t) batch_chunks_.size());
                        }
                        // h1326 Item 1: the merged chunk's head is the wait
                        // program, so the chunk is "prefixed" if either program
                        // in it was built with the prefix (the list-cache
                        // identity must carry the layout either way).
                        if (fold) {
                            std::vector<uint8_t> & merged = merged_cb_;
                            merged.resize(wait_cb->size() + cb_size);
                            memcpy(merged.data(), wait_cb->data(), wait_cb->size());
                            memcpy(merged.data() + wait_cb->size(), part_cb, cb_size);
                            const size_t merged_before = batch_chunks_.size();
                            if (img_arena_) {
                                // arena_push_keyed does not count its chunk;
                                // batch_push_keyed's census lives here
                                if (arena_push_keyed(pkey, merged.data(), merged.size(), p.qid) == 0) {
                                    return -1;
                                }
                                chunks_all_++;
                            } else if (!batch_push(merged.data(), merged.size(), p.qid)) {
                                return -1;
                            }
                            batch_note_prefixed(merged_before, lay.prefixed || wait_pref);
                            merged_chunks_++;
                        } else {
                            if (wait_cb != nullptr) {
                                // the folded CB would overflow the slot: push the
                                // two chunks as today
                                const size_t wait_before = batch_chunks_.size();
                                if (!batch_push(wait_cb->data(), wait_cb->size(), p.qid)) {
                                    return -1;
                                }
                                batch_note_prefixed(wait_before, wait_pref);
                                order_tag('W', p.qid);
                                wait_chunks_++;
                                // h1331: an unfolded leading wait begins its round.
                                if (!batch_chunks_.empty()) {
                                    batch_wait_at_.push_back((uint32_t) batch_chunks_.size() - 1);
                                }
                            }
                            const size_t op_before = batch_chunks_.size();
                            if (!batch_push_keyed(pkey, part_cb, cb_size, p.qid)) {
                                return -1;
                            }
                            batch_note_prefixed(op_before, lay.prefixed);
                        }
                        // p.so_msg is fence_so_value(gen, lidx) = (gen<<8)|lidx
                        order_tag('L', p.so_msg & 0xFFu);
                    }
                    // h29: this partition's own word is now pending on its
                    // queue; the next chunk pushed there publishes it (or the
                    // pass's tail signal chunk does).
                    if (pub_behalf_ && pub_op_) {
                        pub_put(p.qid, pub_va);
                        batch_pub_op_[p.qid] = batch_op;
                    }
                    // (chunk carrier: the publish word is pushed later, when and
                    // only if an op in this pass turns out to wait on it)
                    cur_qids.push_back(p.qid);
                    if (publish_witness_) {
                        // h861: part_list[p] is this partition's SO slot; keep it
                        // alongside the queue so the witness can read the SOB the
                        // TPC writes when this partition's descriptor completes.
                        cur_so_addrs.push_back(p.so_addr);
                    }
                    built++;
                }
                h579_mark(ggml::gaudi::h579::l_pre_parts);
            }
        }
        if (batch_) {
            if (built == 0) {
                return -1;
            }
            if (batch_trace_) {
                std::string dl;
                for (uint32_t dep : deps) {
                    dl += ' ';
                    dl += std::to_string(dep);
                }
                GGML_LOG_INFO("ggml-gaudi: batch op %u: %s parts %u in %u out %u deps %s slots 0x%llx\n", batch_op,
                              d.kernel_name, built, d.n_inputs, d.n_outputs, dl.empty() ? "none" : dl.c_str(),
                              (unsigned long long) slot_base);
            }
            if (order_fence_) {
                // h68: snapshot this op's completion counts BEFORE cur_qids is
                // moved into the record — the consumer of `op` arms against
                // these, not against the queue's live counter.
                const uint32_t op_index = (uint32_t) batch_op_recs_.size();
                for (uint32_t q : cur_qids) {
                    order_op_end_[order_op_key(op_index, q)] = order_launch_idx_[q];
                }
                if (order_signal_qman_) {
                    // One producer signal per (op, queue): a QMAN msg_long that
                    // writes this op's LAST value into that queue's ordering
                    // SOB, emitted right after the op's chunks on the same
                    // queue. This is the vendor's generateSignalCommand path,
                    // and it replaces the TPC descriptor's completion write —
                    // the one difference left against Synech (FINDINGS §27.18).
                    for (uint32_t q : cur_qids) {
                        const uint32_t n = order_launch_idx_.count(q) ? order_launch_idx_[q] : 0u;
                        if (n != 0 && !order_push_signal(q, gaudi2_qid_dcore(q), (oseq << 8) | ((n - 1u) & 0xFFu))) {
                            return -1;
                        }
                    }
                }
            }
            // h667: every op partition publishes exactly one mailbox word at pass
            // close (publish-on-behalf + batch_publish_tails). Record this op's
            // words so the pass-level wait can target them instead of the CS.
            if (batch_wait_words_) {
                for (uint32_t p = 0; p < (uint32_t) cur_qids.size(); p++) {
                    // h861: carry the partition's own SO slot for the publish
                    // witness (captured at the cur_qids push above — part_list is
                    // out of scope here). Same index; 0 when the witness is off,
                    // where the field is never read.
                    const uint32_t so_addr = (publish_witness_ && p < cur_so_addrs.size()) ? cur_so_addrs[p] : 0u;
                    batch_build_words_.push_back(
                        { slot_base + (uint64_t) p * sizeof(int32_t), cur_qids[p], batch_op, p, so_addr });
                }
            }
            batch_op_recs_.push_back({ built, slot_base, std::move(cur_qids), !batch_pub_tpc_ });
            // record what this op wrote; batch_war_ also records its inputs, so
            // a later writer is ordered after an earlier reader.
            // NB the range is [first listed operand, n_inputs + n_outputs): with
            // the inputs skipped the end must still be the operand count — it
            // was `d.n_outputs` here, which made [n_inputs, n_outputs) empty for
            // every op and left the whole pass ordered by the previous-op
            // fallback alone (2026-10-28).
            const uint32_t t_end = d.n_inputs + d.n_outputs;
            for (uint32_t t = batch_war_ ? 0 : d.n_inputs; t < t_end; t++) {
                const uint64_t lo = d.tensors[t].device_addr;
                batch_writers_.push_back({ lo, lo + view_bytes(d.tensors[t]), batch_op, t >= d.n_inputs });
            }
            // S20: every operand this pass touches, so a host copy into or out
            // of one of these ranges can tell that it has to drain the pass
            // first (the graph boundary no longer does it for free).
            for (uint32_t t = 0; t < t_end; t++) {
                const uint64_t lo = d.tensors[t].device_addr;
                if (lo != 0) {
                    batch_ranges_.push_back({ lo, lo + view_bytes(d.tensors[t]) });
                }
            }
            batch_prev_parts_ = built;  // diagnostics only (see BATCH_TRACE)
            batch_prev_slots_ = slot_base;
            scratch_epoch_++;           // next op gets its own scratch slice
            return 0;                   // synchronize() submits the whole pass
        }
        // h1313: the per-op carrier submits one legacy CS per launch and waits
        // it. Under scal_init that CS executes but never retires, so the path
        // cannot run on the scal transport; refuse it by name rather than hang
        // or mix the transports. The knob's scope is the decode batch pass.
        if (scal_pass_on_ && session_->scal() != nullptr) {
            GGML_LOG_ERROR(
                "ggml-gaudi: scal-pass: the per-op carrier (GGML_GAUDI_BATCH=0) is a legacy CS that "
                "never retires under scal_init; use GGML_GAUDI_BATCH=1\n");
            return -1;
        }
        if (chunks.empty()) {
            return -1;
        }
        if (trace) {
            fprintf(stderr, "ggml-gaudi: launch trace: %s built %u chunk(s)\n", d.kernel_name,
                    (uint32_t) chunks.size());
        }

        {
            GGML_GAUDI_PROF_SPAN(prof_stage, "stage", d.kernel_name, (long) stage_off, -1, -1);
            scoped_timing t(timing_->stage, timing_on_);
            const size_t  stage_bytes = stage_off;  // packed extent, see stage_off above
            const bool    staged      = staging_ready_ ? session_->staging_upload(stage_buf_, sram_base, stage_bytes) :
                                                         session_->copy_h2d_direct(sram_base, stage_image, stage_bytes);
            if (!staged) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: %s: CB staging failed (%u parts, %u sram parts, "
                    "persistent=%d, sram_base=0x%llx, ring slot %u)\n",
                    d.kernel_name, parts, sram_parts_, (int) staging_ready_, (unsigned long long) sram_base, ring_slot);
                return -1;
            }
        }

        // profile: the compute CS, submit..wait (the per-op path's device time)
        GGML_GAUDI_PROF_SPAN(prof_pass, "pass", d.kernel_name, (long) chunks.size(), (long) parts, -1);
        scoped_timing compute_t(timing_->compute, timing_on_);
        if (trace) {
            fprintf(stderr, "ggml-gaudi: launch trace: %s staged, submitting\n", d.kernel_name);
        }
        if (group_cs) {
            const uint64_t seq = session_->submit_at_group(chunks.data(), (uint32_t) chunks.size());
            if (seq == 0) {
                GGML_LOG_ERROR("ggml-gaudi: group launch of %s: submit rejected (%u chunks)\n", d.kernel_name,
                               (uint32_t) chunks.size());
                return -1;
            }
            if (pipeline_) {
                pending_.push_back(seq);
                sram_ring_next_ = (sram_ring_next_ + 1) % sram_ring_;
                return 0;
            }
            uint32_t st = 0;
            if (!session_->wait(seq, hlthunk_session::default_timeout_us, &st)) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: group launch of %s: CS %llu not completed (status %u,"
                    " %u chunks)\n",
                    d.kernel_name, (unsigned long long) seq, st, (uint32_t) chunks.size());
                return -1;
            }
        } else {
            // §27.5 baseline: submit all first, then wait — waiting per part
            // would serialize the TPCs
            bool                  ok = true;
            std::vector<uint64_t> seqs(chunks.size(), 0);
            for (uint32_t i = 0; i < chunks.size() && ok; i++) {
                seqs[i] = session_->submit_at(chunks[i].cb_va, chunks[i].cb_size, chunks[i].qid);
                ok      = seqs[i] != 0;
            }
            if (pipeline_) {
                for (uint32_t i = 0; i < chunks.size(); i++) {
                    if (seqs[i] != 0) {
                        pending_.push_back(seqs[i]);
                    }
                }
                sram_ring_next_ = (sram_ring_next_ + 1) % sram_ring_;
                return ok ? 0 : -1;  // synchronize() drains what was submitted
            }
            if (!ok) {
                return -1;
            }
            for (uint32_t i = 0; i < chunks.size() && ok; i++) {
                ok = session_->wait(seqs[i], hlthunk_session::default_timeout_us);
                if (!ok) {
                    GGML_LOG_ERROR("ggml-gaudi: launch of %s failed (part %u, seq %llu)\n", d.kernel_name, i,
                                   (unsigned long long) seqs[i]);
                }
            }
            if (!ok) {
                return -1;
            }
        }
        launches_++;
        timing_->launches++;
        scratch_epoch_++;
        return 0;
    }

    int synchronize() override {
        if (batch_ && batch_flush() != 0) {
            // R12: a failed flush must not leave a previously queued pass
            // spinning; depth 1 has already retired it before this point.
            if (queue_depth_ > 1) {
                batch_wait_all();
            }
            return -1;
        }
        bool ok = true;
        // S13 item 2: the last batch pass left its wait to us. R6: drain EVERY
        // pending pass (depth 1 has one; depth 2 may have one, and a failed
        // flush can leave more).
        if (batch_ && !batch_wait_all()) {
            ok = false;
        }
        for (uint64_t seq : pending_) {
            uint32_t st = 0;
            if (!session_->wait(seq, hlthunk_session::default_timeout_us, &st)) {
                GGML_LOG_ERROR("ggml-gaudi: pipelined CS %llu not completed (status %u)\n", (unsigned long long) seq,
                               st);
                ok = false;
                break;
            }
        }
        pending_.clear();
        // h838/R1: the live-CS list at this drain. Env-gated (GGML_GAUDI_CS_TRACE)
        // inside — a no-op otherwise. The last synchronize() before teardown is
        // the close-time set the KMD counts as "[N active CS]".
        if (session_ != nullptr) {
            gaudi_cs_live_report(session_->fd(), "synchronize");
        }
        return ok ? 0 : -1;
    }

    // h840: the claim's own-word drain. The MME claim appends exactly one op
    // (its activation cast) to the ambient pass and immediately asks to drain
    // it. Under GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 we flush the pass (the cast's
    // CB must reach the device) and then wait ONLY the words that op appended,
    // against the pass sequence this flush published. A neighbour op's
    // unreached word does not fail the claim, and batch_inflight_words_ /
    // batch_inflight_expected_ are left intact so the graph's normal drain still
    // waits every op. Every non-batch/no-words path is the shipped
    // synchronize(), so the default is byte-identical.
    int drain_claim_cast() override {
        if (!claim_scoped_drain_ || !batch_ || !batch_wait_words_) {
            return synchronize();
        }
        if (batch_ops_ == 0) {
            return synchronize();  // no pass pending: preserve the shipped contract
        }
        // The claim's cast is the most recently appended op (nothing else
        // launches between the cast and this drain), so its pass-local index is
        // the last one handed out.
        const uint32_t op = batch_ops_ - 1;
        // Flush: submit the cast's CB and fix the pass sequence its words publish.
        // Under the overlap this defers the wait (the pending entry carries the
        // words); without it the flush already waited the whole pass.
        if (batch_flush() != 0) {
            return -1;
        }
        if (batch_pending_.empty()) {
            return 0;  // non-pipe flush retired the pass already (its wait passed)
        }
        // The newest entry is the pass this flush just submitted; its words stay
        // in the queue for the graph's normal drain.
        const pending_pass & pp = batch_pending_.newest();
        if (pp.words.empty()) {
            return 0;
        }
        const int32_t want = pp.mail_expected;
        uint64_t      lo = UINT64_MAX, hi = 0;
        size_t        n = 0;
        for (const batch_word & w : pp.words) {
            if (w.op != op) {
                continue;
            }
            lo = w.va < lo ? w.va : lo;
            hi = w.va + 4 > hi ? w.va + 4 : hi;
            n++;
        }
        if (n == 0) {
            GGML_LOG_ERROR("ggml-gaudi: claim drain: op %u published no words\n", op);
            return -1;
        }
        const size_t         nwords = (size_t) ((hi - lo) / sizeof(int32_t));
        std::vector<int32_t> buf(nwords, -1);
        using scoped_clock                        = std::chrono::steady_clock;
        const scoped_clock::time_point t0         = scoped_clock::now();
        const auto                     elapsed_us = [&t0] {
            return std::chrono::duration<double, std::micro>(scoped_clock::now() - t0).count();
        };
        const double bud   = (double) hlthunk_session::batch_timeout_us;
        size_t       polls = 0;
        size_t       miss  = 0;
        for (;;) {
            if (!session_->copy_d2h(buf.data(), lo, nwords * sizeof(int32_t))) {
                GGML_LOG_ERROR("ggml-gaudi: claim drain: word read-back failed (copy qid %u)\n", session_->copy_qid());
                return -1;
            }
            polls++;
            miss = 0;
            // h839: the claim's own partition word, at the first and last poll,
            // under the existing BATCH_TRACE (no new knob). This is the datum
            // that separates a word that publishes from one bound to the wrong
            // op index/VA (never in this set) or a target that ran ahead.
            if (polls == 1 && batch_trace_) {
                for (const batch_word & w : pp.words) {
                    if (w.op != op) {
                        continue;
                    }
                    fprintf(stderr, "[h839-poll1] op %u part %u qid %u va 0x%llx = %d (want %d)\n", w.op, w.part, w.qid,
                            (unsigned long long) w.va, buf[(size_t) ((w.va - lo) / sizeof(int32_t))], want);
                }
            }
            for (const batch_word & w : pp.words) {
                if (w.op == op && buf[(size_t) ((w.va - lo) / sizeof(int32_t))] != want) {
                    miss++;
                }
            }
            if (miss == 0) {
                break;
            }
            const double elapsed_now_us = elapsed_us();
            if (elapsed_now_us > bud) {
                fprintf(stderr,
                        "[h840-scoped] op %u: %zu/%zu own words not reached after %zu polls "
                        "(%llu us, want %d)\n",
                        op, miss, n, polls, (unsigned long long) elapsed_now_us, want);
                for (const batch_word & w : pp.words) {
                    if (w.op != op) {
                        continue;
                    }
                    const int32_t v = buf[(size_t) ((w.va - lo) / sizeof(int32_t))];
                    if (v != want) {
                        fprintf(stderr, "[h840-scoped] op %u part %u qid %u va 0x%llx = %d (want %d)\n", w.op, w.part,
                                w.qid, (unsigned long long) w.va, v, want);
                    }
                }
                return -1;
            }
            // h1336: no sleep here. The poll at the top of this loop is
            // re-issued at once; the copy's own DMA wait paces it and the
            // elapsed_us() budget above bounds the spin.
        }
        if (batch_trace_) {
            for (const batch_word & w : pp.words) {
                if (w.op != op) {
                    continue;
                }
                fprintf(stderr, "[h839-drain] op %u part %u qid %u va 0x%llx = %d (want %d) after %zu polls\n", w.op,
                        w.part, w.qid, (unsigned long long) w.va, buf[(size_t) ((w.va - lo) / sizeof(int32_t))], want,
                        polls);
            }
        }
        fprintf(stderr,
                "[h840-scoped] op %u: %zu own words reached %d after %zu polls "
                "(%llu us) — ENGAGED\n",
                op, n, want, polls, (unsigned long long) elapsed_us());
        (void) word_waits_;
        return 0;
    }

    // h1357: the claim's pass-isolation flush. batch_flush() already returns 0
    // on an empty pass, so a claim that runs before the batch is up (the first
    // op of the process) is a no-op here; a batch-off launcher has no pass and
    // answers 0 without touching batch_flush().
    int flush_pass() override { return batch_ ? batch_flush() : 0; }

    uint64_t pass_count() const override { return batch_passes_; }

    // h1410: MoE one-pass batching. moe_batch_begin() arms the per-chunk
    // program grouping (only on the merged scal-pass launcher; otherwise the
    // op keeps the shipped per-chunk flush behavior). moe_chunk_begin() closes
    // the previous chunk record's TPC-chunk slice and opens the next one;
    // queue_mme_in_pass() stamps the record with the open slice's first chunk.
    bool moe_batch_begin() {
        if (!mme_in_pass_mode()) {
            return false;
        }
        moe_batch_          = true;
        moe_group_first_    = (uint32_t) batch_chunks_.size();
        moe_chunks_started_ = 0;
        moe_chunk_idx_      = 0;
        moe_drop_prevdep_   = false;
        mme_cast_shared_next_ = false;
        moe_shared_cast_sod_  = 1;
        return true;
    }
    void moe_batch_end() {
        moe_batch_          = false;
        moe_tpc_offset_     = 0;
        moe_parts_cap_      = 0;
        moe_drop_prevdep_   = false;
        mme_cast_chain_next_   = false;
        mme_cast_chain_record_ = false;
        mme_cast_shared_next_  = false;
        moe_shared_cast_sod_   = 1;
    }
    void moe_batch_set_drop_prevdep(bool drop) { moe_drop_prevdep_ = drop; }
    void moe_chunk_place(uint32_t tpc_offset, uint32_t parts_cap) {
        moe_tpc_offset_ = tpc_offset;
        moe_parts_cap_  = parts_cap;
    }
    void moe_group_reset() {
        if (!moe_batch_) {
            return;
        }
        moe_chunks_started_ = 0;
        moe_chunk_idx_      = 0;
        moe_scratch_used_   = 0;
        moe_scratch_map_.clear();
    }
    bool moe_batch_active() const { return moe_batch_; }
    void moe_chunk_begin() {
        if (!moe_batch_) {
            return;
        }
        const uint32_t now = (uint32_t) batch_chunks_.size();
        if (!pending_mme_.empty() && pending_mme_.back().prog_last == 0) {
            pending_mme_.back().prog_last = now;
        }
        moe_group_first_ = now;
        moe_chunk_idx_   = moe_chunks_started_++;
    }
    uint64_t moe_record_scratch(uint32_t tag, size_t bytes) {
        if (!moe_batch_ || moe_scratch_base_ == 0) {
            return scratch_slot(tag, bytes);
        }
        const uint32_t ri = moe_chunk_idx_;
        const uint64_t key = ((uint64_t) ri << 32) | (uint64_t) tag;
        const auto     it  = moe_scratch_map_.find(key);
        if (it != moe_scratch_map_.end()) {
            return it->second;
        }
        const size_t need = (bytes + 4095u) & ~static_cast<size_t>(4095u);
        if (moe_scratch_used_ + need > moe_scratch_bytes_) {
            return 0;
        }
        const uint64_t va = moe_scratch_base_ + moe_scratch_used_;
        moe_scratch_used_ += need;
        moe_scratch_map_[key] = va;
        return va;
    }
    bool moe_scratch_reserve(size_t bytes) {
        if (!moe_batch_) {
            return false;
        }
        size_t rounded = 1u << 20;
        while (rounded < bytes) {
            rounded <<= 1;
        }
        static constexpr uint32_t kMoeOpScratchTag = 0x72u;
        const uint64_t            base             = scratch_slot(kMoeOpScratchTag, rounded);
        if (base == 0) {
            return false;
        }
        moe_scratch_base_  = base;
        moe_scratch_bytes_ = rounded;
        moe_scratch_used_  = 0;
        moe_scratch_map_.clear();
        return true;
    }
    uint32_t pass_chunks_left() const {
        if (!batch_) {
            return 0xFFFFFFFFu;
        }
        const uint32_t used = (uint32_t) batch_chunks_.size();
        // A batched MoE op may grow its pass to 448 chunks (the driver rejects
        // more than 512 per CS); its explicit chunk-boundary flush uses this.
        const uint32_t cap = moe_batch_ ? 448u : batch_max_chunks_;
        return cap > used ? cap - used : 0u;
    }
    // h1410: the claim's chain slot. In a batched MoE op every queued record
    // gets its own SOB pair (0x400+2*ri / 0x401+2*ri) and its own 4 KiB CB
    // scratch page; returns false outside batch mode (legacy 0x400/0x401 +
    // slot-3 4 KiB scratch).
    bool mme_claim_slot(uint32_t & mme_sob_id, uint32_t & cast_sob_id, uint64_t & cb_va, uint32_t & cb_slot_bytes,
                        uint32_t & tpc_offset, uint32_t & parts_cap) {
        if (!moe_batch_) {
            return false;
        }
        const uint32_t ri = (uint32_t) pending_mme_.size();
        if (ri >= kMoeBatchMaxRecords) {
            return false;
        }
        static constexpr uint32_t kMoeCbSlotTag = 0x71u;
        const uint32_t            page         = 0x1000u;
        const uint64_t            base         = scratch_slot(kMoeCbSlotTag, (size_t) kMoeBatchMaxRecords * page);
        if (base == 0) {
            return false;
        }
        mme_sob_id    = gaudi_mme_sob_mme(ri);
        cast_sob_id   = gaudi_mme_sob_cast(ri);
        cb_va         = base + (uint64_t) ri * page;
        cb_slot_bytes = page;
        tpc_offset    = moe_tpc_offset_;
        parts_cap     = moe_parts_cap_;
        return true;
    }

    // h1400: the K=2 cumulative pair's arena reservation (see launcher in
    // gaudi-launch.h). Only the append-only image arena needs the guarantee;
    // the per-pass image path and a launcher without a pass answer 0 so the
    // pair path is unchanged there. ensure_batch_arena refuses when a pass is
    // still open (batch_ops_ != 0: the caller must be at a pass boundary), and
    // otherwise resets the arena (which drains pending passes and clears the
    // L10 table, both required once the arena's offsets restart at 0).
    uint64_t batch_arena_op_bytes(uint32_t parts) const override {
        return batch_ && img_arena_ ? arena_op_bytes(parts) : 0;
    }
    int ensure_batch_arena(uint64_t bytes) override {
        if (!batch_ || !img_arena_ || bytes == 0) {
            return 0;
        }
        if ((uint64_t) arena_used_ + bytes <= (uint64_t) arena_bytes_) {
            return 0;
        }
        if (batch_ops_ != 0) {
            return -1;
        }
        return arena_reset() ? 0 : -1;
    }
    // h1452: route C's lazy reservation (GGML_GAUDI_MOE_SLOT_MERGE). The plan
    // helper decides: fits -> no-op (the open pass survives); short with an
    // open pass -> flush it first, then reset; short with no open pass -> reset
    // only. With the merge OFF the caller has already flushed, so batch_ops_
    // is 0 and this makes the same reset decision as ensure_batch_arena().
    int ensure_batch_arena_lazy(uint64_t bytes) override {
        if (!batch_ || !img_arena_ || bytes == 0) {
            return 0;
        }
        const arena_reserve_action plan =
            arena_reserve_plan((uint64_t) arena_used_, (uint64_t) arena_bytes_, bytes, batch_ops_ != 0);
        if (plan == arena_reserve_action::none) {
            return 0;
        }
        if (plan == arena_reserve_action::flush_reset && batch_flush() != 0) {
            return -1;
        }
        return arena_reset() ? 0 : -1;
    }

    // h1337 Item 1: the merged-program transport for the claim's MME dispatch.
    // `mme_in_pass_ready` is the cheap eligibility probe the claim asks BEFORE
    // it casts (so an ineligible launcher falls back to the shipped drain +
    // submit path without paying the CB build twice). `queue_mme_in_pass`
    // records a prepared dispatch and its anchor (the TPC chunks queued so far)
    // for scal_pass_submit_chunks() to fold into the pass's one program; it
    // does not submit anything.
    // h1337 Item 3 fix: MODE does not require batch_ready_, which ensure_batch()
    // sets lazily on the first launch(). The claim's `merged` and its cast signal
    // run before that launch, so they must not fail on the process's first op
    // (the one-token decode case). The queue and the MME-CB fence query run after
    // the cast launch has ensured the batch, so they keep the full readiness.
    bool mme_in_pass_mode() const {
        return claim_mme_in_pass_ && batch_ && scal_pass_on_ && session_ != nullptr && session_->scal() != nullptr;
    }

    bool mme_in_pass_ready() const { return mme_in_pass_mode() && batch_ready_; }

    // h1357: mme_prepare_fp16_abt builds both QMAN CBs and hands their exact
    // bytes here, right after it publishes them, so the pending pass can store
    // the images instead of the store site rebuilding the descriptors.
    bool stash_mme_images(const uint8_t * cb0, uint32_t n0, const uint8_t * cb1, uint32_t n1) {
        if (cb0 == nullptr || cb1 == nullptr || n0 == 0 || n0 != n1) {
            return false;
        }
        prepared_mme_cb0_.assign(cb0, cb0 + n0);
        prepared_mme_cb1_.assign(cb1, cb1 + n1);
        prepared_mme_resident_token_  = 0;  // a legacy image record is never resident
        prepared_mme_resident_digest_ = 0;
        return true;
    }

    // h1455: stash a resident record's token + digest for the next queued MME
    // record. A resident record carries no host image copy: the exact bytes
    // live in the immutable resident page (and the entry keeps them for the
    // tests), so any stashed legacy images are cleared.
    bool stash_mme_resident(uint64_t token, uint64_t digest) {
        if (token == 0 || digest == 0) {
            return false;
        }
        prepared_mme_cb0_.clear();
        prepared_mme_cb1_.clear();
        prepared_mme_resident_token_  = token;
        prepared_mme_resident_digest_ = digest;
        return true;
    }

    // h1455: the dense claim's command-block residency table. Enabled only on
    // the scal-backed merged in-pass launcher with the knob ON (default ON,
    // GGML_GAUDI_MME_CB_RESIDENT=0 opts out), and never inside an open
    // batched-MoE op (those records are cb_deferred and queue_mme_in_pass
    // forces their token to 0); every other launcher (mock, stub, scal seam
    // off) answers false and the claim keeps the shared slot-3 path byte for
    // byte.
    bool mme_cb_resident_enabled() const { return mme_cb_resident_on_ && !moe_batch_ && mme_in_pass_mode(); }

    // The dedicated resident page arena: one global_hbm allocation on first
    // use (cap x 4 KiB + alignment padding), base aligned up to 4 KiB. The
    // page cursor only moves forward, so a failed build/upload never reuses a
    // page; allocation failure is sticky (fallback to slot 3, no retry per op).
    uint64_t reserve_mme_cb_resident_page() {
        if (!mme_cb_resident_tried_) {
            mme_cb_resident_tried_ = true;
            if (session_ != nullptr && session_->scal() != nullptr) {
                const size_t pages = mme_cb_resident_.capacity();
                const size_t bytes = pages * (size_t) mme::mme_cb_resident_page_bytes + 0xFFFu;
                uint64_t     va    = 0;
                void *       buff  = session_->scal()->alloc(ggml::gaudi::scal_operands::pool::global_hbm, bytes, &va,
                                                             "mme-cb-resident");
                if (buff != nullptr && va != 0) {
                    mme_cb_resident_buff_ = buff;
                    mme_cb_resident_base_ = (va + 0xFFFu) & ~(uint64_t) 0xFFFu;
                    mme_cb_resident_cap_  = pages;
                }
            }
        }
        if (mme_cb_resident_used_ >= mme_cb_resident_cap_) {
            return 0;
        }
        return mme_cb_resident_base_ +
               (uint64_t) mme_cb_resident_used_++ * (uint64_t) mme::mme_cb_resident_page_bytes;
    }

    mme::mme_cb_resident_result acquire_mme_cb(const mme::mme_cb_resident_key & key,
                                               mme::mme_cb_resident_builder & builder) {
        if (!mme_cb_resident_enabled()) {
            return {};  // token 0: the caller stays on the shared slot-3 path
        }
        return mme_cb_resident_.acquire(key, builder);
    }

    bool validate_mme_cb_token(uint64_t token, uint64_t cb_dev_va, uint32_t recipe_base_offset,
                               uint64_t digest) const {
        return mme_cb_resident_.validate(token, cb_dev_va, recipe_base_offset, digest);
    }

    // h1391: the monitor/reset requirement mask for one queued record, from the
    // process-constant DIAG bits: bit 2 drops cast monitors, 1 drops the MME
    // monitor, 4 drops the resets, 8 drops the re-arm words.
    uint32_t mme_requirement_bits() const {
        uint32_t req = 0;
        if ((mme_diag_ & 2u) == 0u) {
            req |= GAUDI_MME_REQ_CAST_MONITORS;
        }
        if ((mme_diag_ & 1u) == 0u) {
            req |= GAUDI_MME_REQ_MME_MONITOR;
        }
        if ((mme_diag_ & 4u) == 0u) {
            req |= GAUDI_MME_REQ_RESETS;
        }
        if ((mme_diag_ & 8u) == 0u) {
            req |= GAUDI_MME_REQ_REARM;
        }
        return req;
    }

    // h1391: append one MME record at the current chunk anchor. The claim's
    // `gaudi_launcher_queue_mme` still queues one record per call; a pass may
    // carry several (the KxN strip apparatus). The images prepare published are
    // taken by this record; an incomplete record is refused by name at the L10
    // store (prepared_mme_refusal), never silently dropped.
    bool queue_mme_in_pass(const gaudi_raw_dispatch & raw) {
        if (!mme_in_pass_ready() || raw.present == 0) {
            return false;
        }
        const uint32_t anchor = (uint32_t) batch_chunks_.size();
        const uint32_t req    = mme_requirement_bits() |
                             (mme_cumulative_ ? GAUDI_MME_REQ_CUMULATIVE : 0u) |
                             (mme_cast_chain_record_ ? GAUDI_MME_REQ_CAST_CHAIN : 0u) |
                             (mme_cast_shared_next_ ? GAUDI_MME_REQ_CAST_SHARED : 0u);
        mme_cast_chain_record_ = false;
        // h1391 gap B: attach the producer launch's actual partition count as
        // this record's cast SOB target (1 when no armed cast was captured,
        // keeping every K=1 cast byte-identical). Consumed by this record.
        // h1417: a shared-cast record targets the ONE cast launch's partition
        // count, captured in `moe_shared_cast_sod_` (every record, owner
        // included, reads the same shared SOB 0x401).
        const uint32_t sod    = mme_cast_shared_next_ ? moe_shared_cast_sod_ : mme_cast_sod_;
        mme_cast_shared_next_ = false;
        // h1455: resident tokens never ride the batched-MoE (deferred publish)
        // records; the dense claim's token + digest are consumed here.
        const uint64_t resident_token  = moe_batch_ ? 0 : prepared_mme_resident_token_;
        const uint64_t resident_digest = moe_batch_ ? 0 : prepared_mme_resident_digest_;
        // h1464 A10: no exact-fit reserve here; push_back's geometric growth
        // avoids reallocating on every queued record (the moved-out vector
        // starts empty again at the next pass).
        if (!prepared_mme_queue(pending_mme_, raw, anchor, prepared_mme_cb0_, prepared_mme_cb1_, req, sod,
                                resident_token, resident_digest)) {
            return false;
        }
        if (moe_batch_) {
            pending_mme_.back().prog_first  = moe_group_first_;
            pending_mme_.back().prog_last   = 0;  // closed by the next chunk_begin / flush
            pending_mme_.back().cb_deferred = true;
        }
        prepared_mme_cb0_.clear();
        prepared_mme_cb1_.clear();
        prepared_mme_resident_token_  = 0;
        prepared_mme_resident_digest_ = 0;
        mme_cast_sod_ = 1;
        return true;
    }

    // h1357/h1391: drop every queued MME after a claim failure. A dispatch is
    // consumed only when a pass is submitted; after a queued dispatch's widen
    // or trim fails it must not be folded into a later pass, which would run an
    // MME the claim already abandoned and hand it another pass's anchor.
    void clear_pending_mme() {
        pending_mme_.clear();
        prepared_mme_cb0_.clear();
        prepared_mme_cb1_.clear();
        prepared_mme_resident_token_  = 0;
        prepared_mme_resident_digest_ = 0;
        mme_cast_sod_      = 1;
        mme_cast_chain_next_   = false;
        mme_cast_chain_record_ = false;
        mme_cast_shared_next_  = false;
        moe_shared_cast_sod_   = 1;
        mme_cumulative_    = false;
        mme_cumulative_plant_ = false;
        mme_fence_next_fanout_ = false;
        mme_fence_fanout_done_ = false;
        mme_fence_tpcs_.clear();
    }

    // h1394: arm the cumulative-SOB chain for the MME records queued into the
    // next pass (K=2). `plant` is TEST ONLY (record 1 cast target forced to 1).
    bool mme_cumulative_chain(bool on, bool plant) {
        if (!mme_in_pass_mode()) {
            return false;
        }
        mme_cumulative_       = on;
        mme_cumulative_plant_ = on && plant;
        return true;
    }

    // h1357/h1391: restore a stored pass's MME records for a replay. The apply
    // half is the shared, host-testable helper (gaudi-pass-table.h); this
    // wrapper gives it the session copy and clears the pending list on every
    // failure, refusing by name, so an abandoned dispatch (or set) is never
    // folded into a later pass.
    bool restore_mme(const prepared_pass_table::pass & p) {
        auto copy = [this](uint64_t va, const std::vector<uint8_t> & img) {
            return session_ != nullptr && !img.empty() && session_->copy_h2d(va, img.data(), img.size());
        };
        // h1455: a resident record (token != 0) skips both copies once its
        // token validates against the live immutable entry; token 0 keeps the
        // legacy two copies. A stale token refuses without copying.
        auto validate = [this](uint64_t token, uint64_t cb_dev_va, uint32_t recipe_base_offset,
                               uint64_t digest) {
            return validate_mme_cb_token(token, cb_dev_va, recipe_base_offset, digest);
        };
        std::string why;
        const bool  ok =
            mme_replay_apply(p, pending_mme_, mme_cast_armed_, mme_fence_next_tpc_, copy, &why, validate);
        if (!ok) {
            clear_pending_mme();
            GGML_LOG_ERROR("ggml-gaudi: scal-pass: replay refused the pass's MME record(s): %s\n",
                           why.empty() ? "(no reason reported)" : why.c_str());
        }
        return ok;
    }

    // h1337 Item 3: the claim's one-shot signals. `mme_cast_signal` makes the
    // NEXT launch's descriptors add 1 into `sob32` (the cast object, 0x401);
    // `mme_fence_widen` makes the NEXT launch's per-partition CBs begin with the
    // engine fence packet (id 3, target 1, dec 1) that the MME monitors credit.
    bool mme_cast_signal(uint32_t sob32) {
        if (!mme_in_pass_mode()) {  // mode: the cast precedes the first ensure_batch()
            return false;
        }
        mme_cast_sob_   = sob32;
        mme_cast_armed_ = true;
        mme_cast_sod_   = 1;  // re-captured by the armed launch's partition count
        return true;
    }

    // h1412: arm the cast-chain fence for the NEXT launch (a grouped MoE record
    // ri > 0's cast) and mark the next queued MME record so the pass builder
    // adds the record's chain monitor (watching record ri-1's cast SOB and
    // crediting this record's TPC fence 2).
    bool mme_cast_chain_fence() {
        if (!mme_in_pass_mode() || !moe_batch_) {
            return false;
        }
        mme_cast_chain_next_   = true;
        mme_cast_chain_dec_    = 1;  // production values (h1414 configurable for test)
        mme_cast_chain_target_ = 1;
        mme_cast_chain_record_ = true;
        return true;
    }

    // h1417 (FP8 #1): mark the next queued MME record as a shared-cast record
    // of the current batched MoE op. The op's single cast launch (the hoisted
    // quant, in record 0's slice) captured its partition count into
    // `moe_shared_cast_sod_`; every record's cast monitors watch SOB 0x401 at
    // that target.
    bool mme_cast_shared() {
        if (!mme_in_pass_mode() || !moe_batch_) {
            return false;
        }
        mme_cast_shared_next_ = true;
        return true;
    }

    bool mme_fence_widen() {
        if (!mme_in_pass_mode()) {
            return false;
        }
        // DIAG bit 1: no widen fence (no head packet).
        if ((mme_diag_ & 1u) == 0u) {
            mme_fence_next_tpc_ = true;
            mme_fence_tpc_dec_    = 1;  // production values (h1414 configurable for test)
            mme_fence_tpc_target_ = 1;
        }
        return true;
    }

    // h1403 (W8): the fan-out widen. Same head fence packet on the next
    // launch, but the record's MME monitor set is built from the ACTIVE
    // partitions' TPC indices (captured in launch()) instead of the fixed
    // TPC0 credit, so an N-partition epilogue on N TPCs is ordered.
    bool mme_fence_widen_fanout() {
        if (!mme_in_pass_mode()) {
            return false;
        }
        if ((mme_diag_ & 1u) == 0u) {
            mme_fence_next_fanout_ = true;
            mme_fence_tpc_dec_     = 1;
            mme_fence_tpc_target_  = 1;
        }
        return true;
    }

    // h1414: the build-skip CB cache's test hooks (declared on the launcher
    // base; see gaudi-launch.h).
    void set_build_cache_for_test(bool enabled, uint32_t max_entries) override {
        build_cache_enabled_     = enabled;
        build_cache_max_entries_ = max_entries;
    }
    void build_cache_stats_for_test(uint64_t * hits, uint64_t * misses, uint32_t * entries,
                                    uint64_t * clears) const override {
        if (hits != nullptr) {
            *hits = build_cache_hits_;
        }
        if (misses != nullptr) {
            *misses = build_cache_misses_;
        }
        if (entries != nullptr) {
            *entries = (uint32_t) build_cache_.size();
        }
        if (clears != nullptr) {
            *clears = build_cache_clears_;
        }
    }
    bool build_cache_corrupt_for_test(uint32_t what) override {
        for (auto & kv : build_cache_) {
            if (kv.second.empty()) {
                continue;
            }
            built_cb & c = kv.second.front();
            switch (what) {
                case 0:  // a descriptor record byte
                    if (c.key.desc_bytes() == 0) {
                        return false;
                    }
                    c.key.b[c.key.desc_bytes() - 1] ^= 0x01u;
                    return true;
                case 1:
                    c.key.prefix_state ^= 0x01u;
                    return true;
                case 2:
                    c.key.fence_target[0] ^= 0x01u;
                    return true;
                case 3:
                    c.key.fence_id[0] ^= 0x01u;
                    return true;
                default:
                    return false;
            }
        }
        return false;
    }
    void set_next_fence_head_for_test(uint32_t slot, uint8_t id, uint8_t dec, uint8_t target) override {
        if (slot == 0) {
            if (id == 0) {
                mme_cast_chain_next_ = false;
            } else if (id == 2) {
                mme_cast_chain_next_   = true;
                mme_cast_chain_dec_    = dec;
                mme_cast_chain_target_ = target;
            }
        } else if (slot == 1) {
            if (id == 0) {
                mme_fence_next_tpc_ = false;
            } else if (id == 3) {
                mme_fence_next_tpc_    = true;
                mme_fence_tpc_dec_     = dec;
                mme_fence_tpc_target_  = target;
            }
        }
    }
    void set_per_engine_prefix_for_test(bool on) override { per_engine_prefix_test_ = on; }
    void reset_prefetch_pass_for_test() override { prefetch_pass_.clear(); }

    // DIAG bit 2: the MME CBs are unfenced (the claim asks before prepare).
    bool mme_buffers_fenced() const { return mme_in_pass_mode() && (mme_diag_ & 2u) == 0u; }

    // DIAG bit 16: print dcore0 SOB 0x401 (cast) and 0x400 (MME) with the same
    // host debug read the claim's poll uses. Used pre-submit and at the word wait.
    void mme_diag_print(const char * when) const {
        if ((mme_diag_ & 16u) == 0u || session_ == nullptr) {
            return;
        }
        uint32_t   v401 = 0, v400 = 0;
        const bool r401 =
            detail::mme_sob_read(session_->fd(), (uint32_t) (smsync::sob_addr(0, 0x401) & 0xFFFFFFFFull), &v401);
        const bool r400 =
            detail::mme_sob_read(session_->fd(), (uint32_t) (smsync::sob_addr(0, 0x400) & 0xFFFFFFFFull), &v400);
        fprintf(stderr, "[mme-diag] %s pass=%llu cast401=%s%u mme400=%s%u\n", when,
                (unsigned long long) batch_inflight_pass_, r401 ? "" : "?", r401 ? v401 : 0u, r400 ? "" : "?",
                r400 ? v400 : 0u);
    }

    // batch owns the SRAM image and defers submission to synchronize(), so the
    // S8 pipeline ring (which would overlap the batch area) stays off
    void set_pipeline(bool on) override { pipeline_ = on && !batch_; }

    // S20: close the graph's last pass without retiring it. The next graph's
    // ops then build into the arena while this pass executes; its own flush
    // waits for it first (S18's deferred wait, now spanning the graph
    // boundary). Any host access to a range the pass touches drains it first
    // (inflight_touches / launcher_drain_for_range), so the deferral is only
    // ever concurrent with host-side work that cannot see device memory.
    int end_graph() override {
        if (!batch_ || !cross_graph_) {
            return synchronize();  // the synchronous contract
        }
        defer_graphs_++;
        return batch_flush();
    }

    // ---- L10: the prepared pass (GGML_GAUDI_PASS_CACHE) -------------------
    //
    // The plan a graph produces is a pure function of its node list (§L10): the
    // node list fixes the kernels, operands, partition plan and ordering
    // chunks, and the one per-pass value — the pass sequence — lives in the
    // host-mapped args page every wait chunk reads at run time, never in the
    // CBs. So the finished chunk list can be submitted again. On a hit the
    // host skips the node loop and every l_pre segment; the flush below still
    // advances the sequence, writes the args page and submits exactly as it
    // would for a built pass.
    //
    // Every knob whose per-pass state lives OUTSIDE the chunk list disables the
    // replay: the per-pass mailbox ring when the pass has no fixed slot, the
    // word-drain wait unless PASS_CACHE_WORDS carries the word list through
    // the entry (h1294), the S26 fence and driver carriers (per-pass arm CBs,
    // launch indices, wait points), and the diagnostics that append state of
    // their own. All are off on the shipped decode path.
    //
    // The ring-words refusal is about the SLOT: with the ring on, mail_pos()
    // moves per pass and the chunk CBs bake that pass's mailbox word (and
    // sequence-word) addresses, so a stored chunk list is valid only for the
    // slot layout it was built in. Under the launch queue (depth 2) the mailbox
    // stays flat and the single sequence word is addressed once, only its VALUE
    // is advanced by the device -- so a graph's chunk list is identical for
    // every pass and L10 works exactly as at depth 1, one entry per graph.
    bool pass_cache_on() const override {
        return pass_cache_on_ && batch_ && batch_ready_ && img_arena_ && arena_ready_ && !batch_ring_words_ &&
               (!batch_wait_words_ || pass_cache_words_on_) && !batch_flush_each_ && !publish_witness_ &&
               !claim_scoped_drain_ && !order_fence_ && !order_drv_wait_ && !order_wdump_;
        // h1357: a graph carrying a merged MME is storable too (the dispatch and
        // its CB images ride the pass record); the store site refuses the shapes
        // a replay cannot reproduce (queue depth > 1, a non-vendor_init form).
    }

    void pass_cache_graph_begin() override {
        pass_cache_key_ = 0;
        pass_cache_words_.clear();
        pass_cache_flushes_ = 0;
        // h1446: this graph's build has read nothing from the per-token cast
        // cache yet. A replay skips the node loop, so the flag stays false and
        // a replayed (self-contained) pass is stored again as usual.
        pass_cache_token_cache_read_ = false;
        // L10 multi-pass: this graph's finished passes are staged here as each
        // flush completes, then committed as one ordered entry by the flush that
        // closes an armed store. Drop anything half-staged from the last graph.
        pass_cache_stage_.clear();
        pass_cache_ranges_cur_.clear();
        pass_cache_words_cur_.clear();  // h1294: a failed pass's words never outlive the graph
        pass_cache_mme_cur_ = {};       // h1357: nor a half-captured MME dispatch
        // h1188: the host fills this graph executed, staged with every pass and
        // committed with them by the closing flush (see pass_cache_note_fill).
        pass_cache_fills_.clear();
        pass_cache_stage_eligible_ = true;
        g_l10.graphs++;
        // L10: the repack generation at graph entry. A build that creates or
        // frees a plane is NOT side-effect free (replay would skip the ensure),
        // so a store is refused if this moved during the build. Every stored
        // entry also carries the stamp: a freed plane's VA can be re-used, which
        // is the same hazard the arena `gen`/`base` rule already guards.
        pass_cache_gen_begin_ = gaudi_repack_generation();
        // L10 multi-pass: every pass of a graph must be built under ONE arena
        // generation -- a reset between passes makes their chunk VAs name two
        // arenas, which a single replay cannot restore. The first staged pass
        // records the stamp; a later pass that sees a different one sets this
        // flag and the graph is refused at the store site. (A reset BEFORE the
        // first pass is fine: every pass then shares the new stamp.)
        pass_cache_gen_mixed_ = false;
    }

    // h935: the graph's op count, set once per backend graph_compute. The decode
    // partition count is a property of the graph's SHAPE, not of the model: the
    // 27B splits into 401 graphs of <= 15 ops, the 1B is one 310-op graph, so a
    // threshold in the gap separates the two distributions (see the policy at
    // decode_parts_for_graph). 0 = no graph announced (the mock, a probe path),
    // which keeps the shipped constant.
    void graph_begin(int32_t n_nodes) override {
        graph_nodes_ = n_nodes > 0 ? (uint32_t) n_nodes : 0;
        // h1452: the op-count cut's graph/lookahead state starts clean for
        // every graph: a merged route-C MoE op sets the exemption during the
        // graph's build, and the lookahead hint / burst skip are per graph.
        cut_exempt_graph_    = false;
        cut_tail_launches_   = 0;
        cut_tail_certain_    = false;
        cut_tail_merged_     = false;
        // h955: the copy bytes paid since the previous graph's entry, i.e. the
        // copies in the gap the previous graph opened (the 6.0 ms/token of h902).
        // Silent unless a copy ran and GGML_GAUDI_LAUNCH_TIMING is on.
        timing_->dump_copy_delta("gap");
    }

    // h1452: the op-count cut's tail-merge lookahead (see gaudi-launch.h). The
    // graph loop sets the hint before each node's dispatch; launch() consumes
    // it. cut_tail_lookahead_wanted() gates the loop's scan: it is false when
    // the tail-merge knob is off, the cut is disabled (0), or batch mode is
    // off, so the shipped path pays nothing.
    void set_cut_tail_lookahead(uint32_t launches_left, bool certain) override {
        cut_tail_launches_ = launches_left;
        cut_tail_certain_  = certain;
    }
    bool cut_tail_lookahead_wanted() const override {
        return batch_ && batch_cut_tail_merge_ && batch_cut_ops_ != 0 && !cut_exempt_graph_;
    }
    void exempt_graph_from_op_cut() override { cut_exempt_graph_ = true; }
    bool cut_exempt_graph() const override { return cut_exempt_graph_; }

    // h1188: re-issue one recorded GGML_OP_FILL. The build wrote it through the
    // buffer interface (memset_tensor / set_tensor), so reproduce THAT byte
    // image exactly: a c == 0.0f fill is a staged zero h2d (the 27B's only
    // case), a non-zero fill stages the constant repeated at the dst dtype and
    // an f16 constant rounds through ggml_fp32_to_fp16 (ggml_compute_forward_
    // fill_f16). Drain a still-in-flight pass that touches the range first, the
    // same launcher_drain_for_range the buffer memset does -- on replay this
    // retires the just-submitted pass if it shares the buffer, so the fill lands
    // after it and before the pass it precedes, matching the build order.
    bool replay_fill(const prepared_pass_table::fill & f) {
        if (f.nbytes == 0) {
            return true;  // zero-sized view: the graph's documented no-op
        }
        ggml::gaudi::launcher_drain_for_range(f.va, f.nbytes);
        float c;
        memcpy(&c, &f.value_bits, sizeof(c));
        std::vector<uint8_t> staging;
        if (c == 0.0f) {
            staging.assign((size_t) f.nbytes, 0);  // +0 bytes == +0.0f for f32 and f16
        } else if (f.dtype == GGML_TYPE_F32) {
            staging.resize((size_t) f.nbytes);
            float * p = reinterpret_cast<float *>(staging.data());
            for (size_t i = 0; i < (size_t) f.nbytes / sizeof(float); i++) {
                p[i] = c;
            }
        } else {  // F16, the only other dtype supports_op admits
            const ggml_fp16_t h = ggml_fp32_to_fp16(c);
            staging.resize((size_t) f.nbytes);
            ggml_fp16_t * p = reinterpret_cast<ggml_fp16_t *>(staging.data());
            for (size_t i = 0; i < (size_t) f.nbytes / sizeof(ggml_fp16_t); i++) {
                p[i] = h;
            }
        }
        return session_->copy_h2d(f.va, staging.data(), (size_t) f.nbytes);
    }

    void pass_cache_note_fill(uint64_t va, uint64_t nbytes, uint32_t value_bits, uint8_t dtype) override {
        // Only a graph that is being built for a legal store stages fills; a
        // replay returns before its node loop, so nothing is noted there.
        if (!pass_cache_stage_eligible_) {
            return;
        }
        // Pass-granularity replay is EXACT for a fill, even one that ran while
        // the current pass had chunks queued. In batch mode those chunks are
        // deferred -- they execute only when this pass flushes -- so the fill's
        // host write landed BEFORE every chunk of this pass. (If the fill's own
        // range-drain forced a flush first, batch_chunks_ is empty here and the
        // ordinal has already advanced past the flushed pass, so the fill lands
        // after it.) Re-issuing the fill before passes[pass_ordinal] in the
        // replay therefore reproduces the build order physically.
        prepared_pass_table::fill f;
        f.pass_ordinal = (uint32_t) pass_cache_stage_.size();  // the pass this fill precedes
        f.va           = va;
        f.nbytes       = nbytes;
        f.value_bits   = value_bits;
        f.dtype        = dtype;
        pass_cache_fills_.push_back(f);
        g_l10.fills++;
    }

    // h1294: a stored word list is replayable only if every word is a pure
    // function of the node list. Under the flat mailbox each word VA is
    // mail_va_ + op*batch_max_slots*4 + part*4, which needs mail_pos()==0 (the
    // arena's flat slot; pass_cache_on also requires it) and no publish witness
    // (so_addr). The launch queue keeps this flat mailbox (only the sequence
    // word's VALUE is device-advanced), so the same check holds at depth 2. A
    // list that fails any check is refused, never replayed.
    bool pass_cache_words_pure(const std::vector<prepared_pass_table::pass> & passes) const {
        if (mail_pos() != 0 || publish_witness_) {
            return false;
        }
        const uint64_t base = mail_va_;
        const uint64_t end =
            mail_va_ + (uint64_t) mail_ring() * batch_max_ops * batch_max_slots * (uint64_t) sizeof(int32_t);
        for (const prepared_pass_table::pass & p : passes) {
            if (p.ops != 0 && p.words.empty()) {
                return false;  // a pass with ops must have published its words
            }
            for (const batch_word & w : p.words) {
                if (w.so_addr != 0 || w.op >= batch_max_ops || w.part >= batch_max_slots) {
                    return false;
                }
                if (w.va < base || w.va % sizeof(int32_t) != 0 || w.va + sizeof(int32_t) > end) {
                    return false;
                }
            }
        }
        return true;
    }

    // h1357: may this graph's staged passes be stored? A graph with no merged
    // MME always may. A graph that carries one is storable only where a replay
    // reproduces the dispatch exactly:
    //   - queue depth 1. Under the launch queue nothing drains before the slot-3
    //     image copy; at depth 1 the flush retires the previous pass before it
    //     submits the next, so a copy made just before a pass's flush is safe.
    //     At depth 2 the previous pass may still read slot 3.
    //   - the vendor_init launch form (5). Only there is the CB build cache
    //     forced off, so the cast/widen one-shot signals the claim armed are
    //     provably in the stored TPC chunk bytes; a replay must not re-arm them.
    // A malformed record (bad anchor or image size) is refused here too.
    // h1357/h1391: WHY this graph's staged passes cannot be stored (nullptr =
    // storable). A graph with no merged MME always may. A graph that carries
    // one or more is storable only where a replay reproduces every record
    // exactly:
    //   - queue depth 1 (at depth 2 the previous pass may still read slot 3);
    //   - the vendor_init launch form (5), so the cast/widen one-shot signals
    //     the claim armed are provably in the stored TPC chunk bytes and a
    //     replay must not re-arm them;
    //   - every record valid and complete (prepared_mme_refusal), with anchors
    //     in non-decreasing order.
    // The name is returned so the store site can refuse by name: a dropped
    // strip MME would be a silent wrong answer.
    const char * pass_cache_mme_storable_reason() const {
        for (const prepared_pass_table::pass & p : pass_cache_stage_) {
            if (p.mmes.empty()) {
                continue;
            }
            if (const char * why = prepared_mme_store_refusal(p, queue_depth_ <= 1, launch_form_ == 5)) {
                return why;
            }
        }
        return nullptr;
    }

    bool pass_cache_mme_storable() const { return pass_cache_mme_storable_reason() == nullptr; }

    int pass_cache_replay(uint64_t key, const std::vector<uint64_t> & words) override {
        if (!pass_cache_on() || batch_ops_ != 0 || !batch_chunks_.empty()) {
            return 1;  // not at a graph boundary: never replay over a live build
        }
        // L10 under the launch queue: the graph's chunk list is identical for
        // every pass (flat mailbox, one fixed sequence-word address), so the
        // table key is the graph key itself -- one entry per graph, exactly as
        // at depth 1 (pass_cache_table_key is the identity).
        const uint64_t                     table_key = pass_cache_table_key(key);
        // The whole verdict is the table's: arena window, then the repack
        // generation (a plane created or freed since the entry was built makes
        // a chunk VA name a different plane), then the word record (the key is
        // a candidate, the record is the verdict), then every chunk of every
        // pass still inside the live arena.
        const prepared_pass_table::entry * hit =
            pass_cache_.find(table_key, words, arena_resets_, arena_sram_va_, gaudi_repack_generation(), arena_sram_va_,
                             (size_t) arena_used_);
        if (hit != nullptr) {
            // h1455: validate EVERY record's resident token against the live
            // residency table before any pass of this hit is submitted: the
            // entry must exist, base + recipe_base_offset must equal
            // raw.cb_dev_va, and the digest must match. A stale or invalid
            // token is an L10 miss -- rebuild the graph, never upload to a
            // stale address.
            {
                auto validate = [this](uint64_t token, uint64_t cb_dev_va, uint32_t recipe_base_offset,
                                       uint64_t digest) {
                    return validate_mme_cb_token(token, cb_dev_va, recipe_base_offset, digest);
                };
                bool tokens_ok = true;
                for (const prepared_pass_table::pass & p : hit->passes) {
                    if (prepared_mme_resident_tokens_refusal(p, validate) != nullptr) {
                        tokens_ok = false;
                        break;
                    }
                }
                if (!tokens_ok) {
                    pass_cache_misses_++;
                    g_l10.pc_misses++;
                    g_l10.pc_keys = pass_cache_.keys();
                    return 1;
                }
            }
            // h1294: never replay a hit whose word list the word wait cannot
            // reproduce. Refuse it as "not stored" and let the graph build.
            // h1464 A9: the launcher stores the words_pure verdict at insert;
            // a hand-built entry falls back to the live check.
            if (pass_cache_words_on_ && batch_wait_words_ &&
                !(hit->words_checked ? hit->words_pure : pass_cache_words_pure(hit->passes))) {
                g_l10.caps++;
                pass_cache_misses_++;
                g_l10.pc_misses++;
                return 1;
            }
            // A replay must not re-store: disarm and stop staging this graph.
            pass_cache_key_ = 0;
            pass_cache_words_.clear();
            pass_cache_stage_eligible_ = false;
            // h1357: a replay never re-arms the claim's one-shot signals -- the
            // cast guard and the widen fence are baked into the stored TPC chunk
            // bytes. Force both off so a stale arm from the build cannot fire on
            // a replayed pass.
            mme_cast_armed_     = false;
            mme_fence_next_tpc_ = false;
            clear_pending_mme();  // h1357: start from a clean slot; a failure leaves it clean
            // L10 multi-pass: submit every stored pass in order, exactly as the
            // build did when it split -- batch_flush() for a mid-graph pass
            // (its wait deferred under S20), end_graph() for the graph's close.
            // Each flush advances the args-page sequence, the image region and
            // the ring itself, so nothing here is re-derived from the node list.
            //
            // h1188: the FILLs the build executed between passes are re-issued
            // here at their recorded ordinal, BEFORE the pass they precede. The
            // fills are stored in build order (pass ordinals only increase), so
            // a single forward cursor interleaves them with the pass submissions.
            const size_t npass         = hit->passes.size();
            size_t       fi            = 0;
            const size_t nfill         = hit->fills.size();
            // h1297: the stored chunk list already carries each pass's closer;
            // batch_flush must not append a second one.
            batch_replay_active_       = true;
            for (size_t i = 0; i < npass; i++) {
                while (fi < nfill && hit->fills[fi].pass_ordinal == (uint32_t) i) {
                    if (!replay_fill(hit->fills[fi])) {
                        batch_replay_active_ = false;
                        return -1;
                    }
                    fi++;
                }
                const prepared_pass_table::pass & p = hit->passes[i];
                // h1357: re-publish this pass's MME images and stage its dispatch
                // before the flush that submits it. Depth 1 is the only stored
                // shape (pass_cache_mme_storable); a failure clears the pending
                // slot inside restore_mme.
                if (!restore_mme(p)) {
                    batch_replay_active_ = false;
                    return -1;
                }
                batch_chunks_                       = p.chunks;
                batch_wait_at_                      = p.wait_at;  // h1331: the same round starts on a replay
                // h1326 Item 1: the stored prefix-layout record goes with it, so
                // a replay's list-cache key matches the build that stored it.
                batch_prefixed_at_                  = p.prefixed_at;
                batch_build_words_                  = p.words;      // h1294: the words this pass published
                batch_ranges_                       = p.ranges;     // S20: a host copy still drains this pass
                batch_ops_                          = p.ops;
                arena_pass0_                        = arena_used_;  // a prepared pass appends no arena bytes
                // h1331: the sequence word's ADDRESS is fixed (flat, chosen at
                // init), so a replay needs no retarget: the stored chunks already
                // name it, and their advancing chunk increments its VALUE.
                const int rc                        = (i + 1 < npass) ? batch_flush() : end_graph();
                if (rc != 0) {
                    batch_replay_active_ = false;
                    return -1;
                }
            }
            batch_replay_active_ = false;
            // defensive: a fill recorded at or past the last pass (impossible in
            // the build's own order -- the closing flush is the final pass -- but
            // run it after the graph rather than drop it silently).
            while (fi < nfill) {
                if (!replay_fill(hit->fills[fi])) {
                    batch_replay_active_ = false;
                    return -1;
                }
                fi++;
            }
            pass_cache_hits_++;
            g_l10.pc_hits++;
            g_l10.pc_keys = pass_cache_.keys();
            if (npass > 1) {
                g_l10.multi_hits++;
            }
            if (!pass_cache_announced_) {
                pass_cache_announced_ = true;
                size_t nchunks        = 0;
                for (const auto & p : hit->passes) {
                    nchunks += p.chunks.size();
                }
                // h1256: recorded here and printed at teardown. This line used to
                // be an unconditional fprintf on the hit path -- THE mid-token
                // interleaver the text gate saw.
                pc_first_npass_   = npass;
                pc_first_nchunks_ = nchunks;
                pc_first_words_   = hit->words.size();
                pc_first_fills_   = nfill;
                pc_first_pass_no_ = batch_passes_;
            }
            return 0;
        }
        pass_cache_misses_++;
        g_l10.pc_misses++;
        g_l10.pc_keys = pass_cache_.keys();
        return 1;
    }

    void pass_cache_store(uint64_t key, std::vector<uint64_t> && words) override {
        pass_cache_key_ = 0;
        pass_cache_words_.clear();
        if (!pass_cache_on()) {
            return;
        }
        // L10 multi-pass: a graph that flushed mid-build no longer refuses whole.
        // Its passes were staged at their own flushes; the flush that closes this
        // armed store commits them as one ordered entry (see the store site in
        // batch_flush). Only the per-graph repack guard remains here.
        // L10: the build must not have created or freed a repack plane. A
        // quantized weight's private plane is ensured lazily INSIDE the
        // dispatch, and a replay skips that ensure (the gate's q8_0/q4_K/q5_K
        // ERR ~2.0). A build that touches the repack table is not side-effect
        // free, so it is not a legal pass to keep.
        if (gaudi_repack_generation() != pass_cache_gen_begin_) {
            g_l10.repack++;
            return;
        }
        // L10 under the launch queue: store under the same key the lookup uses.
        // The graph's chunk list is identical for every pass, so this is the
        // graph key itself -- one entry per graph, the same as depth 1.
        pass_cache_key_   = pass_cache_table_key(key);
        pass_cache_words_ = std::move(words);
    }

    void pass_cache_note_refused(int reason) override {
        switch (reason) {
            case pass_cache_refused_holds:
                g_l10.holds++;
                break;
            case pass_cache_refused_repack:
                g_l10.repack++;
                break;
            case pass_cache_refused_midgraph:
                g_l10.midgraph++;
                break;
            case pass_cache_refused_caps:
                g_l10.caps++;
                break;
            case pass_cache_refused_moe_ids:
                g_l10.moe_ids++;
                break;
            case pass_cache_refused_token_cache:
                g_l10.token_cache++;
                break;
            default:
                break;
        }
    }

    // h1446: the dispatch read a per-token cast plane while building this
    // graph. The store decision (gaudi_pass_store_refusal) refuses the graph;
    // this only remembers the fact for that decision.
    void pass_cache_note_token_cache_read() override { pass_cache_token_cache_read_ = true; }

    bool pass_cache_read_token_cache() const override { return pass_cache_token_cache_read_; }

    // h1395: consume one armed store and commit the passes staged by this
    // graph's flushes as a single ordered entry, or refuse by name. Called from
    // the closing flush that carries the graph's last chunks AND from a closing
    // flush that finds NO queued chunks (every node already flushed mid-build:
    // a strip/copy claim flushes per op, so a graph ending in a claimed MUL_MAT
    // reaches end_graph() with an empty batch_chunks_). Before this, the armed
    // store was consumed at the top of batch_flush() and then dropped on the
    // empty early-return, silently discarding the graph's staged passes without
    // counting a store or a refusal (h1392 PPL: ~11.3k of 31k graphs per arm).
    // Leaving the stage/files in place on refusal is not an option: the graph's
    // store is consumed either way.
    void commit_prepared_store(uint64_t pass_store_key, std::vector<uint64_t> && pass_store_words) {
        const uint64_t gen_repack = gaudi_repack_generation();
        if (pass_cache_gen_mixed_) {
            // a reset mid-build: the passes name VAs from two arenas
            g_l10.xgen++;
        } else if (pass_cache_words_on_ && batch_wait_words_ && !pass_cache_words_pure(pass_cache_stage_)) {
            // h1294: a word list a replay could not reproduce. Keep it out of
            // the table (counted as not stored) rather than wait on the wrong
            // words; the graph itself still ran.
            g_l10.caps++;
        } else if (const char * mme_refusal = pass_cache_mme_storable_reason()) {
            // h1357/h1391: an MME-bearing graph a replay cannot reproduce
            // exactly (depth > 1, a non-vendor_init form, a malformed or
            // incomplete record, or anchors out of order). Counted with the
            // not-stored refusals; refused by name (once per distinct reason)
            // so a strip MME is never silently dropped; the graph still ran.
            g_l10.caps++;
            if (pass_cache_mme_refusal_logged_ != mme_refusal) {
                pass_cache_mme_refusal_logged_ = mme_refusal;
                GGML_LOG_WARN("ggml-gaudi: pass-cache: MME-bearing graph refused: %s\n", mme_refusal);
            }
        } else {
            const bool                 multi_pass = pass_cache_stage_.size() > 1;
            prepared_pass_table::entry e;
            e.gen        = pass_cache_gen_first_;
            e.base       = pass_cache_base_first_;
            e.gen_repack = gen_repack;
            e.words      = std::move(pass_store_words);
            e.passes     = std::move(pass_cache_stage_);
            // h1188: the host fills the build executed, ordered by pass. A
            // replay re-issues each before the pass it precedes.
            e.fills = std::move(pass_cache_fills_);
            // h1464 A9: record the hit-time verdicts once at insert (the
            // arena is append-only until a reset clears the table, and the
            // store branch only runs when the words are pure).
            e.arena_checked = true;
            e.arena_live    = prepared_pass_table::entry_live_in_arena(e, arena_sram_va_, (size_t) arena_used_);
            e.words_checked = pass_cache_words_on_ && batch_wait_words_;
            e.words_pure    = true;
            // The table owns the caps, eviction and counter; the repack
            // re-check is ours because only the launcher knows when a held
            // flush could have created a plane during the build.
            const int refused = pass_cache_.insert(pass_store_key, std::move(e),
                                                   gen_repack != pass_cache_gen_begin_, pass_cache_multi_on());
            if (refused < 0) {
                pass_cache_stores_++;
                g_l10.pc_stores++;
                g_l10.pc_keys = pass_cache_.keys();
                if (multi_pass) {
                    g_l10.multi_stores++;
                }
                // h1256: the periodic `[gaudi-pass-cache] … stored` snapshot is
                // gone from the store path. The same totals print once at
                // teardown under LAUNCH_TIMING (the L10 pass cache line in the
                // destructor); the mid-token interleaver is retired.
            } else if (refused == pass_cache_refused_caps) {
                g_l10.caps++;
            } else if (refused == pass_cache_refused_repack) {
                g_l10.repack++;
            }
        }
        // The armed store is consumed: nothing more stages this graph.
        pass_cache_stage_.clear();
        pass_cache_fills_.clear();
        pass_cache_stage_eligible_ = false;
    }

    // Does a submitted-but-not-retired pass still read or write this range?
    // The launcher records every operand range of the pass at submit time;
    // copies between splits are the only host operation that can race it.
    // R6: depth 2 means the range may belong to ANY pending pass, so the test
    // scans every entry, and synchronize() (the drain) retires all of them.
    bool inflight_touches(uint64_t addr, uint64_t bytes) const override {
        if (!cross_graph_) {
            return false;
        }
        drain_queries_++;
        if (batch_pending_.empty() || bytes == 0) {
            return false;
        }
        if (batch_pending_.touches(addr, bytes)) {
            drain_hits_++;
            return true;
        }
        return false;
    }

    bool read_bytes(uint64_t va, void * host, size_t n) override {
        return session_ != nullptr && n != 0 && session_->copy_d2h_direct(host, va, n);
    }

    bool batches() const override { return batch_; }

    int device_fd() const override { return session_ != nullptr ? session_->fd() : -1; }

    bool real_device() const override { return true; }

    // launcher-owned scratch, one allocation per distinct byte size. The
    // Q8_0 dispatch asks for x_q (K B) and x_d (K/32 * 4 B) once per launch;
    // keying by size keeps both alive across ops without growing the graph.
    uint64_t scratch(size_t bytes) override {
        if (session_ == nullptr || bytes == 0) {
            return 0;
        }
        // Per-op slices (opt-in, GGML_GAUDI_BATCH_SCRATCH_EPOCH=1) would be the
        // clean fix for a pass that queues several quantizers before their
        // GEMVs, but each slice is a separate hlthunk_device_memory_alloc and
        // this driver rounds every allocation to its 768 MiB page (M3) — 32
        // slices per size fail outright. So batch mode keeps the shared,
        // size-keyed buffers and gets the WAR edge from the dependency tracker
        // instead (batch_war_, on by default there): a later quantizer waits
        // for the earlier GEMV that reads the same half.
        const bool     per_op_scratch = batch_ && batch_scratch_epoch_;
        const uint64_t key =
            per_op_scratch ? (((scratch_epoch_ % batch_scratch_slices) << 40) | bytes) : (uint64_t) bytes;
        return scratch_keyed(key, bytes);
    }

    uint64_t scratch_keyed(uint64_t key, size_t bytes) {
        if (session_ == nullptr || bytes == 0) {
            return 0;
        }
        const auto it = scratch_.find(key);
        if (it != scratch_.end()) {
            note_scratch_handout(it->second.va, bytes);
            return it->second.va;
        }
        // h900: a bump arena, not one allocation per distinct size.
        //
        // The driver rounds EVERY hlthunk allocation to its 768 MiB page, and
        // this table is keyed by size and never freed, so ~127 distinct sizes
        // exhaust a 95 GiB device. Past that point every scratch request fails
        // -- including a 6,656 B one -- and the op that needed it is refused, so
        // the full suite reports refusals as numeric FAILs (58 rows, h878).
        //
        // Sub-ranges are page-aligned because each size used to arrive
        // page-aligned from the driver and a kernel may assume it. Arenas are
        // never moved: a sub-range's VA must stay valid, so growth appends a
        // new arena and the older ones live for the launcher's lifetime.
        const size_t need = (bytes + 4095) & ~(size_t) 4095;
        for (scratch_arena & a : scratch_arenas_) {
            if (a.capacity - a.used >= need) {
                const uint64_t va = a.va + a.used;
                a.used += need;
                scratch_[key] = scratch_alloc{ 0, va, nullptr };
                note_scratch_handout(va, bytes);
                return va;
            }
        }
        // grow: 32 MiB, doubling, never below what this key needs
        size_t cap = scratch_arenas_.empty() ? (32u << 20) : (scratch_arenas_.back().capacity * 2);
        if (cap < need) {
            cap = need;
        }
        scratch_arena a;
        a.capacity                        = cap;
        // h700: seam-on, allocate from scal's global_hbm (the pool that owns the
        // DRAM after scal_init); seam-off (scal null) the two hlthunk calls are
        // the old path verbatim.
        ggml::gaudi::scal_operands * scal = session_->scal();
        if (scal != nullptr) {
            a.scal_buff = scal->alloc(ggml::gaudi::scal_operands::pool::global_hbm, cap, &a.va, "scratch");
        } else {
            a.handle = hlthunk_device_memory_alloc(session_->fd(), cap, 0, true, false);
            a.va     = a.handle != 0 ? hlthunk_device_memory_map(session_->fd(), a.handle, 0) : 0;
        }
        if (a.va == 0) {
            GGML_LOG_ERROR("ggml-gaudi: scratch: %zu B arena alloc/map failed\n", cap);
            return 0;
        }
        const uint64_t va = a.va;
        a.used            = need;
        scratch_arenas_.push_back(a);
        scratch_[key] = scratch_alloc{ 0, va, nullptr };
        note_scratch_handout(va, bytes);
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: scratch %zu B -> key 0x%llx va 0x%llx (%zu KiB arena, %zu total)\n", bytes,
                          (unsigned long long) key, (unsigned long long) va, cap >> 10, scratch_arenas_.size());
        }
        return va;
    }

    // h31 item 0: h30's hanging slot form, behind a knob. Same key scheme as
    // the D6 commit (tag 0xD6 above the per-op epochs).
    uint64_t scratch_slot(uint32_t slot, size_t bytes) override {
        if (session_ == nullptr || bytes == 0) {
            return 0;
        }
        return scratch_keyed(((uint64_t) slot << 40) | bytes, bytes);
    }

    // The probe buffer: 1 MiB, a distinct key, allocated once and never used.
    uint64_t probe_scratch(uint32_t idx = 0) {
        return scratch_keyed(((uint64_t) (0xA110C + idx) << 40) | (1u << 20), 1u << 20);
    }

    // GGML_GAUDI_ALLOC_PROBE = construct | first | matmul | norm, optional
    // "_drain" suffix (synchronize() before allocating). See the launcher
    // interface; the point is to separate "any extra allocation" from "one made
    // while a pass is in flight" and "only from a GEMV".
    void probe_alloc(const char * op_name) override {
        if (probe_done_) {
            return;
        }
        const char * v = session_knobs::instance().alloc_probe();
        if (v == nullptr || v[0] == '\0') {
            probe_done_ = true;
            return;
        }
        std::string what(v);
        bool        drain = false;
        if (what.size() > 6 && what.compare(what.size() - 6, 6, "_drain") == 0) {
            what.resize(what.size() - 6);
            drain = true;
        }
        if (what == "construct") {  // already done in the ctor
            probe_done_ = true;
            return;
        }
        const bool match = what == "first" || (what == "matmul" && strcmp(op_name, "MUL_MAT") == 0) ||
                           (what == "norm" && strcmp(op_name, "RMS_NORM") == 0);
        if (!match) {
            return;
        }
        probe_done_ = true;
        if (drain) {
            synchronize();
        }
        const uint64_t va = probe_scratch();
        fprintf(stderr, "[gaudi-probe] extra 1 MiB alloc at %s%s: va 0x%llx\n", op_name, drain ? " (drained)" : "",
                (unsigned long long) va);
    }

    void debug_dump() override {
        GGML_LOG_INFO("ggml-gaudi: hlthunk launcher: %zu launches, %zu kernels cached (%zu uploads)\n", launches_,
                      kernels_ ? kernels_->cache_size() : 0, kernels_ ? kernels_->upload_count() : 0);
        if (img_arena_ && arena_ready_) {
            if (arena_key_collisions_ != 0 || arena_seed_ != 0) {
                GGML_LOG_INFO("ggml-gaudi: CB arena: %llu key collisions (appended), seed 0x%llx\n",
                              (unsigned long long) arena_key_collisions_, (unsigned long long) arena_seed_);
            }
            GGML_LOG_INFO(
                "ggml-gaudi: CB arena: %llu hits, %llu misses, %llu resets, %llu B staged,"
                " %u/%u B resident\n",
                (unsigned long long) arena_hits_, (unsigned long long) arena_misses_,
                (unsigned long long) arena_resets_, (unsigned long long) arena_staged_b_, arena_used_, arena_bytes_);
        }
        if (build_cache_enabled_) {
            GGML_LOG_INFO("ggml-gaudi: build cache: %llu hits, %llu misses, %llu clears, %zu distinct keys\n",
                          (unsigned long long) build_cache_hits_, (unsigned long long) build_cache_misses_,
                          (unsigned long long) build_cache_clears_, build_cache_.size());
        }
        timing_->dump("hlthunk launcher");
    }

  private:
    // ---- S11 batch mode state (GGML_GAUDI_BATCH=1) ----
    // One CS per graph pass. Every op's partition chunks are appended to a
    // single SRAM image and submitted by synchronize(). Ordering between ops is
    // explicit, because a CS is FIFO only per queue: each producer chunk
    // publishes a mailbox word with a msg_long packet appended after its
    // execute packet (the engine barrier holds the QMAN until the TPC retires),
    // and each consumer queue gets a wait chunk that spins on the producer's
    // words before its own chunks (kernels/wait_so_gaudi2.c). Both halves are
    // card-proven with `gaudi-bringup s11_order`.
    static constexpr uint32_t kMoeBatchMaxRecords = 12u;
    static_assert(gaudi_mme_grouped_max_mon_id(kMoeBatchMaxRecords) < GAUDI_MME_MONITORS_PER_DCORE,
                  "h1464 H2: kMoeBatchMaxRecords grouped records must leave every monitor id below the "
                  "per-dcore monitor id space");
    struct mme_bank_state {
        bool                 armed   = false;
        uint32_t             mon_sig = 0;
        gaudi_mme_tpc_list   tpcs;  // h1463 P7: fixed ordered destination list
    };
    struct mme_bank_update {
        uint32_t             key;
        uint32_t             mon_sig;
        gaudi_mme_tpc_list   tpcs;
    };
    std::unordered_map<uint32_t, mme_bank_state> mme_banks_;
    bool     moe_batch_          = false;
    uint32_t moe_group_first_    = 0;
    uint32_t moe_chunks_started_ = 0;
    uint32_t moe_chunk_idx_      = 0;
    uint32_t moe_tpc_offset_     = 0;
    uint32_t moe_parts_cap_      = 0;
    bool     moe_drop_prevdep_   = false;
    uint64_t moe_scratch_base_   = 0;
    uint32_t moe_scratch_bytes_ = 0;
    uint32_t moe_scratch_used_ = 0;
    std::unordered_map<uint64_t, uint64_t> moe_scratch_map_;
    bool     batch_            = false;
    bool     batch_ready_      = false;
    bool     batch_flush_each_ = false;  // GGML_GAUDI_BATCH_FLUSH_EACH (diagnostic)
    uint32_t batch_op_delay_   = 0;      // GGML_GAUDI_BATCH_OP_DELAY cycles (diagnostic)
    uint32_t batch_max_cb_     = 0;      // largest chunk CB pushed in this pass
    bool     batch_pub_tpc_    = true;   // publish from a TPC (chunk or kernel epilogue)
    bool     batch_pub_signal_ =
        true;  // per-partition signal chunks; PUB=kernel (in-epilogue) is FALSIFIED — see the knob comment
    // h29 publish-on-behalf: the previous chunk on a producer's queue publishes
    // its completion word in its PROLOGUE, and a real `signal` chunk is only
    // emitted for the last chunk on each queue in a pass. Same ordering
    // guarantee as the signal chunk (a TPC runs its queue's chunks in order, so
    // a kernel boundary separates the producer's stores from the word), with
    // one chunk instead of one chunk per producer PARTITION — the h28 census
    // has publish chunks at ~35 % of every chunk the model pushes.
    // GGML_GAUDI_BATCH_PUB=signal restores the per-partition signal chunks.
    bool                                   pub_behalf_ = true;
    // the op-kernel half of the above. =0 keeps the wait-chunk carrier only
    // (a publish falls back to a signal chunk when the next chunk on the queue
    // is an op chunk), so one binary can price the two halves separately.
    bool                                   pub_op_     = true;
    // per queue: the completion word of the last chunk pushed on it that no
    // later chunk has published yet. 0 = nothing pending.
    std::unordered_map<uint32_t, uint64_t> batch_pub_pending_;
    // h1403 (W8): the op that produced each pending word (for the fan-out
    // fence's publish-before-fence decision: a carry from the immediately
    // preceding op cannot be awaited by an earlier op, so the fenced CB may
    // publish it normally; a stale-by-one carry may be, and is pre-published).
    std::unordered_map<uint32_t, uint32_t> batch_pub_op_;
    uint64_t                               behalf_chunks_ = 0;  // census: chunks that carried a publish
    uint64_t              sig_tail_chunks_ = 0;  // census: tail signal chunks (pub_chunks_ counts them too)
    // h29 item 2 census: the dependency graph's shape (see the teardown line)
    uint64_t              dep_edges_       = 0;      // (op -> producer op) edges the pass ordered
    uint64_t              dep_wait_words_  = 0;      // completion words a wait chunk actually spun on
    bool                  batch_prevdep_   = true;   // conservative dep; GGML_GAUDI_BATCH_PREVDEP=0 to disable
    bool                  batch_war_       = false;  // record inputs as writers too (on in batch)
    bool                  batch_input_raw_ = true;   // h150: consumer INPUT waits on true writers only
    bool                  batch_noorder_   = false;  // ceiling probe: no publish/wait chunks at all
    // h1464 A7: session knobs resolved once in the constructor; need_pq_ folds
    // l9_off, order_fence_, order_drv_wait_ and order_wdump.
    bool                  l9_off_         = false;
    bool                  order_wdump_    = false;
    bool                  require_luts_   = false;
    bool                  need_pq_        = false;
    // h28 probe A: emit every ordering chunk exactly as shipped (publish
    // included) but run the wait chunk as an empty kernel, so the chunk costs
    // its launch and barrier and imposes no dependency. shipped - NOSPIN is
    // the price of the serialization, NOSPIN - NOORDER the price of the
    // chunks. Incoherent by construction — a probe, not a mode.
    bool                  order_nospin_    = false;
    // S11 ordering carrier: the kernels themselves (kernels/sync_gaudi2.h) or,
    // with GGML_GAUDI_BATCH_SYNC=chunk, the signal/wait chunks. The two
    // interoperate — both use the same mailbox words — so a half-migrated pass
    // is still ordered.
    // S11 ordering carrier: the signal/wait chunks (default, sound) or, with
    // GGML_GAUDI_BATCH_SYNC=kernel, the kernels themselves (sync_gaudi2.h —
    // faster and NOT deterministic on this part; see the card result in
    // h4-next-plan §6). The two interoperate — both use the same mailbox
    // words — so a half-migrated pass is still ordered.
    // L9: the per-partition dep-wait scratch, reused across launches (was four
    // fresh std::vector per partition -- twelve allocations per MUL_MAT)
    std::vector<uint32_t> dep_widx_;
    std::vector<uint32_t> dep_pq_;
    std::vector<uint32_t> dep_pq_end_;
    std::vector<uint32_t> dep_pq_all_;

    // L9 control: =0 restores the pre-L9 producer-queue analysis, so the same
    // binary can A/B it inside one container (the h489 knob discipline: an
    // A/B control, never a cell). Default on.
    // h1464 A7: l9_off() / order_wdump_on() helpers removed; the constructor
    // resolves the session knobs into l9_off_ / order_wdump_ / require_luts_ /
    // need_pq_ once.


    bool                  batch_sync_kernel_       = false;
    uint64_t              batch_sram_va_           = 0;        // SRAM base of the pass image
    uint32_t              batch_sram_used_         = 0;        // bytes used in this pass
    uint32_t              batch_ops_               = 0;        // ops enqueued in this pass
    uint64_t              batch_passes_            = 0;        // passes since init (ring-clear cadence)
    uint32_t              batch_ring_pos_          = 0;        // mailbox ring slot for this pass
    uint32_t              batch_prev_parts_        = 0;        // partitions of the previous op
    uint64_t              batch_prev_slots_        = 0;        // its mailbox slot base
    uint64_t              mail_va_                 = 0;        // mailbox ring (device DRAM)
    uint64_t              mail_handle_             = 0;
    void *                mail_scal_buff_          = nullptr;  // h738: hbm_shared handle when the seam is on
    uint64_t              batch_mail_words_        = 0;  // its word count (ring x ops x slots, or flat x ops x slots)
    uint64_t              one_va_                  = 0;  // device word holding 1 (wait target)
    uint64_t              one_handle_              = 0;
    void *                one_scal_buff_           = nullptr;  // h738: hbm_shared handle when the seam is on
    const loaded_kernel * wait_kernel_             = nullptr;
    const loaded_kernel * wait_idx_kernel_         = nullptr;  // merged per-queue waiter
    // h1372 candidate C1: the fused closer (wait_idx + host-page signal in one
    // TPC launch), selected by GGML_GAUDI_BATCH_CLOSER_FUSED. Loaded only when
    // that knob is ON and no closer diagnostic blocks it; a missing ELF is a
    // named refusal (no silent fallback).
    const loaded_kernel * closer_fused_kernel_     = nullptr;
    // h1382 (C-C): the tailfold variant of the fused closer (its own ELF,
    // closer_fused_tailfold_gaudi2.c: publish-on-behalf prologue + the shipped
    // serial wait). Loaded only under GGML_GAUDI_BATCH_CLOSER_TAILFOLD; a
    // missing ELF is a named "ignored (kernel not found)" fallback.
    const loaded_kernel * closer_fused_tailfold_kernel_ = nullptr;
    // h1317 Item 9: wait_idx that opens with cache_flush() before its
    // invalidate, selected for the closer wait by GGML_GAUDI_BATCH_WAIT_FLUSH.
    // Loaded only when that knob is ON; a missing ELF is fatal (no fallback).
    const loaded_kernel * wait_idx_flush_kernel_   = nullptr;
    // h1317 Item 19: wait_idx with Synapse's data-prefetcher-reset invalidate
    // (cache_invalidate(SW_D | SW_RST_D_PREF) in the target read and the poll
    // loop), selected for the closer wait by GGML_GAUDI_BATCH_WAIT_RSTPREF.
    // Loaded only when that knob is ON; a missing ELF is fatal (no fallback).
    const loaded_kernel * wait_idx_rstpref_kernel_ = nullptr;
    const loaded_kernel * wait_nop_kernel_         = nullptr;  // h28 probe A: a wait chunk that does not wait
    const loaded_kernel * signal_kernel_           = nullptr;  // TPC-side completion publish
    // h1317 Item 8: the same publish with a bounded retry on a zero read of the
    // sequence word, selected by GGML_GAUDI_BATCH_SIGNAL_RETRY. Loaded only when
    // that knob is ON; a missing ELF is fatal (no silent fallback to `signal`).
    const loaded_kernel * signal_retry_kernel_     = nullptr;
    // h1317 Item 9: the publish that also stores the loaded value into a spare
    // word (op 0 slot 21), selected by GGML_GAUDI_BATCH_SIGNAL_DUAL. Loaded only
    // when that knob is ON; a missing ELF is fatal (no fallback).
    const loaded_kernel * signal_dual_kernel_      = nullptr;
    // h1317 Item 10: the const-flag protocol's publish (no load; stores the
    // constant 1), the sentinel publish (shipped load, value into `word` and
    // `word2`, 0x5A5A5A5A into `word3`), and the wait with the target read
    // removed (compare >= 1). Loaded only under their knobs; a missing ELF is a
    // named refusal (no silent fallback).
    const loaded_kernel * signal_const_kernel_     = nullptr;
    const loaded_kernel * signal_sentinel_kernel_  = nullptr;
    const loaded_kernel * wait_idx_const_kernel_   = nullptr;
    // h1317 Item 11: the const protocol's wait with the flush before its
    // invalidate (wait_idx_const + cache_flush), selected for the closer wait
    // when BATCH_PUBLISH_CONST and BATCH_WAIT_FLUSH are both ON; and the
    // self-witnessing publish (shipped read, store into `word`, invalidate +
    // read it back, copy what was read into op 0 slot 21), selected by
    // BATCH_SIGNAL_SELFWITNESS. Loaded only under their knobs; a missing ELF is
    // a named refusal (no silent fallback).
    const loaded_kernel * wait_idx_const_flush_kernel_ = nullptr;
    const loaded_kernel * signal_selfwitness_kernel_   = nullptr;
    // h1317 Item 13: the fence publish — the shipped signal plus the vendor aso
    // fence after its store, selected for the MAILBOX-WORD publish chunks by
    // BATCH_SIGNAL_FENCE; the closer signal (host mirror page) keeps `signal`.
    const loaded_kernel * signal_fence_kernel_         = nullptr;
    // h1317 Item 14: the same signal_const ELF, used by the same-queue tail
    // witness (stores the constant 1 into op 0 slot 22).
    const loaded_kernel * tail_witness_kernel_         = nullptr;
    // h1317 Item 23: the closer witness — a signal_const chunk between the
    // closer wait and the closer signal (slot 23), selected by
    // GGML_GAUDI_BATCH_CLOSER_WITNESS.
    const loaded_kernel * closer_witness_kernel_       = nullptr;
    // h1331: the device-advanced pass sequence for the launch queue (depth 2).
    // One integer kernel: load the single sequence word, add one, store it back.
    // Loaded only under depth 2; a missing ELF downgrades the queue to depth 1.
    const loaded_kernel * seq_advance_kernel_          = nullptr;
    // h1312: GGML_GAUDI_BATCH_MERGE_WAIT — fold a partition's wait_idx chunk
    // into its op chunk (wait program first, each 64-B aligned), so a pass
    // submits one CB per partition instead of two. On by default (unset or
    // empty); only the literal "0" turns it off. Only the default wait_idx
    // regime folds (order fence / driver wait / nospin / the wait_so carrier
    // keep two chunks).
    bool                  merge_wait_                  = true;
    uint64_t              merged_chunks_               = 0;  // census: op chunks that carry their wait
    // h1313/h1332: GGML_GAUDI_SCAL_PASS. DEFAULT ON since 2026-12-10: when the
    // operands seam brought scal_init up (session_->scal() != nullptr), a batch
    // pass's TPC command buffers go out through scal_tpc_pass_submit instead of
    // the legacy group CS. Only the literal "0" opts out; with the pass off the
    // submit path is byte-identical to the pre-change backend. The pass cannot
    // engage without the shim (every consumer also tests session_->scal()).
    bool                  scal_pass_on_                = false;
    // h1337 Item 1: GGML_GAUDI_MME_IN_PASS, read ONCE in the constructor.
    // DEFAULT ON (h1357): unset/empty and any value but exactly "0" queue the
    // claim's MME dispatch into the pass being built instead of submitting it
    // on its own transport; "0" is the opt-out. h1357: the L10 prepared-pass
    // cache is no longer disabled under it -- a pass that carries a merged MME
    // stores the dispatch and its two CB images, and a replay re-publishes them.
    bool                  claim_mme_in_pass_           = false;
    // The pending MME dispatches the claim queued for the pass being built, in
    // queue order (h1391: a vector of records, each with its own anchor, CB
    // pair and monitor/reset requirements; h1357's single record is a
    // one-element vector byte for byte). Consumed (moved into
    // `pass_cache_mme_cur_`) by batch_flush() before the submit.
    std::vector<prepared_pass_table::mme_record> pending_mme_;
    // h1357: the images mme_prepare_fp16_abt just published, held until the
    // claim's queue_mme_in_pass() takes them. Separate from the pending records
    // so a refused queue cannot overwrite an already-queued dispatch's images.
    std::vector<uint8_t>  prepared_mme_cb0_;
    std::vector<uint8_t>  prepared_mme_cb1_;
    // h1455: the resident payload for the next queued MME record (token +
    // digest; a resident record carries no host image copy).
    uint64_t              prepared_mme_resident_token_  = 0;
    uint64_t              prepared_mme_resident_digest_ = 0;

    // h1455: dense MME claim command-block residency (GGML_GAUDI_MME_CB_RESIDENT,
    // default ON; "0" opts out). One immutable 4 KiB page per distinct dense
    // claim in one dedicated global_hbm arena, allocated lazily on the first
    // eligible miss and freed once in the destructor; the table owns the token
    // namespace.
    class mme_resident_sink_impl final : public mme::mme_cb_resident_sink {
      public:
        explicit mme_resident_sink_impl(hlthunk_launcher * owner) : owner_(owner) {}
        uint64_t allocate_page() override;
        bool     upload(uint64_t va, const uint8_t * data, size_t n) override;
        void     discard_page(uint64_t va) override;

      private:
        hlthunk_launcher * owner_;
    };
    mme_resident_sink_impl     mme_resident_sink_{ this };
    mme::mme_cb_resident_table mme_cb_resident_{ mme_resident_sink_ };
    bool                       mme_cb_resident_on_   = true;  // default ON; "0" opts out, read once in the ctor
    bool                       mme_cb_resident_tried_ = false;
    void *                     mme_cb_resident_buff_ = nullptr;  // opaque global_hbm handle
    uint64_t                   mme_cb_resident_base_ = 0;        // 4 KiB-aligned arena base
    size_t                     mme_cb_resident_cap_  = 0;        // pages
    size_t                     mme_cb_resident_used_ = 0;        // pages handed out
    // h1337 Item 3: the claim's one-shot signals. `mme_cast_armed_` makes the
    // NEXT launch's partitions write +1 into `mme_cast_sob_` (the cast object);
    // `mme_fence_next_tpc_` makes the NEXT launch's per-partition CBs head with
    // packet_fence{id 3, target 1, dec 1} (the widen). `mme_monitors_armed_`
    // records which monitor ids the one-time arming program has scoped
    // (h1391: per monitor id, so each record's monitor triple is armed once).
    bool                  mme_cast_armed_           = false;
    // h1412: one-shot cast-chain fence for the next launch, and the flag that
    // stamps the MME record queued right after it with GAUDI_MME_REQ_CAST_CHAIN.
    bool                  mme_cast_chain_next_     = false;
    bool                  mme_cast_chain_record_   = false;
    // h1417 (FP8 #1): one-shot stamp for the next queued MME record as
    // GAUDI_MME_REQ_CAST_SHARED, and the partition count of the batched MoE
    // op's single shared cast launch (reset at moe_batch_begin/end).
    bool                  mme_cast_shared_next_    = false;
    uint32_t              moe_shared_cast_sod_     = 1;
    // h1414: the fence head's dec/target values; production arms 1/1 (the
    // emitted bytes are unchanged), the host test plants other values to prove
    // the cache keys on them.
    uint8_t               mme_cast_chain_dec_      = 1;
    uint8_t               mme_cast_chain_target_   = 1;
    uint8_t               mme_fence_tpc_dec_       = 1;
    uint8_t               mme_fence_tpc_target_    = 1;
    // h1394: the next MME records queued into this pass use the cumulative-SOB
    // chain (shared 0x401/0x400, cumulative targets). Set by the claim/rung
    // through gaudi_launcher_mme_cumulative; consumed by the flush and cleared
    // there (or by clear_pending_mme). `mme_cumulative_plant_` is the TEST-ONLY
    // wrong-target negative control (record 1's cast target forced to 1).
    bool                  mme_cumulative_           = false;
    bool                  mme_cumulative_plant_     = false;
    // h1391 gap B: the actual partition count of the armed cast launch, taken
    // by the next queued MME record as its cast SOB target (1 = unset/K=1).
    uint32_t              mme_cast_sod_             = 1;
    uint32_t              mme_cast_sob_             = 0;
    bool                  mme_fence_next_tpc_       = false;
    // h1403 (W8): the fan-out widen. `mme_fence_next_fanout_` makes the next
    // launch head with the same engine fence packet and capture its ACTIVE
    // partitions' TPC indices into `mme_fence_tpcs_`; the next flush attaches
    // them to the pass's last MME record (GAUDI_MME_REQ_TPC_FANOUT). The
    // armed-destination list lets a geometry change re-configure the monitors.
    bool                  mme_fence_next_fanout_    = false;
    bool                  mme_fence_fanout_done_    = false;
    std::vector<uint8_t>  mme_fence_tpcs_;
    std::vector<uint8_t>  mme_fanout_armed_tpcs_;
    // h1403 (W8): the configured destination count per fan-out group index
    // (0 = not configured). A group's destinations are fixed by its position
    // (TPCs 4g..4g+3); only the count (wr_num) changes with the geometry, so a
    // group whose required count matches its configured count needs no rewrite.
    std::array<uint8_t, gaudi_mme_fanout_max_groups> mme_fanout_group_cnt_{};
    std::unordered_set<uint32_t> mme_monitors_armed_;
    // h1391: the last L10 MME-store refusal name logged, so a refused graph
    // names itself once instead of once per token.
    const char *          pass_cache_mme_refusal_logged_ = nullptr;
    // h1337 diagnostic bisect (GGML_GAUDI_MME_IN_PASS_DIAG), read once in the
    // constructor. `mme_diag_pass_` is the pass number that carried the last
    // merged MME, so the word wait can print the objects for THAT pass.
    uint32_t              mme_diag_                 = 0;
    uint64_t              mme_diag_pass_            = UINT64_MAX;
    // h1326 Item 1: the resolved launch form, read ONCE at init (after the
    // scal-pass default is armed) so no launch or pass re-derives it. Only 5
    // (vendor_init) turns on the per-engine prefetch tracking; every other form
    // keeps its bytes and adds no lookup.
    uint32_t              launch_form_              = 0;
    // h1464 P11: the launch form and op tpc_cmd knob state resolved once in
    // the constructor (after the scal-pass default is armed); the build path
    // passes these into op_program_prefetch / build_program.
    tpc::tpc_launch_form_state tpc_launch_form_state_ = { false, 0 };
    tpc::tpc_cmd_knob_state    tpc_cmd_op_state_      = { false, false, 0x1Fu };
    // h1464 A8: the resolved scal-pass knob table, timing singleton/enable
    // flag, and the pass timing/trace booleans held as launcher members.
    ggml::gaudi::scal_pass_knobs * scal_knobs_ = &ggml::gaudi::scal_pass_knobs::instance();
    ggml::gaudi::timing *          timing_     = &ggml::gaudi::timing::get();
    bool                           timing_on_  = ggml::gaudi::timing::enabled();
    bool                           pass_timing_ = false;
    bool                           pass_trace_  = false;
    // h1464 A2: the per-pass set of TPC engines already prefetched under
    // vendor_init (form 5). Owned by the launcher instead of a process-wide
    // function-local static slot; build_program claims into it by pointer.
    tpc::tpc_prefetch_pass prefetch_pass_;
    bool                  order_fence_              = false;  // S26: fence gate instead of the wait chunk
    bool                  order_so_move_            = false;  // S26 §16 probe: move only so.addr
    bool                  order_fence_nowait_       = false;  // S26 probe: arm but do not wait
    // S26 isolation (h66): the descriptor's completion SO write. The TPC LBW
    // write into its own dcore's SM is the only TPC-side access the carrier
    // adds, and it is the one variable `ORDER_FENCE_NOWAIT` cannot remove.
    bool                  order_so_write_           = true;  // GGML_GAUDI_ORDER_FENCE_SO_WRITE=0
    // S26 (h68): emit the arm CB as the vendor runtime does — no MON_STATUS
    // clear, no mon_config write, payload lo before hi. Everything else about
    // the carrier is byte-identical to Synapse's generateWaitCommand, so this is
    // the last packet-level difference between our arm CB and a card-released
    // one. GGML_GAUDI_ORDER_VENDOR_ARM=1.
    bool                  order_vendor_arm_         = false;
    // h68: how many producer queues a fence gate may cover. 4 is the fence-id
    // range; 1 restricts the carrier to fan-out edges, where the queue-granular
    // "queue q reached launch k" signal cannot overlap into a cycle.
    uint32_t              order_max_prod_           = 4;  // GGML_GAUDI_ORDER_FENCE_MAXPROD
    // h68: arm target form. false = the dependency op's end (well-founded);
    // true = the producer queue's live count at this consumer (A/B, cycles).
    bool                  order_target_live_        = false;  // GGML_GAUDI_ORDER_TARGET=live

    // h73: the DRIVER carrier. A wait is its own command submission, so a
    // dependency becomes a cut in the pass list plus signal(producer) and
    // wait(consumer) between the segments — no monitor, no fence register, no
    // mailbox (FINDINGS §27.38/§27.39). GGML_GAUDI_ORDER_DRVWAIT=1.
    struct order_drv_wait {
        uint32_t              at;    // chunk index the wait belongs at
        uint32_t              cqid;  // consumer queue
        std::vector<uint32_t> pq;    // producer queues
    };

    std::vector<order_drv_wait> order_drv_waits_;
    bool                        order_drv_wait_       = false;
    bool                        order_drv_cross_only_ = false;  // DRVWAIT=cross
    uint64_t                    drv_wait_points_      = 0;
    uint64_t                    drv_waits_            = 0;
    uint32_t                    order_dbg_qid_        = UINT32_MAX;  // S26 probe: read this queue's SO after the pass

    // what the last arm CB programmed, for the in-flight poll
    struct order_dbg_arm {
        uint32_t cqid, dcore, mon0, npq, pq[4], edge, armw;
    };

    order_dbg_arm              order_dbg_last_ = {};
    std::vector<order_dbg_arm> order_dbg_all_;                    // h68: this pass's arms, for the poll
    long                       order_poll_ms_           = 0;      // GGML_GAUDI_ORDER_FENCE_POLL
    bool                       order_trace_             = false;  // cached GGML_GAUDI_ORDER_FENCE_TRACE
    // S26: 24 monitor ids (6 queues x 4 producers) taken ONCE per dcore from
    // the process-wide pool. A raw base at 1024 never fired (out of range) and
    // a low one collided with the completion DB (LIN_DMA failure), so the ids
    // have to come from the pool that the rest of the backend draws on.
    bool                       order_mon_forced_        = false;
    uint32_t                   order_mon_base_dcore_[4] = { UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
    uint32_t                   order_so_slot_base       = 384;  // h66: first SO slot the ordering SOBs own
    bool                       order_cfg_logged_[4]     = { false, false, false, false };  // h66 one-shot address print
    std::unordered_map<uint32_t, uint32_t> order_launch_idx_;  // per-queue launch index this pass
    // h68: per producer queue, the launch count when its last gate was emitted.
    // Launches at or above it sit behind that gate and can never run; an arm
    // that waits on one is the `fence_cycle` deadlock (FINDINGS §27.30).
    std::unordered_map<uint32_t, uint32_t> order_q_gate_live_;
    uint64_t                               order_fwd_skips_    = 0;
    uint32_t                               order_mon_base_     = 1024;  // monitor id base (per dcore SM)
    uint64_t                               fence_arms_         = 0;     // arm CBs pushed
    uint64_t                               fence_skips_        = 0;  // dependencies left to the spin (cross-dcore / >4)
    // item 0: the 8-bit completion index and the 7-bit generation wrap. The
    // guard is silent corruption otherwise, so the overflow arm is logged once.
    bool                                   order_idx_warned_   = false;
    // item 0 (wrap): one QMAN per dcore that has ever armed a monitor, so the
    // reset CS can reach that dcore's SM (a QMAN messages only its own dcore).
    uint32_t                               order_reset_qid_[4] = { UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
    uint64_t                               order_reset_sweeps_ = 0;
    hlthunk_session::cb_buffer             order_reset_cb_{};  // the reset CS's device-resident CBs

    // h66: one device-resident slot per arm CB (monitors only). They are
    // submitted as the pass's FIRST CS, before any producer — monitors are
    // edge-triggered, so the arm has to be in place before the producer retires.
    struct order_arm_ent {
        uint64_t dev_va;
        uint32_t size;
        uint32_t qid;
    };

    static constexpr uint32_t              order_arm_slots_max  = 256;
    static constexpr uint32_t              order_arm_slot_bytes = 512;
    std::vector<order_arm_ent>             order_arms_;
    hlthunk_session::cb_buffer             order_arm_cb_{};
    // h68: the per-pass edge-value cursor (8-bit, the fence target's width) and
    // the per-dcore CB that zeroes every fence counter before the pass runs.
    uint32_t                               order_pass_edge_   = 0;
    // The vendor's wait consumes what it waited for (dec = target = 1), so the
    // registers end each wait at 0 and nothing has to be zeroed per pass. The
    // reset stays behind a knob for the dec=0 experiments of §27.7-§27.11.
    bool                                   order_reset_pass_  = false;  // GGML_GAUDI_ORDER_RESET=1
    // false = the vendor's shape (monitors in the gate's own CB); true = arm in
    // a leading CS that is waited for (probes only)
    bool                                   order_arm_early_   = false;  // GGML_GAUDI_ORDER_ARM_EARLY
    // h68: producer signal source. false = the TPC descriptor's completion SO
    // write; true = a QMAN message packet after the producer's chunks (the
    // vendor's generateSignalCommand). The last untested difference from
    // Synapse: FINDINGS §27.18.
    bool                                   order_signal_qman_ = false;  // GGML_GAUDI_ORDER_SIGNAL
    uint32_t                               order_fence_probe_ = 0;      // GGML_GAUDI_ORDER_FENCE_PROBE=1|2
    uint32_t                               order_arm_seq_     = 0;      // arms this pass (monitor set index)
    // h68: the monitor's action path. The vendor source never sets lbw_en; ours
    // did (the rung's SOB write worked either way, but a stalled CP may only
    // observe one of the two paths).
    bool                                   order_lbw_         = true;  // GGML_GAUDI_ORDER_LBW=0
    // h68 V2: signal chunks write the consumer's fence register directly, so no
    // monitor is involved at all (FINDINGS §27.21).
    bool                                   order_sig_         = true;  // GGML_GAUDI_ORDER_MON=1 keeps the monitor path
    // h68: the largest arm threshold armed against each producer queue this pass
    std::unordered_map<uint32_t, uint32_t> order_arm_max_sod_;
    // h68: chunk positions — every launch's chunk index per queue, and every
    // fence chunk with what it waits for. A fence whose producer's needed
    // launch sits at a HIGHER index is a scheduling cycle.
    std::unordered_map<uint32_t, std::vector<uint32_t>> order_launch_chunk_;

    struct order_fence_pos {
        uint32_t chunk, cqid, n, pq[4], target[4];
    };

    std::vector<order_fence_pos>           order_fence_pos_;
    // h68: per (op, queue) — that queue's launch count right after this op's
    // partitions were pushed. A consumer must wait for ITS dependency's
    // completion, not for whatever that queue does later in the pass; arming on
    // the live counter made every consumer wait for the producer queue's whole
    // pass and closed cycles (FINDINGS §27.13).
    std::unordered_map<uint64_t, uint32_t> order_op_end_;

    static constexpr uint64_t order_op_key(uint32_t op, uint32_t q) { return ((uint64_t) op << 32) | (uint64_t) q; }

    uint32_t order_op_end_count(uint32_t op, uint32_t q) const {
        const auto it = order_op_end_.find(order_op_key(op, q));
        return it != order_op_end_.end() ? it->second : 0u;
    }

    static constexpr uint32_t  order_reset_mon_off = 1100;  // monitor ids for the reset action
    hlthunk_session::cb_buffer order_rst_cb_{};
    // h69 §27.34: the pass structure, kept for the stall dump. The chunk list
    // and its maps are cleared right after submission, so the only way to see
    // what physically preceded a launch at the stall is a snapshot taken then.
    // `kind` is 'L' launch, 'G' gate, 'W' wait_idx, 'P' publish/signal, '?'
    // anything else; `arg` carries the launch index for 'L'.
    std::vector<char>          order_chunk_kind_;
    std::vector<uint32_t>      order_chunk_arg_;

    struct order_stall_snap {
        bool                                                valid = false;
        uint32_t                                            pass  = 0;
        uint32_t                                            gen   = 0;
        std::vector<hlthunk_session::cb_at>                 chunks;
        std::vector<char>                                   kind;
        std::vector<uint32_t>                               arg;
        std::vector<uint32_t>                               cuts;
        std::unordered_map<uint32_t, std::vector<uint32_t>> launch;
        std::vector<order_fence_pos>                        fence;
        std::vector<order_dbg_arm>                          arms;
        std::vector<uint64_t>                               seqs;
    } order_stall_snap_;

    void order_tag(char k, uint32_t a) {
        if (!order_trace_) {
            return;
        }
        while (order_chunk_kind_.size() + 1u < batch_chunks_.size()) {
            order_chunk_kind_.push_back('?');  // a chunk pushed without a tag
            order_chunk_arg_.push_back(0);
        }
        order_chunk_kind_.push_back(k);
        order_chunk_arg_.push_back(a);
    }

    // item 1: the chunk index of every arm CB pushed this pass. h1464 H4/P5:
    // the legacy non-scal submit path is removed, so this never-filled vector
    // and its cut construction are gone.
    uint64_t                            fence_splits_ = 0;  // compute CSs submitted (1/pass before item 1)
    // item 1 note / item 2 knob: the vendor waits with REGISTER|MESSAGE on
    // every packet of its fence CB; ours are `none` on the msg_longs and `eng`
    // on the fence. ORDER_FENCE_BARRIERS=1 uses eng_msg throughout so a
    // regression can be attributed to the barrier choice.
    cb::barrier                         order_bar_    = cb::barrier::none;
    std::vector<hlthunk_session::cb_at> batch_chunks_;
    // h1331: the indices (into batch_chunks_) of the chunks that BEGIN a round —
    // the standalone wait chunks a partition's op round opens with. A parallel
    // record so hlthunk_session::cb_at (and every chunk's bytes/order) is
    // untouched; scal_pass_submit_chunks turns these into
    // SCAL_PASS_CHUNK_BEGINS_ROUND flags for the merge rounding. The pass's
    // closer is a wait too, but it ENDS a round (it spins on the published
    // words after the publish chunks) and is deliberately not listed here.
    std::vector<uint32_t>               batch_wait_at_;
    // h1326 Item 1: the indices (into batch_chunks_) of the chunks whose CB was
    // built with the vendor icache prefix. Populated ONLY under launch form 5
    // (vendor_init); every other form leaves it empty and pays one bool check
    // per chunk push. scal_pass_submit_chunks turns these into
    // SCAL_PASS_CHUNK_PREFIXED flags so the list-cache key distinguishes the
    // prefix layout; the prepared-pass record stores it for a replay.
    std::vector<uint32_t>               batch_prefixed_at_;
    // h1464 A5: reusable per-pass scratch vectors (capacity retained across
    // passes; cleared before each use). On the scal route `pass_seqs_` is
    // empty (one scal program), and `scal_submit_chunks_` is the chunk array
    // handed to scal_tpc_pass_submit every pass, including L10 replays.
    std::vector<scal_pass_chunk>        scal_submit_chunks_;
    std::vector<uint64_t>               pass_seqs_;
    std::vector<uint32_t>               closer_widx_;
    // h1464 A3: wait-fold capture vectors (indexed by partition) and the
    // wait+op merged chunk buffer, reused across launches.
    std::vector<std::vector<uint8_t>>   wait_by_part_;
    std::vector<uint64_t>               wait_key_by_part_;
    std::vector<uint8_t>                wait_prefixed_by_part_;
    std::vector<uint8_t>                merged_cb_;
    // h1464 A11: reusable per-launch partition scratch.
    std::vector<partition>              part_list_;
    // h1464 A6: per-list-slot cache pointers resolved once per launcher.
    scal_list_cache *                   list_cache_slots_[2]    = { nullptr, nullptr };
    bool *                              list_cache_engaged_ptr_ = &scal_list_cache_engaged();
    hlthunk_session::staging_buffer     batch_stage_{};
    hlthunk_session::staging_buffer     zero_buf_{};  // persistent zero page
    bool                                zero_ready_ = false;

    // Dependency tracking for the pass. "Wait for the previous op" is not
    // enough: inside one split the q/k/v GEMVs all read the norm from several
    // ops earlier, so each op must wait on its actual writers. The launcher
    // sees every operand view, so record each op's written ranges and look the
    // next op's inputs up by range containment (covers views/offsets).
    struct batch_op_rec {
        uint32_t              parts;      // partitions (= mailbox words) of the op
        uint64_t              slots;      // its mailbox slot base
        std::vector<uint32_t> qids;       // each partition's queue (where its signal goes)
        bool                  published;  // signal chunks pushed (first consumer)
    };

    struct batch_writer {
        uint64_t lo, hi;  // written byte range
        uint32_t op;      // pass-local op index
        // h150: false for the input ranges batch_war_ records. A later
        // consumer's *input* needs a RAW edge to actual writers only; a
        // consumer's *output* still needs WAR/WAW against readers too.
        bool     wrote;
    };

    std::vector<batch_op_rec>                        batch_op_recs_;
    std::vector<batch_writer>                        batch_writers_;
    // deps each queue has already waited on this pass (see the wait emission
    // in launch(): a satisfied word stays satisfied until the ring re-zero)
    // h1463 P12: the inner container is membership-only (count / insert, no
    // ordered iteration), so it is an unordered_set.
    std::unordered_map<uint32_t, std::unordered_set<uint32_t>> batch_waited_;

    static uint64_t view_bytes(const gaudi_tensor_view & v) {
        // h1394: explicit strides bound the real extent (the dense product of
        // the dims underestimates padded or token-strided views); the pure
        // helper lives beside the descriptor so the host test pins it.
        return gaudi_view_span_bytes(v);
    }

    // h38 item 0: dump every built partition CB, in BOTH carriers, so the
    // per-op and batch images of the same launch can be diffed byte for byte.
    // The pass-image dump (GGML_GAUDI_IMG_DUMP) only exists in batch mode and
    // only carries what the arena appended, which cannot answer "is the pair's
    // CB different per-op vs batch" -- the question that decides whether the
    // shipped Q8_0 pair is exposed too.
    //
    //   GGML_GAUDI_CB_DUMP=<dir>            write <seq>_<kernel>_p<part>.{bin,txt}
    //   GGML_GAUDI_CB_DUMP_KERNEL=<substr>  only kernels whose name contains it
    //   GGML_GAUDI_CB_DUMP_MAX=<n>          stop after n CBs (default 2048)
    //
    // The .txt sidecar is the classification key: every differing word in the
    // .bin is (i) mailbox, (ii) SO slot, (iii) publish/carry, or (iv) anything
    // else -- the plan's item-0 gate.
    void cb_dump(const char *                kernel,
                 uint32_t                    part,
                 uint32_t                    parts,
                 uint32_t                    qid,
                 const uint8_t *             cb,
                 uint32_t                    cb_size,
                 const tpc::desc &           pd,
                 uint32_t                    records,
                 uint32_t                    n_inputs,
                 uint32_t                    n_outputs,
                 const tpc::program_layout & lay,
                 uint64_t                    pub_va,
                 uint64_t                    carry) {
        const char * dir = cb_dump_dir_;
        if (dir == nullptr) {
            return;
        }
        if (cb_dump_filter_ != nullptr && strstr(kernel, cb_dump_filter_) == nullptr) {
            return;
        }
        if (cb_dump_n_ >= cb_dump_max_) {
            return;
        }
        const uint64_t seq = cb_dump_n_++;
        char           path[768];
        snprintf(path, sizeof(path), "%s/%06llu_%s_p%u.bin", dir, (unsigned long long) seq, kernel, part);
        if (FILE * f = fopen(path, "wb")) {
            fwrite(cb, 1, cb_size, f);
            fclose(f);
        }
        snprintf(path, sizeof(path), "%s/%06llu_%s_p%u.txt", dir, (unsigned long long) seq, kernel, part);
        if (FILE * m = fopen(path, "w")) {
            fprintf(m, "seq %llu\nmode %s\nkernel %s\npart %u parts %u qid %u\ncb_size %u\n", (unsigned long long) seq,
                    batch_ ? "batch" : "perop", kernel, part, parts, qid, cb_size);
            fprintf(m, "records %u n_inputs %u n_outputs %u\n", records, n_inputs, n_outputs);
            fprintf(m, "so_addr 0x%x tid_base %u tid_size %u\n", pd.so.addr, pd.k.tid[0][0], pd.k.tid[0][1]);
            fprintf(m, "pub_va 0x%llx carry 0x%llx\n", (unsigned long long) pub_va, (unsigned long long) carry);
            // where those words and each tensor record sit in THIS cb
            fprintf(m, "off_so %u off_tid_base %u off_tid_size %u off_pub %u\n", lay.at(tpc::program_layout::so_addr),
                    lay.at(tpc::program_layout::tid0_base), lay.at(tpc::program_layout::tid0_size),
                    records > n_inputs + n_outputs ? lay.at(tpc::program_layout::tensor_off(n_inputs + n_outputs + 2)) :
                                                     0u);
            for (uint32_t t = 0; t < records; t++) {
                const tpc::tensor_desc & td = pd.tensors[t];
                fprintf(m, "t%u %016llx config 0x%05x dims %u %u %u %u %u\n", t,
                        (unsigned long long) td.base_addr_lo | ((unsigned long long) td.base_addr_hi << 32), td.config,
                        td.dim[0][0], td.dim[1][0], td.dim[2][0], td.dim[3][0], td.dim[4][0]);
            }
            fclose(m);
        }
    }

    uint32_t batch_so_next_[4] = { 0, 0, 0, 0 };  // per-pass SO slots

    // h1317 Item 8b: dump a signal chunk's command buffer (the tail signals, the
    // closer signal, the witness chunks). Same directory as the op-CB dump;
    // filename <seq>_signal_q<qid>_<n>.bin, where seq is the shared dump counter
    // (so it orders against the op dumps) and n is a per-launcher signal-chunk
    // counter. Logs one line with the pass index, qid, word VA, byte size, and
    // where the chunk landed in the arena/image (offset relative to the recipe
    // base the scal pass reports). No-op when GGML_GAUDI_CB_DUMP is off.
    void cb_dump_signal(uint32_t        qid,
                        uint64_t        word_va,
                        const uint8_t * cb,
                        uint32_t        cb_size,
                        uint64_t        cb_va,
                        uint32_t        arena_size) {
        const char * dir = cb_dump_dir_;
        if (dir == nullptr || cb_dump_n_ >= cb_dump_max_) {
            return;
        }
        const uint64_t seq = cb_dump_n_++;
        const uint64_t n   = cb_dump_signal_n_++;
        char           path[768];
        snprintf(path, sizeof(path), "%s/%06llu_signal_q%u_%llu.bin", dir, (unsigned long long) seq, qid,
                 (unsigned long long) n);
        if (FILE * f = fopen(path, "wb")) {
            fwrite(cb, 1, cb_size, f);
            fclose(f);
        }
        const uint64_t base = img_arena_ ? arena_sram_va_ : batch_pass_sram_;
        const uint64_t off  = cb_va >= base ? cb_va - base : 0;
        GGML_LOG_INFO(
            "ggml-gaudi: cb-dump signal pass=%llu qid=%u word=0x%llx cb=%uB "
            "arena_va=0x%llx arena_off=%llu arena_size=%u seq=%llu file=%s\n",
            (unsigned long long) batch_passes_, qid, (unsigned long long) word_va, cb_size, (unsigned long long) cb_va,
            (unsigned long long) off, arena_size, (unsigned long long) seq, path);
    }

    // h38 item 0: per-CB dump (both carriers). Pointers into the environment,
    // which outlives the launcher.
    const char * cb_dump_dir_      = nullptr;  // GGML_GAUDI_CB_DUMP
    const char * cb_dump_filter_   = nullptr;  // GGML_GAUDI_CB_DUMP_KERNEL
    uint64_t     cb_dump_max_      = 2048;     // GGML_GAUDI_CB_DUMP_MAX
    uint64_t     cb_dump_n_        = 0;
    uint64_t     cb_dump_signal_n_ = 0;        // h1317 Item 8b: signal-chunk dump counter

    // The SM's SO object pool holds 437 objects on this part, and a slot index
    // past it trips its overflow/underflow check, which RESETS the device
    // (`SM1_AXI_ERROR_RESPONSE ... SOB ID 0x1B6`, 2026-10-30). A pass is capped
    // at the pass chunk cap (<= 512), so the per-pass counters cannot reach 437 by
    // themselves -- if one ever does, something else is drawing from the same
    // pool and we want its name instead of a reset. Budget below the pool size
    // and refuse the launch rather than corrupt the pool.
    static constexpr uint32_t so_slots_max = 384;

    // Returns the next SO slot for this dcore. False means "budget exceeded":
    // the caller must abandon the launch (a bad address would reset the card).
    bool next_so_slot(uint32_t dcore, uint32_t & slot) {
        uint32_t & counter = batch_so_next_[dcore < 4 ? dcore : 0];
        slot               = counter++;
        if (slot >= so_slots_max) {
            GGML_LOG_ERROR(
                "ggml-gaudi: SO slot %u on dcore %u is past the %u-slot budget; "
                "refusing the launch instead of corrupting the SM's SO pool\n",
                slot, dcore < 4 ? dcore : 0, so_slots_max);
            return false;
        }
        return true;
    }

    // 8 MiB of CB image fits ~1000 chunks; 512 ops/pass is a soft cap (a pass
    // that overflows flushes mid-graph, which is still correct).
    static constexpr uint32_t batch_sram_max           = 8u << 20;
    static constexpr uint32_t batch_max_ops            = 512;
    // The driver's per-CS limit is 512 chunks ("Number of chunks can NOT be
    // larger than 512", habanalabs dmesg) and it rejects the ioctl with EINVAL
    // rather than truncating — a 755-chunk pass in a fused test graph did
    // exactly that. A flush mid-graph is always correct, it only costs a
    // submit + wait; GGML_GAUDI_BATCH_CHUNKS sizes the pass (default half the
    // limit, which keeps a wide margin against the driver's check).
    static constexpr uint32_t batch_max_chunks_default = 256;
    uint32_t                  batch_max_chunks_        = batch_max_chunks_default;
    // h1358: the decode-only op-count cut (GGML_GAUDI_BATCH_CUT_OPS). A pass
    // that already holds this many dispatches is flushed before the next
    // single-token launch is added. Default ON since h1385 at 7; exactly "0"
    // opts out (the same-binary OFF arm). h1361: only on a small announced
    // graph (decode_small_graph(); see the cut site).
    static constexpr uint32_t batch_cut_ops_default      = 7;
    uint32_t                  batch_cut_ops_             = batch_cut_ops_default;
    // h1452: GGML_GAUDI_BATCH_CUT_TAIL_MERGE (default ON, "0" off), copied from
    // backend_knobs in the constructor. With it ON the op-count cut is skipped
    // when the burst has at most two launches left (cut_tail_merge_skip).
    bool                      batch_cut_tail_merge_       = true;
    // h1452: the op-count cut's per-graph exemption, reset at graph_begin() and
    // set by a merged route-C MoE dispatch (exempt_graph_from_op_cut()).
    bool                      cut_exempt_graph_           = false;
    // h1452: the graph loop's per-node tail-merge lookahead (consumed by the
    // next launch()) and the burst's one-time skip decision (cleared at a pass
    // flush and at graph_begin()).
    uint32_t                  cut_tail_launches_          = 0;
    bool                      cut_tail_certain_           = false;
    bool                      cut_tail_merged_            = false;
    // per-op scratch slices (see scratch()); 32 covers a whole layer's GEMVs
    static constexpr uint64_t batch_scratch_slices     = 32;
    static constexpr uint32_t batch_max_slots          = 24;
    static constexpr uint32_t batch_ring_max           = 16;
    uint32_t                  batch_ring               = 16;  // GGML_GAUDI_BATCH_RING
    uint32_t                  img_slot_                = 64;  // GGML_GAUDI_IMG_SLOT

    // ---- S13-B/S21: durable, content-addressed CB arena (GGML_GAUDI_IMG_ARENA) ----
    //
    // The pass image is byte-identical across passes except for a handful of
    // words (the mailbox ring position, the SO slot counter, and — on the 1B —
    // nothing else), so re-staging ~420 KB/pass is pure waste: the card pays
    // ~80-90 us/pass for it (h26 probe: 256x the bytes costs 31 % of 1B decode).
    // Two changes make the bytes durable:
    //
    //   * ring-free completion: the mailbox is indexed by (op-in-pass,
    //     partition) with no ring position, and "done" becomes a per-pass
    //     SEQUENCE (producers write `seq`, consumers wait for `>= seq`). Words
    //     are never cleared, so the 16-pass ring-clear DMA is gone too, and the
    //     mailbox address in every CB is a session constant.
    //   * an append-only SRAM arena: every CB/data block is written once, keyed
    //     by a hash of its bytes. A pass reuses the resident copy when the same
    //     bytes recur and stages only the suffix appended since the last flush.
    //
    // Ordering is the S11 lesson: the arena never rewrites a resident slot
    // while a pass can still read it. A full arena is reset only after EVERY
    // pending pass has been retired (batch_wait_all), which is the same point
    // the old image was free to overwrite.
    bool     img_arena_        = true;  // GGML_GAUDI_IMG_ARENA=0 -> the per-pass image
    // h850: GGML_GAUDI_BATCH_RING_WORDS=1 -> the mailbox words get their own
    // per-pass slot (batch_ring_pos_ honored) even under img_arena_. The arena
    // normally keeps ONE flat word region (pass N+1's op K aliases pass N's op
    // K); this restores the pre-S13-B ring without touching the SRAM image —
    // the mailbox is a separate host-DRAM allocation.
    bool     batch_ring_words_ = false;
    bool     arena_ready_      = false;
    uint64_t arena_sram_va_    = 0;  // SRAM base of the arena
    uint32_t arena_bytes_      = 0;  // its size
    uint32_t arena_used_       = 0;  // host mirror high-water mark == bytes in SRAM
    uint32_t arena_staged_     = 0;  // bytes already uploaded
    uint32_t arena_pass0_      = 0;  // arena_used_ when this pass started

    struct arena_slot {
        uint32_t off;  // byte offset in the arena
        uint32_t len;  // block length (pad to 64 B between blocks)
    };

    std::unordered_map<uint64_t, arena_slot> arena_;  // content key -> resident block
    uint64_t arena_key_collisions_ = 0;               // h38: key hits whose bytes differed (appended instead)

    // h862: the programme's identity. Everything build_program() reads out of
    // the descriptor -- the bound tensor records, the SO object and the
    // non-tensor record -- packed contiguously so a hit is one memcmp. nt is
    // kept so the compare covers only the slots this launch bound.
    //
    // h1414: the build inputs beyond the descriptor that also shape the bytes:
    // the vendor_init prefix decision, the resolved launch form and op tpc_cmd,
    // the fence packet(s) the CB heads with (up to two, in emission order:
    // cast-chain id 2 then widen id 3; production dec 1 / target 1), the
    // msg_long publish flag and the LUT bases (null = the 8 LUT WReg32s are
    // omitted). Every one of them is compared on a hit, so a hit can only
    // return bytes built with the same prefix state, head(s), publish form and
    // LUTs; the hash folds them in so a differing variant is normally a
    // different bucket already.
    struct cb_key_rec {
        uint32_t                nt    = 0;
        uint8_t                 prefix_state = 0;  // 1 = program carries the prefetch prefix
        uint8_t                 launch_form  = 0;  // tpc_launch_form().form (0..5)
        uint8_t                 tpc_cmd      = 0;  // resolved op tpc_cmd value (0x1F/0x0F)
        uint8_t                 fence_n      = 0;  // 0..2 heads, in emission order
        uint8_t                 fence_id[2]  = { 0, 0 };
        uint8_t                 fence_dec[2] = { 0, 0 };
        uint8_t                 fence_target[2] = { 0, 0 };
        uint8_t                 msg_long_flag = 0;
        uint8_t                 has_lut       = 0;
        uint64_t                lut[4]        = { 0, 0, 0, 0 };
        static constexpr size_t meta_bytes    = 48;  // the variant fields' footprint
        // 16 is tpc::desc's tensor array; key_nt can be n_tensors + 3 (<= 15)
        static constexpr size_t slots = sizeof(tpc::desc::tensors) / sizeof(tpc::tensor_desc);
        // no initializer on purpose: build() fills the used prefix and the
        // compare only reads bytes(), so zeroing 1.5 KiB per launch (including
        // every launch on the shipped, cache-off path) would be pure waste
        uint8_t b[slots * sizeof(tpc::tensor_desc) + sizeof(tpc::sync_object) + sizeof(tpc::non_tensor_desc)];

        void build(const tpc::desc & d, uint32_t n) {
            nt              = n > (uint32_t) slots ? (uint32_t) slots : n;
            const size_t tb = (size_t) n * sizeof(tpc::tensor_desc);
            memcpy(b, d.tensors, tb);
            memcpy(b + tb, &d.so, sizeof(d.so) + sizeof(d.k));
        }

        void set_variant(uint8_t prefix, uint8_t form, uint8_t cmd, uint8_t head_n, const uint8_t ids[2],
                         const uint8_t decs[2], const uint8_t targets[2], bool msg_long_in, const uint64_t * luts) {
            prefix_state  = prefix;
            launch_form   = form;
            tpc_cmd       = cmd;
            fence_n       = head_n;
            msg_long_flag = msg_long_in ? 1u : 0u;
            has_lut       = luts != nullptr ? 1u : 0u;
            for (int i = 0; i < 2; i++) {
                fence_id[i]     = i < (int) head_n ? ids[i] : 0;
                fence_dec[i]    = i < (int) head_n ? decs[i] : 0;
                fence_target[i] = i < (int) head_n ? targets[i] : 0;
            }
            for (int i = 0; i < 4; i++) {
                lut[i] = luts != nullptr ? luts[i] : 0;
            }
        }

        size_t desc_bytes() const {
            return (size_t) nt * sizeof(tpc::tensor_desc) + sizeof(tpc::sync_object) + sizeof(tpc::non_tensor_desc);
        }

        size_t bytes() const { return meta_bytes + desc_bytes(); }

        bool operator==(const cb_key_rec & o) const {
            return nt == o.nt && prefix_state == o.prefix_state && launch_form == o.launch_form &&
                   tpc_cmd == o.tpc_cmd && fence_n == o.fence_n && msg_long_flag == o.msg_long_flag &&
                   has_lut == o.has_lut && memcmp(fence_id, o.fence_id, sizeof(fence_id)) == 0 &&
                   memcmp(fence_dec, o.fence_dec, sizeof(fence_dec)) == 0 &&
                   memcmp(fence_target, o.fence_target, sizeof(fence_target)) == 0 &&
                   memcmp(lut, o.lut, sizeof(lut)) == 0 && memcmp(b, o.b, desc_bytes()) == 0;
        }

        // the key: FNV-1a over the kernel VA, the LUT bases, the variant fields
        // and each bound operand's address. Deliberately not injective -- see
        // the call site.
        uint64_t hash(uint64_t kernel_va, const uint64_t * lut_ptr, bool msg_long) const {
            uint64_t h   = 0xcbf29ce484222325ull;
            auto     eat = [&h](uint64_t v) {
                h = (h ^ v) * 0x100000001b3ull;
            };
            eat(kernel_va);
            eat(msg_long ? 1u : 0u);
            eat(((uint64_t) prefix_state) | ((uint64_t) launch_form << 8) | ((uint64_t) tpc_cmd << 16) |
                ((uint64_t) fence_n << 24) | ((uint64_t) msg_long_flag << 28) | ((uint64_t) has_lut << 29) |
                ((uint64_t) fence_id[0] << 32) | ((uint64_t) fence_id[1] << 40) |
                ((uint64_t) fence_dec[0] << 48) | ((uint64_t) fence_dec[1] << 56));
            eat(((uint64_t) fence_target[0]) | ((uint64_t) fence_target[1] << 8));
            for (int i = 0; i < 4; i++) {
                eat(lut_ptr != nullptr ? lut_ptr[i] : 0);
                eat(lut[i]);
            }
            for (uint32_t i = 0; i < nt; i++) {
                tpc::tensor_desc t;
                memcpy(&t, b + (size_t) i * sizeof(tpc::tensor_desc), sizeof(t));
                eat(((uint64_t) t.base_addr_hi << 32) | t.base_addr_lo);
            }
            return h;
        }
    };

    // h162 item 1: the build-skip cache. build_program() is emitted per launch
    // (~9.5 us/call, 342 calls per decode token), and across decode tokens the
    // descriptor is byte-identical, so the emitted CB is the same bytes every
    // time. A hit is verified against the stored record: a collision is a miss,
    // never a wrong CB (the h38 rule). Stores the post-align bytes, the layout
    // and the publish offset. ON by default; GGML_GAUDI_BUILD_CACHE=0 opts out.
    struct built_cb {
        cb_key_rec           key;
        std::vector<uint8_t> bytes;
        tpc::program_layout  lay;
        uint32_t             msg_pub_off;
    };

    std::unordered_map<uint64_t, std::vector<built_cb>> build_cache_;
    uint64_t                                            build_cache_hits_      = 0;
    uint64_t                                            build_cache_misses_    = 0;
    uint64_t                                            build_cache_clears_    = 0;
    bool                                                build_cache_announced_ = false;

    uint64_t                        arena_seed_     = 0;  // h34: GGML_GAUDI_ARENA_SEED (collision probe)
    uint64_t                        arena_hits_     = 0;
    uint64_t                        arena_misses_   = 0;
    uint64_t                        arena_resets_   = 0;
    uint64_t                        arena_staged_b_ = 0;  // total bytes staged through the arena
    // the per-pass sequence word: host memory mapped into the device MMU once,
    // so the host updates it with a plain store (no DMA per pass)
    hlthunk_session::staging_buffer args_page_{};
    bool                            args_ready_          = false;
    int32_t                         batch_seq_           = 0;  // sequence of the last COMMITTED pass (pass 1 = 1)
    // what producers publish and consumers wait on: the args page (arena) or
    // the constant-1 word (the pre-S13-B ring image)
    uint64_t                        batch_wait_va_       = 0;
    // h1317 Item 6: GGML_GAUDI_BATCH_SEQ_DEVICE keeps that sequence word in a
    // 64-byte scal hbm_shared buffer instead of the host-mapped args page, so
    // it is written by the session's scal copy transport (a DMA) rather than a
    // plain host store. Off (unset/empty/exactly "0") leaves batch_wait_va_ on
    // the args page and the memcpy byte-identical.
    bool                            batch_seq_device_    = false;
    void *                          batch_seq_scal_buff_ = nullptr;  // the hbm_shared handle (freed with the session)
    uint64_t                        batch_seq_va_        = 0;        // ... and its device VA (batch_wait_va_ when on)

    // h38 is why every content key in this file is a CANDIDATE, not a verdict:
    // the old final fold was `h0 ^= h1 + (h2 << 13) + (h3 >> 7)`, which drops
    // the top 13 bits of h2 and the low 7 of h3 — enough for two real templates
    // to collide. The D4-Q4_0 pair's CBs differ only in the four weight-plane
    // address words (deltas of 0x90000000 from the allocation layout); those
    // landed in the h2/h3 lanes and cancelled exactly, so one layer silently
    // executed another layer's command buffer (22/129 failing pairs, moving
    // with the layout). The fix that shipped then was a stronger hash plus a
    // byte compare on every hit. The compare is the part that matters: it is
    // why a weak key can only cost a miss.
    //
    // h862: so the hash itself is now a plain FNV-1a over 64-bit words.
    // Content keys here are always verified by the caller (arena_push_keyed's
    // memcmp, built_cb::key), and at these lengths the four-lane mix plus its
    // avalanche finalizer bought nothing over this ~10 lines.
    static uint64_t arena_hash(const void * p, size_t n) {
        const uint8_t * b = static_cast<const uint8_t *>(p);
        uint64_t        h = 0xcbf29ce484222325ull;
        size_t          i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w = 0;
            memcpy(&w, b + i, 8);
            h = (h ^ w) * 0x100000001b3ull;
        }
        for (; i < n; i++) {
            h = (h ^ b[i]) * 0x100000001b3ull;
        }
        return h;
    }

    // fold one more word into a key (the per-partition patch values)
    static uint64_t arena_mix(uint64_t h, uint64_t v) {
        h ^= v * 0x9E3779B97F4A7C15ull;
        h *= 0xff51afd7ed558ccdull;
        return h ^ (h >> 29);
    }

    // S25(a) shipped on; GGML_GAUDI_ARENA_KEY=cb restores the pre-h39 key (the
    // finished CB's bytes) so the build bucket has a same-binary A/B.
    inline static const bool arena_key_desc_on = [] {
        const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ARENA_KEY");
        return v == nullptr || v[0] == '\0' || strcmp(v, "cb") != 0;
    }();

    // h162 item 1: the build-skip cache. h1414: DEFAULT ON — the knob follows
    // the project's opt-out convention (unset / empty / anything but the
    // literal "0" = ON; exactly "0" = OFF) and is read ONCE here; production
    // copies the static into build_cache_enabled_ and never reads the
    // environment on a launch path.
    inline static const bool build_cache_on = [] {
        return ggml::gaudi::build_cache_knob_on(ggml::gaudi::knob_getenv("GGML_GAUDI_BUILD_CACHE"));
    }();
    // Bounds: a full-F8 MoE token issues ~4,800 distinct launches (120 ops x 40)
    // and the Q4 op ~1,920 (120 ops x 16 launches: 8 experts x 2). 16,384 gives
    // 3.4x / 8.5x headroom. Host RAM: the record is a 1,552 B key + a typical
    // 1,664 B CB (+8 B fence head when fenced) + vector/map/allocator overhead
    // ~= 3.4 KiB/entry, so ~55 MiB at the bound (and ~16 MiB for one full-F8
    // token). The map can grow past one token's set when expert routing rotates
    // (distinct (op, expert) pairs accumulate; ~76,800 for 120 ops x 128 experts
    // x 5 launches) or when per-step addresses move (activations/KV views), so
    // the bound stays: reaching it clears the whole map (safe, misses rebuild).
    static constexpr uint32_t build_cache_max_entries_default = 16384;
    bool                      build_cache_enabled_            = build_cache_on;
    uint32_t                  build_cache_max_entries_        = build_cache_max_entries_default;
    // h1414 TEST ONLY hook (set_per_engine_prefix_for_test): run the
    // vendor_init per-engine prefix tracking without a batch pass. False in
    // production; see per_engine_prefix_active().
    bool                      per_engine_prefix_test_         = false;

    // h1414: the per-engine prefix tracking is a batch-pass rule in production
    // (vendor_init, form 5). The test override lets a non-batch host test on
    // the SRAM-less CI stub exercise the same launcher path.
    bool per_engine_prefix_active() const { return (batch_ || per_engine_prefix_test_) && launch_form_ == 5; }

    // L10: the prepared-pass cache is default ON (h1459, not_zero form: unset,
    // empty and any value but exactly "0" are ON; exactly "0" is the same-binary
    // opt-out). Unlike the build cache it is not a per-op CB dedup — the arena
    // already does that — it is the per-graph pass PLAN: on a hit the launcher
    // skips the whole node loop and the l_pre build and submits the chunk list
    // the previous token produced. See decode-optimizations.md §L10 and
    // pass_cache_replay() below.
    inline static const bool pass_cache_on_ = [] {
        return ggml::gaudi::pass_cache_knob_on(ggml::gaudi::knob_getenv("GGML_GAUDI_PASS_CACHE"));
    }();
    // h1294: let the prepared pass coexist with the word-drain wait by carrying
    // each pass's published word list through store and replay. ON unless set:
    // unset and empty are on (the word wait's default), only the literal "0" is
    // off. With it off, pass_cache_on() still refuses a word-wait replay
    // exactly as before.
    inline static const bool pass_cache_words_on_ = [] {
        const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_PASS_CACHE_WORDS");
        return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
    }();
    // the caps (word list, per-key, key count, total records) live in
    // prepared_pass_table: they are part of the store rule, which is kept once.

    // S25(a) safety falsifier: GGML_GAUDI_ARENA_KEY_BITS=8 truncates every key
    // to 8 bits, so hits become common and almost all of them WRONG. Output
    // must stay bit-identical (arena_push_keyed's byte compare rejects the bad
    // hits and appends), which is what proves the memcmp is really on the path.
    inline static const uint32_t arena_key_bits = [] {
        const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_ARENA_KEY_BITS");
        const long   n = v != nullptr && v[0] != '\0' ? strtol(v, nullptr, 0) : 64;
        return (uint32_t) (n <= 0 ? 64 : (n > 64 ? 64 : n));
    }();

    // S25(a): the pre-build content key. Everything build_program emits comes
    // from (kernel VA, LUT bases, the two packet flags, the descriptor), so
    // this covers the CB without hashing its ~1.5-1.9 KiB. Per tensor record it
    // takes the address, the declared size and stride of every dimension, the
    // element/valid-dim config and the padding stride; stride-only differences
    // between two otherwise identical ops are what it would under-discriminate,
    // and those cost a miss (arena_push_keyed's byte compare), not a bad CB.
    static uint64_t arena_key_desc(const tpc::desc & d,
                                   uint32_t          nt_used,
                                   uint64_t          kernel_va,
                                   const uint64_t *  lut,
                                   bool              op_delay) {
        uint64_t h = arena_mix(0x9E3779B97F4A7C15ull, kernel_va);
        h          = arena_mix(h, op_delay ? 1u : 0u);
        if (lut != nullptr) {
            for (int i = 0; i < 4; i++) {
                h = arena_mix(h, lut[i]);
            }
        }
        h = arena_mix(h, ((uint64_t) d.k.kernel_config << 32) | d.k.kernel_id);
        for (int i = 0; i < 5; i++) {
            h = arena_mix(h, ((uint64_t) d.k.tid[i][0] << 32) | d.k.tid[i][1]);
        }
        h = arena_mix(h, ((uint64_t) d.so.message << 32) | d.so.addr);
        for (uint32_t i = 0; i < nt_used && i < 16; i++) {
            const tpc::tensor_desc & t = d.tensors[i];
            h                          = arena_mix(h, (uint64_t) t.base_addr_lo | ((uint64_t) t.base_addr_hi << 32));
            for (int k = 0; k < 5; k++) {
                h = arena_mix(h, ((uint64_t) t.dim[k][0] << 32) | t.dim[k][1]);
            }
            h = arena_mix(h, ((uint64_t) t.config << 32) | t.pref_stride);
            h = arena_mix(h, (uint64_t) t.padding_value);
        }
        return h;
    }

    // worst case an op can append to the arena: one CB per partition, one
    // signal chunk per partition and one wait chunk per queue, plus the
    // dependency index blocks (all bounded by the pass caps)
    //
    // h1089b measured this bound as NOT the submission binder: the card's SRAM
    // is 48 MiB (not the 1 MiB the CI stub reports), so the arena holds ~50
    // passes and shrinking the reservation to 8 KiB/op changed the flush count
    // by exactly zero -- 77,393 flushes for 193 tokens in all three arms, tg
    // identical to 0.15 %. The binder is `end_graph()`'s flush: one CS per
    // scheduler split (401/GAUDI splits = 401 CS per token). Keep the bound.
    static uint32_t arena_op_bytes(uint32_t parts) { return parts * 0x2000u + 8u * 0x2000u + (64u << 10); }

    // Forget the arena's contents. The only moment a resident CB may be
    // overwritten is when no pass can still read it, so this drains EVERY
    // pending pass first (depth 1: the one; depth 2: the queued pass).
    bool arena_reset() {
        // R7: the arena is rewritten from 0, so EVERY pending pass must be
        // retired first (depth 1: the one; depth 2: the one still in flight).
        if (!batch_wait_all()) {
            return false;
        }
        arena_.clear();
        arena_used_   = 0;
        arena_staged_ = 0;
        arena_pass0_  = 0;
        arena_resets_++;
        // L10: every stored chunk VA is an offset into the arena that just
        // restarted at base, so a prepared pass from before the reset would
        // execute whatever block now sits there. Invalidate the whole table —
        // the entries' `gen` check alone would also reject them, this is the
        // invariant spelled out where the VAs move.
        pass_cache_.clear();
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: arena reset %llu (device idle), %llu hits / %llu misses so far\n",
                          (unsigned long long) arena_resets_, (unsigned long long) arena_hits_,
                          (unsigned long long) arena_misses_);
        }
        return true;
    }

    bool ensure_batch() {
        if (batch_ready_) {
            return true;
        }
        const auto & hw = session_->hw_ip();
        // S13 item 2 needs two image regions (the resident one keeps executing
        // while the next pass stages into the other). S13-B's arena is
        // append-only and needs no second region at all: a pass stages only
        // bytes it has never built, which cannot be what the in-flight pass is
        // executing. Fall back to a single region — i.e. no overlap — rather
        // than refusing batch mode.
        if (img_arena_ && hw.sram_base_address != 0) {
            const uint64_t avail = hw.sram_size > 0x40000 ? hw.sram_size - 0x40000 : 0;
            if (avail < (2ull << 20)) {
                GGML_LOG_INFO(
                    "ggml-gaudi: batch: SRAM too small for the CB arena (%llu KiB) — "
                    "per-pass image\n",
                    (unsigned long long) (avail / 1024));
                img_arena_ = false;
            }
        } else if (hw.sram_base_address == 0) {
            img_arena_ = false;
        }
        const uint64_t img_span = img_arena_ ? 0 : (batch_pipe_ ? 2ull * batch_sram_max : (uint64_t) batch_sram_max);
        if (hw.sram_base_address == 0 || hw.sram_size < 0x40000 + img_span) {
            if (batch_pipe_ && hw.sram_base_address != 0 && hw.sram_size >= 0x40000 + batch_sram_max) {
                GGML_LOG_INFO("ggml-gaudi: batch: SRAM holds one pass image, not two — overlap off\n");
                batch_pipe_ = false;
            } else {
                GGML_LOG_ERROR("ggml-gaudi: batch: no SRAM for the pass image (need %u KiB)\n",
                               (uint32_t) ((img_span + 0x40000) / 1024));
                return false;
            }
        }
        batch_sram_va_ = hw.sram_base_address + 0x40000;  // above the per-launch ring
        wait_kernel_   = kernels_->get("wait_so");
        if (wait_kernel_ == nullptr) {
            GGML_LOG_ERROR("ggml-gaudi: batch: wait_so kernel missing\n");
            return false;
        }
        // the merged per-queue waiter (indices, so one chunk covers several
        // deps); missing is not fatal — falls back to the per-dep wait_so
        wait_idx_kernel_ = kernels_->get("wait_idx");
        // h1331: the launch queue's device-advanced sequence word. Loaded only
        // when depth 2 is armed; the engagement gate below downgrades to depth 1
        // if the ELF is missing, rather than failing an unrelated run.
        if (queue_depth_ > 1) {
            seq_advance_kernel_ = kernels_->get("seq_advance");
        }
        // h28 probe A: the empty-bodied twin of wait_idx, selected by the
        // launcher. Only the body differs — descriptor, queue and barrier are
        // the same shape, so the chunk's cost is identical and only the
        // dependency goes. Missing while the knob is on is fatal: a silent
        // fallback would turn the probe back into the shipped carrier.
        if (order_nospin_) {
            wait_nop_kernel_ = kernels_->get("wait_nop");
            if (wait_nop_kernel_ == nullptr) {
                GGML_LOG_ERROR("ggml-gaudi: batch: GGML_GAUDI_ORDER_NOSPIN needs the wait_nop kernel\n");
                return false;
            }
        }
        // the producer-side publish; GGML_GAUDI_BATCH_PUB=msg keeps the old
        // QMAN msg_long form for A/B (see batch_push_publish), =kernel opts
        // into the in-epilogue publish. Signal chunks are the DEFAULT: the
        // epilogue publish was falsified on the card (2026-10-29) — with
        // kernel publish + chunk waits the greedy race script gives a
        // different text on every run, i.e. the word becomes observable
        // before the producer's data is. The signal chunk is a separate
        // kernel launch after the producer retires, and that kernel boundary
        // is what makes the publish safe. Both halves of the in-kernel
        // carrier are therefore unsound, each for its own reason.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_PUB"); v != nullptr && v[0] != '\0') {
            // h29: "behalf" (the default, see below) or "signal" for the old
            // per-partition signal chunks; "msg"/"kernel" are the falsified A/Bs.
            if (strcmp(v, "msg") == 0) {
                batch_pub_tpc_    = false;
                batch_pub_signal_ = true;
                pub_behalf_       = false;
            } else if (strcmp(v, "kernel") == 0) {
                batch_pub_signal_ = false;
                pub_behalf_       = false;
            } else if (strcmp(v, "signal") == 0) {
                pub_behalf_ = false;
            }
        }
        if (batch_ && !batch_noorder_ && pub_behalf_) {
            // the op-kernel half of the carrier; =0 leaves only the wait chunks
            if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_PUB_OP"); v != nullptr && v[0] != '\0') {
                pub_op_ = strcmp(v, "0") != 0;
            }
            // the carrier needs the merged wait chunk (it is what a publish can
            // ride when no op chunk follows on the queue), and it replaces the
            // retired in-kernel pair, so the two are exclusive
            if (wait_idx_kernel_ == nullptr) {
                GGML_LOG_INFO("ggml-gaudi: batch: no wait_idx kernel, keeping signal-chunk publishes\n");
                pub_behalf_ = false;
            }
            if (batch_sync_kernel_ || !batch_pub_signal_) {
                GGML_LOG_INFO("ggml-gaudi: batch: publish-on-behalf replaces the %s carrier\n",
                              batch_sync_kernel_ ? "in-kernel" : "in-epilogue");
                batch_sync_kernel_ = false;
                batch_pub_signal_  = true;
                batch_pub_tpc_     = true;
            }
        }
        if (batch_pub_tpc_) {
            signal_kernel_ = kernels_->get("signal");
            if (signal_kernel_ == nullptr) {
                GGML_LOG_ERROR("ggml-gaudi: batch: signal kernel missing, falling back to msg_long\n");
                batch_pub_tpc_ = false;
            }
        }
        // S13-B publishes a pass sequence, not a constant 1. The in-kernel
        // carrier (sync_gaudi2.h) hard-codes 1 on both halves and is a
        // measurement-only A/B anyway, and a QMAN msg_long is not ordered
        // after the engine retires — so the arena requires the signal chunk.
        if (img_arena_ && batch_sync_kernel_) {
            GGML_LOG_INFO(
                "ggml-gaudi: batch: IMG_ARENA needs the chunk ordering carrier — "
                "ignoring BATCH_SYNC=kernel\n");
            batch_sync_kernel_ = false;
        }
        if (img_arena_ && !batch_pub_tpc_) {
            GGML_LOG_INFO(
                "ggml-gaudi: batch: IMG_ARENA needs the signal-chunk publish — "
                "ignoring BATCH_PUB=msg\n");
            batch_pub_tpc_    = true;
            batch_pub_signal_ = true;
            signal_kernel_    = kernels_->get("signal");
            if (signal_kernel_ == nullptr) {
                GGML_LOG_ERROR("ggml-gaudi: batch: signal kernel missing (IMG_ARENA)\n");
                return false;
            }
        }
        // h667: the pass's wait target. `words` is only expressible when every op
        // partition publishes exactly one word at pass close — publish-on-behalf
        // (the default) guarantees that: the pending word is taken by the next
        // chunk on the queue, and batch_publish_tails() flushes whatever is left
        // as one signal chunk per queue. With the per-partition signal carrier
        // (PUB=signal) a word is only published when a consumer waits on it, so
        // the op count would not be observable — keep the CS wait there rather
        // than add a terminal publish (a second variable this lane does not own).
        // h1301: `words` is the default; unset/empty select it, and only an
        // explicit value that is not `words` keeps the blocking CS wait.
        const char * wait_v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_WAIT");
        batch_wait_words_   = wait_v == nullptr || wait_v[0] == '\0' || strcmp(wait_v, "words") == 0;
        batch_wait_trace_   = env_on("GGML_GAUDI_BATCH_WAIT_TRACE");
        // h861: the publish witness. When the pass word-drain sticks, read each
        // stuck partition's own SO slot (captured in batch_word.so_addr) over the
        // debug path: the TPC writes/increments that SOB when its descriptor
        // completes. An UNCHANGED SOB is strong evidence the chunk never ran
        // (NEVER-EXECUTED); a CHANGED one is the weaker signal — h661 found the
        // in-band SOB increment is NOT ordered after the engine/DMA, so a store
        // may still be unordered even when the SOB moved. Default off: it records
        // nothing, reads nothing, and the wait path is byte-identical.
        // Explicit "0" is OFF (env_on treats "0" as ON); unset/empty is OFF too.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_PUBLISH_WITNESS"); v != nullptr && v[0] != '\0') {
            publish_witness_ = strcmp(v, "0") != 0;
        }
        if (batch_wait_words_ && !(pub_behalf_ && pub_op_ && batch_pub_tpc_)) {
            GGML_LOG_INFO(
                "ggml-gaudi: batch: WAIT=words needs publish-on-behalf with op chunks "
                "(publish-on-behalf %d, op half %d, tpc publish %d); keeping the CS wait\n",
                (int) pub_behalf_, (int) pub_op_, (int) batch_pub_tpc_);
            batch_wait_words_ = false;
        }
        if (batch_wait_words_) {
            GGML_LOG_INFO(
                "ggml-gaudi: batch: pass completion waits on the published words "
                "(one per op partition), trace %d\n",
                (int) batch_wait_trace_);
        }
        // h1297: GGML_GAUDI_MAILBOX_HOST — the word wait reads a host-page done
        // word with a plain CPU load instead of copying the word span on every
        // poll. The per-pass closer (one wait_idx spinning on every published
        // word, then one same-queue signal) writes this pass's sequence into the
        // host page. Default on (only the literal "0" turns it off); when off
        // nothing below is allocated or emitted.
        const char * mailbox_v = ggml::gaudi::knob_getenv("GGML_GAUDI_MAILBOX_HOST");
        batch_mailbox_host_    = mailbox_v == nullptr || mailbox_v[0] == '\0' || strcmp(mailbox_v, "0") != 0;
        if (batch_mailbox_host_ && !batch_wait_words_) {
            GGML_LOG_INFO("ggml-gaudi: batch: MAILBOX_HOST needs BATCH_WAIT=words; ignoring\n");
            batch_mailbox_host_ = false;
        }
        if (batch_mailbox_host_ && !img_arena_) {
            GGML_LOG_INFO("ggml-gaudi: batch: MAILBOX_HOST needs the CB arena (IMG_ARENA); ignoring\n");
            batch_mailbox_host_ = false;
        }
        if (batch_mailbox_host_ && order_nospin_) {
            // the closer is a wait chunk; ORDER_NOSPIN's twin does not wait and
            // would publish the done word before the pass finished.
            GGML_LOG_INFO("ggml-gaudi: batch: MAILBOX_HOST needs a spinning closer (ORDER_NOSPIN off); ignoring\n");
            batch_mailbox_host_ = false;
        }
        if (batch_mailbox_host_ && batch_wait_trace_) {
            // the per-word trace belongs to the copy read; a host wait has none.
            GGML_LOG_INFO("ggml-gaudi: batch: MAILBOX_HOST off under BATCH_WAIT_TRACE (the trace reads words)\n");
            batch_mailbox_host_ = false;
        }
        if (batch_mailbox_host_ && signal_kernel_ == nullptr) {
            GGML_LOG_INFO("ggml-gaudi: batch: MAILBOX_HOST needs the signal kernel; ignoring\n");
            batch_mailbox_host_ = false;
        }
        if (batch_mailbox_host_) {
            GGML_LOG_INFO("ggml-gaudi: batch: word wait reads a host-page completion word\n");
        }
        // h1377: strict opt-in throttle of the timeout clock reads in the word
        // wait loops. Read once here (the backend knob table is loaded once per
        // process), never on the per-pass/per-poll path. OFF prints nothing.
        batch_wait_clock_throttle_ = ggml::gaudi::backend_knobs::instance().wait_clock_throttle();
        if (batch_wait_clock_throttle_) {
            GGML_LOG_INFO("ggml-gaudi: batch: %s wait: timeout clock every %zu polls (GGML_GAUDI_WAIT_CLOCK_THROTTLE)\n",
                          batch_mailbox_host_ ? "mailbox host" : "word",
                          ggml::gaudi::k_wait_clock_throttle_polls);
        }
        // h1317 Item 6: two default-off instruments for the pass-7 stall. Both
        // are presence checks (unset/empty/exactly "0" = OFF, any other
        // non-empty = ON), never env_on (which reads "0" as ON).
        //   BATCH_SEQ_DEVICE: hold the pass sequence in a device buffer written
        //     over the scal copy transport instead of the host-mapped args page.
        //   BATCH_WITNESS: add one signal chunk on the closer's queue that
        //     publishes what a TPC reads from the args page into a spare slot,
        //     then have the host print it after a mailbox miss.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_SEQ_DEVICE"); v != nullptr && v[0] != '\0') {
            batch_seq_device_ = strcmp(v, "0") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_WITNESS"); v != nullptr && v[0] != '\0') {
            batch_witness_ = strcmp(v, "0") != 0;
        }
        // h1317 Item 8: two more default-off instruments for the same pass-7
        // stall, presence checks (unset/empty/exactly "0" = OFF, any other
        // non-empty = ON), never env_on (which reads "0" as ON).
        //   BATCH_SIGNAL_RETRY: the publish chunks built by batch_push_publish
        //     use signal_retry (the read retried while it returns 0) instead of
        //     signal. A missing retry ELF is a named error, never a fallback.
        //   BATCH_WITNESS_PRE: add one signal chunk on the closer's queue,
        //     BEFORE that queue's tail signals, publishing what a TPC reads from
        //     the args page into unused op 0 slot 22; the host prints it after a
        //     mailbox miss. Off adds no chunk and prints nothing.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_SIGNAL_RETRY"); v != nullptr && v[0] != '\0') {
            batch_signal_retry_ = strcmp(v, "0") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_WITNESS_PRE"); v != nullptr && v[0] != '\0') {
            batch_witness_pre_ = strcmp(v, "0") != 0;
        }
        // h1317 Item 14: the same-queue tail witness. One signal_const chunk on
        // the TAIL SIGNAL's queue, immediately after it, word = op 0 slot 22;
        // the host pre-writes slot 22 = 0x5A5A5A5A before each pass and prints
        // it after a miss. Presence check (unset/empty/exactly "0" = OFF).
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_TAIL_WITNESS"); v != nullptr && v[0] != '\0') {
            batch_tail_witness_ = strcmp(v, "0") != 0;
        }
        // h1317 Item 9: two default-off separators for the same stall, presence
        // checks (unset/empty/exactly "0" = OFF), never env_on.
        //   BATCH_SIGNAL_DUAL: the publish chunks built by batch_push_publish
        //     use signal_dual (the shipped read, then the same value stored into
        //     slot 0 AND into op 0 slot 21); the host prints slot 21 after a miss.
        //   BATCH_WAIT_FLUSH: the closer's wait_idx chunk uses wait_idx_flush
        //     (cache_flush before the invalidate that precedes the target read).
        // Both loads sit AFTER their parses (trap 77); a missing ELF is refused.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_SIGNAL_DUAL"); v != nullptr && v[0] != '\0') {
            batch_signal_dual_ = strcmp(v, "0") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_WAIT_FLUSH"); v != nullptr && v[0] != '\0') {
            batch_wait_flush_ = strcmp(v, "0") != 0;
        }
        // h1317 Item 19: the closer wait uses wait_idx_rstpref (Synapse's
        // cache_invalidate(SW_D | SW_RST_D_PREF) in both the target read and the
        // poll loop). Presence check (unset/empty/exactly "0" = OFF); the load
        // sits after this parse (trap 77), and it is mutually exclusive with
        // BATCH_WAIT_FLUSH by name.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_WAIT_RSTPREF"); v != nullptr && v[0] != '\0') {
            batch_wait_rstpref_ = strcmp(v, "0") != 0;
        }
        // h1317 Item 8: load the retry publish ELF only under the knob, and ONLY
        // after GGML_GAUDI_BATCH_SIGNAL_RETRY has been parsed above (the first
        // version sat upstream of the parse, so the knob never turned it on and
        // every publish failed with a null kernel). A missing ELF is refused by
        // name — never a silent fallback to `signal`.
        if (batch_signal_retry_) {
            signal_retry_kernel_ = kernels_->get("signal_retry");
            if (signal_retry_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_SIGNAL_RETRY is set but the "
                    "signal_retry kernel could not be loaded (signal_retry_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO("ggml-gaudi: batch: publish chunks use the signal_retry kernel\n");
        }
        // h1317 Item 9: load each new ELF after its parse. A missing ELF is a
        // named refusal, never a silent fallback.
        if (batch_signal_dual_) {
            signal_dual_kernel_ = kernels_->get("signal_dual");
            if (signal_dual_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_SIGNAL_DUAL is set but the "
                    "signal_dual kernel could not be loaded (signal_dual_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: publish chunks use the signal_dual kernel "
                "(second store into op 0 slot 21)\n");
        }
        if (batch_wait_flush_) {
            wait_idx_flush_kernel_ = kernels_->get("wait_idx_flush");
            if (wait_idx_flush_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_WAIT_FLUSH is set but the "
                    "wait_idx_flush kernel could not be loaded (wait_idx_flush_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: the closer wait uses the wait_idx_flush kernel "
                "(flush before invalidate)\n");
        }
        // h1317 Item 19: load the reset-prefetch wait after its parse; refuse by
        // name when combined with BATCH_WAIT_FLUSH or when the ELF is missing.
        if (batch_wait_rstpref_ && batch_wait_flush_) {
            GGML_LOG_ERROR(
                "ggml-gaudi: batch: GGML_GAUDI_BATCH_WAIT_RSTPREF and GGML_GAUDI_BATCH_WAIT_FLUSH are "
                "mutually exclusive; refusing the pass\n");
            return false;
        }
        if (batch_wait_rstpref_) {
            wait_idx_rstpref_kernel_ = kernels_->get("wait_idx_rstpref");
            if (wait_idx_rstpref_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_WAIT_RSTPREF is set but the "
                    "wait_idx_rstpref kernel could not be loaded (wait_idx_rstpref_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: the closer wait uses the wait_idx_rstpref kernel "
                "(cache_invalidate(SW_D | SW_RST_D_PREF) before the target read and every poll)\n");
        }
        // h1317 Item 10: the const-flag protocol and the sentinel publish. Both
        // are presence checks (unset / empty / exactly "0" = OFF), never env_on,
        // and both parses sit BEFORE their ELF loads (trap 77).
        //   BATCH_PUBLISH_CONST: take the sequence read off the device ordering
        //     path. Every publish chunk that writes a MAILBOX word uses
        //     signal_const (no load; stores 1); every wait_idx uses
        //     wait_idx_const (no target read; compares >= 1). The closer signal
        //     (its word is the host mirror page) keeps the shipped `signal`,
        //     because the host waits on that page for the pass sequence. Before
        //     each pass the host zeroes the mailbox's first 16 words with a
        //     completion-waited scal h2d, so a stale 1 from the previous pass
        //     cannot satisfy the closer wait early.
        //   BATCH_SIGNAL_SENTINEL: the publish chunks use signal_sentinel (the
        //     shipped load, the value into `word` and op 0 slot 21, then the
        //     constant 0x5A5A5A5A into op 0 slot 20). After a miss the host
        //     prints slot 20 as `witness-sentinel`.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_PUBLISH_CONST"); v != nullptr && v[0] != '\0') {
            batch_publish_const_ = strcmp(v, "0") != 0;
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_SIGNAL_SENTINEL");
            v != nullptr && v[0] != '\0') {
            batch_signal_sentinel_ = strcmp(v, "0") != 0;
        }
        // h1317 Item 11: the self-witnessing publish — the shipped read, the
        // store into the word, then invalidate + read the word back and copy
        // what was read into op 0 slot 21. Presence check (unset/empty/exactly
        // "0" = OFF). The load sits AFTER this parse (trap 77); a missing ELF is
        // a named refusal, never a silent fallback.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS");
            v != nullptr && v[0] != '\0') {
            batch_signal_selfwitness_ = strcmp(v, "0") != 0;
        }
        if (batch_publish_const_) {
            signal_const_kernel_ = kernels_->get("signal_const");
            if (signal_const_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_PUBLISH_CONST is set but the "
                    "signal_const kernel could not be loaded (signal_const_gaudi2.o)\n");
                return false;
            }
            wait_idx_const_kernel_ = kernels_->get("wait_idx_const");
            if (wait_idx_const_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_PUBLISH_CONST is set but the "
                    "wait_idx_const kernel could not be loaded (wait_idx_const_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: publish protocol CONSTANT FLAG — mailbox-word publishes use "
                "signal_const (store 1, no load), waits use wait_idx_const (compare >= 1, no target "
                "read), the closer signal keeps `signal` for the host page, and the mailbox's first "
                "16 words are zeroed by a completion-waited scal h2d before each pass "
                "(GGML_GAUDI_BATCH_PUBLISH_CONST)\n");
        }
        if (batch_signal_sentinel_) {
            signal_sentinel_kernel_ = kernels_->get("signal_sentinel");
            if (signal_sentinel_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_SIGNAL_SENTINEL is set but the "
                    "signal_sentinel kernel could not be loaded (signal_sentinel_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: publish chunks use the signal_sentinel kernel "
                "(value into slot 0 and op 0 slot 21, 0x5A5A5A5A into op 0 slot 20)\n");
        }
        // h1317 Item 11: the two combined-selection ELFs, loaded after BOTH of
        // their parses (trap 77). A missing ELF is a named refusal.
        //   PUBLISH_CONST + WAIT_FLUSH: the closer wait needs the const
        //     protocol's dropped target read AND the flush before its
        //     invalidate; wait_idx_const_flush does both and takes precedence
        //     for the closer wait in batch_push_wait_idx.
        //   SIGNAL_SELFWITNESS: the publish chunk that reads its own store back
        //     into op 0 slot 21 (the self-witness).
        if (batch_publish_const_ && batch_wait_flush_) {
            wait_idx_const_flush_kernel_ = kernels_->get("wait_idx_const_flush");
            if (wait_idx_const_flush_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_PUBLISH_CONST + GGML_GAUDI_BATCH_WAIT_FLUSH are set "
                    "but the wait_idx_const_flush kernel could not be loaded (wait_idx_const_flush_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: the closer wait uses the wait_idx_const_flush kernel "
                "(flush before invalidate, no target read)\n");
        }
        if (batch_signal_selfwitness_) {
            signal_selfwitness_kernel_ = kernels_->get("signal_selfwitness");
            if (signal_selfwitness_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS is set but the "
                    "signal_selfwitness kernel could not be loaded (signal_selfwitness_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: publish chunks use the signal_selfwitness kernel "
                "(invalidate + read the word back into op 0 slot 21; host pre-writes slot 21 = 0x5A5A5A5A)\n");
        }
        // h1317 Item 13: the fence publish — the shipped signal plus the vendor
        // aso fence (SW_INC/SW_VPU then SW_DEC/SW_SPU) between the store and the
        // trailing flush. Presence check (unset/empty/exactly "0" = OFF). The
        // load sits AFTER this parse (trap 77); a missing ELF is a named refusal.
        // Only the MAILBOX-WORD publish chunks use it: the closer signal, whose
        // word is the host mirror page, keeps the shipped `signal`.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_SIGNAL_FENCE"); v != nullptr && v[0] != '\0') {
            batch_signal_fence_ = strcmp(v, "0") != 0;
        }
        if (batch_signal_fence_) {
            signal_fence_kernel_ = kernels_->get("signal_fence");
            if (signal_fence_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_SIGNAL_FENCE is set but the "
                    "signal_fence kernel could not be loaded (signal_fence_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: mailbox-word publish chunks use the signal_fence kernel "
                "(vendor aso fence after the store; the closer signal keeps `signal` for the host page)\n");
        }
        // h1317 Item 14: the tail witness uses the existing signal_const ELF. The
        // load sits AFTER the knob parse (trap 77); a missing ELF is a named
        // refusal. The engagement line is printed at the first pass that pushes
        // the chunk, not here, so the arm proves the chunk was placed.
        if (batch_tail_witness_) {
            tail_witness_kernel_ = kernels_->get("signal_const");
            if (tail_witness_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_TAIL_WITNESS is set but the "
                    "signal_const kernel could not be loaded (signal_const_gaudi2.o)\n");
                return false;
            }
        }
        // h1317 Item 22: the closer wait's non-waiting body (the h28 wait_nop
        // ELF), a diagnostic that separates the wait's reads from its launch
        // WITHOUT touching MAILBOX_HOST/the closer. Presence check (unset/empty/
        // exactly "0" = OFF). Mutually exclusive by name with the other
        // closer-wait selectors; the load sits after every parse and before the
        // pass build (trap 77); a missing ELF is a named refusal.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_CLOSER_NOP"); v != nullptr && v[0] != '\0') {
            batch_closer_nop_ = strcmp(v, "0") != 0;
        }
        // h1372 C1: fuse the closer's wait_idx chunk and host-page signal
        // chunk into one closer_fused kernel. DEFAULT ON: unset, empty and any
        // value except the literal "0" select it (env_not_zero, the CS_SINGLE /
        // SO_PER_PART shape); "0" keeps the split closer. Read once here with
        // the other batch knobs; eligibility (every closer diagnostic and depth
        // 2 refuse it) is resolved after all knobs and the launch-queue depth
        // are final, and the ELF is loaded only then.
        batch_closer_fused_ = env_not_zero("GGML_GAUDI_BATCH_CLOSER_FUSED");
        if (batch_closer_nop_) {
            if (batch_wait_flush_ || batch_wait_rstpref_ || batch_publish_const_ || order_nospin_) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_NOP is mutually exclusive with "
                    "GGML_GAUDI_BATCH_WAIT_FLUSH, GGML_GAUDI_BATCH_WAIT_RSTPREF, "
                    "GGML_GAUDI_BATCH_PUBLISH_CONST and GGML_GAUDI_ORDER_NOSPIN; refusing the pass\n");
                return false;
            }
            wait_nop_kernel_ = kernels_->get("wait_nop");
            if (wait_nop_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_NOP is set but the "
                    "wait_nop kernel could not be loaded (wait_nop_gaudi2.o)\n");
                return false;
            }
            GGML_LOG_INFO(
                "ggml-gaudi: batch: the closer wait uses the wait_nop kernel (does not poll; "
                "diagnostic only)\n");
        }
        // h1317 Item 23: a signal_const witness chunk between the closer wait
        // and the closer signal, on the same queue (slot 23). It runs only if
        // the closer wait chunk before it retired. Presence check (unset/empty/
        // exactly "0" = OFF); parsed and the ELF loaded before the pass build
        // (trap 77); a missing ELF is a named refusal.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_CLOSER_WITNESS");
            v != nullptr && v[0] != '\0') {
            batch_closer_witness_ = strcmp(v, "0") != 0;
        }
        if (batch_closer_witness_) {
            closer_witness_kernel_ = kernels_->get("signal_const");
            if (closer_witness_kernel_ == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_WITNESS is set but the "
                    "signal_const kernel could not be loaded (signal_const_gaudi2.o)\n");
                return false;
            }
        }
        // h1317 Item 24: retarget the closer signal's store from the host mirror
        // page into a DEVICE mailbox word (op 0 slot 24, the first word past the
        // 24-slot per-op stride; free on the one-op pass). Presence check (unset /
        // empty / exactly "0" = OFF); with the knob off the closer signal still
        // stores mirror_page_.host_va and every command buffer is unchanged. The
        // explicit `closer` flag threaded into batch_push_publish keeps the
        // shipped `signal` kernel for the retargeted chunk (the word is no longer
        // the host page, so the old address test would misclassify it).
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_CLOSER_DEVICE"); v != nullptr && v[0] != '\0') {
            batch_closer_device_ = strcmp(v, "0") != 0;
        }
        if (batch_closer_device_) {
            GGML_LOG_INFO(
                "ggml-gaudi: batch: the closer signal stores into a DEVICE mailbox word "
                "(mail_va_ + 24*4 = op 0 slot 24) instead of the host mirror page "
                "(GGML_GAUDI_BATCH_CLOSER_DEVICE); the host page will miss every pass\n");
        }
        // h840: the claim's scoped drain. Explicit "0" is OFF (env_on treats "0"
        // as ON), and compose forwards unset knobs as empty strings.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_CLAIM_SCOPED_DRAIN"); v != nullptr && v[0] != '\0') {
            claim_scoped_drain_ = strcmp(v, "0") != 0;
        }
        if (claim_scoped_drain_) {
            if (!batch_wait_words_) {
                GGML_LOG_INFO(
                    "ggml-gaudi: claim drain: scoped drain requested but BATCH_WAIT!=words "
                    "— the claim keeps the full synchronize()\n");
            } else {
                GGML_LOG_INFO("ggml-gaudi: claim drain: SCOPED (wait only the claim cast's own words)\n");
            }
        }
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_RING"); v != nullptr && v[0] != '\0') {
            const unsigned long n = strtoul(v, nullptr, 0);
            if (n >= 1 && n <= batch_ring_max) {
                batch_ring = (uint32_t) n;
            }
        }
        // h850: =0 restores the flat arena mailbox (each pass aliases the same
        // op slots); anything else (and the unset default) keeps the ring off,
        // so the flag's ON arm is opt-in and the default is byte-identical.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_RING_WORDS"); v != nullptr && v[0] != '\0') {
            batch_ring_words_ = strcmp(v, "0") != 0;
        }
        // h1331: the launch queue's depth-2 design. The sequence word is ONE
        // flat word advanced by the device at the end of each pass (seq_advance,
        // in the closing chunk), and the mailbox words are the shipped flat
        // set, shared by the two in-flight passes. That is only sound with:
        //   * the CB arena and the word wait (the shipped fast path; the
        //     per-pass image and the CS wait have no place for the advance);
        //   * MAILBOX_HOST on: its closer is the P1 fence. The closer's wait_idx
        //     spins on every queue's last published word, so every sequence-word
        //     read of the pass has completed before the closer signal and the
        //     advancing chunk run on that same FIFO queue;
        //   * the SEQUENCE protocol, not the const one: const publishes the
        //     constant 1 and needs the mailbox zeroed before every pass, which a
        //     flat mailbox shared with a still-executing pass cannot do;
        //   * the closer signal writing the host page (not CLOSER_DEVICE): the
        //     host-page completion target is the pass sequence (P3);
        //   * a real spin (not ORDER_NOSPIN) and both the closer wait and the
        //     advance kernels present.
        // Depth 1 is unchanged: it keeps the host per-pass store and emits no
        // advancing chunk.
        if (queue_depth_ > 1) {
            const char * why = nullptr;
            if (!img_arena_) {
                why = "needs the CB arena (GGML_GAUDI_IMG_ARENA=1)";
            } else if (!batch_wait_words_) {
                why = "needs BATCH_WAIT=words";
            } else if (!batch_mailbox_host_) {
                why = "needs GGML_GAUDI_MAILBOX_HOST (its closer is the sequence-word fence)";
            } else if (batch_publish_const_) {
                why = "cannot share the flat mailbox with GGML_GAUDI_BATCH_PUBLISH_CONST's per-pass zeroing";
            } else if (batch_closer_device_) {
                why = "needs the closer signal on the host page, not GGML_GAUDI_BATCH_CLOSER_DEVICE";
            } else if (order_nospin_) {
                why = "needs a real closer wait, not GGML_GAUDI_ORDER_NOSPIN";
            } else if (batch_closer_nop_) {
                why = "needs a real closer wait, not GGML_GAUDI_BATCH_CLOSER_NOP";
            } else if (wait_idx_kernel_ == nullptr) {
                why = "needs the wait_idx kernel";
            } else if (seq_advance_kernel_ == nullptr) {
                why = "needs the seq_advance kernel";
            }
            if (why != nullptr) {
                GGML_LOG_WARN("ggml-gaudi: scal-pass: launch queue depth 2 %s; keeping depth 1\n", why);
                queue_depth_   = 1;
                batch_pending_ = pending_pass_queue(1);
            } else {
                // R9: ONE engagement line naming the depth and the forced
                // bracket. An unconditional fprintf (the text/bench gates run
                // untraced, where GGML_LOG_INFO is suppressed); the `[gaudi-`
                // tag keeps cli_text_diff from reading it as generated text.
                // R7: it also states whether L10 is on; with the single flat
                // mailbox and the device-advanced word the graph's chunk list is
                // identical for every pass, so L10 keys on the graph alone (ONE
                // entry per graph, as at depth 1).
                fprintf(stderr,
                        "[gaudi-scal-pass] launch queue depth 2 engaged: the per-launch barrier bracket "
                        "is forced on every program (GGML_GAUDI_SCAL_PASS_QUEUE=2); the sequence word is "
                        "advanced by the device (seq_advance); L10 %s\n",
                        pass_cache_on_ ? "pass cache ON (one entry per graph)" :
                                         "pass cache OFF (GGML_GAUDI_PASS_CACHE=0)");
            }
        }
        // h1372 candidate C1: resolve the fused closer after every knob parse
        // and the final launch-queue depth. Every closer/publish diagnostic is
        // mutually exclusive with the fused mode so those arms keep their exact
        // chunk lists; the ELF is loaded only after the refusal check, and a
        // missing ELF is a named refusal (never a silent fallback).
        if (batch_closer_fused_) {
            closer_conflict_flags cf;
            cf.mailbox_host       = batch_mailbox_host_;
            cf.order_nospin       = order_nospin_;
            cf.closer_nop         = batch_closer_nop_;
            cf.wait_flush         = batch_wait_flush_;
            cf.wait_rstpref       = batch_wait_rstpref_;
            cf.publish_const      = batch_publish_const_;
            cf.closer_device      = batch_closer_device_;
            cf.witness            = batch_witness_;
            cf.witness_pre        = batch_witness_pre_;
            cf.tail_witness       = batch_tail_witness_;
            cf.closer_witness     = batch_closer_witness_;
            cf.signal_dual        = batch_signal_dual_;
            cf.signal_retry       = batch_signal_retry_;
            cf.signal_sentinel    = batch_signal_sentinel_;
            cf.signal_selfwitness = batch_signal_selfwitness_;
            cf.signal_fence       = batch_signal_fence_;
            cf.depth2             = queue_depth_ > 1;
            if (const char * why = closer_fused_refusal(cf)) {
                GGML_LOG_INFO(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_FUSED ignored (%s); using the split closer\n", why);
                batch_closer_fused_ = false;
            } else {
                closer_fused_kernel_ = kernels_->get("closer_fused");
                if (closer_fused_kernel_ == nullptr) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_FUSED is set but the closer_fused kernel could "
                        "not be loaded (closer_fused_gaudi2.o)\n");
                    return false;
                }
                GGML_LOG_INFO(
                    "ggml-gaudi: batch: closer uses the fused wait+publish kernel (GGML_GAUDI_BATCH_CLOSER_FUSED)\n");
            }
        }
        // h1381 (C-A), h1382 (C-C): the two closer knobs. Read once here from
        // the process knob table (loaded once) into members, so the per-pass/
        // per-launch path reads no environment. C-A (early queue) is default ON
        // since h1386: unset/empty/anything but exactly "0" = ON, exactly "0" =
        // the same-binary OFF arm, other non-"1" values stay ON with one
        // warning line. C-C (tailfold) stays strict opt-in: unset/empty/
        // exactly "0" = OFF, exactly "1" = ON, any other value is OFF with one
        // warning line. C-A wins over C-C in v1 and the dropped C-C is named
        // once (set C-A="0" to run C-C).
        {
            const auto &       kb       = ggml::gaudi::backend_knobs::instance();
            const closer_opt_in early    = kb.batch_closer_early_state();
            const closer_opt_in tailfold = kb.batch_closer_tailfold_state();
            if (early == closer_opt_in::invalid) {
                GGML_LOG_WARN(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_EARLY is not 0 or 1; treating it as ON\n");
            }
            if (tailfold == closer_opt_in::invalid) {
                GGML_LOG_WARN(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_TAILFOLD is not 0 or 1; treating it as OFF\n");
            }
            const closer_knob_selection ck = closer_knobs_resolve(
                early != closer_opt_in::off, tailfold == closer_opt_in::on);
            batch_closer_early_    = ck.early;
            batch_closer_tailfold_ = ck.tailfold;
            if (ck.tailfold_dropped) {
                GGML_LOG_WARN("ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_TAILFOLD ignored because "
                              "GGML_GAUDI_BATCH_CLOSER_EARLY is on (default ON since h1386; set it to 0); "
                              "C-A wins\n");
            }
            if (!batch_closer_early_) {
                GGML_LOG_INFO("ggml-gaudi: batch: closer stays on the last op's queue "
                              "(GGML_GAUDI_BATCH_CLOSER_EARLY=0)\n");
            }
        }
        // h1382 (C-C): the tailfold closer is its own ELF, loaded only under
        // the knob and only when the fused closer is engaged (the split closer
        // has no tailfold). A missing ELF falls back to the shipped path with
        // one log line.
        if (batch_closer_tailfold_) {
            if (!batch_closer_fused_) {
                batch_closer_tailfold_ = false;
            } else {
                closer_fused_tailfold_kernel_ = kernels_->get("closer_fused_tailfold");
                if (closer_fused_tailfold_kernel_ == nullptr) {
                    GGML_LOG_INFO(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_TAILFOLD ignored (kernel not found: "
                        "closer_fused_tailfold_gaudi2.o); using the shipped closer path\n");
                    batch_closer_tailfold_ = false;
                } else {
                    GGML_LOG_INFO(
                        "ggml-gaudi: batch: closer tailfold uses its own kernel "
                        "(GGML_GAUDI_BATCH_CLOSER_TAILFOLD)\n");
                }
            }
        }
        // h1381 (C-A): every enabled TPC's stream-0 launch queue, in tpc_ids_
        // order. ensure_sram_cb() filled tpc_ids_ before this first batch init;
        // the per-pass idle-queue pick reads only this member.
        batch_tpc_qids_.clear();
        batch_tpc_qids_.reserve(tpc_ids_.size());
        for (uint32_t t : tpc_ids_) {
            batch_tpc_qids_.push_back(gaudi2_tpc_qid(t, 0));
        }
        // pass size: a decode token is ~440 ops and each pass costs ~220 us of
        // host-side build/stage/submit plus a CS round trip, so the chunk cap
        // is what sets the per-token overhead. The driver rejects > 512.
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_CHUNKS"); v != nullptr && v[0] != '\0') {
            const unsigned long n = strtoul(v, nullptr, 0);
            // 512 is exactly the driver's per-CS limit and it rejects the ioctl
            // (EINVAL) rather than truncating, so stop below it.
            // h1327: the floor was 16 (the knob's first commit gave no reason
            // for it). 1..15 is now accepted because 1 makes the batch carrier
            // the per-op carrier: the flush below runs before an op is added
            // once the pass holds one chunk, so every op that launches gets a
            // pass of its own -- on BOTH transports. The per-op carrier proper
            // (GGML_GAUDI_BATCH=0) is refused under the scal pass (h1313), so
            // this is the only way to price one op there. The default (256) is
            // unchanged and a value outside 1..448 is still ignored.
            if (n >= 1 && n <= 448) {
                batch_max_chunks_ = (uint32_t) n;
            }
        }
        // h1358/h1385: the decode-only op-count cut is read once in the
        // launcher constructor (GGML_GAUDI_BATCH_CUT_OPS), as is the h1452 tail
        // merge knob; nothing on the per-pass or per-launch path reads the
        // environment (see the ctor).
        // S13-B: no ring. Words are indexed by (op in pass, partition) and the
        // pass sequence is the "done" value, so a word left at `seq - 1` by an
        // earlier pass cannot satisfy this pass's wait — the same words are
        // reused without ever being cleared (and the 16-pass ring-clear DMA
        // disappears with the ring).
        const uint64_t mail_words         = (uint64_t) mail_ring() * batch_max_ops * batch_max_slots;
        const uint64_t bytes              = mail_words * sizeof(int32_t);
        batch_mail_words_                 = mail_words;
        // h738: seam-on both mailbox words come from scal's hbm_shared pool;
        // seam-off the two hlthunk calls are the old path verbatim.
        ggml::gaudi::scal_operands * scal = session_->scal();
        if (scal != nullptr) {
            mail_scal_buff_ = scal->alloc(ggml::gaudi::scal_operands::pool::hbm_shared, bytes, &mail_va_, "mailbox");
        } else {
            mail_handle_ = hlthunk_device_memory_alloc(session_->fd(), bytes, 0, true, false);
            mail_va_     = mail_handle_ != 0 ? hlthunk_device_memory_map(session_->fd(), mail_handle_, 0) : 0;
        }
        if (mail_va_ == 0) {
            GGML_LOG_ERROR("ggml-gaudi: batch: mailbox alloc failed (%llu B)\n", (unsigned long long) bytes);
            return false;
        }
        // h782: with scal's copy transport up (SCAL_COPY + SCAL_OPERANDS), both
        // init copies ride scal's PDMA-TX stream + completion group off the
        // saturated qid 0. The guard is the PUBLIC scal_copy_transport(), NOT
        // the operands pointer above: SCAL_OPERANDS=1 + SCAL_COPY=0 must keep
        // today's legacy body. `scal_copy_transport() != nullptr` also implies
        // `scal != nullptr`, so mail_va_/one_va_ are scal hbm_shared VAs — the
        // destination contract sc->h2d requires. A scal-h2d refusal returns
        // false here; there is no silent fallback to the (dead) legacy CS.
        const bool           scal_copy_route = session_->scal_copy_transport() != nullptr;
        std::vector<uint8_t> zeros(bytes, 0);
        if (!(scal_copy_route ? session_->copy_h2d(mail_va_, zeros.data(), bytes) :
                                session_->copy_h2d_direct(mail_va_, zeros.data(), bytes))) {
            GGML_LOG_ERROR("ggml-gaudi: batch: mailbox init copy failed\n");
            return false;
        }
        // h738: seam-on the target word is an hbm_shared allocation too.
        if (scal != nullptr) {
            one_scal_buff_ = scal->alloc(ggml::gaudi::scal_operands::pool::hbm_shared, 64, &one_va_, "one");
        } else {
            one_handle_ = hlthunk_device_memory_alloc(session_->fd(), 64, 0, true, false);
            one_va_     = one_handle_ != 0 ? hlthunk_device_memory_map(session_->fd(), one_handle_, 0) : 0;
        }
        // the value producers publish AND the value waits require; set them
        // apart to prove the waits are really gating (GGML_GAUDI_BATCH_TARGET)
        int32_t one = 1;
        if (const char * v = ggml::gaudi::knob_getenv("GGML_GAUDI_BATCH_TARGET"); v != nullptr && v[0] != 0) {
            one = (int32_t) strtoul(v, nullptr, 0);
        }
        if (one_va_ != 0 && !(scal_copy_route ? session_->copy_h2d(one_va_, &one, sizeof(one)) :
                                                session_->copy_h2d_direct(one_va_, &one, sizeof(one)))) {
            GGML_LOG_ERROR("ggml-gaudi: batch: target word init failed\n");
            return false;
        }
        batch_one_ = one;  // h667: the non-arena pass publishes this value
        // h29 removed the scratch word this block used to allocate: "nothing to
        // publish" is an EMPTY tensor record, not a dummy address. (A dummy
        // address works — the first h29 build wedged only because the signal
        // carrier left the record zero-based instead of empty — but it costs
        // two cache_flush()es on every chunk that carries nothing, which
        // measured a 1.7 % decode loss.)
        if (img_arena_) {
            // the arena *is* the staging buffer: CBs are written into its host
            // mirror and a pass uploads only the suffix appended since the last
            // flush, so no copy between a build buffer and a staging buffer.
            arena_bytes_   = (uint32_t) ((hw.sram_size - 0x40000) & ~(uint64_t) 63);
            arena_sram_va_ = batch_sram_va_;
            if (!session_->staging_alloc(batch_stage_, arena_bytes_)) {
                GGML_LOG_ERROR("ggml-gaudi: batch: CB arena staging failed (%u KiB)\n", arena_bytes_ / 1024);
                return false;
            }
            if (!session_->staging_alloc(args_page_, 4096)) {
                GGML_LOG_ERROR("ggml-gaudi: batch: args page (host-mapped) failed\n");
                return false;
            }
            memset(args_page_.host, 0, 4096);
            args_ready_    = true;
            batch_wait_va_ = args_page_.host_va;  // [0] = the pass sequence
            // h1317 Item 6: move the sequence word into a device buffer when the
            // knob is on. The operands shim, the allocation and the copy
            // transport are all required; a missing piece is a named error and
            // no silent fallback to the args page.
            if (batch_seq_device_) {
                if (scal == nullptr) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_SEQ_DEVICE needs the scal operands shim "
                        "(GGML_GAUDI_SCAL_OPERANDS); refusing\n");
                    return false;
                }
                batch_seq_scal_buff_ =
                    scal->alloc(ggml::gaudi::scal_operands::pool::hbm_shared, 64, &batch_seq_va_, "batch-seq");
                if (batch_seq_scal_buff_ == nullptr || batch_seq_va_ == 0) {
                    GGML_LOG_ERROR("ggml-gaudi: batch: GGML_GAUDI_BATCH_SEQ_DEVICE: hbm_shared 64-byte alloc failed\n");
                    batch_seq_scal_buff_ = nullptr;
                    batch_seq_va_        = 0;
                    return false;
                }
                if (session_->scal_copy_transport() == nullptr) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_SEQ_DEVICE needs the scal copy transport "
                        "(GGML_GAUDI_SCAL_COPY); refusing\n");
                    return false;
                }
                batch_wait_va_ = batch_seq_va_;
                GGML_LOG_INFO(
                    "ggml-gaudi: batch: pass sequence in device memory 0x%llx "
                    "(GGML_GAUDI_BATCH_SEQ_DEVICE)\n",
                    (unsigned long long) batch_seq_va_);
            }
            arena_ready_ = true;
            GGML_LOG_INFO(
                "ggml-gaudi: batch: CB arena at SRAM 0x%llx (%u KiB), args page 0x%llx"
                " (host %p)\n",
                (unsigned long long) arena_sram_va_, arena_bytes_ / 1024, (unsigned long long) batch_wait_va_,
                args_page_.host);
        } else {
            if (one_va_ == 0 || !session_->staging_alloc(batch_stage_, batch_sram_max)) {
                GGML_LOG_ERROR("ggml-gaudi: batch: staging buffer failed (%u KiB)\n", batch_sram_max / 1024);
                return false;
            }
            batch_wait_va_ = one_va_;
        }
        // h1331: the launch queue's single sequence word is initialised ONCE to
        // the value pass 1 reads (`seq_word_next(0) == 1`). The device advances
        // it at the end of every pass thereafter; the host writes it again only
        // when a flush finds the device idle (seq_word_host_store -- the resync
        // after a failed or drained pass). Depth 1 never reaches here: it stores
        // its sequence into this word before every pass.
        if (seq_word_device_advanced(queue_depth_) && !batch_seq_store(seq_word_next(batch_seq_))) {
            return false;
        }
        // h1297: map the host completion page once (never per pass; h782: a map
        // is ~35 us). The closer's signal writes this pass's sequence here and
        // the host polls it with a load.
        if (batch_mailbox_host_ && !batch_mirror_init()) {
            GGML_LOG_INFO("ggml-gaudi: batch: MAILBOX_HOST init failed; keeping the copy read\n");
            batch_mailbox_host_ = false;
        }
        // a persistent zero page for the ring-clear DMA: copy_h2d_direct maps
        // and unmaps its source (~2 x 196 us on this driver), which is exactly
        // the S4/S5 trap — the fast path must never re-map. The arena has no
        // ring to clear, so this is only allocated for the per-pass image.
        if (!img_arena_) {
            const uint64_t ring_bytes = (uint64_t) batch_ring * batch_max_ops * batch_max_slots * sizeof(int32_t);
            zero_ready_               = session_->staging_alloc(zero_buf_, ring_bytes);
            if (zero_ready_) {
                memset(zero_buf_.host, 0, ring_bytes);
            }
        }
        GGML_LOG_INFO(
            "ggml-gaudi: batch mode: pass image at SRAM 0x%llx (%u KiB), mailbox 0x%llx"
            " (%u passes x %u ops x %u slots), arena %d\n",
            (unsigned long long) batch_sram_va_, (img_arena_ ? arena_bytes_ : batch_sram_max) / 1024,
            (unsigned long long) mail_va_, mail_ring(), batch_max_ops, batch_max_slots, (int) img_arena_);
        batch_ready_ = true;
        return true;
    }

    // Reserve one chunk's slot in the pass image and record it, returning a
    // writable pointer to `n` bytes (zero-filled to the granule). A finished CB
    // is batch_push(); a partition's program is one template copied and
    // re-pointed in place, which is why the reservation is exposed.
    //
    // The chunk's SRAM slot is rounded to img_slot_ (GGML_GAUDI_IMG_SLOT,
    // 0x1000 by default). Every staged byte crosses PCIe at ~2.9 GB/s, so
    // padding is pure cost: a partition CB is ~1.7 KiB against a 4 KiB
    // slot. 0x40 packs the image to 64-B lines; the card decides whether
    // that alignment is legal for the CB fetch (guarded: a fault means the
    // granule is too small, not that the ranking is wrong).
    uint8_t * batch_reserve(size_t n, uint32_t qid) {
        const uint32_t slot = (uint32_t) ((n + img_slot_ - 1) & ~(size_t) (img_slot_ - 1));
        if (n > slot) {
            GGML_LOG_ERROR("ggml-gaudi: batch: CB %zu B overflows the 0x%x slot\n", n, img_slot_);
            return nullptr;
        }
        if (batch_sram_used_ + slot > batch_sram_max) {
            GGML_LOG_ERROR("ggml-gaudi: batch: pass image full (%u B)\n", batch_sram_used_);
            return nullptr;
        }
        uint8_t * dst = static_cast<uint8_t *>(batch_stage_.host) + batch_sram_used_;
        memset(dst, 0, slot);
        batch_chunks_.push_back({ batch_pass_sram_ + batch_sram_used_, (uint32_t) n, qid });
        batch_sram_used_ += slot;
        if ((uint32_t) n > batch_max_cb_) {
            batch_max_cb_ = (uint32_t) n;
        }
        return dst;
    }

    // copy one finished chunk into the pass image and record it
    bool batch_push(const void * cb, size_t n, uint32_t qid) {
        // h28: count every chunk, and the two ordering kinds separately, so the
        // S23 / carrier redesign can be priced (op chunks = total - pub - wait)
        const bool ok = img_arena_ ? (arena_push(cb, n, qid) != 0) : [&] {
            uint8_t * dst = batch_reserve(n, qid);
            if (dst == nullptr) {
                return false;
            }
            memcpy(dst, cb, n);
            return true;
        }();
        if (ok) {
            chunks_all_++;
        }
        return ok;
    }

    // the same with the arena key supplied (a partition CB = the op's template
    // plus patch words; see arena_push_keyed). Ignored by the image path, which
    // has no cache.
    bool batch_push_keyed(uint64_t key, const void * cb, size_t n, uint32_t qid) {
        if (img_arena_) {
            // the arena path does not go through batch_push, so the census
            // counter has to count here too (the first version missed every
            // op chunk and reported "0 op")
            const bool ok = arena_push_keyed(key, cb, n, qid) != 0;
            if (ok) {
                chunks_all_++;
            }
            return ok;
        }
        return batch_push(cb, n, qid);
    }

    // h1326 Item 1: record that the chunk pushed at index `before` (the
    // batch_chunks_ size captured BEFORE the push) carries the vendor prefix.
    // Guarded on the resolved form so forms 0-4 record nothing (and their keys
    // stay byte-identical). Only a prefix-emitting push that added exactly one
    // chunk is noted; a data-only push (qid == UINT32_MAX) adds none, and a
    // refusal is not a chunk.
    void batch_note_prefixed(size_t before, bool prefixed) {
        if (prefixed && launch_form_ == 5 && batch_chunks_.size() == before + 1) {
            batch_prefixed_at_.push_back((uint32_t) before);
        }
    }

    // S13-B: place one CB (or data block) in the durable arena and record its
    // chunk. Bytes that recur — the same op at the same position with the same
    // tensors — are already resident, so nothing is appended and the flush has
    // nothing to stage for them. Returns the SRAM VA, or 0 on failure.
    uint64_t arena_push(const void * bytes, size_t n, uint32_t qid) {
        if (bytes == nullptr || n == 0 || !arena_ready_) {
            return 0;
        }
        return arena_push_keyed(arena_hash(bytes, n), bytes, n, qid);
    }

    // the same, with the content key already known: a partition's CB is the
    // op's template plus three patch words, so the caller hashes the template
    // once per op and folds in the words here instead of re-hashing every
    // partition's ~1.7 KiB (which was the whole build-bucket cost).
    uint64_t arena_push_keyed(uint64_t key, const void * bytes, size_t n, uint32_t qid) {
        if (bytes == nullptr || n == 0 || !arena_ready_) {
            return 0;
        }
        const auto it = arena_.find(key);
        if (it != arena_.end() && it->second.len == n) {
            // S25 / h38 item 2: a key hit is only a CANDIDATE — the resident
            // bytes decide. A 64-bit key is not injective, and h38 measured a
            // systematic collision (see arena_hash): two Q4_0 pair CBs from
            // different layers hashed equal, so the pair ran another layer's
            // weights. Correctness therefore must not depend on the key: a
            // mismatch falls through to the append path and the wrong resident
            // block is simply orphaned. Collisions then cost a cache miss.
            const uint8_t * res = static_cast<const uint8_t *>(batch_stage_.host) + it->second.off;
            if (memcmp(res, bytes, n) != 0) {
                arena_key_collisions_++;
                if (arena_key_collisions_ <= 8) {
                    GGML_LOG_ERROR("ggml-gaudi: arena key 0x%llx COLLISION (%zu B) — appending\n",
                                   (unsigned long long) key, n);
                }
            } else {
                const uint64_t va = arena_sram_va_ + it->second.off;
                if (qid != UINT32_MAX) {
                    batch_chunks_.push_back({ va, (uint32_t) n, qid });
                }
                arena_hits_++;
                if ((uint32_t) n > batch_max_cb_) {
                    batch_max_cb_ = (uint32_t) n;
                }
                return va;
            }
        }
        // 64 B is the granule the CB fetch is aligned to (the launch path's
        // align_to(64)); blocks are packed on it so two resident blocks can
        // never overlap.
        const uint32_t slot = (uint32_t) ((n + 63u) & ~(size_t) 63u);
        if (arena_used_ + slot > arena_bytes_) {
            GGML_LOG_ERROR("ggml-gaudi: arena full (%u + %u > %u B)\n", arena_used_, slot, arena_bytes_);
            return 0;
        }
        uint8_t * dst = static_cast<uint8_t *>(batch_stage_.host) + arena_used_;
        memset(dst, 0, slot);
        memcpy(dst, bytes, n);
        const uint64_t va = arena_sram_va_ + arena_used_;
        if (qid != UINT32_MAX) {
            batch_chunks_.push_back({ va, (uint32_t) n, qid });
        }
        arena_[key] = arena_slot{ arena_used_, (uint32_t) n };
        arena_used_ += slot;
        arena_misses_++;
        if ((uint32_t) n > batch_max_cb_) {
            batch_max_cb_ = (uint32_t) n;
        }
        return va;
    }

    // copy data (not a CB) into the pass image and return its SRAM VA. Used for
    // the per-op dependency word-index lists the kernels poll; the slot uses
    // the same granule as the CB slots.
    uint64_t batch_push_data(const void * bytes, size_t n) {
        if (bytes == nullptr || n == 0) {
            return 0;
        }
        if (img_arena_) {
            // same content-addressed placement as a CB: the index list is read
            // by the wait chunk, so it lives in the arena and is staged only
            // when these exact words have never been seen (UINT32_MAX = data,
            // not a chunk of its own)
            return arena_push(bytes, n, UINT32_MAX);
        }
        const uint32_t slot = (uint32_t) ((n + img_slot_ - 1) & ~(size_t) (img_slot_ - 1));
        if (batch_sram_used_ + slot > batch_sram_max) {
            GGML_LOG_ERROR("ggml-gaudi: batch: pass image full (%u B) on a dep list\n", batch_sram_used_);
            return 0;
        }
        uint8_t * dst = static_cast<uint8_t *>(batch_stage_.host) + batch_sram_used_;
        memset(dst, 0, slot);
        memcpy(dst, bytes, n);
        const uint64_t va = batch_pass_sram_ + batch_sram_used_;
        batch_sram_used_ += slot;
        return va;
    }

    // push one op's signal chunks, once. Called from the first consumer's
    // launch, i.e. an op that nothing in the pass reads never publishes — the
    // per-partition chunk and kernel launch is the whole per-op batch cost.
    // (h29: unused when publish-on-behalf is on — the carries replace it.)
    bool batch_publish_op(uint32_t op) {
        if (op >= batch_op_recs_.size() || !batch_pub_tpc_) {
            return true;
        }
        batch_op_rec & rec = batch_op_recs_[op];
        if (rec.published) {
            return true;
        }
        for (uint32_t p = 0; p < rec.parts && p < rec.qids.size(); p++) {
            const uint32_t qid   = rec.qids[p];
            const uint32_t dcore = gaudi2_qid_dcore(qid);
            if (!batch_push_publish(qid, dcore, rec.slots + (uint64_t) p * sizeof(int32_t))) {
                return false;
            }
        }
        rec.published = true;
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: published op %u (%u part(s))\n", op, rec.parts);
        }
        return true;
    }

    // the producer-side completion publish: a TPC chunk on the producer's own
    // queue that sets one mailbox word. A TPC runs its queue's chunks one at a
    // time, so this chunk cannot start before the producer kernel on the same
    // queue has retired — which is exactly the guarantee a QMAN `msg_long`
    // packet appended to the producer's CB does not provide (the card showed a
    // multi-op pass incoherent with that publish and coherent with one op per
    // pass, independent of every ordering knob). The kernel also flushes its
    // data cache, so the store that announces the data cannot pass it.
    bool batch_push_publish(uint32_t              qid,
                            uint32_t              dcore,
                            uint64_t              word_va,
                            const loaded_kernel * forced_kernel = nullptr,
                            bool                  closer        = false) {
        // h1317 Item 8: the retry body only differs in the read; the descriptor,
        // the store path and the launch shape are the shipped signal's.
        // h1317 Item 9: signal_dual differs only in a second store of the same
        // value into op 0 slot 21 (a different cache line from slot 0).
        // h1317 Item 10: under the const protocol every chunk that writes a
        // MAILBOX word uses signal_const (store 1, no load). The closer signal —
        // the one whose word is the host mirror page — keeps the shipped `signal`
        // because the host waits on that page for the pass sequence (and that
        // read is not on the ordering path). The sentinel differs only in the
        // extra stores into op 0 slots 21 / 20.
        // h1317 Item 24: GGML_GAUDI_BATCH_CLOSER_DEVICE retargets the closer
        // signal's store off the host mirror page onto a DEVICE mailbox word, so
        // the address test below no longer identifies it. The call site passes
        // `closer = true` explicitly; the same exclusions (const / self-witness /
        // fence) then still keep the shipped `signal` for that chunk. With the
        // knob off `closer` is only ever true for a word that equals the host
        // page, so `closer_word` is byte-for-byte the old test.
        const bool            closer_word      = closer || (mirror_ready_ && word_va == mirror_page_.host_va);
        const bool            closer_signal    = batch_publish_const_ && closer_word;
        const bool            const_word       = batch_publish_const_ && !closer_signal;
        // h1317 Item 11: the self-witnessing publish covers every mailbox-word
        // chunk; the closer signal (its word is the host mirror page, which the
        // host waits on for the sequence) keeps the shipped `signal`.
        const bool            selfwitness_word = batch_signal_selfwitness_ && !closer_word;
        // h1317 Item 13: the fence publish covers every MAILBOX-WORD chunk; the
        // closer signal (its word is the host mirror page, which the host waits
        // on for the sequence) keeps the shipped `signal`.
        const bool            fence_word       = batch_signal_fence_ && !closer_word;
        const loaded_kernel * sk               = forced_kernel != nullptr ? forced_kernel :
                                                 fence_word               ? signal_fence_kernel_ :
                                                 const_word               ? signal_const_kernel_ :
                                                 selfwitness_word         ? signal_selfwitness_kernel_ :
                                                 batch_signal_sentinel_   ? signal_sentinel_kernel_ :
                                                 batch_signal_dual_       ? signal_dual_kernel_ :
                                                 batch_signal_retry_      ? signal_retry_kernel_ :
                                                                            signal_kernel_;
        if (sk == nullptr) {
            return false;
        }
        tpc::desc sd  = {};
        sd.tensors[0] = tpc::make_tensor_1d(word_va, 1, 4);
        if (batch_signal_sentinel_) {
            // word2 = op 0 slot 21 (the value), word3 = op 0 slot 20 (the
            // constant 0x5A5A5A5A inside the kernel), value_t = the sequence.
            sd.tensors[1] = tpc::make_tensor_1d(mail_va_ + (uint64_t) 21 * sizeof(int32_t), 1, 4);
            sd.tensors[2] = tpc::make_tensor_1d(mail_va_ + (uint64_t) 20 * sizeof(int32_t), 1, 4);
            sd.tensors[3] = tpc::make_tensor_1d(batch_wait_va_, 1, 4);
        } else if (batch_signal_dual_ || selfwitness_word) {
            // the spare word: op 0 slot 21 (signal_dual and signal_selfwitness
            // share the same three-tensor layout: word, word2, value_t).
            sd.tensors[1] = tpc::make_tensor_1d(mail_va_ + (uint64_t) 21 * sizeof(int32_t), 1, 4);
            sd.tensors[2] = tpc::make_tensor_1d(batch_wait_va_, 1, 4);  // the value to publish
        } else {
            // signal / signal_retry / signal_const: the value tensor is bound but
            // signal_const never reads it (it stores the constant 1).
            sd.tensors[1] = tpc::make_tensor_1d(batch_wait_va_, 1, 4);
        }
        sd.so.message  = 0u;  // never increment: a 15-bit SO overflows (see desc.so.message)
        uint32_t sslot = 0;
        if (!img_arena_ && !next_so_slot(dcore, sslot)) {
            return false;  // arena: slot 0, a constant (see the main loop)
        }
        sd.so.addr          = gaudi_so_addr(dcore, sslot);
        sd.k.kernel_base_lo = (uint32_t) (sk->device_addr & 0xFFFFFFFFu);
        sd.k.kernel_base_hi = (uint32_t) (sk->device_addr >> 32);
        sd.k.tid[0][1]      = 1;
        sd.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder b;
        b.reserve(0x2000);
        // h1317 Item 17: sync-class launch (publish/tail signal) — the sync
        // knob (or the op knob it follows) selects its tpc_cmd; an invalid
        // value refuses the chunk by name.
        if (!tpc::tpc_cmd_sync_ok()) {
            return false;
        }
        tpc::program_layout play =
            tpc::build_program(b, sd, sk->device_addr, nullptr, /*pulses*/ 0,
                               /*exec_eng_barrier*/ true, tpc::tpc_cmd_sync(), tpc::program_role::sync, qid,
                               &prefetch_pass_, &tpc_cmd_op_state_, &tpc_launch_form_state_);
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: publish chunk qid %u word 0x%llx\n", qid, (unsigned long long) word_va);
        }
        b.align_to(64);
        // h1317 Item 8b: capture the chunk count so the landed VA/size (assigned
        // inside batch_push) can be reported for this exact signal chunk.
        const size_t before = batch_chunks_.size();
        const bool   pushed = batch_push(b.bytes().data(), b.bytes().size(), qid);
        if (pushed) {
            batch_note_prefixed(before, play.prefixed);  // h1326: the publish program's own prefix
            order_tag('P', qid);                         // publish: signals the queue's next word
            pub_chunks_++;
            if (cb_dump_dir_ != nullptr) {
                uint64_t cva = 0;
                uint32_t csz = 0;
                if (batch_chunks_.size() > before) {
                    cva = batch_chunks_.back().cb_va;
                    csz = batch_chunks_.back().cb_size;
                }
                cb_dump_signal(qid, word_va, b.bytes().data(), (uint32_t) b.bytes().size(), cva, csz);
            }
        }
        return pushed;
    }

    // ---- h1297: the host completion page ---------------------------------
    //
    // Two pieces, the page built once and the closer appended per pass:
    //   page   : one staging_alloc() host page, mapped once at init. A TPC
    //            store into it is visible to a plain volatile CPU load (h1296),
    //            which is what makes a poll a load and not a copy.
    //   closer : one wait_idx chunk that spins on every word this pass
    //            publishes, then (same TPC queue, FIFO) one signal chunk that
    //            writes this pass's sequence into the host page. It joins the
    //            pass's own chunk list, so it costs no extra submission.
    // Off (the default) none of this is allocated or emitted.

    // the poll's inter-load pause (x86 host); the budget still bounds the loop
    static void mirror_pause() {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }

    // Map the host page once (staging_alloc zeroes it). The first pass's target
    // is 1 and the closers write the sequence in execution order, so the page
    // only ever advances; the wait below uses the wrap-safe reached-or-passed
    // rule (pending_pass_queue::completed), never equality, which also makes a
    // page already showing a NEWER pass's sequence (depth 2) count as complete
    // for the older pending pass. The page never needs clearing again.
    bool batch_mirror_init() {
        if (!img_arena_ || batch_wait_va_ == 0 || session_ == nullptr) {
            return false;
        }
        if (!session_->staging_alloc(mirror_page_, 4096)) {
            GGML_LOG_ERROR("ggml-gaudi: batch: MAILBOX_HOST host page failed\n");
            return false;
        }
        mirror_ready_ = true;
        GGML_LOG_INFO("ggml-gaudi: batch: MAILBOX_HOST ready: host page 0x%llx (host %p)\n",
                      (unsigned long long) mirror_page_.host_va, mirror_page_.host);
        return true;
    }

    // The queue the closer (batch_mirror_close) joins, and the queue the
    // pre-tail witness rides (h1317 Item 8): the LAST op record's first queue.
    // Mirrors the reverse scan batch_mirror_close used inline.
    uint32_t batch_closer_qid() const {
        for (auto it = batch_op_recs_.rbegin(); it != batch_op_recs_.rend(); ++it) {
            if (!it->qids.empty()) {
                return it->qids[0];
            }
        }
        return gaudi2_tpc_qid(0);
    }

    // Append this pass's closer to the chunk list: wait_idx on each queue's
    // LAST published word, then a same-queue signal writing the sequence into
    // the host page. Must run before the staging upload so both CBs land in
    // this pass's image. A cache replay carries the closer already (it was
    // stored with the pass).
    bool batch_mirror_close() {
        batch_mirror_closed_ = false;
        if (batch_replay_active_) {
            return true;  // the stored chunk list already carries the closer + advance
        }
        if (!batch_mailbox_host_ || batch_build_words_.empty()) {
            // Depth 2 uses the closer's wait as its sequence-word fence and its
            // advancing chunk as the last action. A pass with no closer would
            // leave the advance unfenced (a later pass could read the word after
            // the increment) or absent (the next pass deadlocks). The engagement
            // gate requires MAILBOX_HOST and a flushed pass always publishes
            // words, so this is a refusal, never a silent skip.
            if (queue_depth_ > 1) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: scal-pass: depth 2 needs the closer (mailbox host %d, %zu words); "
                    "refusing the pass\n",
                    (int) batch_mailbox_host_, batch_build_words_.size());
                return false;
            }
            return true;
        }
        const bool wait_ready = batch_closer_fused_ ? (closer_fused_kernel_ != nullptr) : (wait_idx_kernel_ != nullptr);
        if (!mirror_ready_ || !wait_ready) {
            if (queue_depth_ > 1) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: scal-pass: depth 2 needs the closer wait (mirror %d, wait_idx %d); "
                    "refusing the pass\n",
                    (int) mirror_ready_, (int) (wait_idx_kernel_ != nullptr));
                return false;
            }
            return true;
        }
        const uint32_t     fallback_qid = batch_closer_qid();
        const closer_kind plan = closer_plan_select(batch_mailbox_host_, !batch_build_words_.empty(), mirror_ready_,
                                                    wait_ready, batch_closer_fused_);
        // h1381 (C-A): place the fused closer on a TPC launch queue no chunk of
        // this pass uses, so it is resident and spinning while the ops run.
        // Default ON since h1386; GGML_GAUDI_BATCH_CLOSER_EARLY=0 opts out.
        // `batch_chunks_` at this point holds every chunk the pass has built
        // (op chunks, folded waits, tail signals), so its qids are exactly the
        // used queues. The pick falls back to the shipped last-op queue when
        // the knob is 0, the plan is not fused, the depth is not 1, or every
        // TPC queue is already used (e.g. a 24-part pass).
        closer_early_pick pick;
        pick.qid = fallback_qid;
        if (batch_closer_early_) {
            // h1464 A4: one pass over the chunks builds a bitmask of used TPC
            // indices; only the fused plan consults it.
            uint32_t used_tpc_mask = 0;
            if (plan == closer_kind::fused) {
                for (const auto & c : batch_chunks_) {
                    const uint32_t t = gaudi2_tpc_index_for_qid(c.qid);
                    if (t != GAUDI2_TPC_INDEX_INVALID) {
                        used_tpc_mask |= 1u << t;
                    }
                }
            }
            pick = closer_early_select_mask(true, plan, queue_depth_, used_tpc_mask, batch_tpc_qids_, fallback_qid);
            if (pick.early) {
                closer_early_passes_++;
                if (!closer_early_logged_) {
                    closer_early_logged_ = true;
                    GGML_LOG_INFO("ggml-gaudi: batch: closer dispatched early on an idle TPC queue "
                                  "(GGML_GAUDI_BATCH_CLOSER_EARLY), qid %u\n",
                                  pick.qid);
                }
            } else {
                closer_early_fallbacks_++;
                if (!closer_early_fallback_logged_) {
                    closer_early_fallback_logged_ = true;
                    GGML_LOG_INFO("ggml-gaudi: batch: closer early placement fell back (%s) "
                                  "(GGML_GAUDI_BATCH_CLOSER_EARLY)\n",
                                  closer_early_fallback_name(pick.fallback));
                }
            }
        }
        const uint32_t qid   = pick.qid;
        const uint32_t dcore = gaudi2_qid_dcore(qid);
        // h1382 (C-C): batch_publish_tails() recorded the closer queue's
        // pending word when it skipped that queue's tail chunk; publish it in
        // the tailfold closer's prologue (its own ELF) and drop that queue from
        // the wait list.
        uint64_t closer_pub_va   = 0;
        uint32_t closer_drop_qid = UINT32_MAX;
        if (batch_closer_tailfold_ && !batch_replay_active_) {
            if (plan == closer_kind::fused && closer_tailfold_va_ != 0 && qid == closer_tailfold_qid_) {
                closer_pub_va   = closer_tailfold_va_;
                closer_drop_qid = qid;
                closer_tailfold_passes_++;
                if (!closer_tailfold_logged_) {
                    closer_tailfold_logged_ = true;
                    GGML_LOG_INFO("ggml-gaudi: batch: closer folds the closer queue's tail signal into its prologue "
                                  "(GGML_GAUDI_BATCH_CLOSER_TAILFOLD), qid %u word 0x%llx\n",
                                  qid, (unsigned long long) closer_pub_va);
                }
            } else if (plan != closer_kind::none) {
                closer_tailfold_fallbacks_++;
            }
        }
        closer_tailfold_qid_ = UINT32_MAX;
        closer_tailfold_va_  = 0;
        // h1298: wait on each queue's LAST published word only. Every earlier
        // word on that queue is published by a later chunk on the same queue
        // (the carry prologue, or that queue's tail signal), and a TPC runs a
        // queue FIFO, so the last word is set only after the last op there has
        // retired. batch_last_word_ is filled by pub_take() and
        // batch_publish_tails(). The full-list fallback only fires if the
        // bookkeeping disagrees with the word list; it keeps the wait sound
        // rather than signalling the host page early.
        std::vector<uint32_t> & widx = closer_widx_;
        closer_wait_indices_into(widx, mail_va_, batch_last_word_, batch_build_words_, closer_drop_qid);
        // h1372 candidate C1: with GGML_GAUDI_BATCH_CLOSER_FUSED one fused
        // chunk replaces the wait_idx chunk (and its witness instruments) plus
        // the closer signal; the kernel spins on the same index list and
        // writes the host page only after the whole loop. Every diagnostic
        // that sits between or around those two chunks is refused under fused
        // (see closer_fused_refusal), so this branch has no witness chunks.
        if (plan == closer_kind::fused) {
            if (closer_pub_va != 0) {
                if (!batch_push_closer_fused_tailfold(qid, dcore, widx, mirror_page_.host_va, closer_pub_va)) {
                    return false;
                }
            } else if (!batch_push_closer_fused(qid, dcore, widx, mirror_page_.host_va)) {
                return false;
            }
        } else {
        // h1317 Item 6: the witness signal. One extra signal on this queue,
        // after the tail signals and before the closer's wait_idx, publishing
        // whatever a TPC reads from the args page right now into op 0 slot 23
        // (unused by this pass: the closer waits only on batch_last_word_, and
        // the host word list never includes this slot). The host reads it after
        // a miss to separate "the TPC's read returned 0" from "the store did
        // not land".
        if (batch_witness_) {
            const uint64_t witness_va = mail_va_ + (uint64_t) 23 * sizeof(int32_t);
            if (!batch_push_publish(qid, dcore, witness_va)) {
                return false;
            }
        }
        if (!batch_push_wait_idx(qid, dcore, widx, /*carry*/ 0, nullptr, nullptr,
                                 /*capture_prefixed*/ nullptr,
                                 /*flush_kernel*/ batch_wait_flush_, /*closer*/ true)) {
            return false;
        }
        // h1317 Item 23: the closer witness runs only if the closer wait chunk
        // before it on this queue dispatched and retired (same-engine FIFO).
        if (batch_closer_witness_) {
            if (!batch_push_publish(qid, dcore, mail_va_ + (uint64_t) 23 * sizeof(int32_t), closer_witness_kernel_)) {
                return false;
            }
            if (!closer_witness_engaged_) {
                closer_witness_engaged_ = true;
                GGML_LOG_INFO(
                    "ggml-gaudi: batch: closer-witness engaged — signal_const chunk on qid %u "
                    "between the closer wait and the closer signal, word = op 0 slot 23 "
                    "(GGML_GAUDI_BATCH_CLOSER_WITNESS)\n",
                    qid);
            }
        }
        // h1317 Item 24: with GGML_GAUDI_BATCH_CLOSER_DEVICE the closer
        // signal's store targets a DEVICE mailbox word (op 0 slot 24,
        // mail_va_ + 24 * 4) instead of the host mirror page; everything else is
        // unchanged. With the knob off the chunk stores mirror_page_.host_va
        // exactly as before (every CB is unchanged). The explicit `closer` flag
        // keeps the shipped `signal` kernel even though the retargeted word is no
        // longer the host page (the const / self-witness / fence exclusions key
        // on that flag, not on the address).
        const uint64_t closer_word_va =
            batch_closer_device_ ? mail_va_ + (uint64_t) 24 * sizeof(int32_t) : mirror_page_.host_va;
        if (!batch_push_publish(qid, dcore, closer_word_va, nullptr, /*closer*/ true)) {
            return false;
        }
        }
        // h1331: the launch queue's device-advanced sequence. This is the VERY
        // LAST chunk of the pass, on the closer's queue, after the closer wait
        // (which fenced every queue's last publish) and after the closer signal
        // (which read the old value for the host page). Same-engine FIFO makes it
        // run only after both; the per-launch bracket keeps the next pass from
        // starting before it. Depth 1 emits no such chunk.
        if (seq_word_device_advanced(queue_depth_)) {
            if (!batch_push_seq_advance(qid, dcore)) {
                return false;
            }
        }
        batch_mirror_closed_ = true;
        return true;
    }

    // h1372 candidate C1: the fused closer chunk — one TPC launch that spins on
    // every index in `widx` (each queue's last published word, or the full word
    // list fallback) and ONLY THEN stores the pass sequence into `word_va` (the
    // host-mapped completion page). Descriptor: mailbox {W}, idx {N} (empty when
    // no words), target sequence {1}, word {1}. Same sync-class program shape as
    // batch_push_wait_idx / batch_push_publish. An empty wait list is legal:
    // the kernel's loop is skipped and the page is still written (the same
    // completion semantics as a skipped wait chunk + signal). h1383: do not
    // grow this kernel — its image size is paid per pass (10.3 KB vs 5.8 KB
    // cost 3.1 % tg256); descriptor variants get their own ELF
    // (batch_push_closer_fused_tailfold).
    bool batch_push_closer_fused(uint32_t qid, uint32_t dcore, const std::vector<uint32_t> & widx, uint64_t word_va) {
        if (closer_fused_kernel_ == nullptr) {
            return false;  // loaded only under the knob; a null here is a bug
        }
        if (!tpc::tpc_cmd_sync_ok()) {
            return false;
        }
        const uint64_t idx_va = widx.empty() ? 0 : batch_push_data(widx.data(), widx.size() * sizeof(uint32_t));
        if (!widx.empty() && idx_va == 0) {
            return false;
        }
        tpc::desc wd  = {};
        wd.tensors[0] = tpc::make_tensor_1d(mail_va_, (uint32_t) batch_mail_words_, 4);
        wd.tensors[1] = widx.empty() ? tpc::tensor_desc{} : tpc::make_tensor_1d(idx_va, (uint32_t) widx.size(), 4);
        wd.tensors[2] = tpc::make_tensor_1d(batch_wait_va_, 1, 4);  // the pass sequence to reach
        wd.tensors[3] = tpc::make_tensor_1d(word_va, 1, 4);         // the host completion page word
        wd.so.message = 0u;  // never increment: a 15-bit SO overflows (see desc.so.message)
        uint32_t sslot = 0;
        if (!img_arena_ && !next_so_slot(dcore, sslot)) {
            return false;  // arena: slot 0, a constant (see the main loop)
        }
        wd.so.addr          = gaudi_so_addr(dcore, sslot);
        wd.k.kernel_base_lo = (uint32_t) (closer_fused_kernel_->device_addr & 0xFFFFFFFFu);
        wd.k.kernel_base_hi = (uint32_t) (closer_fused_kernel_->device_addr >> 32);
        wd.k.tid[0][1]      = 1;
        wd.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder b;
        b.reserve(0x2000);
        tpc::program_layout play = tpc::build_program(b, wd, closer_fused_kernel_->device_addr, nullptr, /*pulses*/ 0,
                                                      /*exec_eng_barrier*/ true, tpc::tpc_cmd_sync(),
                                                      tpc::program_role::sync, qid, &prefetch_pass_, &tpc_cmd_op_state_, &tpc_launch_form_state_);
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: closer_fused chunk qid %u words %zu (idx at 0x%llx) word 0x%llx\n", qid,
                          widx.size(), (unsigned long long) idx_va, (unsigned long long) word_va);
        }
        b.align_to(64);
        const size_t before = batch_chunks_.size();
        const bool   pushed = batch_push(b.bytes().data(), b.bytes().size(), qid);
        if (pushed) {
            batch_note_prefixed(before, play.prefixed);
            // One chunk plays both roles: counted as publish so the census
            // remainder (total - publish - wait) stays exactly the op chunks.
            order_tag('P', qid);
            pub_chunks_++;
        }
        return pushed;
    }

    // h1382 (C-C): the tailfold closer chunk — the shipped serial wait + host
    // page store with a publish-on-behalf prologue (its own ELF,
    // kernels/closer_fused_tailfold_gaudi2.c). Descriptor: mailbox {W}, idx {N},
    // target sequence {1}, word {1}, pub_word {1} (the closer queue's pending
    // completion word). Used only on a folded pass; every other pass binds the
    // shipped 4-tensor closer above.
    bool batch_push_closer_fused_tailfold(uint32_t qid, uint32_t dcore, const std::vector<uint32_t> & widx,
                                          uint64_t word_va, uint64_t pub_va) {
        if (closer_fused_tailfold_kernel_ == nullptr) {
            return false;  // loaded only under the knob; a null here is a bug
        }
        if (!tpc::tpc_cmd_sync_ok()) {
            return false;
        }
        const uint64_t idx_va = widx.empty() ? 0 : batch_push_data(widx.data(), widx.size() * sizeof(uint32_t));
        if (!widx.empty() && idx_va == 0) {
            return false;
        }
        tpc::desc wd  = {};
        wd.tensors[0] = tpc::make_tensor_1d(mail_va_, (uint32_t) batch_mail_words_, 4);
        wd.tensors[1] = widx.empty() ? tpc::tensor_desc{} : tpc::make_tensor_1d(idx_va, (uint32_t) widx.size(), 4);
        wd.tensors[2] = tpc::make_tensor_1d(batch_wait_va_, 1, 4);  // the pass sequence to reach
        wd.tensors[3] = tpc::make_tensor_1d(word_va, 1, 4);         // the host completion page word
        wd.tensors[4] = tpc::make_tensor_1d(pub_va, 1, 4);          // the closer queue's pending word to publish
        wd.so.message = 0u;  // never increment: a 15-bit SO overflows (see desc.so.message)
        uint32_t sslot = 0;
        if (!img_arena_ && !next_so_slot(dcore, sslot)) {
            return false;  // arena: slot 0, a constant (see the main loop)
        }
        wd.so.addr          = gaudi_so_addr(dcore, sslot);
        wd.k.kernel_base_lo = (uint32_t) (closer_fused_tailfold_kernel_->device_addr & 0xFFFFFFFFu);
        wd.k.kernel_base_hi = (uint32_t) (closer_fused_tailfold_kernel_->device_addr >> 32);
        wd.k.tid[0][1]      = 1;
        wd.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder b;
        b.reserve(0x2000);
        tpc::program_layout play = tpc::build_program(b, wd, closer_fused_tailfold_kernel_->device_addr, nullptr,
                                                      /*pulses*/ 0, /*exec_eng_barrier*/ true, tpc::tpc_cmd_sync(),
                                                      tpc::program_role::sync, qid, &prefetch_pass_, &tpc_cmd_op_state_, &tpc_launch_form_state_);
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: closer_fused_tailfold chunk qid %u words %zu (idx at 0x%llx) word 0x%llx "
                          "pub 0x%llx\n",
                          qid, widx.size(), (unsigned long long) idx_va, (unsigned long long) word_va,
                          (unsigned long long) pub_va);
        }
        b.align_to(64);
        const size_t before = batch_chunks_.size();
        const bool   pushed = batch_push(b.bytes().data(), b.bytes().size(), qid);
        if (pushed) {
            batch_note_prefixed(before, play.prefixed);
            // One chunk plays both roles: counted as publish so the census
            // remainder (total - publish - wait) stays exactly the op chunks.
            order_tag('P', qid);
            pub_chunks_++;
            behalf_chunks_++;  // h1382 (C-C): the prologue published a tail word
        }
        return pushed;
    }

    // h1317 Item 6: after a mailbox miss (or in the plain copy-read fallback)
    // read the witness slot and print ONE line: the value a TPC published from
    // the args page, the in-flight pass index, the sequence and the expected
    // value. Guarded to one line per pass; a no-op when the knob is off.
    void batch_witness_report(const char * where) {
        if (!batch_witness_ || witness_reported_pass_ == batch_inflight_pass_) {
            return;
        }
        witness_reported_pass_ = batch_inflight_pass_;
        const uint64_t wva     = batch_inflight_mail_base_ + (uint64_t) 23 * sizeof(int32_t);
        int32_t        wit     = 0;
        const bool     got     = session_ != nullptr && session_->copy_d2h(&wit, wva, sizeof(wit));
        fprintf(stderr, "ggml-gaudi: batch: witness [%s] slot 23 = %d%s (pass %llu, seq %d, want %d)\n", where,
                got ? wit : 0, got ? "" : " [read failed]", (unsigned long long) batch_inflight_pass_,
                batch_inflight_seq_, batch_inflight_expected_);
    }

    // h1317 Item 8: the pre-tail witness report. Same shape as the slot-23
    // report above, reading op 0 slot 22 (the value a TPC read from the args
    // page immediately after the last op chunk, before the tail signal). One
    // line per pass; a no-op when the knob is off.
    void batch_witness_pre_report(const char * where) {
        if (!batch_witness_pre_ || witness_pre_reported_pass_ == batch_inflight_pass_) {
            return;
        }
        witness_pre_reported_pass_ = batch_inflight_pass_;
        const uint64_t wva         = batch_inflight_mail_base_ + (uint64_t) 22 * sizeof(int32_t);
        int32_t        pre         = 0;
        const bool     got         = session_ != nullptr && session_->copy_d2h(&pre, wva, sizeof(pre));
        fprintf(stderr, "ggml-gaudi: batch: witness-pre [%s] slot 22 = %d%s (pass %llu, seq %d, want %d)\n", where,
                got ? pre : 0, got ? "" : " [read failed]", (unsigned long long) batch_inflight_pass_,
                batch_inflight_seq_, batch_inflight_expected_);
    }

    // h1317 Item 14: the same-queue tail-witness report. Reads op 0 slot 22
    // (the word the signal_const chunk placed immediately after the tail signal
    // stored 1 into). One line per pass; a no-op when the knob is off.
    void batch_tail_witness_report(const char * where) {
        if (!batch_tail_witness_ || tail_witness_reported_pass_ == batch_inflight_pass_) {
            return;
        }
        tail_witness_reported_pass_ = batch_inflight_pass_;
        const uint64_t wva          = batch_inflight_mail_base_ + (uint64_t) 22 * sizeof(int32_t);
        int32_t        tw           = 0;
        const bool     got          = session_ != nullptr && session_->copy_d2h(&tw, wva, sizeof(tw));
        fprintf(stderr, "ggml-gaudi: batch: tail-witness [%s] slot22=%d (0x%08x)%s (pass %llu, seq %d, want %d)\n",
                where, got ? tw : 0, got ? (uint32_t) tw : 0u, got ? "" : " [read failed]",
                (unsigned long long) batch_inflight_pass_, batch_inflight_seq_, batch_inflight_expected_);
    }

    // h1317 Item 23: the closer-witness report — op 0 slot 23, written by the
    // signal_const chunk placed between the closer wait and the closer signal.
    // One line per pass; a no-op when the knob is off.
    void batch_closer_witness_report(const char * where) {
        if (!batch_closer_witness_ || closer_witness_reported_pass_ == batch_inflight_pass_) {
            return;
        }
        closer_witness_reported_pass_ = batch_inflight_pass_;
        const uint64_t wva            = batch_inflight_mail_base_ + (uint64_t) 23 * sizeof(int32_t);
        int32_t        cw             = 0;
        const bool     got            = session_ != nullptr && session_->copy_d2h(&cw, wva, sizeof(cw));
        fprintf(stderr, "ggml-gaudi: batch: closer-witness [%s] slot23=%d (0x%08x)%s (pass %llu, seq %d, want %d)\n",
                where, got ? cw : 0, got ? (uint32_t) cw : 0u, got ? "" : " [read failed]",
                (unsigned long long) batch_inflight_pass_, batch_inflight_seq_, batch_inflight_expected_);
    }

    // h1317 Item 9: the dual-store witness report. Same shape as the reports
    // above, reading op 0 slot 21 (the second word signal_dual stored the value
    // it read into). Slot 21 = expected with slot 0 = 0 means the load was fine
    // and slot 0's store was lost/zeroed after it; both 0 means the load was bad
    // or both stores were lost. One line per pass; a no-op when the knob is off.
    void batch_witness_dual_report(const char * where) {
        if (!batch_signal_dual_ || witness_dual_reported_pass_ == batch_inflight_pass_) {
            return;
        }
        witness_dual_reported_pass_ = batch_inflight_pass_;
        const uint64_t wva          = batch_inflight_mail_base_ + (uint64_t) 21 * sizeof(int32_t);
        int32_t        dual         = 0;
        const bool     got          = session_ != nullptr && session_->copy_d2h(&dual, wva, sizeof(dual));
        fprintf(stderr, "ggml-gaudi: batch: witness-dual [%s] slot 21 = %d%s (pass %llu, seq %d, want %d)\n", where,
                got ? dual : 0, got ? "" : " [read failed]", (unsigned long long) batch_inflight_pass_,
                batch_inflight_seq_, batch_inflight_expected_);
    }

    // h1317 Item 10: the sentinel witness report. Same shape as the reports
    // above, reading op 0 slot 20 (the constant 0x5A5A5A5A signal_sentinel
    // stored). 0x5A5A5A5A means the chunk's stores LAND, so a slot-0 miss is a
    // bad load; anything else means the stores were lost. One line per pass; a
    // no-op when the knob is off.
    void batch_witness_sentinel_report(const char * where) {
        if (!batch_signal_sentinel_ || witness_sentinel_reported_pass_ == batch_inflight_pass_) {
            return;
        }
        witness_sentinel_reported_pass_ = batch_inflight_pass_;
        const uint64_t wva              = batch_inflight_mail_base_ + (uint64_t) 20 * sizeof(int32_t);
        int32_t        sen              = 0;
        const bool     got              = session_ != nullptr && session_->copy_d2h(&sen, wva, sizeof(sen));
        fprintf(stderr,
                "ggml-gaudi: batch: witness-sentinel [%s] slot 20 = %d (0x%08x)%s (pass %llu, seq %d, want %d)\n",
                where, got ? sen : 0, (unsigned) (got ? sen : 0), got ? "" : " [read failed]",
                (unsigned long long) batch_inflight_pass_, batch_inflight_seq_, batch_inflight_expected_);
    }

    // h1317 Item 11: the self-witness report. Reads op 0 slot 21 (what the
    // self-witnessing publish read back from its own word) AND op 0 slot 0 (the
    // word itself). Slot 21 = the sequence with slot 0 = the sequence means the
    // tail's store lands and survives an invalidate, so the fault is in the
    // wait's read; slot 21 = 0 with slot 0 = 0 means the chunk read 0; slot 21 =
    // 0x5A5A5A5A means the chunk did not execute. One line per pass; a no-op
    // when the knob is off.
    void batch_witness_self_report(const char * where) {
        if (!batch_signal_selfwitness_ || witness_self_reported_pass_ == batch_inflight_pass_) {
            return;
        }
        witness_self_reported_pass_ = batch_inflight_pass_;
        const uint64_t w21          = batch_inflight_mail_base_ + (uint64_t) 21 * sizeof(int32_t);
        const uint64_t w0           = batch_inflight_mail_base_;
        int32_t        v21          = 0;
        int32_t        v0           = 0;
        const bool     got21        = session_ != nullptr && session_->copy_d2h(&v21, w21, sizeof(v21));
        const bool     got0         = session_ != nullptr && session_->copy_d2h(&v0, w0, sizeof(v0));
        fprintf(
            stderr,
            "ggml-gaudi: batch: witness-self [%s] slot 21 = %d (0x%08x), slot 0 = %d%s (pass %llu, seq %d, want %d)\n",
            where, got21 ? v21 : 0, (unsigned) (got21 ? v21 : 0), got0 ? v0 : 0,
            (got21 && got0) ? "" : " [read failed]", (unsigned long long) batch_inflight_pass_, batch_inflight_seq_,
            batch_inflight_expected_);
    }

    // The host-page word wait: a volatile load, a pause between loads, bounded
    // by the batch budget. On a miss print one line and run the ordinary copy
    // read for this pass, so the run always completes.
    bool batch_wait_words_host_pass() {
        if (!mirror_ready_ || !batch_inflight_mirror_) {
            return batch_wait_words_pass();
        }
        using host_clock                   = std::chrono::steady_clock;
        volatile int32_t *           word  = reinterpret_cast<volatile int32_t *>(mirror_page_.host);
        // The host page holds the pass SEQUENCE written by the closer signal
        // (which keeps the shipped `signal` even under the const protocol). So
        // this wait targets the sequence, not the mailbox flags (which are 1
        // under const and feed only the fallback copy read).
        const int32_t                want  = batch_inflight_host_want_;
        static const double          bud      = (double) hlthunk_session::batch_timeout_us;
        const host_clock::time_point t0       = host_clock::now();
        const bool                   throttle = batch_wait_clock_throttle_;
        size_t                       polls    = 0;
        int32_t                      last     = 0;
        for (;;) {
            last = *word;
            polls++;
            // R5: the page may already hold a NEWER pass's sequence (the
            // closer of pass N ran before the host looked for N-1). Completion
            // is "reached or passed", wrap-safe, never equality.
            if (pending_pass_queue::completed(last, want)) {
                break;
            }
            // h1377: the completed() check still runs every poll; the clock is
            // read every poll with the knob OFF, else on the first failed poll
            // and every k_wait_clock_throttle_polls polls thereafter.
            if (wait_clock_due(polls, throttle)) {
                const double us = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
                if (us > bud) {
                    mirror_host_polls_ += polls;
                    mirror_host_fallbacks_++;
                    fprintf(stderr,
                            "ggml-gaudi: batch: mailbox host wait missed (word %d != %d, %zu polls, %llu us) — "
                            "falling back to the copy read for this pass\n",
                            last, want, polls, (unsigned long long) us);
                    batch_witness_report("host miss");
                    batch_witness_pre_report("host miss");
                    batch_tail_witness_report("host miss");
                    batch_closer_witness_report("host miss");
                    batch_witness_dual_report("host miss");
                    batch_witness_sentinel_report("host miss");
                    batch_witness_self_report("host miss");
                    return batch_wait_words_pass();
                }
            }
            mirror_pause();
        }
        mirror_host_polls_ += polls;
        mirror_host_success_++;
        word_waits_ += batch_inflight_words_.size();
        return true;
    }

    // ---- h29 publish-on-behalf bookkeeping -------------------------------
    //
    // One entry per queue: the completion word of the last chunk pushed on it
    // that no later chunk has published yet. Every chunk that is pushed while a
    // word is pending takes it as its `carry` and publishes it in its prologue;
    // op chunks then leave their own word pending. Whatever is still pending
    // when the pass is closed becomes one real `signal` chunk per queue — the
    // only publish chunks the pass pays for.
    uint64_t pub_take(uint32_t qid) {
        const auto it = batch_pub_pending_.find(qid);
        if (it == batch_pub_pending_.end()) {
            return 0;
        }
        const uint64_t w = it->second;
        it->second       = 0;
        // h1298: the chunk that took it publishes this word in its prologue (or
        // re-puts it for a later chunk / the tail signal). Either way it is set
        // only after the op that produced it retired on this FIFO queue, so the
        // closer may wait on it; keep the latest one per queue.
        if (batch_mailbox_host_ && w != 0) {
            batch_last_word_[qid] = w;
        }
        return w;
    }

    void pub_put(uint32_t qid, uint64_t word) { batch_pub_pending_[qid] = word; }

    // ---- S26: the fence carrier (GGML_GAUDI_ORDER_FENCE) -------------------
    //
    // Card-proven pieces (intel/gaudi-mme-instr-re/s26/FINDINGS.md §13-§16):
    //   * a TPC descriptor's completion sync object WRITES the value in
    //     desc.so.message when the launch retires (0x80000001 = add 1; a plain
    //     value = write it), so one pass's launch sequence needs no reset,
    //     no counter and no overflow management;
    //   * a monitor armed on an already-satisfied SOB still fires, so the arm
    //     may be submitted in the existing chunk order — no pass-wide pre-pass;
    //   * the monitor's payload write reaches the arming QMAN's
    //     CP_FENCE<f>_RDATA_<stream>, and packet_fence stalls on it.
    //
    // Only same-dcore dependencies can use it: a monitor watches its own SM's
    // SOBs, and a QMAN messages only its own dcore's SM (S9). Cross-dcore
    // dependencies keep the spin chunk.
    static uint32_t order_so_slot(uint32_t qid) {
        // one SOB per TPC queue within its dcore, stable across passes; the
        // streams of one queue share it (this path only submits stream 0)
        return (qid / GAUDI2_PQ_PER_QMAN) % GAUDI2_TPC_PER_DCORE;
    }

    // the per-dcore reset SOB: one object that, when it takes an edge, fires
    // every reset monitor at once and zeroes all of that dcore's fence counters
    static constexpr uint32_t order_so_reset_slot = GAUDI2_TPC_PER_DCORE;  // slot 390 of the band
    // ---- h66: WHY THE CARRIER FAULTED, AND WHERE ITS SOBs MUST LIVE --------
    //
    // An SOB object's address is `objs_base + id*4` (smsync::sob_addr), and the
    // driver's `first_available_sync_object` is 437 on this card: every id
    // BELOW it belongs to the KMD. The carrier put its ordering objects at ids
    // 32..37 — objects the TPC does not own — so the SM refused the TPC's
    // completion write and raised `tpc_lbw_bresp_err`
    // (DCORE0_TPC0_AXI_ERR_RSP, 4/4 across h65 and h66). Isolating it needed
    // GGML_GAUDI_ORDER_FENCE_SO_WRITE=0: `so.message = 0` is still a WRITE of 0
    // at `so.addr`, so dropping the value does not drop the faulting access.
    //
    // The arm register is NOT the limit: mon_arm_for_sob packs `sob_id >> 3`
    // into the 8-bit `sid` field (the one-hot-CLEAR `mask` picks the object
    // inside the group), so any id up to 2047 is addressable — the earlier
    // "stay under 256" note confused the group index with the object id.
    //
    // The six ordering objects therefore come from the LAUNCHER'S OWN SO slot
    // space (`gaudi_so_addr`: ids 438 + 2*slot, every one >=
    // first_available_sync_object), taken from a band just past the per-pass
    // slot budget so the pass counter (0..so_slots_max-1) can never collide.
    static constexpr uint32_t order_so_slot_count = GAUDI2_TPC_PER_DCORE;

    uint32_t order_so_obj(uint32_t slot) const {
        // gaudi_so_addr's byte offset over the 4-byte SOB stride
        return (0x6D8u + slot * 8u) / 4u;
    }

    // the ordering SOB object id for the queue that owns slot k of the band;
    // the id is the same number in every dcore's OBJS block
    uint32_t order_so_idx(uint32_t qid, uint32_t dcore) const {
        (void) dcore;
        return order_so_obj(order_so_slot_base + order_so_slot(qid));
    }

    // the 32-bit SO offset the descriptor carries (identical to gaudi_so_addr,
    // which is the card-proven form the rest of the launcher submits)
    uint32_t order_so_off(uint32_t dcore, uint32_t qid) const {
        return gaudi_so_addr(dcore, order_so_slot_base + order_so_slot(qid));
    }

    // the absolute SM address of ordering slot k on `dcore`
    uint64_t order_so_abs(uint32_t dcore, uint32_t k) const {
        return 0x1000007F00000000ull | gaudi_so_addr(dcore, order_so_slot_base + k);
    }

    // item 0: every producer queue's launch index must still fit the 8-bit
    // field. Evaluated in the arm predicate (an arm that cannot be encoded
    // falls back to the spin chunk); the arithmetic is the host-tested
    // smsync::fence_index_fits.
    bool order_fence_index_ok(const std::vector<uint32_t> & pq) {
        for (uint32_t q : pq) {
            const auto     it = order_launch_idx_.find(q);
            const uint32_t n  = it != order_launch_idx_.end() ? it->second : 1u;
            if (!smsync::fence_index_fits(n)) {
                if (!order_idx_warned_) {
                    order_idx_warned_ = true;
                    GGML_LOG_ERROR(
                        "ggml-gaudi: S26: queue %u pushed %u launches this pass — the "
                        "completion index is 8 bits; using the spin chunk\n",
                        q, n);
                }
                return false;
            }
        }
        return true;
    }

    // h73: the driver's wait/signal pair, resolved once. Struct layouts are the
    // image's (hlthunk.h:246-258 and :278-301); using dlopen keeps the shim and
    // the CI stub untouched until the carrier is proven.
    struct drv_api {
        bool ok                            = false;
        int (*signal)(int, void *, void *) = nullptr;
        int (*wait)(int, void *, void *)   = nullptr;
    };

    static const drv_api & order_drv_api() {
        static const drv_api a = [] {
            drv_api r{};
            void *  lib = dlopen("libhl-thunk.so", RTLD_NOW);
            if (lib == nullptr) {
                return r;
            }
            r.signal = (int (*)(int, void *, void *)) dlsym(lib, "hlthunk_signal_submission");
            r.wait   = (int (*)(int, void *, void *)) dlsym(lib, "hlthunk_wait_for_signal");
            r.ok     = r.signal != nullptr && r.wait != nullptr;
            return r;
        }();
        return a;
    }

    // signal on every producer queue, then one wait CS per signal on the consumer
    bool order_drv_emit(const order_drv_wait & w) {
        const drv_api & api = order_drv_api();
        if (!api.ok) {
            GGML_LOG_ERROR("ggml-gaudi: S26: driver wait/signal unavailable\n");
            return false;
        }

        struct sig_in {
            void *   chunks_restore;
            uint32_t num_chunks_restore;
            uint32_t queue_index;
            uint32_t flags;
        };

        struct sig_out {
            uint64_t seq;
            uint32_t status;
            uint32_t sob_base_addr_offset;
            uint16_t sob_count_before_submission;
        };

        struct wait_data {
            union {
                uint64_t * signal_seq_arr;
                uint64_t   encaps_signal_seq;
            };

            uint32_t signal_seq_nr;
            uint32_t queue_index;
            uint32_t flags;
            uint32_t collective_engine_id;
            uint32_t encaps_signal_offset;
        };

        struct wait_in {
            void *     chunks_restore;
            uint32_t   num_chunks_restore;
            uint64_t * hlthunk_wait_for_signal;
            uint32_t   num_wait_for_signal;
            uint32_t   flags;
        };

        struct wait_out {
            uint64_t seq;
            uint32_t status;
        };

        for (uint32_t p : w.pq) {
            sig_in  si{};
            sig_out so{};
            si.queue_index = p;
            if (drv_waits_ == 0) {
                fprintf(stderr, "[s26-drv] first wait: cq %u <- %zu producer(s) q%u\n", w.cqid, w.pq.size(), p);
            }
            if (api.signal(session_->fd(), &si, &so) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: S26: signal on qid %u failed\n", p);
                return false;
            }
            wait_data wd{};
            wait_in   wi{};
            wait_out  wo{};
            wd.signal_seq_arr          = &so.seq;
            wd.signal_seq_nr           = 1;
            wd.queue_index             = w.cqid;
            wi.hlthunk_wait_for_signal = (uint64_t *) &wd;
            wi.num_wait_for_signal     = 1;
            if (api.wait(session_->fd(), &wi, &wo) != 0) {
                GGML_LOG_ERROR("ggml-gaudi: S26: wait on qid %u for qid %u failed\n", w.cqid, p);
                return false;
            }
            drv_waits_++;
        }
        return true;
    }

    // h68: would this arm wait on a producer launch that sits BEHIND that
    // producer queue's own gate? A packet_fence blocks its queue, so such a
    // launch can never run and the wait can never be satisfied — rung
    // `fence_cycle` is exactly that shape and deadlocks with an acyclic
    // dependency graph (FINDINGS §27.30). `order_q_gate_live_` records, per
    // queue, the launch count at the moment its last gate was emitted; launches
    // numbered at or above that live behind it. A consumer with a forward
    // dependency keeps the spin chunk.
    bool order_forward_arm(const std::vector<uint32_t> & pq, const std::vector<uint32_t> & pq_end) {
        for (size_t i = 0; i < pq.size(); i++) {
            const auto g = order_q_gate_live_.find(pq[i]);
            if (g == order_q_gate_live_.end()) {
                continue;  // this producer queue has no gate yet: nothing blocks it
            }
            const auto     it     = order_launch_idx_.find(pq[i]);
            const uint32_t live   = it != order_launch_idx_.end() ? it->second : 1u;
            const uint32_t n_done = (i < pq_end.size() && pq_end[i] != 0) ? pq_end[i] : live;
            if (n_done - 1u >= g->second) {
                return true;
            }
        }
        return false;
    }

    // the arming QMAN's fence counter: getQMANBase + 0x290 + 0x14*fence +
    // 4*stream (vendor getCPFenceOffset; the card readback in §13)
    static uint64_t order_fence_addr(uint32_t qid, uint32_t fence_id) {
        return scal_init_dccm_block(gaudi2_queue_to_arc_cpu(qid)) + QMAN_DCCM_WINDOW + 0x290ull + 0x14ull * fence_id +
               4ull * (qid % GAUDI2_PQ_PER_QMAN);
    }

    uint32_t order_mon0(uint32_t dcore) {
        if (dcore < 4 && order_mon_base_dcore_[dcore] != UINT32_MAX) {
            return order_mon_base_dcore_[dcore];
        }
        uint32_t         base = order_mon_base_;
        smsync::sm_ids & pool = smsync::sm_ids::instance();
        if (!order_mon_forced_ && session_ != nullptr && pool.ensure(session_->fd(), dcore, &session_->hw_ip())) {
            base = pool.acquire(dcore, 24).mon;
        }
        if (dcore < 4) {
            order_mon_base_dcore_[dcore] = base;
        }
        return base;
    }

    // the consumer-side gate: one monitor per producer queue, armed on that
    // queue's SOB at this pass's sequence, writing this QMAN's fence; then one
    // packet_fence per monitor. Replaces batch_push_wait_idx entirely.
    //
    // The fence value is the pass generation, not a constant: the register
    // keeps its last written value until packet_fence retires, and a sticky 1
    // would let every later pass open without waiting (measured — the first
    // A/B produced garbage). Generation semantics:
    //   * the monitor writes the arm target (`(generation << 8) | index`) into
    //     the fence counter when the producer's SOB reaches it;
    //   * packet_fence waits for `>= target`; its dec = 1 returns the counter
    //     to 0 between passes (FINDINGS §16 variant 3), so nothing resets the
    //     fence per pass;
    //   * this CB does NOT zero the ordering SOB. Within a generation every
    //     stale value is smaller than the target, but across the 127-pass wrap
    //     the previous cycle's 127 satisfies the new cycle's `>= 1`, so a
    //     separate reset CS zeroes the objects first (item 0).
    bool batch_push_arm_fence(uint32_t                      qid,
                              uint32_t                      dcore,
                              const std::vector<uint32_t> & pq,
                              const std::vector<uint32_t> & pq_end,
                              uint32_t                      oseq,
                              uint64_t                      carry,
                              const std::vector<uint32_t> & deps) {
        // h68: one monitor SET per arm, not per queue — and the slot must be
        // counted independently of order_arms_, which only the leading-CS form
        // populates. Using order_arms_.size() here gave EVERY arm in the vendor
        // shape mon361, so each arm overwrote the previous arm's monitor and
        // only the last fence could ever open (poll dump, FINDINGS §27.20).
        const uint32_t mon0 = order_mon0(dcore) + order_arm_seq_ * 4u;
        order_arm_seq_++;
        // h66: print the ACTUAL addresses once per dcore. The h65 record could
        // not say which SOB objects a descriptor wrote, which is why the
        // address never got ruled in or out.
        if (dcore < 4 && !order_cfg_logged_[dcore]) {
            order_cfg_logged_[dcore] = true;
            fprintf(stderr,
                    "[s26-so] dcore %u: descriptors write SO objects %u..%u "
                    "(slots %u..%u, addr 0x%llx), monitors %u..%u, so_write=%d\n",
                    dcore, order_so_idx(qid, dcore), order_so_obj(order_so_slot_base + order_so_slot_count - 1u),
                    order_so_slot_base, order_so_slot_base + order_so_slot_count - 1u,
                    (unsigned long long) order_so_abs(dcore, 0), mon0, mon0 + (uint32_t) pq.size() * 4u - 1u,
                    (int) order_so_write_);
        }
        if (carry != 0) {
            // keep h29's bookkeeping honest: the carry word is published by the
            // kernel prologue of the next chunk, not here
            pub_put(qid, carry);
        }
        if (pq.empty()) {
            return true;
        }
        // h68: the value this edge's monitor writes into the fence counter, and
        // the target its wait compares `>=` against. It must fit the fence's
        // 8-bit target and be unique within the pass (the registers are zeroed
        // at the start of every pass, so a stale value cannot satisfy it).
        if (order_pass_edge_ >= 250u) {
            return false;  // the pass is out of 8-bit edge values: keep the spin
        }
        const uint32_t edge_val = ++order_pass_edge_;
        // this queue's launches numbered from here on sit behind the gate
        // emitted below and cannot run until it opens (FINDINGS §27.30). A queue
        // is FIFO, so the FIRST gate of the pass binds every later launch —
        // keep it, never overwrite with a later gate's higher count.
        order_q_gate_live_.emplace(qid, order_launch_idx_.count(qid) ? order_launch_idx_[qid] : 0u);

        // ---- (1) the ARM: monitors only, device-resident, submitted as the
        // pass's FIRST CS, before any producer can run -----------------------
        //
        // Monitors are EDGE-triggered, not level: rung `so_signal` on 2026-11-05
        // prints "arm on an already-satisfied SOB: silent :: EDGE-TRIGGERED
        // (arms must precede every producer chunk)" — the opposite of what
        // FINDINGS §23 recorded, and the reason this cannot stay where the wait
        // chunk used to be.
        cb::builder b;
        uint32_t    dbg_armw = 0;
        if (order_sig_ && pq_end.size() == pq.size()) {
            // ---- h68 V2: no monitors at all -----------------------------------
            // Card-proven (FINDINGS §27.21): a QMAN msg_long can write a CP
            // fence register (probe 2) and a write emitted as a chunk on the
            // PRODUCER queue satisfies a gate on the CONSUMER queue (probe 3).
            // The producer's launches carry an engine barrier, so the QMAN does
            // not retire the signal chunk until the TPC work is done.
            for (uint32_t i = 0; i < pq.size(); i++) {
                cb::builder s;
                s.msg_long(order_fence_addr(qid, i), edge_val, cb::barrier::eng_msg);
                s.nop();
                s.align_to(64);
                if (!batch_push(s.bytes().data(), s.bytes().size(), pq[i])) {
                    return false;
                }
                order_tag('P', edge_val);  // producer-side fence-register write
            }
            if (!order_fence_nowait_) {
                cb::builder g;
                for (uint32_t i = 0; i < pq.size(); i++) {
                    // dec 0: the value stands, and the per-pass reset below
                    // zeroes the registers before the next pass can reuse them.
                    g.fence((uint8_t) i, 0, (uint8_t) edge_val, order_bar_);
                }
                g.nop();
                g.align_to(64);
                if (!batch_push(g.bytes().data(), g.bytes().size(), qid)) {
                    return false;
                }
                order_tag('G', edge_val);
            }
            fence_arms_++;
            order_dbg_last_.cqid  = qid;
            order_dbg_last_.dcore = dcore;
            order_dbg_last_.mon0  = 0;
            order_dbg_last_.edge  = edge_val;
            order_dbg_last_.npq   = (uint32_t) std::min<size_t>(pq.size(), 4);
            for (uint32_t i = 0; i < order_dbg_last_.npq; i++) {
                order_dbg_last_.pq[i] = pq[i];
            }
            if (dcore < 4 && order_reset_qid_[dcore] == UINT32_MAX) {
                order_reset_qid_[dcore] = qid;
            }
            return true;
        }
        // h69 §27.32: print the fence bookkeeping as VALUES, per emitted arm,
        // as of the arm's own build position. §27.31's `[s26-fwd]` boolean hid
        // them, and a stale `order_op_end_count` reads as a small "safe" number.
        //   arm@      this gate chunk's index in the flattened pass chunk list;
        //   dep/q     the dependency op and the producer queue it runs on;
        //   op_end    order_op_end_count(dep, q) — the map lookup the target
        //             came from;
        //   target    the launch count the monitor fires at (n_done, 1-based);
        //   live      order_launch_idx_[q] at THIS arm's build position;
        //   chunks    order_launch_chunk_[q].size() — launches with a real
        //             chunk in the pass image (a live > chunks split is
        //             hypothesis 2: the index advanced for a launch that is
        //             not in the list);
        //   need@     the chunk index of launch (target-1), the one the monitor
        //             needs, or "none" when that launch has no chunk yet;
        //   gate_live order_q_gate_live_[q] — the FIRST gate's launch count on
        //             q, i.e. the launches behind that gate;
        //   safe      target <= live at this build position (the pre-registered
        //             falsifier's condition).
        if (session_knobs::instance().order_fence_trace()) {
            const uint32_t arm_chunk = (uint32_t) batch_chunks_.size();
            for (uint32_t dep : deps) {
                const batch_op_rec & rec = batch_op_recs_[dep];
                for (uint32_t p = 0; p < rec.parts && p < rec.qids.size(); p++) {
                    const uint32_t q = rec.qids[p];
                    if (q == qid) {
                        continue;  // same-queue: ordered by FIFO, not by an arm
                    }
                    const auto pit = std::find(pq.begin(), pq.end(), q);
                    if (pit == pq.end()) {
                        continue;  // cross-dcore or over the producer cap: spin path
                    }
                    const size_t   k      = (size_t) (pit - pq.begin());
                    const auto     lit    = order_launch_idx_.find(q);
                    const uint32_t live   = lit != order_launch_idx_.end() ? lit->second : 1u;
                    const uint32_t target = (order_target_live_ || pq_end[k] == 0) ? std::max(1u, live) : pq_end[k];
                    const auto     cit    = order_launch_chunk_.find(q);
                    const uint32_t chunks = cit == order_launch_chunk_.end() ? 0u : (uint32_t) cit->second.size();
                    char           need[24];
                    if (cit != order_launch_chunk_.end() && target >= 1u && target <= cit->second.size()) {
                        snprintf(need, sizeof(need), "%u", cit->second[target - 1u]);
                    } else {
                        snprintf(need, sizeof(need), "none");
                    }
                    const auto git = order_q_gate_live_.find(q);
                    char       gl[16];
                    if (git == order_q_gate_live_.end()) {
                        snprintf(gl, sizeof(gl), "none");
                    } else {
                        snprintf(gl, sizeof(gl), "%u", git->second);
                    }
                    fprintf(stderr,
                            "[s26-bk] arm@%u cq%u dc%u edge=%u dep%u q%u op_end=%u target=%u "
                            "live=%u chunks=%u need@=%s gate_live=%s safe=%d\n",
                            arm_chunk, qid, dcore, edge_val, dep, q, order_op_end_count(dep, q), target, live, chunks,
                            need, gl, (target <= live) ? 1 : 0);
                }
            }
        }
        for (uint32_t i = 0; i < pq.size(); i++) {
            // A monitor that already fired keeps a status bit, and the launcher
            // re-arms the same 24 ids every pass (the vendor's
            // MonitorStateMachine clears MON_STATUS between uses). One extra
            // msg_long; probe S26, FINDINGS §19. `ORDER_VENDOR_ARM` drops it:
            // generateWaitCommand emits no status write and no mon_config.
            if (!order_vendor_arm_) {
                b.msg_long(sm_glbl::objs_base(dcore) + sm_objs::MON_STATUS_REG + (uint64_t) (mon0 + i) * 4, 0,
                           order_bar_);
            }
            smsync::monitor_desc m{};
            m.dcore        = dcore;
            m.mon_id       = mon0 + i;
            m.config       = sm_objs::mon_config_word(/*long_sob*/ false, /*cq_en*/ false,
                                                /*wr_num_minus_1*/ 0, order_lbw_);
            m.payload_addr = order_fence_addr(qid, i);
            // The vendor's exact action (Synapse
            // CommandBufferPktGenerator::generateWaitCommand): the monitor writes
            // the constant 1 and the wait is Fence(target=1, dec=1), so each
            // wait CONSUMES what it waited for. That is only sound because each
            // wait carries its own monitor — which is what this arm CB does now
            // (one monitor set per arm, not per queue). Measured against the
            // alternatives: FINDINGS §27.7 (dec=1 with a SHARED monitor spends
            // the fire and the next wait stalls) and §27.9.
            m.payload_data = 1;
            smsync::emit_monitor(b, m, order_bar_, order_vendor_arm_);
            // The arm compares `>=` on a generation that rises every pass. The
            // arm word is the vendored SPEC form (sid:8@0 | mask:8@8 | sop:1@16
            // | sod:15@17, mon_arm_for_sob packs the SOB's group and mask). The
            // vendor runtime helper's packing (((target*2)|mask)<<16 | isEqual<<8
            // | sobj_id) never fired (§24).
            //
            // h68: the target is the producer queue's launch index at the END
            // of the dependency op — a launch that provably precedes this
            // consumer AND this queue's own earlier gates, which is what makes
            // the wait well-founded. The build-position form (the queue's live
            // count) names launches that can sit behind the producer queue's
            // own gate, and pointer-then-goes-forward is exactly the cycle;
            // measured 0x503 against `prod 0x500` for a whole poll (FINDINGS
            // §27.28). ORDER_FENCE_TARGET=live restores that form for A/B.
            const auto     it_idx   = order_launch_idx_.find(pq[i]);
            const uint32_t live     = it_idx != order_launch_idx_.end() ? it_idx->second : 1u;
            const uint32_t n_done   = order_target_live_ ?
                                          std::max(1u, live) :
                                          (i < pq_end.size() && pq_end[i] != 0 ? pq_end[i] : std::max(1u, live));
            const uint16_t arm_val  = (uint16_t) smsync::fence_so_value(oseq, n_done - 1u);
            const uint32_t arm_word = sm_objs::mon_arm_for_sob(order_so_idx(pq[i], dcore), arm_val, /*equal*/ false);
            b.msg_long(smsync::mon_addr(dcore, mon0 + i, smsync::mon_reg::arm), arm_word, order_bar_);
            if (i == 0) {
                dbg_armw = arm_word;
            }
            {
                uint32_t & mx = order_arm_max_sod_[pq[i]];
                mx            = std::max(mx, (uint32_t) (arm_word >> 17));
            }
        }
        b.nop();
        b.align_to(64);
        if (order_arm_early_ && !order_arm_push(qid, b)) {
            return false;
        }

        if (session_knobs::instance().order_fence_trace()) {
            fprintf(stderr, "[s26-arm] qid %u dcore %u seq %u mon %u fence0 0x%llx producers %zu", qid, dcore, oseq,
                    mon0, (unsigned long long) order_fence_addr(qid, 0), pq.size());
            for (uint32_t q : pq) {
                fprintf(stderr, " (qid %u sob %u)", q, order_so_idx(q, dcore));
            }
            fprintf(stderr, "\n");
        }
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: arm qid %u dcore %u seq %u: %zu monitor(s)\n", qid, dcore, oseq, pq.size());
        }

        // ---- (2) the GATE: packet_fence at the CONSUMER's own position ------
        //
        // A queue runs its CBs in submission order, so a `packet_fence` emitted
        // ahead of that queue's own producer chunks stalls the queue and the
        // producers never run — every consumer then waits forever. That is
        // precisely what the h65 "3 CS" split did (it kept the fence inside the
        // arm CB, which the split dragged in front of the producers): measured
        // as `CS 198 has not finished in 30 seconds`, no AXI error. Here the
        // fence rides the chunk list where the spin chunk used to be, i.e. after
        // everything this queue has already been told to do and before this
        // consumer's own work.
        if (!order_fence_nowait_ && order_so_write_) {
            cb::builder f;
            if (order_fence_probe_) {
                // h68: probes of the transport, not the design.
                //   1 = fence{dec 0, target 0}: satisfied by construction.
                //   2 = the QMAN writes 1 to the address we would arm a monitor
                //       at, then the gate waits for 1 — separates "wrong
                //       address" from "the CP does not see the SM's write".
                //   3 = as 2 but the write is a chunk on the PRODUCER queue,
                //       behind its launches (which carry an engine barrier), so
                //       a QMAN signal can be ordered after the TPC work. If this
                //       retires, the carrier needs no monitors at all.
                if (order_fence_probe_ == 3) {
                    cb::builder s;
                    s.msg_long(order_fence_addr(qid, 0), 1, cb::barrier::eng);
                    s.nop();
                    s.align_to(64);
                    if (!batch_push(s.bytes().data(), s.bytes().size(), pq[0])) {
                        return false;
                    }
                    order_tag('P', 1);
                    f.fence(0, 0, 1, cb::barrier::none);
                } else if (order_fence_probe_ == 2) {
                    f.msg_long(order_fence_addr(qid, 0), 1, cb::barrier::eng);
                    f.fence(0, 0, 1, cb::barrier::none);
                } else {
                    f.fence(0, 0, 0, cb::barrier::eng);
                }
                f.nop();
                f.align_to(64);
                if (!batch_push(f.bytes().data(), f.bytes().size(), qid)) {
                    return false;
                }
                order_tag('G', (uint32_t) order_fence_probe_);
                fence_arms_++;
                return true;
            }
            if (!order_arm_early_) {
                // VENDOR SHAPE (Synapse CommandBufferPktGenerator::
                // generateWaitCommand): the monitor's config/payload/arm packets
                // sit in the SAME command buffer as the gate, immediately before
                // it. The producer is on another queue and has not finished, so
                // the edge still arrives after the arm; no leading arm CS is
                // needed, and none is submitted.
                f.raw_bytes(b.bytes().data(), b.bytes().size());
            }
            for (uint32_t i = 0; i < pq.size(); i++) {
                // vendor form: GenFence::generatePacket(target=1, dec=1, id).
                // The retirements consume the monitor's write, so nothing has to
                // be zeroed between passes and no value has to fit 8 bits.
                // h68: NO barrier by default. The launcher used to force an
                // engine barrier here while the card-proven rung
                // (`fence_multi`, qid 24 and qid 132) submits the fence with
                // none — and an engine barrier on the gate is a plausible reason
                // the QMAN never evaluates it.
                f.fence((uint8_t) i, 1, 1, order_bar_);
            }
            f.nop();
            // h68: the vendor's wait CB is [wait][signal] — a real packet behind
            // the gate, never a NOP ("we can't submit just the setup without
            // execution"). Ours ends on the gate; append a harmless message
            // packet with REGISTER|MESSAGE behind it.
            f.msg_long(order_so_abs(dcore, order_so_reset_slot), sm_objs::sob_obj_word(1, false, false),
                       cb::barrier::eng_msg);
            f.align_to(64);
            const uint32_t fence_at = (uint32_t) batch_chunks_.size();
            if (!batch_push(f.bytes().data(), f.bytes().size(), qid)) {
                return false;
            }
            order_tag('G', edge_val);
            fence_arms_++;
            {
                order_fence_pos fp{};
                fp.chunk = fence_at;
                fp.cqid  = qid;
                fp.n     = (uint32_t) std::min<size_t>(pq.size(), 4);
                for (uint32_t i = 0; i < fp.n; i++) {
                    fp.pq[i]     = pq[i];
                    fp.target[i] = i < pq_end.size() ? pq_end[i] : 0u;
                }
                order_fence_pos_.push_back(fp);
            }
        }
        if (dcore < 4 && order_reset_qid_[dcore] == UINT32_MAX) {
            // item 0: a QMAN that has run an arm CB can reach its own dcore's
            // SM, so it is the one the generation-wrap reset is submitted on.
            order_reset_qid_[dcore] = qid;
        }
        order_dbg_last_.cqid  = qid;
        order_dbg_last_.dcore = dcore;
        order_dbg_last_.mon0  = mon0;
        order_dbg_last_.npq   = (uint32_t) std::min<size_t>(pq.size(), 4);
        order_dbg_last_.edge  = edge_val;
        order_dbg_last_.armw  = dbg_armw;  // pq[0]'s arm word, recorded below
        if (order_dbg_all_.size() < 64) {
            order_dbg_all_.push_back(order_dbg_last_);
        }
        for (uint32_t i = 0; i < order_dbg_last_.npq; i++) {
            order_dbg_last_.pq[i] = pq[i];
        }
        return true;
    }

    // h68: zero every fence counter of `dcore` at the start of a pass. A
    // CP_FENCE register has no register write path (a WREG_32 is a no-op), so the
    // only writer is a monitor action — 24 payload-0 monitors (6 TPC queues x 4
    // fence ids) armed on ONE dedicated SOB, which then takes a single edge.
    // Card-proven at FINDINGS §27.11 ("a payload-0 fire zeroed the register").
    bool order_push_reset(uint32_t dcore, std::vector<hlthunk_session::cb_at> & out) {
        if (order_sig_) {
            // V2: a QMAN msg_long can write a CP fence register (probe 2), so
            // zeroing them needs no monitor at all.
            cb::builder q;
            for (uint32_t k = 0; k < GAUDI2_TPC_PER_DCORE; k++) {
                const uint32_t qid = gaudi2_tpc_qid(dcore * GAUDI2_TPC_PER_DCORE + k);
                for (uint32_t f = 0; f < GAUDI2_PQ_PER_QMAN; f++) {
                    q.msg_long(order_fence_addr(qid, f), 0, cb::barrier::none);
                }
            }
            q.nop();
            q.align_to(64);
            constexpr uint32_t slot_bytes = 4096;
            if (order_rst_cb_.host == nullptr && !session_->alloc_cb(order_rst_cb_, 4ull * slot_bytes)) {
                GGML_LOG_ERROR("ggml-gaudi: S26: reset CB alloc failed\n");
                return false;
            }
            const size_t bytes = q.bytes().size();
            if (bytes > slot_bytes) {
                GGML_LOG_ERROR("ggml-gaudi: S26: reset CB overflows (%zu B)\n", bytes);
                return false;
            }
            uint8_t * dst = static_cast<uint8_t *>(order_rst_cb_.host) + (size_t) dcore * slot_bytes;
            memset(dst, 0, slot_bytes);
            memcpy(dst, q.bytes().data(), bytes);
            out.push_back({ order_rst_cb_.device_va + (uint64_t) dcore * slot_bytes,
                            (uint32_t) ((bytes + 63u) & ~(size_t) 63u), gaudi2_tpc_qid(dcore * GAUDI2_TPC_PER_DCORE) });
            return true;
        }
        const uint32_t sobj   = order_so_obj(order_so_slot_base + order_so_reset_slot);
        const uint64_t so_abs = order_so_abs(dcore, order_so_reset_slot);
        const uint32_t monb   = order_mon0(dcore) + order_reset_mon_off;
        cb::builder    b;
        for (uint32_t k = 0; k < GAUDI2_TPC_PER_DCORE; k++) {
            const uint32_t q = gaudi2_tpc_qid(dcore * GAUDI2_TPC_PER_DCORE + k);
            for (uint32_t f = 0; f < GAUDI2_PQ_PER_QMAN; f++) {
                const uint32_t mid = monb + k * GAUDI2_PQ_PER_QMAN + f;
                b.msg_long(sm_glbl::objs_base(dcore) + sm_objs::MON_STATUS_REG + (uint64_t) mid * 4, 0,
                           cb::barrier::none);
                smsync::monitor_desc m{};
                m.dcore        = dcore;
                m.mon_id       = mid;
                m.config       = sm_objs::mon_config_word(false, false, 0, true);
                m.payload_addr = order_fence_addr(q, f);
                m.payload_data = 0;
                smsync::emit_monitor(b, m, cb::barrier::none);
                b.msg_long(smsync::mon_addr(dcore, mid, smsync::mon_reg::arm),
                           sm_objs::mon_arm_for_sob(sobj, 1, /*equal*/ false), cb::barrier::none);
            }
        }
        // a fresh edge on the reset SOB fires all 24 at once
        b.msg_long(so_abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
        b.msg_long(so_abs, 0, cb::barrier::none);
        b.msg_long(so_abs, sm_objs::sob_obj_word(1, false, true), cb::barrier::none);
        b.nop();
        b.align_to(64);
        constexpr uint32_t slot_bytes = 4096;
        if (order_rst_cb_.host == nullptr && !session_->alloc_cb(order_rst_cb_, 4ull * slot_bytes)) {
            GGML_LOG_ERROR("ggml-gaudi: S26: reset CB alloc failed (%u B)\n", 4u * slot_bytes);
            return false;
        }
        const size_t bytes = b.bytes().size();
        if (bytes > slot_bytes) {
            GGML_LOG_ERROR("ggml-gaudi: S26: reset CB overflows (%zu B)\n", bytes);
            return false;
        }
        uint8_t * dst = static_cast<uint8_t *>(order_rst_cb_.host) + (size_t) dcore * slot_bytes;
        memset(dst, 0, slot_bytes);
        memcpy(dst, b.bytes().data(), bytes);
        out.push_back({ order_rst_cb_.device_va + (uint64_t) dcore * slot_bytes,
                        (uint32_t) ((bytes + 63u) & ~(size_t) 63u), gaudi2_tpc_qid(dcore * GAUDI2_TPC_PER_DCORE) });
        return true;
    }

    // h68: a QMAN producer signal — one message packet writing `value` into the
    // queue's ordering SOB, pushed on that queue right after its chunks.
    bool order_push_signal(uint32_t qid, uint32_t dcore, uint32_t value) {
        cb::builder b;
        b.msg_long(order_so_abs(dcore, order_so_slot(qid)),
                   sm_objs::sob_obj_word((uint16_t) (value & 0x7FFFu), false, false), cb::barrier::eng);
        b.nop();
        b.align_to(64);
        if (!batch_push(b.bytes().data(), b.bytes().size(), qid)) {
            return false;
        }
        order_tag('S', value);  // ordering-SO signal (completion value)
        return true;
    }

    // Copy an arm CB into the pass's device-resident arm buffer. One slot per
    // arm; the buffer is reused every pass, which is safe because
    // batch_flush waits for the inflight pass (batch_wait_inflight) BEFORE it
    // builds the next one — no arm CB is live while this runs.
    bool order_arm_push(uint32_t qid, const cb::builder & b) {
        if (order_arm_cb_.host == nullptr &&
            !session_->alloc_cb(order_arm_cb_, (uint64_t) order_arm_slot_bytes * order_arm_slots_max)) {
            GGML_LOG_ERROR("ggml-gaudi: S26: arm CB alloc failed (%llu B)\n",
                           (unsigned long long) order_arm_slot_bytes * order_arm_slots_max);
            return false;
        }
        const uint32_t slot  = (uint32_t) order_arms_.size();
        const size_t   bytes = b.bytes().size();
        if (slot >= order_arm_slots_max || bytes > order_arm_slot_bytes) {
            GGML_LOG_ERROR(
                "ggml-gaudi: S26: %u arms / %zu B overflows the %u x %u B arm buffer; "
                "refusing the pass\n",
                slot, bytes, order_arm_slots_max, order_arm_slot_bytes);
            return false;
        }
        uint8_t * dst = static_cast<uint8_t *>(order_arm_cb_.host) + (size_t) slot * order_arm_slot_bytes;
        memset(dst, 0, order_arm_slot_bytes);
        memcpy(dst, b.bytes().data(), bytes);
        order_arms_.push_back({ order_arm_cb_.device_va + (uint64_t) slot * order_arm_slot_bytes,
                                (uint32_t) ((bytes + 63u) & ~(size_t) 63u), qid });
        fence_arms_++;
        return true;
    }

    // Close the pass's publish bookkeeping: at most one signal chunk per queue
    // that still owns an unpublished word. Must run before the staging upload so
    // the CBs land in the same pass image.
    bool batch_publish_tails() {
        if (!pub_behalf_) {
            return true;
        }
        // h1382 (C-C): reset the per-pass tailfold record; the closer queue's
        // tail chunk is skipped below when the fold applies.
        closer_tailfold_qid_ = UINT32_MAX;
        closer_tailfold_va_  = 0;
        // h1382 (C-C): decide BEFORE the tail loop whether the closer queue's
        // tail signal is folded into the tailfold closer's prologue (its own
        // ELF). The fused plan is resolved here with the same gates
        // batch_mirror_close uses;
        // only the depth-1 fused closer on a built pass carrying a pending
        // closer-queue word folds. Anything else keeps today's tail chunk.
        bool     closer_tailfold     = false;
        uint32_t closer_tailfold_qid = UINT32_MAX;
        if (batch_closer_tailfold_ && !batch_replay_active_ && batch_mailbox_host_ && !batch_build_words_.empty() &&
            mirror_ready_) {
            const bool wait_ready =
                batch_closer_fused_ ? (closer_fused_kernel_ != nullptr) : (wait_idx_kernel_ != nullptr);
            const closer_kind plan = closer_plan_select(batch_mailbox_host_, !batch_build_words_.empty(),
                                                        mirror_ready_, wait_ready, batch_closer_fused_);
            if (plan == closer_kind::fused) {
                closer_tailfold_qid = batch_closer_qid();
                const closer_tailfold_pick tf = closer_tailfold_select(
                    true, plan, queue_depth_, batch_replay_active_, closer_tailfold_qid, batch_pub_pending_);
                closer_tailfold = tf.fold;
                if (tf.fold) {
                    closer_tailfold_qid_ = closer_tailfold_qid;
                    closer_tailfold_va_  = tf.pub_va;
                }
            }
        }
        // h1317 Item 8: the pre-tail witness. One signal chunk on the closer's
        // queue, pushed BEFORE that queue's tail signal (so it sits immediately
        // after the last op chunk on it), publishing what a TPC reads from the
        // args page into unused op 0 slot 22. Gated like the closer so it exists
        // only in a pass that actually gets one.
        const bool witness_pre = batch_witness_pre_ && batch_mailbox_host_ && !batch_build_words_.empty() &&
                                 !batch_replay_active_ && mirror_ready_ && wait_idx_kernel_ != nullptr;
        const uint32_t witness_qid  = witness_pre ? batch_closer_qid() : 0;
        // h1317 Item 14: the same-queue tail witness. One signal_const chunk on
        // the closer queue (the tail signal's queue), immediately AFTER that
        // queue's tail signal, storing the constant 1 into op 0 slot 22. Gated
        // like the other pass instruments (a real, non-replay pass with the
        // closer).
        const bool     tail_witness = batch_tail_witness_ && batch_mailbox_host_ && !batch_build_words_.empty() &&
                                  !batch_replay_active_ && mirror_ready_ && tail_witness_kernel_ != nullptr;
        const uint32_t tail_witness_qid = tail_witness ? batch_closer_qid() : 0;
        bool           witness_pushed   = false;
        for (const auto & kv : batch_pub_pending_) {
            if (kv.second == 0) {
                continue;
            }
            if (closer_tailfold && kv.first == closer_tailfold_qid) {
                // h1382 (C-C): the tailfold closer publishes this word in its
                // prologue on the same FIFO queue, so the tail chunk is not
                // pushed. Keep the last-word bookkeeping so batch_mirror_close
                // can drop this queue explicitly from `widx` (a 1-queue pass
                // then waits on nothing: the closer is FIFO behind that op).
                if (batch_mailbox_host_) {
                    batch_last_word_[kv.first] = kv.second;
                }
                continue;
            }
            if (witness_pre && !witness_pushed && kv.first == witness_qid) {
                const uint64_t pre_va = mail_va_ + (uint64_t) 22 * sizeof(int32_t);
                if (!batch_push_publish(kv.first, gaudi2_qid_dcore(kv.first), pre_va)) {
                    return false;
                }
                witness_pushed = true;
            }
            if (!batch_push_publish(kv.first, gaudi2_qid_dcore(kv.first), kv.second)) {
                return false;
            }
            // h1317 Item 14: immediately after the tail signal on its own queue,
            // one signal_const chunk storing 1 into op 0 slot 22.
            if (tail_witness && kv.first == tail_witness_qid) {
                const uint64_t w22 = mail_va_ + (uint64_t) 22 * sizeof(int32_t);
                if (!batch_push_publish(kv.first, gaudi2_qid_dcore(kv.first), w22, tail_witness_kernel_)) {
                    return false;
                }
                if (!tail_witness_engaged_) {
                    tail_witness_engaged_ = true;
                    GGML_LOG_INFO(
                        "ggml-gaudi: batch: tail-witness engaged — signal_const chunk on qid %u "
                        "immediately after the tail signal, word = op 0 slot 22 "
                        "(GGML_GAUDI_BATCH_TAIL_WITNESS; host pre-writes 0x5A5A5A5A each pass)\n",
                        kv.first);
                }
            }
            // h1298: this signal is the queue's LAST publish in the pass (it
            // sits after every earlier chunk on the FIFO queue), so it is the
            // word the host-page closer must wait on for this queue.
            if (batch_mailbox_host_) {
                batch_last_word_[kv.first] = kv.second;
            }
            sig_tail_chunks_++;
        }
        // The closer's queue had no pending tail word: still put the witness
        // immediately after its last op chunk (there is no tail signal to
        // precede it). Only reachable when the closer itself will run.
        if (witness_pre && !witness_pushed) {
            const uint64_t pre_va = mail_va_ + (uint64_t) 22 * sizeof(int32_t);
            if (!batch_push_publish(witness_qid, gaudi2_qid_dcore(witness_qid), pre_va)) {
                return false;
            }
        }
        batch_pub_pending_.clear();
        batch_pub_op_.clear();
        return true;
    }

    // the merged consumer-side ordering chunk: one launch spinning on the
    // indexed words of every dep this queue still needs (kernels/wait_idx).
    // `carry` (h29) is the completion word of the previous chunk on this queue;
    // the kernel publishes it before it spins. 0 = nothing to publish.
    // h1312: `capture`, when non-null, receives the program instead of a push;
    // the caller folds it into the partition's op chunk (merged_chunks_).
    // `capture_key` receives an O(1) content key over the words the program
    // embeds, so the merged CB needs no full-buffer hash (arena hits still
    // verify the bytes).
    bool batch_push_wait_idx(uint32_t                      qid,
                             uint32_t                      dcore,
                             const std::vector<uint32_t> & widx,
                             uint64_t                      carry            = 0,
                             std::vector<uint8_t> *        capture          = nullptr,
                             uint64_t *                    capture_key      = nullptr,
                             uint8_t *                     capture_prefixed = nullptr,
                             bool                          flush_kernel     = false,
                             bool                          closer           = false) {
        // h28 probe A swaps only the kernel; the index list, the target word
        // and the chunk shape stay exactly as shipped, so the difference
        // between the two arms is the dependency and nothing else.
        // h1317 Item 9: flush_kernel selects wait_idx_flush (cache_flush before
        // the invalidate) for the closer wait. The ELF is loaded at init under
        // the knob, so a null here is a bug and is refused, not skipped.
        if (flush_kernel && wait_idx_flush_kernel_ == nullptr) {
            return false;
        }
        // h1317 Item 19: the closer wait's reset-prefetch variant (Synapse's
        // cache_invalidate(SW_D | SW_RST_D_PREF)). Loaded at init under its knob;
        // a null here is a refusal, never a fallback to the shipped wait.
        const bool rstpref = batch_wait_rstpref_ && closer && !order_nospin_;
        if (rstpref && wait_idx_rstpref_kernel_ == nullptr) {
            return false;
        }
        // h1317 Item 10: under the const protocol every wait chunk on the
        // ordering path uses wait_idx_const (no target read; compare >= 1), so a
        // stale/wrong sequence cannot steer the wait. This covers the closer
        // wait and the merged per-queue waiters alike. A missing ELF under the
        // knob is a refusal, never a silent fallback.
        if (batch_publish_const_ && wait_idx_const_kernel_ == nullptr) {
            return false;
        }
        // h1317 Item 11: BOTH knobs together select the const+flush wait for the
        // closer wait. Its ELF is loaded only under both (see the knob block); a
        // null here is a refusal, never a silent fallback to either single-change
        // kernel.
        if (flush_kernel && batch_publish_const_ && wait_idx_const_flush_kernel_ == nullptr) {
            return false;
        }
        // h1317 Item 22: the closer wait's non-waiting body (diagnostic). The
        // descriptor AND the program's icache-base argument must both name
        // wait_nop (the alt_wait form below), unlike ORDER_NOSPIN's form.
        const bool closer_nop = batch_closer_nop_ && closer;
        if (closer_nop && wait_nop_kernel_ == nullptr) {
            return false;
        }
        const loaded_kernel * wk = closer_nop                             ? wait_nop_kernel_ :
                                   order_nospin_                          ? wait_nop_kernel_ :
                                   rstpref                                ? wait_idx_rstpref_kernel_ :
                                   (batch_publish_const_ && flush_kernel) ? wait_idx_const_flush_kernel_ :
                                   batch_publish_const_                   ? wait_idx_const_kernel_ :
                                   flush_kernel                           ? wait_idx_flush_kernel_ :
                                                                            wait_idx_kernel_;
        if (wk == nullptr || (widx.empty() && carry == 0)) {
            return true;
        }
        // an empty index list is legal: the chunk exists only to publish (the
        // case where nothing downstream needs a wait on this queue)
        const uint64_t idx_va = widx.empty() ? 0 : batch_push_data(widx.data(), widx.size() * sizeof(uint32_t));
        if (!widx.empty() && idx_va == 0) {
            return false;
        }
        const uint64_t words = batch_mail_words_;
        tpc::desc      wd    = {};
        wd.tensors[0]        = tpc::make_tensor_1d(mail_va_, (uint32_t) words, 4);
        wd.tensors[1]  = widx.empty() ? tpc::tensor_desc{} : tpc::make_tensor_1d(idx_va, (uint32_t) widx.size(), 4);
        wd.tensors[2]  = tpc::make_tensor_1d(batch_wait_va_, 1, 4);  // the pass sequence to reach
        // h29: what this chunk publishes (the previous chunk on this queue). An
        // empty record = nothing to publish, which is the cheap skip (the same
        // one the per-op path takes); a chunk that does carry pays the store.
        wd.tensors[3]  = carry != 0 ? tpc::make_tensor_1d(carry, 1, 4) : tpc::tensor_desc{};
        wd.so.message  = 0u;  // never increment: a 15-bit SO overflows (see desc.so.message)
        uint32_t sslot = 0;
        if (!img_arena_ && !next_so_slot(dcore, sslot)) {
            return false;  // arena: slot 0, a constant (see the main loop)
        }
        wd.so.addr          = gaudi_so_addr(dcore, sslot);
        wd.k.kernel_base_lo = (uint32_t) (wk->device_addr & 0xFFFFFFFFu);
        wd.k.kernel_base_hi = (uint32_t) (wk->device_addr >> 32);
        wd.k.tid[0][1]      = 1;
        wd.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder    b;
        b.reserve(0x2000);
        // h1317 Item 9: when the flush kernel is selected it must be the kernel
        // both the descriptor and the launch program point at. Otherwise keep
        // the shipped program argument (the wait_idx address) byte-identical.
        // h1317 Item 10: the same holds for the const kernel (and the shipped
        // order_nospin_ form is left exactly as it was).
        const bool     alt_wait = !order_nospin_ && (batch_publish_const_ || flush_kernel || rstpref || closer_nop);
        const uint64_t wait_kva = alt_wait ? wk->device_addr : wait_idx_kernel_->device_addr;
        // h1317 Item 17: sync-class launch (closer wait)
        if (!tpc::tpc_cmd_sync_ok()) {
            return false;
        }
        tpc::program_layout wlay =
            tpc::build_program(b, wd, wait_kva, nullptr, /*pulses*/ 0,
                               /*exec_eng_barrier*/ true, tpc::tpc_cmd_sync(), tpc::program_role::sync, qid,
                               &prefetch_pass_, &tpc_cmd_op_state_, &tpc_launch_form_state_);
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: %s chunk qid %u words %u (idx at 0x%llx) publishes 0x%llx\n",
                          order_nospin_ ? "wait_nop" : "wait_idx", qid, (uint32_t) widx.size(),
                          (unsigned long long) idx_va, (unsigned long long) carry);
        }
        b.align_to(64);
        if (capture != nullptr) {
            // h1312: the caller pushes this program as the first half of the
            // partition's op chunk. It is then one op chunk, so it is not
            // counted as a wait chunk; the publish it carries is still counted.
            capture->assign(b.bytes().begin(), b.bytes().end());
            if (capture_key != nullptr) {
                // every word this program embeds; the kernel VA and the
                // constants are fixed, the rest are the fields below
                uint64_t h   = arena_mix(0x9E3779B97F4A7C15ull, (uint64_t) wk->device_addr);
                h            = arena_mix(h, mail_va_);
                h            = arena_mix(h, idx_va);
                h            = arena_mix(h, (uint64_t) widx.size());
                h            = arena_mix(h, batch_wait_va_);
                h            = arena_mix(h, carry);
                h            = arena_mix(h, wd.so.addr);
                h            = arena_mix(h, wd.k.kernel_config);
                *capture_key = h;
            }
            if (capture_prefixed != nullptr) {
                // h1326 Item 1: the folded chunk's head is this wait program.
                *capture_prefixed = wlay.prefixed ? 1u : 0u;
            }
            if (carry != 0) {
                behalf_chunks_++;
            }
            return true;
        }
        const size_t wait_before = batch_chunks_.size();
        const bool   pushed      = batch_push(b.bytes().data(), b.bytes().size(), qid);
        if (pushed) {
            batch_note_prefixed(wait_before, wlay.prefixed);  // h1326: the wait program's own prefix
            order_tag('W', qid);                              // wait_idx: spins on the indexed dep words
            wait_chunks_++;
            // h1331: a standalone wait begins its partition's round; the
            // closer (closer == true) ends the pass and is not flagged.
            if (!closer && !batch_chunks_.empty()) {
                batch_wait_at_.push_back((uint32_t) batch_chunks_.size() - 1);
            }
            if (carry != 0) {
                behalf_chunks_++;
            }
        }
        return pushed;
    }

    // the consumer-side ordering chunk: spin on one dependency op's words
    bool batch_push_wait(uint32_t qid, uint32_t dcore, uint32_t dep_op) {
        if (dep_op >= batch_op_recs_.size() || wait_kernel_ == nullptr) {
            return true;
        }
        const batch_op_rec & rec = batch_op_recs_[dep_op];
        if (rec.parts == 0) {
            return true;
        }
        tpc::desc wd   = {};
        wd.tensors[0]  = tpc::make_tensor_1d(rec.slots, rec.parts, 4);
        wd.tensors[1]  = tpc::make_tensor_1d(batch_wait_va_, 1, 4);  // the pass sequence to reach
        wd.so.message  = 0u;  // never increment: a 15-bit SO overflows (see desc.so.message)
        uint32_t sslot = 0;
        if (!img_arena_ && !next_so_slot(dcore, sslot)) {
            return false;  // arena: slot 0, a constant (see the main loop)
        }
        wd.so.addr          = gaudi_so_addr(dcore, sslot);
        wd.k.kernel_base_lo = (uint32_t) (wait_kernel_->device_addr & 0xFFFFFFFFu);
        wd.k.kernel_base_hi = (uint32_t) (wait_kernel_->device_addr >> 32);
        wd.k.tid[0][1]      = 1;
        wd.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder b;
        b.reserve(0x2000);
        // h1317 Item 17: sync-class launch (wait)
        if (!tpc::tpc_cmd_sync_ok()) {
            return false;
        }
        tpc::program_layout wlay =
            tpc::build_program(b, wd, wait_kernel_->device_addr, nullptr, /*pulses*/ 0,
                               /*exec_eng_barrier*/ true, tpc::tpc_cmd_sync(), tpc::program_role::sync, qid,
                               &prefetch_pass_, &tpc_cmd_op_state_, &tpc_launch_form_state_);
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: wait chunk qid %u dep %u words %u at 0x%llx target 0x%llx\n", qid, dep_op,
                          rec.parts, (unsigned long long) rec.slots, (unsigned long long) batch_wait_va_);
            static bool dumped = false;
            if (!dumped) {
                dumped              = true;
                const uint8_t * raw = b.bytes().data();
                for (size_t off = b.bytes().size() > 96 ? b.bytes().size() - 96 : 0; off < b.bytes().size();
                     off += 16) {
                    char line[160];
                    int  n = snprintf(line, sizeof(line), "%04zx:", off);
                    for (size_t i = 0; i < 16 && off + i < b.bytes().size(); i++) {
                        n += snprintf(line + n, sizeof(line) - n, " %02x", raw[off + i]);
                    }
                    GGML_LOG_INFO("ggml-gaudi: waitcb %s\n", line);
                }
            }
        }
        b.align_to(64);
        const size_t wait_before = batch_chunks_.size();
        if (!batch_push(b.bytes().data(), b.bytes().size(), qid)) {
            return false;
        }
        batch_note_prefixed(wait_before, wlay.prefixed);  // h1326: the wait program's own prefix
        order_tag('W', dep_op);                           // spin on one dep op's words
        // h1331: this wait leads the consumer's round, so it begins one.
        if (!batch_chunks_.empty()) {
            batch_wait_at_.push_back((uint32_t) batch_chunks_.size() - 1);
        }
        return true;
    }

    static double prof_now_us() {
#if defined(GGML_GAUDI_PROFILING)
        return ::ggml::gaudi::profiler::get().now_us();
#else
        return 0.0;
#endif
    }

    // item 0 (generation wrap): zero the ordering SOBs before the pass that
    // restarts the 7-bit generation at 1. The arm compares `>=`, so the
    // previous cycle's 127 would satisfy every arm of the new one. The form is
    // the one the rung proves (tests/gaudi-bringup.cpp rung_so_signal):
    // SOB_LONG_RESET then a plain 0 on the same address, in a CB of its own,
    // submitted and waited. One chunk per dcore that has ever armed a monitor
    // (a QMAN messages only its own dcore's SM); at most four chunks, one CS,
    // once per 127 passes. The CBs are device-resident (`submit_at_group`
    // carries a device VA), like every other chunk the batch path submits.
    bool batch_reset_order_sobs() {
        hlthunk_session::cb_at cs[4];
        uint32_t               ncs = 0;
        for (uint32_t d = 0; d < 4; d++) {
            const uint32_t qid = order_reset_qid_[d];
            if (qid == UINT32_MAX) {
                continue;
            }
            cb::builder b;
            for (uint32_t slot = 0; slot < order_so_slot_count; slot++) {
                const uint64_t abs = order_so_abs(d, slot);
                b.msg_long(abs, sm_objs::SOB_LONG_RESET, cb::barrier::none);
                b.msg_long(abs, 0, cb::barrier::none);
            }
            b.nop();
            b.align_to(64);  // NOP-pad: cb_size must end on a packet, not zero bytes
            if (order_reset_cb_.host == nullptr && !session_->alloc_cb(order_reset_cb_, 4 * 1024)) {
                GGML_LOG_ERROR("ggml-gaudi: S26: ordering-SOB reset CB alloc failed\n");
                return false;
            }
            const size_t off   = (size_t) d * 1024u;
            const size_t bytes = b.bytes().size();
            if (bytes > 1024) {
                GGML_LOG_ERROR("ggml-gaudi: S26: ordering-SOB reset CB overflows (%zu B)\n", bytes);
                return false;
            }
            uint8_t * dst = static_cast<uint8_t *>(order_reset_cb_.host) + off;
            memset(dst, 0, 1024);
            memcpy(dst, b.bytes().data(), bytes);
            cs[ncs++] = { order_reset_cb_.device_va + (uint64_t) off, (uint32_t) ((bytes + 63u) & ~(size_t) 63u), qid };
        }
        if (ncs == 0) {
            return true;  // no arm has ever run: nothing can hold a stale value
        }
        const uint64_t seq = session_->submit_at_group(cs, ncs);
        if (seq == 0) {
            GGML_LOG_ERROR("ggml-gaudi: S26: ordering-SOB reset submit failed (%u chunks)\n", ncs);
            return false;
        }
        uint32_t st = 0;
        if (!session_->wait(seq, hlthunk_session::batch_timeout_us, &st)) {
            GGML_LOG_ERROR("ggml-gaudi: S26: ordering-SOB reset CS %llu not completed (status %u)\n",
                           (unsigned long long) seq, st);
            return false;
        }
        order_reset_sweeps_++;
        return true;
    }

    // stage this pass's image into its own region. staging_upload() waits for
    // its DMA, and that wait is the point of the overlap: it runs while the
    // previous pass is still executing out of the other region.
    //
    // S13-B: an arena pass stages only the suffix appended since the last
    // flush — nothing at all when the whole pass was resident, which is the
    // steady state of a repeated graph.
    bool batch_flush_stage() {
        if (img_arena_) {
            if (arena_used_ == arena_staged_) {
                return true;  // everything this pass uses is already in SRAM
            }
            const uint32_t bytes = arena_used_ - arena_staged_;
            GGML_GAUDI_PROF_SPAN(prof_stage, "stage", "batch", (long) bytes, -1, -1);
            scoped_timing t(timing_->stage, timing_on_);
            if (!session_->staging_upload_at(batch_stage_, arena_staged_, arena_sram_va_ + arena_staged_, bytes)) {
                GGML_LOG_ERROR("ggml-gaudi: batch: arena staging %u B at 0x%llx failed\n", bytes,
                               (unsigned long long) (arena_sram_va_ + arena_staged_));
                return false;
            }
            arena_staged_ = arena_used_;
            arena_staged_b_ += bytes;
            return true;
        }
        GGML_GAUDI_PROF_SPAN(prof_stage, "stage", "batch", (long) batch_sram_used_, -1, -1);
        scoped_timing t(timing_->stage, timing_on_);
        if (!session_->staging_upload(batch_stage_, batch_pass_sram_, batch_sram_used_)) {
            GGML_LOG_ERROR("ggml-gaudi: batch: staging %u B failed\n", batch_sram_used_);
            return false;
        }
        return true;
    }

    // retire the pass that is executing (none = no-op) and close its profiler
    // row. Both the next flush and synchronize() call this.
    // h69 §27.34: at a stalled CS, dump the pass that built it instead of
    // inferring it — per queue, every chunk in global order with its kind, the
    // gates with what they wait for, the arm words decoded from the encoder
    // (sm_objs::mon_arm_word: sid:8@0 | mask:8@8 | sop:1@16 | sod:15@17), the
    // producers' SOBs and the consumer queues' fence registers.
    bool order_dbg_read(uint64_t addr, uint32_t * out) {
        hl_debug_args mode{};
        mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
        mode.enable = 1;
        hlthunk_debug(session_->fd(), &mode);
        hl_debug_params_read_block rb{};
        rb.cfg_address  = addr;
        rb.user_address = (uint64_t) (uintptr_t) out;
        rb.size         = 4;
        hl_debug_args d{};
        d.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
        d.input_ptr  = (uint64_t) (uintptr_t) &rb;
        d.input_size = sizeof(rb);
        return hlthunk_debug(session_->fd(), &d) == 0;
    }

    static const char * order_kind_name(char k) {
        switch (k) {
            case 'L':
                return "launch";
            case 'G':
                return "gate";
            case 'W':
                return "wait_idx";
            case 'P':
                return "publish";
            default:
                return "other";
        }
    }

    void order_dump_stall(uint64_t seq) {
        const order_stall_snap & s = order_stall_snap_;
        if (!s.valid) {
            fprintf(stderr, "[s26-stall] CS %llu: no pass snapshot\n", (unsigned long long) seq);
            return;
        }
        fprintf(stderr, "[s26-stall] CS %llu: pass %u gen %u, %zu chunks in %zu CS", (unsigned long long) seq, s.pass,
                s.gen, s.chunks.size(), s.seqs.size());
        for (size_t i = 0; i + 1 < s.cuts.size(); i++) {
            fprintf(stderr, "%s%u..%u", i == 0 ? " | chunks " : ",", s.cuts[i], s.cuts[i + 1] - 1u);
        }
        fprintf(stderr, "\n");
        // the arm words, decoded from the encoder (not from a guessed layout)
        for (const auto & a : s.arms) {
            const uint32_t sid  = a.armw & 0xFFu;
            const uint32_t mask = (a.armw >> 8) & 0xFFu;
            const uint32_t sop  = (a.armw >> 16) & 1u;
            const uint32_t sod  = (a.armw >> 17) & 0x7FFFu;
            uint32_t       bit  = 0;
            while (bit < 8u && ((mask >> bit) & 1u) != 0) {  // mask is one-hot CLEAR
                bit++;
            }
            fprintf(stderr,
                    "[s26-stall] arm cq%u dc%u mon%u edge=%u word=0x%08x sid=%u mask=0x%02x "
                    "sop=%u(0:>=,1:==) sod=0x%x sob_id=%u prods=",
                    a.cqid, a.dcore, a.mon0, a.edge, a.armw, sid, mask, sop, sod, (uint32_t) ((sid << 3) | bit));
            for (uint32_t j = 0; j < a.npq && j < 4; j++) {
                fprintf(stderr, "%s%u", j == 0 ? "" : ",", a.pq[j]);
            }
            fprintf(stderr, "\n");
        }
        // every queue's chunk list, in the pass's global chunk order
        std::vector<uint32_t> qs;
        for (const auto & c : s.chunks) {
            if (std::find(qs.begin(), qs.end(), c.qid) == qs.end()) {
                qs.push_back(c.qid);
            }
        }
        for (uint32_t q : qs) {
            fprintf(stderr, "[s26-stall] q%u:", q);
            for (size_t i = 0; i < s.chunks.size(); i++) {
                if (s.chunks[i].qid != q) {
                    continue;
                }
                const char     k = i < s.kind.size() ? s.kind[i] : '?';
                const uint32_t a = i < s.arg.size() ? s.arg[i] : 0u;
                if (k == 'L') {
                    fprintf(stderr, " %zu:L#%u", i, a);
                } else {
                    fprintf(stderr, " %zu:%c", i, k);
                }
            }
            fprintf(stderr, "\n");
        }
        // gates: their arm threshold (the fence packet itself is target=1, dec=1)
        for (const auto & fp : s.fence) {
            fprintf(stderr, "[s26-stall] gate@%u cq%u wait:", fp.chunk, fp.cqid);
            for (uint32_t i = 0; i < fp.n; i++) {
                fprintf(stderr, " q%u>=%u", fp.pq[i], fp.target[i]);
            }
            fprintf(stderr, " (fence target=1 dec=1)\n");
        }
        // producers' SOBs and every consumer queue's four fence registers
        fprintf(stderr, "[s26-stall] sob:");
        for (uint32_t q : qs) {
            uint32_t   v = 0;
            const bool r = order_dbg_read(0x1000007F00000000ull | order_so_off(gaudi2_qid_dcore(q), q), &v);
            fprintf(stderr, " q%u=0x%x%s", q, v, r ? "" : "!");
        }
        fprintf(stderr, "\n[s26-stall] fence:");
        for (uint32_t q : qs) {
            fprintf(stderr, " cq%u=", q);
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t   v = 0;
                const bool r = order_dbg_read(order_fence_addr(q, i), &v);
                fprintf(stderr, "%s0x%x%s", i == 0 ? "" : ",", v, r ? "" : "!");
            }
        }
        fprintf(stderr, "\n");
    }

    // h850: the mailbox slot-ring geometry. Under img_arena_ the words share one
    // flat region across passes (mail_pos() == 0) unless BATCH_RING_WORDS is on;
    // without the arena the ring has always been per-pass. mail_ring() is the
    // number of pass slots the mailbox holds.
    uint32_t mail_ring() const { return (img_arena_ && !batch_ring_words_) ? 1u : batch_ring; }

    uint32_t mail_pos() const { return (img_arena_ && !batch_ring_words_) ? 0u : batch_ring_pos_; }

    // h1331: write the single pass-sequence word (the args page's [0], or the
    // BATCH_SEQ_DEVICE buffer). Depth 1 calls this before every pass; depth 2
    // only at init and at a resync (seq_word_host_store). A missing transport or
    // a refused copy refuses the pass by name, never a silent fallback.
    bool batch_seq_store(int32_t value) {
        if (batch_seq_device_) {
            scal_copy * sc = session_->scal_copy_transport();
            if (sc == nullptr) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_SEQ_DEVICE: scal copy transport unavailable; "
                    "refusing the pass\n");
                return false;
            }
            if (!sc->h2d(batch_wait_va_, &value, sizeof(value))) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: GGML_GAUDI_BATCH_SEQ_DEVICE: sequence h2d to 0x%llx failed; "
                    "refusing the pass\n",
                    (unsigned long long) batch_wait_va_);
                return false;
            }
            return true;
        }
        uint8_t * seq_host = static_cast<uint8_t *>(args_page_.host) + (size_t) (batch_wait_va_ - args_page_.host_va);
        memcpy(seq_host, &value, sizeof(value));
        return true;
    }

    // h1331: read the single pass-sequence word back (the device advances it).
    // Used only at a drain (synchronize, arena reset, teardown) to prove the
    // last pass's advancing chunk has run -- the host page is written by the
    // closer signal BEFORE that chunk, so it cannot witness it. Depth 2 only.
    bool batch_seq_read(int32_t * out) {
        if (batch_seq_device_) {
            return session_ != nullptr && session_->copy_d2h(out, batch_wait_va_, sizeof(*out));
        }
        memcpy(out, static_cast<uint8_t *>(args_page_.host) + (size_t) (batch_wait_va_ - args_page_.host_va),
               sizeof(*out));
        return true;
    }

    // h1331: append the closing chunk that advances the single sequence word by
    // one (launch queue depth 2). It runs on the closer's queue AFTER the closer
    // signal (same-engine FIFO), and the closer's wait_idx has already spun on
    // every queue's last published word, so no chunk of this pass can still read
    // the word when this store lands (see seq_advance_gaudi2.c and the P1 table).
    bool batch_push_seq_advance(uint32_t qid, uint32_t dcore) {
        const loaded_kernel * sk = seq_advance_kernel_;
        if (sk == nullptr || batch_wait_va_ == 0) {
            return false;
        }
        tpc::desc sd   = {};
        sd.tensors[0]  = tpc::make_tensor_1d(batch_wait_va_, 1, 4);
        sd.so.message  = 0u;  // never increment: a 15-bit SO overflows (see desc.so.message)
        uint32_t sslot = 0;
        if (!img_arena_ && !next_so_slot(dcore, sslot)) {
            return false;  // arena: slot 0, a constant (see the main loop)
        }
        sd.so.addr          = gaudi_so_addr(dcore, sslot);
        sd.k.kernel_base_lo = (uint32_t) (sk->device_addr & 0xFFFFFFFFu);
        sd.k.kernel_base_hi = (uint32_t) (sk->device_addr >> 32);
        sd.k.tid[0][1]      = 1;
        sd.k.kernel_config  = tpc::default_kernel_config(0);
        cb::builder b;
        b.reserve(0x2000);
        // h1317 Item 17: sync-class launch (sequence advance)
        if (!tpc::tpc_cmd_sync_ok()) {
            return false;
        }
        tpc::program_layout play =
            tpc::build_program(b, sd, sk->device_addr, nullptr, /*pulses*/ 0,
                               /*exec_eng_barrier*/ true, tpc::tpc_cmd_sync(), tpc::program_role::sync, qid,
                               &prefetch_pass_, &tpc_cmd_op_state_, &tpc_launch_form_state_);
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: seq_advance chunk qid %u word 0x%llx\n", qid,
                          (unsigned long long) batch_wait_va_);
        }
        b.align_to(64);
        const size_t adv_before = batch_chunks_.size();
        if (!batch_push(b.bytes().data(), b.bytes().size(), qid)) {
            return false;
        }
        batch_note_prefixed(adv_before, play.prefixed);  // h1326: the advance program's own prefix
        return true;
    }

    // h667: the pass-level wait on the words the pass publishes. Called instead
    // of the CS waits when GGML_GAUDI_BATCH_WAIT=words. Reads the words back
    // from the mailbox arena over the copy qid (a copy CS retires where the
    // compute CS may not — h666) and requires each to reach the pass sequence
    // this pass published. One trace line per word, so a green is engagement,
    // not an exit code.
    bool batch_wait_words_pass() {
        if (batch_inflight_words_.empty()) {
            return batch_inflight_.empty();
        }
        const int32_t want = batch_inflight_expected_;
        uint64_t      lo   = batch_inflight_words_[0].va;
        uint64_t      hi   = lo + 4;
        for (const batch_word & w : batch_inflight_words_) {
            lo = w.va < lo ? w.va : lo;
            hi = w.va + 4 > hi ? w.va + 4 : hi;
        }
        const size_t         nwords = (size_t) ((hi - lo) / sizeof(int32_t));
        std::vector<int32_t> buf(nwords, -1);
        using h667_clock                        = std::chrono::steady_clock;
        const h667_clock::time_point t0         = h667_clock::now();
        const auto                   elapsed_us = [&t0] {
            return std::chrono::duration<double, std::micro>(h667_clock::now() - t0).count();
        };
        static const double bud      = (double) hlthunk_session::batch_timeout_us;
        const bool          throttle = batch_wait_clock_throttle_;
        size_t              polls    = 0;
        size_t              miss     = 0;
        for (;;) {
            if (!session_->copy_d2h(buf.data(), lo, nwords * sizeof(int32_t))) {
                GGML_LOG_ERROR("ggml-gaudi: batch: word read-back failed (copy qid %u)\n", session_->copy_qid());
                return false;
            }
            polls++;
            miss = 0;
            for (const batch_word & w : batch_inflight_words_) {
                // R5: depth 2 means the word may already show a NEWER pass's
                // sequence (pass N completed before the host looked for N-1).
                // "Reached" is the wrap-safe >= rule, not equality.
                if (!pending_pass_queue::completed(buf[(size_t) ((w.va - lo) / sizeof(int32_t))], want)) {
                    miss++;
                }
            }
            if (miss == 0) {
                break;
            }
            // h1377: the word check still runs every poll; the timeout clock is
            // read every poll with the knob OFF, else on the first failed poll
            // and every k_wait_clock_throttle_polls polls thereafter.
            if (wait_clock_due(polls, throttle)) {
                const double elapsed_now_us = elapsed_us();
                if (elapsed_now_us > bud) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: %zu/%zu published words not reached after %zu polls "
                        "(%llu us)\n",
                        miss, batch_inflight_words_.size(), polls, (unsigned long long) elapsed_now_us);
                    for (const batch_word & w : batch_inflight_words_) {
                        const int32_t v = buf[(size_t) ((w.va - lo) / sizeof(int32_t))];
                        if (v != want) {
                            GGML_LOG_ERROR(
                                "ggml-gaudi: batch: word STUCK op %u part %u qid %u va 0x%llx "
                                "= %d (want %d)\n",
                                w.op, w.part, w.qid, (unsigned long long) w.va, v, want);
                        }
                    }
                    if (publish_witness_) {
                        // h861: the SO witness. Each partition has its own SO slot,
                        // which its TPC writes/increments when the descriptor
                        // completes — so reading it after the drain separates "chunk
                        // never dispatched" (SOB unchanged) from "descriptor ran but
                        // the store never landed" (SOB changed). Read the same
                        // 0x1000007F aperture the [s26-sob] block uses, one line per
                        // stuck partition. Caveat (h661): the in-band SOB increment is
                        // NOT ordered after the engine/DMA, so an unchanged SOB is the
                        // strong signal (never ran) while a changed one is weaker (ran,
                        // the store may still be unordered).
                        for (const batch_word & w : batch_inflight_words_) {
                            if (buf[(size_t) ((w.va - lo) / sizeof(int32_t))] == want) {
                                continue;
                            }
                            uint32_t   sob = 0;
                            const bool r   = order_dbg_read(0x1000007F00000000ull | w.so_addr, &sob);
                            fprintf(stderr, "[h861-sob] op %u part %u qid %u so 0x%08x -> %u%s\n", w.op, w.part,
                                    w.qid, w.so_addr, r ? sob : 0u, r ? "" : " [read failed]");
                        }
                    }
                    batch_witness_report("fallback");
                    batch_witness_pre_report("fallback");
                    batch_tail_witness_report("fallback");
                    batch_closer_witness_report("fallback");
                    batch_witness_dual_report("fallback");
                    batch_witness_sentinel_report("fallback");
                    batch_witness_self_report("fallback");
                    // h1337 DIAG bit 16: the objects at the pass's wait timeout.
                    mme_diag_print("post-wait-timeout");
                    return false;
                }
            }
            usleep(50);
        }
        word_waits_ += batch_inflight_words_.size();
        for (const batch_word & w : batch_inflight_words_) {
            const int32_t v = buf[(size_t) ((w.va - lo) / sizeof(int32_t))];
            if (batch_wait_trace_) {
                fprintf(stderr, "[gaudi-h667-word] op %u part %u qid %u va 0x%llx value %d (want %d)\n", w.op, w.part,
                        w.qid, (unsigned long long) w.va, v, want);
            }
        }
        fprintf(stderr,
                "[gaudi-h667-words] %zu published words reached value %d (one per op partition), "
                "%zu polls, %llu us\n",
                batch_inflight_words_.size(), want, polls, (unsigned long long) elapsed_us());
        // h1337 DIAG bit 16: the objects when the pass's words are reached.
        mme_diag_print("post-wait-reached");
        return true;
    }

    // Retire the OLDEST submitted pass. Depth 1: the only one, i.e. the shipped
    // "wait the pass before submitting the next". Depth 2: after pass N has been
    // submitted and recorded, this retires N-1 and leaves N in flight.
    bool batch_wait_inflight() {
        if (batch_pending_.empty()) {
            return true;
        }
        pending_pass p            = batch_pending_.pop_oldest();
        batch_inflight_           = std::move(p.cs);
        batch_inflight_words_     = std::move(p.words);
        batch_inflight_expected_  = p.mail_expected;
        batch_inflight_host_want_ = p.host_want;
        batch_inflight_pass_      = p.pass_no;
        batch_inflight_seq_       = p.seq;
        batch_inflight_mirror_    = p.mirror;
        batch_inflight_mail_base_ = p.mail_base;
        inflight_ranges_          = std::move(p.ranges);
        bool ok                   = true;
        if (batch_wait_words_ && !batch_inflight_words_.empty()) {
            // h667: the ONE variable — the wait target is the published words,
            // not the compute CS. The CS is deliberately not waited: under
            // scal_init it is accepted and executes but never retires.
            // h1297: MAILBOX_HOST polls the host-page done word; its fallback is
            // the copy read, so the run always completes.
            ok = batch_mailbox_host_ ? batch_wait_words_host_pass() : batch_wait_words_pass();
        } else {
            // a pass is a chain of up to BATCH_CHUNKS chunks, so every CS of it
            // gets the batch budget rather than the per-launch watchdog (h11 item 0).
            // item 1: a split pass is several CSs on independent queues, each of
            // which retires on its own, so every seq must be waited.
            const uint64_t wait_us = hlthunk_session::batch_timeout_us;
            for (uint64_t seq : batch_inflight_) {
                uint32_t st = 0;
                if (!session_->wait(seq, wait_us, &st)) {
                    GGML_LOG_ERROR("ggml-gaudi: batch: CS %llu not completed (status %u)\n", (unsigned long long) seq,
                                   st);
                    order_dump_stall(seq);
                    ok = false;
                }
            }
        }
#if defined(GGML_GAUDI_PROFILING)
        if (::ggml::gaudi::profiler::get().on()) {
            const double now = ::ggml::gaudi::profiler::get().now_us();
            const double dur = now - batch_pass_t0_;
            ::ggml::gaudi::profiler::get().add_pass_us(dur);
            ::ggml::gaudi::profiler::get().emit("pass", "batch", batch_pass_t0_, dur, batch_pass_ops_,
                                                batch_pass_chunks_, batch_pass_bytes_);
        }
#endif
        batch_inflight_.clear();
        batch_inflight_words_.clear();  // h667: the words this wait consumed
        // S20: nothing is in flight any more, so no host copy can race it
        inflight_ranges_.clear();
        return ok;
    }

    // h1331: the launch queue's last action is the advancing chunk, which the
    // host page (written by the closer signal, one chunk earlier) does not
    // witness. Any drain that will free or overwrite device resources -- the
    // arena reset, teardown, synchronize -- must also see the word advanced:
    // after every committed pass has run, the word holds batch_seq_ + 1. This is
    // depth-2 only; depth 1 returns immediately (no advancing chunk).
    bool batch_wait_device_idle() {
        if (!seq_word_device_advanced(queue_depth_)) {
            return true;
        }
        // Nothing has ever been built or submitted (the first pass's image, the
        // args page and the sequence word all come up in ensure_batch), so the
        // device holds nothing of ours and the word does not exist to read: the
        // carrier calls synchronize() at context construction, before any
        // launch. Reading the word then dereferenced a null args page.
        if (!batch_ready_ || batch_wait_va_ == 0) {
            return true;
        }
        const int32_t want               = seq_word_next(batch_seq_);
        using host_clock                 = std::chrono::steady_clock;
        const host_clock::time_point t0  = host_clock::now();
        static const double          bud = (double) hlthunk_session::batch_timeout_us;
        for (;;) {
            int32_t v = 0;
            if (!batch_seq_read(&v)) {
                GGML_LOG_ERROR("ggml-gaudi: batch: sequence word read-back failed\n");
                return false;
            }
            // Reached or passed (the same wrap-safe rule the word waits use): a
            // newer pass's advance also proves this one finished.
            if (pending_pass_queue::completed(v, want)) {
                return true;
            }
            const double us = std::chrono::duration<double, std::micro>(host_clock::now() - t0).count();
            if (us > bud) {
                GGML_LOG_ERROR(
                    "ggml-gaudi: batch: sequence word %d did not reach %d after %.0f us "
                    "(the advancing chunk did not run)\n",
                    v, want, us);
                return false;
            }
            usleep(50);
        }
    }

    // Retire EVERY pending pass (synchronize, teardown, the arena reset and the
    // failure path), then wait out the device's advancing chunk. Depth 1: the
    // same one pass as before, with no extra wait.
    bool batch_wait_all() {
        bool ok = true;
        while (!batch_pending_.empty()) {
            if (!batch_wait_inflight()) {
                ok = false;
            }
        }
        if (!batch_wait_device_idle()) {
            ok = false;
        }
        return ok;
    }

    // h1313: hand this pass's TPC chunks to the h1311 scal submit unit. The unit
    // groups them into per-launch static lists (a new list whenever an engine
    // already appears in the current one), reproduces the array's per-queue
    // order across program-ordered dispatches, and submits ONE one-chunk
    // scheduler program on scal's compute0. Completion stays the pass's
    // published words (h667): the launcher's descriptors write 0 into their SO
    // slot rather than increment it (see the per-op SO comment — an increment
    // saturates the 15-bit object and resets the device), so there is no SO
    // delta to poll and the unit is submitted with expected_delta == 0.
    // h1331: the chunks that begin a round carry SCAL_PASS_CHUNK_BEGINS_ROUND
    // (from batch_wait_at_); GGML_GAUDI_SCAL_PASS_ROUNDING=merge runs them
    // segment-wise: each flagged wait opens a list and the chunks after it up
    // to the next wait (op round, publish round, closer) merge into one list.
    bool scal_pass_submit_chunks(bool mme_cumulative_plant) {
        std::vector<scal_pass_chunk> & chunks = scal_submit_chunks_;
        chunks.clear();
        chunks.reserve(batch_chunks_.size());
        for (const hlthunk_session::cb_at & c : batch_chunks_) {
            chunks.push_back({ c.cb_va, c.cb_size, c.qid });
        }
        // h1410: the pass tail (publish tails + closer) is appended after the
        // op chunks, so a grouped pass last program must cover them too.
        if (!pass_cache_mme_cur_.empty() && pass_cache_mme_cur_[0].prog_last > pass_cache_mme_cur_[0].prog_first &&
            pass_cache_mme_cur_.back().prog_last < chunks.size()) {
            pass_cache_mme_cur_.back().prog_last = (uint32_t) chunks.size();
        }
        // h1331: mark the chunks that begin a round with the parallel record the
        // launcher kept as they were pushed. Nothing about a chunk's bytes or its
        // position in this array changes; the default `split` rounding ignores
        // the flags, and `merge` uses them to open a list at each wait.
        // h1326 Item 1: under vendor_init also mark every chunk whose CB was
        // built with the icache prefix. Every other form passes an empty list,
        // so its flags (and therefore its list-cache keys) are unchanged.
        const uint32_t * prefixed =
            (launch_form_ == 5 && !batch_prefixed_at_.empty()) ? batch_prefixed_at_.data() : nullptr;
        scal_pass_chunk_apply_flags(chunks.data(), chunks.size(), batch_wait_at_.data(), batch_wait_at_.size(),
                                    prefixed, prefixed != nullptr ? batch_prefixed_at_.size() : 0);
        scal_pass_opts opts{};
        // The engine fetches a CB from the SRAM region its cb_va values live in
        // (the arena base in the default path). Every cb_va is base + offset.
        opts.recipe_base_va = img_arena_ ? arena_sram_va_ : batch_pass_sram_;
        opts.sob_addr       = 0;  // no SO delta: completion is the published words
        opts.expected_delta = 0;  // submit, do not wait (batch_wait_inflight waits)
        opts.timeout_us     = 0;
        // R8: depth 2 may have two passes in flight, so the lists of pass N must
        // not be overwritten by pass N+1's staging. Split the list home into two
        // per-pass slots and alternate by pass parity (depth 1: one slot, 0).
        opts.list_slots     = queue_depth_ > 1 ? 2u : 1u;
        opts.list_slot      = queue_depth_ > 1 ? (uint32_t) (batch_passes_ & 1u) : 0u;
        // h1464 A8: pass the launcher-resolved scal-pass knob table.
        opts.knobs          = scal_knobs_;
        // h1464 A6: resolve the (fd, list_slot) list-cache entry once per slot
        // and pass it into the submit, skipping the registry's pair-key map
        // lookup on every later pass.
        if (opts.list_slot < 2u) {
            scal_list_cache *& slot_cache = list_cache_slots_[opts.list_slot];
            if (slot_cache == nullptr) {
                slot_cache = &scal_list_cache_for(session_->fd(), opts.list_slot);
            }
            opts.list_cache = slot_cache;
            opts.list_cache_engaged = list_cache_engaged_ptr_;
        }
        // h1337 Item 1: fold the claim's pending MME dispatch into this pass's
        // one scheduler program. The builder emits the MME list pair and one
        // dispatch at the anchor the claim recorded (the chunks queued before
        // it are its cast; the widen/trim follow it). h1457: scal_tpc_pass_
        // submit keeps the list cache off for an MME pass unless
        // GGML_GAUDI_MME_LIST_CACHE is on (the default; "0" opts out) and the
        // pass is a dense single-record one; a cb_deferred (batched-MoE)
        // record is flagged below and stays uncached.
        // h1357: read the flush's captured cursor, not the live pending members
        // -- batch_flush() took ownership of them before the submit, so the
        // store site can still see this pass's dispatch after the submit.
        bool                                                                  grouped = false;
        std::vector<mme_bank_update>                                          bank_updates;
        const uint32_t                                                        k_mme    = (uint32_t) pass_cache_mme_cur_.size();
        const bool cumulative =
            k_mme != 0u && (pass_cache_mme_cur_[0].mme_req & GAUDI_MME_REQ_CUMULATIVE) != 0u;
        grouped = !cumulative && k_mme > 1u &&
                  pass_cache_mme_cur_[0].prog_last > pass_cache_mme_cur_[0].prog_first;
        // h1464 H2: a grouped pass gives each record two monitor banks (keys
        // ri*2+slot), so more than kMoeBatchMaxRecords records would reach the
        // 2048-id space's overflow key (see the static_assert above). Refuse by
        // name before anything is published.
        if (grouped && k_mme > kMoeBatchMaxRecords) {
            GGML_LOG_ERROR("ggml-gaudi: scal-pass: grouped MME pass carries %u records (cap %u); record %u's "
                           "monitor bank would overflow the %u-id per-dcore monitor space\n",
                           k_mme, kMoeBatchMaxRecords, kMoeBatchMaxRecords, GAUDI_MME_MONITORS_PER_DCORE);
            return false;
        }
        // h1410: publish the deferred batched-MoE CB pairs in ONE h2d copy.
        {
            uint64_t lo = ~0ull, hi = 0;
            for (const auto & rec : pass_cache_mme_cur_) {
                if (!rec.cb_deferred || rec.cb0.size() != rec.raw.cb_bytes ||
                    rec.cb1.size() != rec.raw.cb_bytes || rec.raw.cb_dev_va == 0) {
                    continue;
                }
                const uint64_t end = rec.raw.cb_dev_va + prepared_mme_engine_stride + rec.raw.cb_bytes;
                if (rec.raw.cb_dev_va < lo) {
                    lo = rec.raw.cb_dev_va;
                }
                if (end > hi) {
                    hi = end;
                }
            }
            if (lo < hi) {
                std::vector<uint8_t> pair((size_t) (hi - lo), 0);
                for (const auto & rec : pass_cache_mme_cur_) {
                    if (!rec.cb_deferred || rec.cb0.size() != rec.raw.cb_bytes ||
                        rec.cb1.size() != rec.raw.cb_bytes) {
                        continue;
                    }
                    const size_t off = (size_t) (rec.raw.cb_dev_va - lo);
                    std::memcpy(pair.data() + off, rec.cb0.data(), rec.cb0.size());
                    std::memcpy(pair.data() + off + prepared_mme_engine_stride, rec.cb1.data(), rec.cb1.size());
                }
                if (!session_->copy_h2d(lo, pair.data(), pair.size())) {
                    GGML_LOG_ERROR("ggml-gaudi: scal-pass: deferred CB publish failed (%zu B)\n", pair.size());
                    return false;
                }
            }
        }
        if (!pass_cache_mme_cur_.empty()) {
            // h1410: one program per record, each with its own SOB pair and
            // monitor id bank (1344 + (ri*2+slot)*28; two destination-set
            // slots per record index cached in mme_banks_).
            opts.mmes.reserve(k_mme);
            for (const auto & rec : pass_cache_mme_cur_) {
                if (rec.cb_deferred) {
                    opts.mme_cb_deferred = true;  // h1457: deferred CB publish stays uncached
                    break;
                }
            }
            for (uint32_t ri = 0; ri < k_mme; ri++) {
                // h1391: the record's full scal_pass_mme form (disjoint SOB
                // pair + monitor triple + cast_sod arm words) is the shared
                // device-free builder; only arm_due is the launcher's state.
                // h1394: a cumulative-chain record shares SOB 0x400/0x401 and
                // carries its cumulative cast/MME targets and monitor ids.
                const bool fanout =
                    !cumulative && (pass_cache_mme_cur_[ri].mme_req & GAUDI_MME_REQ_TPC_FANOUT) != 0u;
                if (grouped) {
                    const gaudi_mme_tpc_list tpcs =
                        fanout ? gaudi_mme_tpc_list_of(pass_cache_mme_cur_[ri].fence_tpc) : gaudi_mme_tpc_list{};
                    const uint32_t mon_sig = gaudi_mme_mon_sig(pass_cache_mme_cur_[ri].mme_req);
                    uint32_t slot  = 0;
                    bool     found = false;
                    for (uint32_t s = 0; s < 2u && !found; s++) {
                        const auto it = mme_banks_.find(ri * 2u + s);
                        if (it != mme_banks_.end() &&
                            gaudi_mme_bank_matches(it->second.armed, it->second.tpcs, it->second.mon_sig,
                                                   tpcs, mon_sig)) {
                            slot  = s;
                            found = true;
                        }
                    }
                    if (!found) {
                        for (uint32_t s = 0; s < 2u; s++) {
                            const auto it = mme_banks_.find(ri * 2u + s);
                            if (it == mme_banks_.end() || !it->second.armed) {
                                slot = s;
                                break;
                            }
                        }
                    }
                    const uint32_t mon_base = gaudi_mme_grouped_mon_base(ri * 2u + slot);
                    // h1412: a cast-chain record's cast-launch CB head-waits on
                    // its own TPC's fence 2; the chain monitor watches the
                    // previous record's cast SOB and writes that credit.
                    uint32_t chain_mon_id = 0;
                    uint32_t chain_sob    = 0;
                    uint32_t chain_sod    = 0;
                    uint64_t chain_pay    = 0;
                    if ((pass_cache_mme_cur_[ri].mme_req & GAUDI_MME_REQ_CAST_CHAIN) != 0u) {
                        if (ri == 0u || !fanout || pass_cache_mme_cur_[ri].fence_tpc.size() != 1u) {
                            GGML_LOG_ERROR("ggml-gaudi: scal-pass: cast-chain record %u has no single-TPC "
                                           "fan-out destination\n", ri);
                            return false;
                        }
                        chain_mon_id = mon_base + 3u;
                        chain_sob    = gaudi_mme_sob_cast(ri - 1u);
                        chain_sod    = pass_cache_mme_cur_[ri - 1u].cast_sod;
                        chain_pay    = gaudi_mme_tpc_fence2_addr(pass_cache_mme_cur_[ri].fence_tpc[0]);
                    }
                    scal_pass_mme  m = prepared_mme_to_scal(pass_cache_mme_cur_[ri], ri, /*multi_bank=*/true, mon_base,
                                                            chain_mon_id, chain_sob, chain_sod, chain_pay);
                    m.arm_due = false;
                    const uint32_t key = ri * 2u + slot;
                    const auto     it  = mme_banks_.find(key);
                    if (it == mme_banks_.end() ||
                        !gaudi_mme_bank_matches(it->second.armed, it->second.tpcs, it->second.mon_sig,
                                                tpcs, mon_sig)) {
                        m.arm_due      = true;
                        m.mon_arm_mask = 0;  // arm every monitor entry of the bank
                        bank_updates.push_back({ key, mon_sig, tpcs });
                    }
                    if (m.arm_due && ri > 0u &&
                        (pass_cache_mme_cur_[ri].mme_req & GAUDI_MME_REQ_CAST_SHARED) != 0u) {
                        // h1417: the one-time arming program just armed this
                        // record's shared cast monitors (watching 0x401, which
                        // this record's program must NOT reset). A same-pass
                        // re-arm after 0x401 reached its target would fire the
                        // level-triggered monitor a second time and leak a
                        // fence credit; skip only the shared cast monitors'
                        // arm words (the fan-out monitor's own MME SOB is
                        // reset earlier in this program, so its re-arm is safe).
                        const uint32_t a0 =
                            (uint32_t) (smsync::mon_addr(0, mon_base + 0u, smsync::mon_reg::arm) & 0xFFFFFFFFull);
                        const uint32_t a1 =
                            (uint32_t) (smsync::mon_addr(0, mon_base + 1u, smsync::mon_reg::arm) & 0xFFFFFFFFull);
                        uint32_t n = 0;
                        for (uint32_t k = 0; k < m.n_arm; k++) {
                            if (m.arm[k].addr != a0 && m.arm[k].addr != a1) {
                                m.arm[n++] = m.arm[k];
                            }
                        }
                        m.n_arm = n;
                    }
                    opts.mmes.push_back(std::move(m));
                    continue;
                }
                scal_pass_mme m = cumulative ? prepared_mme_cumulative_to_scal(pass_cache_mme_cur_.data(), k_mme, ri,
                                                                               mme_cumulative_plant) :
                                               prepared_mme_to_scal(pass_cache_mme_cur_[ri], ri);
                m.arm_due       = false;
                if (fanout) {
                    // h1403 (W8): the fan-out monitors are configured once per
                    // armed id and re-configured only when their destination
                    // geometry changes. Build the mask of mon[] entries that
                    // need (re)writing: the cast monitors if never armed, and
                    // every fan-out group whose required count differs from the
                    // count it was last configured with OR whose destination
                    // TPCs differ from the configured ones. h1412: each
                    // destination's payload address is that TPC's fence
                    // register, and a rotated single-record MoE chunk has an
                    // arbitrary one-TPC destination list (count 1 every pass,
                    // TPC varying), so the destination identity -- not just the
                    // count -- is part of the geometry.
                    const std::vector<uint8_t> & tpcs = pass_cache_mme_cur_[ri].fence_tpc;
                    const uint32_t               n_dst = (uint32_t) tpcs.size();
                    const bool has_cast = (pass_cache_mme_cur_[ri].mme_req & GAUDI_MME_REQ_CAST_MONITORS) != 0u;
                    const uint32_t fan_base = has_cast ? 2u : 0u;
                    uint32_t   mask     = 0;
                    for (uint32_t mi = 0; mi < m.n_mon; mi++) {
                        if (m.mon[mi].arm_word == 0u) {
                            continue;  // payload bank: follows its group's armed slot
                        }
                        if (mi < fan_base) {
                            if (mme_monitors_armed_.count(m.mon[mi].id) == 0) {
                                mask |= 1u << mi;
                            }
                            continue;
                        }
                        const uint32_t d = mi - fan_base;
                        const uint32_t g = d / gaudi_mme_fanout_group;
                        const uint32_t cnt =
                            n_dst - d < gaudi_mme_fanout_group ? n_dst - d : gaudi_mme_fanout_group;
                        const bool dst_same =
                            g < gaudi_mme_fanout_max_groups &&
                            mme_fanout_group_matches(mme_fanout_armed_tpcs_, tpcs, g);
                        if (g < gaudi_mme_fanout_max_groups && (!dst_same || mme_fanout_group_cnt_[g] != cnt)) {
                            for (uint32_t j = 0; j < cnt && fan_base + d + j < m.n_mon; j++) {
                                mask |= 1u << (fan_base + d + j);
                            }
                        }
                    }
                    m.mon_arm_mask = mask;
                    m.arm_due      = mask != 0u;
                } else {
                    for (uint32_t mi = 0; mi < m.n_mon; mi++) {
                        if (mme_monitors_armed_.count(m.mon[mi].id) == 0) {
                            m.arm_due = true;
                            break;
                        }
                    }
                }
                opts.mmes.push_back(std::move(m));
            }
            // DIAG bit 16: the object values immediately before this merged
            // program is submitted, and the pass number the word wait reports.
            mme_diag_pass_ = batch_passes_;
            if ((mme_diag_ & 16u) != 0u) {
                uint32_t   v401 = 0xFFFFFFFFu, v400 = 0xFFFFFFFFu;
                const bool r401 = detail::mme_sob_read(session_->fd(),
                                                       (uint32_t) (smsync::sob_addr(0, 0x401) & 0xFFFFFFFFull), &v401);
                const bool r400 = detail::mme_sob_read(session_->fd(),
                                                       (uint32_t) (smsync::sob_addr(0, 0x400) & 0xFFFFFFFFull), &v400);
                fprintf(stderr, "[mme-diag] pre-submit pass=%llu cast401=%s%u mme400=%s%u\n",
                        (unsigned long long) batch_passes_, r401 ? "" : "?", r401 ? v401 : 0u, r400 ? "" : "?",
                        r400 ? v400 : 0u);
            }
        }
        scal_tpc_pass_plan plan{};
        std::string        err;
        const bool         timing = pass_timing_;
        if (timing) {
            scal_pass_timing_add_prep(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - pass_pre_t0_).count());
        }
        const auto unit_t0   = timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool submitted = scal_tpc_pass_submit(*session_, chunks.data(), chunks.size(), opts, &err, &plan);
        // h1357: the dispatch was already moved out of the live pending members
        // into `pass_cache_mme_cur_` by batch_flush(), so nothing is consumed
        // here; the cursor is cleared by the store site or the next flush.
        if (submitted) {
            if (grouped) {
                for (const auto & bu : bank_updates) {
                    mme_bank_state & st = mme_banks_[bu.key];
                    st.armed            = true;
                    st.mon_sig          = bu.mon_sig;
                    st.tpcs             = bu.tpcs;
                }
            } else {
            // h1391: record every monitor id whose one-time arming program went
            // out before this pass (K=1: the one triple, as before). h1403: a
            // fan-out record also records the destination list its monitors
            // were just configured with.
            for (uint32_t ri = 0; ri < opts.mmes.size(); ri++) {
                const scal_pass_mme & m = opts.mmes[ri];
                if (!m.arm_due) {
                    continue;
                }
                for (uint32_t mi = 0; mi < m.n_mon; mi++) {
                    mme_monitors_armed_.insert(m.mon[mi].id);
                }
                if (ri < pass_cache_mme_cur_.size() &&
                    (pass_cache_mme_cur_[ri].mme_req & GAUDI_MME_REQ_TPC_FANOUT) != 0u) {
                    const std::vector<uint8_t> & tpcs = pass_cache_mme_cur_[ri].fence_tpc;
                    const uint32_t               n_dst = (uint32_t) tpcs.size();
                    mme_fanout_armed_tpcs_ = tpcs;
                    for (uint32_t d = 0; d < n_dst; d += gaudi_mme_fanout_group) {
                        const uint32_t g = d / gaudi_mme_fanout_group;
                        if (g < gaudi_mme_fanout_max_groups) {
                            mme_fanout_group_cnt_[g] =
                                (uint8_t) (n_dst - d < gaudi_mme_fanout_group ? n_dst - d : gaudi_mme_fanout_group);
                        }
                    }
                }
            }
            }
        }
        if (timing) {
            scal_pass_timing_add_unit(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - unit_t0).count());
        }
        if (!submitted) {
            GGML_LOG_ERROR("ggml-gaudi: scal-pass: submit refused (pass %llu, %zu chunks): %s\n",
                           (unsigned long long) batch_passes_, chunks.size(),
                           err.empty() ? "(no reason reported)" : err.c_str());
            return false;
        }
        // h1322 lever A: one INFO line per pass (11 integers) used to print on
        // EVERY pass, which the shipped route never does (and, under -v, is a
        // fputs + fflush per pass). GGML_GAUDI_SCAL_PASS_TRACE gates it: OFF by
        // default, so the line and its arguments are not even evaluated.
        if (pass_trace_) {
            GGML_LOG_INFO(
                "ggml-gaudi: [gaudi-scal-pass] pass=%llu chunks=%zu lists=%u descriptors=%u engines=%u "
                "end=%s programs=%u "
                "program=%uB area=%uB home=%s staged=%uB route=%s stream=%u recipe=0x%llx "
                "completion=words(%zu)\n",
                (unsigned long long) batch_passes_, chunks.size(), plan.n_lists, plan.n_descriptors, plan.n_engines,
                scal_pass_list_end_name(plan.list_end), plan.n_programs, plan.program_bytes, plan.area_bytes,
                scal_pass_list_home_name(plan.list_home), plan.staged_bytes, scal_pass_route_name(plan.route),
                plan.stream_id, (unsigned long long) opts.recipe_base_va, batch_build_words_.size());
        }
        return true;
    }

    // one CS for the whole pass, then one wait; the ring slot is zeroed for
    // reuse after the wait, when the device is idle
    int batch_flush() {
        // h1452: a pass boundary ends the burst's tail-merge suppression and
        // drops any unconsumed lookahead hint; the graph-scoped exemption is
        // deliberately NOT reset here (a merged MoE graph may span passes).
        cut_tail_merged_   = false;
        cut_tail_launches_ = 0;
        cut_tail_certain_  = false;
        // L10: consume an armed store before anything can fail, so a refused
        // flush never leaves a plan armed for a later graph. The store itself is
        // decided at the end, and only for a flush that succeeded.
        const uint64_t        pass_store_key   = pass_cache_key_;
        std::vector<uint64_t> pass_store_words = std::move(pass_cache_words_);
        pass_cache_key_                        = 0;
        pass_cache_words_.clear();
        // h1357/h1391: capture this pass's merged MME records, and take
        // ownership of them, before the submit consumes the live members. The
        // store site runs after the submit, so it reads this cursor. Taking
        // ownership here also means a flush that fails below abandons the
        // dispatches instead of folding them into a later pass at the wrong
        // anchors. The full ordered vector is moved.
        pass_cache_mme_cur_.clear();
        if (!pending_mme_.empty()) {
            // h1410: close the open MoE chunk group on the last record.
            if (moe_batch_ && pending_mme_.back().prog_last == 0) {
                pending_mme_.back().prog_last = (uint32_t) batch_chunks_.size();
            }
            pass_cache_mme_cur_ = std::move(pending_mme_);
            pending_mme_.clear();
        }
        // h1403 (W8): attach the fan-out fence destinations captured by the
        // armed epilogue launch to the pass's last MME record. A replay's
        // restored records already carry the bit and the list; the live capture
        // is empty there.
        if (mme_fence_fanout_done_) {
            if (!pass_cache_mme_cur_.empty()) {
                auto & rec = pass_cache_mme_cur_.back();
                rec.mme_req |= GAUDI_MME_REQ_TPC_FANOUT;
                rec.fence_tpc.assign(mme_fence_tpcs_.begin(), mme_fence_tpcs_.end());
            }
            mme_fence_fanout_done_ = false;
            mme_fence_tpcs_.clear();
        }
        // h1394: the cumulative-chain selection belongs to the pass just
        // captured; clear it so the next K=1 pass keeps the disjoint chain. The
        // build's TEST-ONLY plant choice rides this flush's submit only.
        const bool mme_cumulative_plant = mme_cumulative_plant_;
        mme_cumulative_                 = false;
        mme_cumulative_plant_           = false;
        if (batch_chunks_.empty()) {
            // h1395: a graph whose last node already flushed mid-build (a
            // strip/copy claim calls flush_pass() per op) reaches its closing
            // flush with no queued chunks. The armed store was consumed above,
            // so commit the passes staged at those earlier flushes instead of
            // dropping them silently.
            if (pass_store_key != 0 && pass_cache_stage_eligible_ && !pass_cache_stage_.empty()) {
                commit_prepared_store(pass_store_key, std::move(pass_store_words));
            }
            return 0;
        }
        // h1313: is this pass on the scal transport? Only when the knob is on AND
        // scal_init ran (the operands shim borrowed a scal handle). h1464 H4: the
        // legacy non-scal submit path is removed; a pass without the scal
        // transport is refused by name instead of falling back (the S26
        // ordering carrier and the h73 driver wait still exist below but are
        // unreachable now).
        const bool scal_pass = scal_pass_on_ && session_->scal() != nullptr;
        if (!scal_pass) {
            GGML_LOG_ERROR(
                "ggml-gaudi: batch: the legacy non-scal submit path has been removed; the pass needs the "
                "scal transport (GGML_GAUDI_SCAL_PASS=0 or a session without scal_init is refused)\n");
            return -1;
        }
        if (order_fence_ || order_drv_wait_ || !order_arms_.empty()) {
            GGML_LOG_ERROR(
                "ggml-gaudi: scal-pass: ordering carrier (fence=%d drv_wait=%d arms=%zu) submits "
                "legacy command streams and is not routed on scal; refusing the pass\n",
                (int) order_fence_, (int) order_drv_wait_, order_arms_.size());
            return -1;
        }
        if (!batch_wait_words_) {
            GGML_LOG_ERROR(
                "ggml-gaudi: scal-pass: this pass must wait its published words "
                "(GGML_GAUDI_BATCH_WAIT); the compute CS never retires under scal_init\n");
            return -1;
        }
        if (batch_build_words_.empty()) {
            GGML_LOG_ERROR(
                "ggml-gaudi: scal-pass: this pass publishes no completion word; there is no "
                "witness to wait on\n");
            return -1;
        }
        // h29: the pass is closed, so nothing else will carry a pending word —
        // one signal chunk per queue that still owns one. Before the staging
        // upload below, so its CB joins this pass's image.
        if (!batch_publish_tails()) {
            return -1;
        }
        // h1297: the closer joins this pass's chunk list (the pass's own CS, no
        // extra submission) before the staging upload and the pass-cache store.
        if (!batch_mirror_close()) {
            return -1;
        }
        // L10 census: what this flush actually submits. Counted after the tail
        // signals are appended so it matches the chunk list the submit below
        // uses. Summed over EVERY flush (including replayed ones), so an
        // OFF-vs-ON comparison is chunk-for-chunk: if ON submits fewer chunks
        // for the same tokens the speed-up is skipped work, and if it submits
        // the same the gain came from somewhere else. Maintained
        // unconditionally (three adds), but only printed when the knob is on.
        g_l10.chunks += batch_chunks_.size();
        g_l10.ops += batch_ops_;
        g_l10.flushes++;
        // S13 probe: hash the staged pass image so the same pass in two
        // consecutive tokens can be compared byte for byte. The whole S13
        // premise ("decode re-runs the same graph, so the image repeats and
        // the staging DMA is pure waste") is exactly this question, and the
        // launcher cannot answer it from the outside — the image is rebuilt
        // from descriptors whose addresses only exist here.
        // GGML_GAUDI_IMG_HASH=<path> appends "pass,bytes,hash" per flush.
        if (const char * hpath = img_hash_path_; hpath != nullptr && hpath[0] != '\0') {
            if (img_hash_f_ == nullptr) {
                img_hash_f_ = fopen(hpath, "w");
            }
            if (img_hash_f_ != nullptr) {
                const uint8_t * p      = static_cast<const uint8_t *>(batch_stage_.host);
                // arena mode has no whole image to hash: the row is this pass's
                // newly appended bytes, which is the S13-B metric (0 on a
                // repeated graph). The per-pass image keeps the old meaning.
                const uint32_t  lo_off = img_arena_ ? arena_pass0_ : 0;
                const uint32_t  nbytes = img_arena_ ? arena_used_ - arena_pass0_ : batch_sram_used_;
                uint64_t        h      = 1469598103934665603ull;  // FNV-1a, 8 bytes at a time
                uint32_t        i      = 0;
                const uint32_t  n      = nbytes & ~7u;
                for (; i < n; i += 8) {
                    uint64_t w = 0;
                    memcpy(&w, p + lo_off + i, 8);
                    h = (h ^ w) * 1099511628211ull;
                }
                for (; i < nbytes; i++) {
                    h = (h ^ p[lo_off + i]) * 1099511628211ull;
                }
                fprintf(img_hash_f_, "%llu,%u,%llu\n", (unsigned long long) img_hash_passes_, nbytes,
                        (unsigned long long) h);
                fflush(img_hash_f_);
                // optional: dump the raw image for a pass range so two passes
                // a period apart can be diffed byte by byte. This is what says
                // *which* descriptor fields move in decode (SO slot, mailbox
                // ring position, tensor addresses), i.e. what S13 has to make
                // static before any of it can be cached.
                const char * dr = img_dump_dir_;
                const char * rr = img_dump_range_;
                if (dr != nullptr && dr[0] != '\0') {
                    unsigned long lo = 0, hi = 0;
                    if (rr == nullptr || sscanf(rr, "%lu:%lu", &lo, &hi) != 2) {
                        lo = 0;
                        hi = ~0ul;
                    }
                    if (img_hash_passes_ >= lo && img_hash_passes_ < hi) {
                        char path[512];
                        snprintf(path, sizeof(path), "%s/img_%llu.bin", dr, (unsigned long long) img_hash_passes_);
                        if (FILE * df = fopen(path, "wb")) {
                            fwrite(p + lo_off, 1, nbytes, df);
                            fclose(df);
                        }
                    }
                }
                img_hash_passes_++;
            }
        }
        // stage into this pass's region first: the DMA overlaps the pass that
        // is still executing out of the other region
        if (!batch_flush_stage()) {
            return -1;
        }
        // S13 item 2 (depth 1): retire the previous pass before submitting this
        // one. It has had this pass's whole host build and staging DMA to run,
        // which is the overlap; waiting here keeps exactly one compute CS in
        // flight and so needs no cross-pass dependency edge. The ring clear
        // also belongs here: it rewrites words a running pass may still be
        // waiting on. R2 (depth 2): this wait moves to AFTER the submit+record
        // below, so the scheduler picks this pass up while the previous runs.
        // h1331: the pass's own host time around the unit, under the same flag
        const bool pass_timing = scal_pass && pass_timing_;
        if (pass_timing) {
            pass_pre_t0_ = std::chrono::steady_clock::now();
        }
        if (batch_pipe_ && queue_depth_ == 1) {
            // Depth 1: retire the previous pass BEFORE submitting this one (the
            // shipped order). Depth 2 skips this: pass N is published, submitted
            // and recorded first, and only then is N-1 retired (R2 below).
            // h1320 Item 3: the previous pass's retirement — the host wait for
            // the pass before this one — timed under GGML_GAUDI_SCAL_PASS_TIMING
            // on the scal route only. OFF costs one cached flag check.
            const bool                            timing_wait = scal_pass && pass_timing_;
            std::chrono::steady_clock::time_point wait_t0;
            if (timing_wait) {
                wait_t0 = std::chrono::steady_clock::now();
            }
            const bool waited = batch_wait_inflight();
            if (timing_wait) {
                scal_pass_timing_add_wait_prev(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - wait_t0).count());
                pass_pre_t0_ = std::chrono::steady_clock::now();  // h1331: prep starts when the wait returns
            }
            if (!waited) {
                return -1;
            }
        }
        // item 0: this pass restarts the 7-bit generation at 1, so the previous
        // cycle's generation-127 values must not survive in the ordering SOBs.
        // The previous pass is retired at this point under either pipe mode
        // (above at depth 1, or synchronously at the end of the previous flush),
        // so the reset CS cannot race a producer that is still writing the
        // object. The S26 carrier is refused on the scal route, which is the
        // only route depth 2 runs on, so no queued pass survives this point.
        if (order_fence_ && smsync::fence_generation_wrap(batch_passes_)) {
            if (!batch_reset_order_sobs()) {
                return -1;
            }
        }
        bool ok = true;
        if (zero_ready_ && batch_pipe_ && batch_passes_ % batch_ring == 0) {
            // The per-pass-image ring clear. `zero_ready_` is allocated only
            // when the CB arena is off, and depth 2 requires the arena, so this
            // never runs with a queued pass.
            const uint64_t ring_bytes = (uint64_t) batch_ring * batch_max_ops * batch_max_slots * sizeof(int32_t);
            ok                        = session_->staging_upload(zero_buf_, mail_va_, ring_bytes);
        }
        // S13-B: publish this pass's sequence before this pass is submitted
        // (every producer reads it when its signal chunk runs, every consumer
        // when its wait chunk does). Depth 1 writes the host counter every pass.
        // Depth 2 leaves the one word to the DEVICE -- the closing chunk adds
        // one at the end of each pass -- and the host writes only when the
        // device is idle (init and resync). A plain host store into mapped
        // memory: no DMA, no CS.
        if (img_arena_ && ok) {
            // h1317 Item 10: the const-flag protocol. Zero the mailbox's first
            // 16 words (a pass's per-queue words) with a completion-waited scal
            // h2d, so a stale 1 from the previous pass cannot let a multi-part
            // closer wait pass before this pass's tail signals store their 1.
            // The zeroing targets the flat mailbox base (mail_va_): the previous
            // pass is retired at this point at depth 1, and depth 2 refuses the
            // const protocol (its per-pass zeroing cannot share the flat mailbox
            // with a still-executing pass). A missing transport or a refused
            // copy is a named refusal.
            if (batch_publish_const_) {
                scal_copy * sc = session_->scal_copy_transport();
                if (sc == nullptr) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_PUBLISH_CONST needs the scal copy "
                        "transport (GGML_GAUDI_SCAL_COPY) for the per-pass mailbox zeroing; "
                        "refusing the pass\n");
                    ok = false;
                } else {
                    const int32_t zeros16[16] = { 0 };
                    if (!sc->h2d(mail_va_, zeros16, sizeof(zeros16))) {
                        GGML_LOG_ERROR(
                            "ggml-gaudi: batch: GGML_GAUDI_BATCH_PUBLISH_CONST: mailbox zeroing h2d "
                            "to 0x%llx failed; refusing the pass\n",
                            (unsigned long long) mail_va_);
                        ok = false;
                    }
                }
            }
            // h1317 Item 11: pre-write op 0 slot 21 (the self-witness word) with
            // the constant sentinel 0x5A5A5A5A, with a completion-waited scal
            // h2d, at the same pass-ordering point as the sequence store below.
            // The self-witnessing publish copies what it reads back from its own
            // word into slot 21, so a slot 21 still holding this sentinel after a
            // miss means the publish chunk did not execute. A missing transport
            // or a refused copy is a named refusal of the pass.
            if (ok && batch_signal_selfwitness_) {
                scal_copy *    sc        = session_->scal_copy_transport();
                const uint64_t slot21_va = mail_va_ + (uint64_t) 21 * sizeof(int32_t);
                if (sc == nullptr) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS needs the scal copy "
                        "transport (GGML_GAUDI_SCAL_COPY) for the per-pass slot-21 sentinel; "
                        "refusing the pass\n");
                    ok = false;
                } else {
                    const int32_t sentinel = (int32_t) 0x5A5A5A5A;
                    if (!sc->h2d(slot21_va, &sentinel, sizeof(sentinel))) {
                        GGML_LOG_ERROR(
                            "ggml-gaudi: batch: GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS: slot-21 sentinel h2d "
                            "to 0x%llx failed; refusing the pass\n",
                            (unsigned long long) slot21_va);
                        ok = false;
                    }
                }
            }
            // h1317 Item 14: pre-write op 0 slot 22 (the tail-witness word) with
            // the constant sentinel 0x5A5A5A5A, completion-waited scal h2d, at
            // the same pass-ordering point as the other pre-pass stores. The
            // signal_const chunk placed immediately after the tail signal stores
            // 1, so a slot 22 still holding the sentinel after a miss means that
            // chunk did not execute. A missing transport or a refused copy is a
            // named refusal of the pass.
            if (ok && batch_tail_witness_) {
                scal_copy *    sc        = session_->scal_copy_transport();
                const uint64_t slot22_va = mail_va_ + (uint64_t) 22 * sizeof(int32_t);
                if (sc == nullptr) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_TAIL_WITNESS needs the scal copy "
                        "transport (GGML_GAUDI_SCAL_COPY) for the per-pass slot-22 sentinel; "
                        "refusing the pass\n");
                    ok = false;
                } else {
                    const int32_t sentinel = (int32_t) 0x5A5A5A5A;
                    if (!sc->h2d(slot22_va, &sentinel, sizeof(sentinel))) {
                        GGML_LOG_ERROR(
                            "ggml-gaudi: batch: GGML_GAUDI_BATCH_TAIL_WITNESS: slot-22 sentinel h2d "
                            "to 0x%llx failed; refusing the pass\n",
                            (unsigned long long) slot22_va);
                        ok = false;
                    }
                }
            }
            // h1317 Item 23: pre-write op 0 slot 23 (the closer-witness word)
            // with the same sentinel, completion-waited scal h2d. The closer
            // witness chunk stores 1 only if the closer wait before it retired.
            if (ok && batch_closer_witness_) {
                scal_copy *    sc        = session_->scal_copy_transport();
                const uint64_t slot23_va = mail_va_ + (uint64_t) 23 * sizeof(int32_t);
                if (sc == nullptr) {
                    GGML_LOG_ERROR(
                        "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_WITNESS needs the scal copy "
                        "transport (GGML_GAUDI_SCAL_COPY) for the per-pass slot-23 sentinel; "
                        "refusing the pass\n");
                    ok = false;
                } else {
                    const int32_t sentinel = (int32_t) 0x5A5A5A5A;
                    if (!sc->h2d(slot23_va, &sentinel, sizeof(sentinel))) {
                        GGML_LOG_ERROR(
                            "ggml-gaudi: batch: GGML_GAUDI_BATCH_CLOSER_WITNESS: slot-23 sentinel h2d "
                            "to 0x%llx failed; refusing the pass\n",
                            (unsigned long long) slot23_va);
                        ok = false;
                    }
                }
            }
            if (ok) {
                if (!seq_word_device_advanced(queue_depth_)) {
                    // Depth 1: the shipped per-pass host store. Advance the
                    // 32-bit counter without signed-overflow UB (the same value
                    // as the old `batch_seq_++`) and write this pass's sequence.
                    batch_seq_ = seq_word_next(batch_seq_);
                    ok         = batch_seq_store(batch_seq_);
                } else if (seq_word_host_store(queue_depth_, batch_pending_.size())) {
                    // Depth 2: the device advances the word at the end of the
                    // pass; the host writes only when the device is idle -- the
                    // start value before pass 1, and the resync after a failed
                    // or drained pass. With a pass in flight its closing advance
                    // will produce this pass's value; a host store here would
                    // race that pass's reads and the device's load-add-store.
                    ok = batch_seq_store(seq_word_next(batch_seq_));
                }
                // Depth 2 commits batch_seq_ only after the submit succeeds (in
                // the pending-pass branch below), so a refused submit leaves
                // the host counter and the device word at the last committed
                // pass (the next idle flush rewrites the same value).
            }
        }
        // item 1: submit the pass as ranges, split at the arm chunks. An arm's
        // packet_fence waits on its producers' SOBs, so it must not share a CS
        // with a producer on the same queue — the fence would gate the producer
        // behind it (§24's deadlock). Cut only where the chunk kind changes: a
        // maximal run of arm chunks is ONE CS (back-to-back arms have no
        // producer in it), and so is each maximal run of the other chunks
        // between two arm runs (their producers). Op chunks, publish/tail
        // signals and the wait_idx spin keep their build order and are never
        // split on their own.
        std::vector<uint64_t> & pass_seqs = pass_seqs_;
        pass_seqs.clear();
        // h66: the arm CBs are the pass's FIRST submission. Every monitor has to
        // be in place before any producer retires (edge-triggered), and the arm
        // must NOT stall — it carries no packet_fence any more, so this CS
        // completes without waiting for anything.
        if (ok && !order_arms_.empty()) {
            std::vector<hlthunk_session::cb_at> arm_cs;
            arm_cs.reserve(order_arms_.size() + 4);
            // h68: zero this dcore's fence counters FIRST — the pass's edge
            // values start at 1, so a value left by the previous pass would
            // otherwise satisfy them.
            for (uint32_t d = 0; d < 4 && ok; d++) {
                bool used = false;
                for (const auto & a : order_arms_) {
                    if (gaudi2_qid_dcore(a.qid) == d) {
                        used = true;
                        break;
                    }
                }
                // h68: the reset used to run only on the V2 path
                // (`order_sig_`). The monitor path needs it just as much: a gate
                // whose arm missed leaves a `1` standing in the fence register,
                // and a LATER pass's gate retires on it (silent unordered
                // execution); it also makes every fence readback unreadable as
                // evidence (FINDINGS §27.27).
                if (used && !order_push_reset(d, arm_cs)) {
                    ok = false;
                }
            }
            if (!ok) {
                GGML_LOG_ERROR("ggml-gaudi: S26: fence-counter reset CB failed\n");
            }
            const uint64_t arm_wait_us = hlthunk_session::batch_timeout_us;
            for (const auto & a : order_arms_) {
                arm_cs.push_back({ a.dev_va, a.size, a.qid });
            }
            const uint64_t s = session_->submit_at_group(arm_cs.data(), (uint32_t) arm_cs.size());
            if (s == 0) {
                GGML_LOG_ERROR("ggml-gaudi: S26: arm CS submit failed (%zu chunks)\n", arm_cs.size());
                ok = false;
            } else {
                // ...and WAIT for it. Command submissions are concurrent, so an
                // unwatched arm CS can lose the race: a producer may retire
                // before its monitor is programmed, and the edge is gone (the
                // monitor then sits armed forever and the consumer stalls —
                // measured, CS "not finished in 30 seconds"). The arm CS is a
                // handful of SM writes and retires immediately; this is the
                // price of an edge-triggered arm.
                uint32_t st = 0;
                if (!session_->wait(s, arm_wait_us, &st)) {
                    GGML_LOG_ERROR("ggml-gaudi: S26: arm CS %llu not completed (status %u)\n", (unsigned long long) s,
                                   st);
                    ok = false;
                } else {
                    pass_seqs.push_back(s);
                }
            }
        }
        if (ok) {
            const uint32_t n_chunks = (uint32_t) batch_chunks_.size();
            // h1313: the whole pass is ONE scal scheduler program. The
            // arm/driver-wait carriers were refused above, so the only cut
            // is {0, n_chunks}; the unit reproduces the legacy per-queue
            // order across program-ordered per-launch dispatches.
            ok = scal_pass_submit_chunks(mme_cumulative_plant);
            if (pass_timing) {
                pass_submit_done_ = std::chrono::steady_clock::now();
            }
            if (ok) {
                fence_splits_ += pass_seqs.size();
                // h69 §27.34: keep the pass that was just submitted. The chunk
                // list and its maps are cleared before the deferred wait runs,
                // so a stalled CS could otherwise not be explained at all.
                if (order_trace_) {
                    order_stall_snap_.valid  = true;
                    order_stall_snap_.pass   = batch_passes_;
                    order_stall_snap_.gen    = smsync::fence_generation(batch_passes_);
                    order_stall_snap_.chunks = batch_chunks_;
                    order_stall_snap_.kind   = order_chunk_kind_;
                    order_stall_snap_.arg    = order_chunk_arg_;
                    order_stall_snap_.cuts   = { 0u, n_chunks };
                    order_stall_snap_.launch = order_launch_chunk_;
                    order_stall_snap_.fence  = order_fence_pos_;
                    order_stall_snap_.arms   = order_dbg_all_;
                    order_stall_snap_.seqs   = pass_seqs;
                }
            }
        }
        if (ok && order_trace_) {
            // h68: the one question left — can the producer queue REACH every
            // threshold armed against it? total = launches pushed this pass,
            // max_sod = the highest completion any consumer waits for.
            for (const auto & kv : order_arm_max_sod_) {
                const uint32_t q     = kv.first;
                const uint32_t total = order_launch_idx_.count(q) ? order_launch_idx_[q] : 0u;
                const uint32_t armed = kv.second & 0xFFu;
                fprintf(stderr, "[s26-reach] q%u launches=%u max_sod=0x%x (%u) -> %s\n", q, total, kv.second, armed,
                        (total >= armed + 1u) ? "reachable" : "UNREACHABLE");
            }
            // h68: the scheduling question — does each fence chunk sit AFTER the
            // producer launch it needs? A fence at a lower chunk index than the
            // launch it waits for is one half of a wait cycle.
            for (const auto & fp : order_fence_pos_) {
                for (uint32_t i = 0; i < fp.n; i++) {
                    const auto it = order_launch_chunk_.find(fp.pq[i]);
                    if (it == order_launch_chunk_.end() || fp.target[i] == 0 || fp.target[i] > it->second.size()) {
                        fprintf(stderr, "[s26-order] fence@%u cq%u -> q%u target=%u: NO SUCH LAUNCH (%zu)\n", fp.chunk,
                                fp.cqid, fp.pq[i], fp.target[i],
                                it == order_launch_chunk_.end() ? 0 : it->second.size());
                        continue;
                    }
                    const uint32_t need = it->second[fp.target[i] - 1u];
                    fprintf(stderr, "[s26-order] fence@%u cq%u -> q%u target=%u launch@%u %s\n", fp.chunk, fp.cqid,
                            fp.pq[i], fp.target[i], need, need > fp.chunk ? "CYCLE (launch after fence)" : "ok");
                }
            }
        }
        if (batch_trace_) {
            GGML_LOG_INFO("ggml-gaudi: batch pass: %u ops, %zu chunks in %zu CS, %u KiB %s, max CB %u B\n", batch_ops_,
                          batch_chunks_.size(), pass_seqs.size(),
                          (img_arena_ ? arena_used_ - arena_pass0_ : batch_sram_used_) / 1024,
                          img_arena_ ? "new" : "image", batch_max_cb_);
        }
        if (op_trace_) {
            fprintf(stderr, "[gaudi-pass] %u ops, %zu chunks, %llu edges\n", batch_ops_, batch_chunks_.size(),
                    (unsigned long long) dep_edges_);
        }
        if (!ok) {
            // a later range failed after earlier ones were submitted: retire
            // them, so the pass image this build references cannot be reused
            // under a live CS. Nothing in flight means the next flush is clean.
            const uint64_t wait_us = hlthunk_session::batch_timeout_us;
            for (uint64_t s : pass_seqs) {
                uint32_t st = 0;
                session_->wait(s, wait_us, &st);
            }
            pass_seqs.clear();
            batch_build_words_.clear();  // h667: this pass was not submitted
            // R12: a refused submit must not leave the PREVIOUS pass spinning.
            // Depth 1 already retired it before this point; depth 2 defers that
            // retire, so drain every pending pass before reporting failure.
            if (queue_depth_ > 1) {
                batch_wait_all();
            }
        } else {
            // profile: the pass row is submit..wait, i.e. device time. With the
            // overlap on, the wait lands in the next flush (or synchronize()).
            // Every compute CS of the pass is tracked: a multi-queue group
            // completes independently, so the last seq is not a pass barrier.
            // R2/R3: record this pass's completion state as ONE pending entry.
            // Every field below used to be a single launcher member; the queue
            // now holds one entry per submitted-but-not-retired pass.
            // h1331: depth 2 commits the host sequence HERE, after the submit
            // succeeded; the pass's closing chunk advances the device word to
            // the next pass's value. Depth 1 already advanced it above.
            if (seq_word_device_advanced(queue_depth_)) {
                batch_seq_ = seq_word_next(batch_seq_);
            }
            pending_pass pp;
            pp.cs            = pass_seqs;
            pass_seqs.clear();
            pp.words         = std::move(batch_build_words_);
            pp.pass_no       = batch_passes_;
            pp.seq           = batch_seq_;
            // h1317 Item 10: the host page (written by the closer signal) holds
            // the pass SEQUENCE, so its target is unchanged; the mailbox words
            // the fallback copy read polls hold the constant flag 1 under the
            // const protocol.
            pp.host_want     = img_arena_ ? (int32_t) batch_seq_ : batch_one_;
            pp.mail_expected = batch_publish_const_ ? 1 : pp.host_want;
            // h1297: this pass carries a closer (built now, or stored+replayed).
            pp.mirror    = batch_mailbox_host_ && !pp.words.empty() && (batch_mirror_closed_ || batch_replay_active_);
            pp.scal      = scal_pass;
            pp.mail_base = mail_va_;  // the flat mailbox base (witness reads)
            batch_mirror_closed_ = false;
            if (order_poll_ms_ > 0 && order_dbg_last_.npq > 0) {
                // S26: sample the SO state while the pass is in flight. This is
                // the only way to see which hop is dead when the CS stalls: the
                // producer's object, the monitor's arm word and status, and the
                // fence counter the CB is waiting on.
                const order_dbg_arm & a = order_dbg_last_;
                for (int k = 0; k < 20; k++) {
                    uint32_t       sob = 0, armv = 0, sts = 0, fen = 0, cfg = 0;
                    const uint32_t p0      = a.pq[0];
                    const uint64_t sob_abs = 0x1000007F00000000ull | order_so_off(gaudi2_qid_dcore(p0), p0);
                    const uint64_t arm_abs = smsync::mon_addr(a.dcore, a.mon0, smsync::mon_reg::arm);
                    const uint64_t sts_abs =
                        sm_glbl::objs_base(a.dcore) + sm_objs::MON_STATUS_REG + (uint64_t) a.mon0 * 4;
                    const uint64_t cfg_abs = smsync::mon_addr(a.dcore, a.mon0, smsync::mon_reg::config);
                    const uint64_t fen_abs = order_fence_addr(a.cqid, 0);
                    hl_debug_args  mode{};
                    mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
                    mode.enable = 1;
                    hlthunk_debug(session_->fd(), &mode);
                    const auto rd = [&](uint64_t addr, uint32_t * out) {
                        hl_debug_params_read_block rb{};
                        rb.cfg_address  = addr;
                        rb.user_address = (uint64_t) (uintptr_t) out;
                        rb.size         = 4;
                        rb.flags        = 0;
                        hl_debug_args d{};
                        d.op         = GAUDI_HL_DEBUG_OP_READBLOCK;
                        d.input_ptr  = (uint64_t) (uintptr_t) &rb;
                        d.input_size = sizeof(rb);
                        return hlthunk_debug(session_->fd(), &d) == 0;
                    };
                    const bool ok_all = rd(sob_abs, &sob) && rd(arm_abs, &armv) && rd(sts_abs, &sts) &&
                                        rd(fen_abs, &fen) && rd(cfg_abs, &cfg);
                    char sobs[128] = { 0 };
                    for (uint32_t j = 0; j < a.npq; j++) {
                        const uint32_t q = a.pq[j];
                        uint32_t       v = 0;
                        rd(0x1000007F00000000ull | order_so_off(gaudi2_qid_dcore(q), q), &v);
                        char one[32];
                        snprintf(one, sizeof(one), " q%u:0x%x", q, v);
                        strncat(sobs, one, sizeof(sobs) - strlen(sobs) - 1);
                    }
                    uint32_t fens[4] = { 0, 0, 0, 0 };
                    for (uint32_t j = 0; j < 4; j++) {
                        rd(order_fence_addr(a.cqid, j), &fens[j]);
                    }
                    fprintf(stderr,
                            "[s26-poll %2d] cq%u mon%u edge=%u arm=0x%08x sts=0x%08x sob%s | "
                            "f0=0x%x f1=0x%x f2=0x%x f3=0x%x%s\n",
                            k, a.cqid, a.mon0, a.edge, armv, sts, sobs, fens[0], fens[1], fens[2], fens[3],
                            ok_all ? "" : " [read failed]");
                    if (k == 0) {
                        // every arm of the pass with its producers and registers:
                        // the one whose f<i> is below its edge is the wait that
                        // never opened
                        for (const auto & ad : order_dbg_all_) {
                            uint32_t fs[4] = { 0, 0, 0, 0 };
                            for (uint32_t j = 0; j < 4; j++) {
                                rd(order_fence_addr(ad.cqid, j), &fs[j]);
                            }
                            char ps[96] = { 0 };
                            for (uint32_t j = 0; j < ad.npq; j++) {
                                uint32_t v = 0;
                                rd(0x1000007F00000000ull | order_so_off(gaudi2_qid_dcore(ad.pq[j]), ad.pq[j]), &v);
                                char one[32];
                                snprintf(one, sizeof(one), " q%u:0x%x", ad.pq[j], v);
                                strncat(ps, one, sizeof(ps) - strlen(ps) - 1);
                            }
                            fprintf(stderr,
                                    "[s26-arm] cq%u mon%u edge=%u armw=0x%08x sod=0x%x prod%s "
                                    "f0=0x%x f1=0x%x f2=0x%x f3=0x%x\n",
                                    ad.cqid, ad.mon0, ad.edge, ad.armw, ad.armw >> 17, ps, fs[0], fs[1], fs[2], fs[3]);
                        }
                    }
                    usleep((useconds_t) (order_poll_ms_ * 1000));
                }
            }
            if (pass_timing) {
                scal_pass_timing_add_tail(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - pass_submit_done_)
                        .count());
            }
            // Profiler row for THIS pass. Deferred to after the retire: the
            // retire of pass N-1 emits ITS row from these members, which must
            // still hold N-1's values when that happens (depth 2).
            const double new_pass_t0     = prof_now_us();
            const long   new_pass_ops    = (long) batch_ops_;
            const long   new_pass_chunks = (long) batch_chunks_.size();
            const long   new_pass_bytes  = (long) (img_arena_ ? arena_used_ - arena_pass0_ : batch_sram_used_);
            // S20/R3: the ranges this pass owns while it is pending.
            pp.ranges.swap(batch_ranges_);
            batch_ranges_.clear();
            // L10: capture this pass's ranges and words before a retire empties
            // the entry. The mailbox is flat and the sequence word is one fixed
            // address, so the captured words carry the addresses a replay of
            // this graph will expect at any pass number.
            if (pass_cache_stage_eligible_) {
                pass_cache_ranges_cur_ = pp.ranges;
                pass_cache_words_cur_  = pp.words;
            }
            batch_pending_.push(std::move(pp));
            if (queue_depth_ > 1) {
                // R2: pass N is now published, submitted and recorded. Only NOW
                // retire pass N-1, so exactly one pass stays in flight between
                // flushes (one executing, one just queued during the flush).
                const bool                            timing_wait = scal_pass && pass_timing_;
                std::chrono::steady_clock::time_point wait_t0;
                if (timing_wait) {
                    wait_t0 = std::chrono::steady_clock::now();
                }
                while (batch_pending_.size() > 1 && ok) {
                    ok = batch_wait_inflight();
                }
                if (timing_wait) {
                    scal_pass_timing_add_wait_prev(
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - wait_t0).count());
                }
                batch_pass_t0_     = new_pass_t0;
                batch_pass_ops_    = new_pass_ops;
                batch_pass_chunks_ = new_pass_chunks;
                batch_pass_bytes_  = new_pass_bytes;
            } else {
                batch_pass_t0_     = new_pass_t0;
                batch_pass_ops_    = new_pass_ops;
                batch_pass_chunks_ = new_pass_chunks;
                batch_pass_bytes_  = new_pass_bytes;
                if (!batch_pipe_) {
                    ok = batch_wait_inflight();
                }
            }
        }
        if (ok && order_dbg_qid_ != UINT32_MAX) {
            // S26: SM objects do not survive the process (FINDINGS §18), so this
            // is the only place an ordering SOB can be observed after the pass
            // retired. Prints what the object holds next to the generation the
            // engines were told to write.
            const uint32_t             dcore = gaudi2_qid_dcore(order_dbg_qid_);
            const uint32_t             off   = order_so_off(dcore, order_dbg_qid_);
            uint32_t                   val   = 0;
            hl_debug_args              rd{};
            hl_debug_params_read_block rb{};
            rb.cfg_address  = 0x1000007F00000000ull | off;
            rb.user_address = (uint64_t) (uintptr_t) &val;
            rb.size         = sizeof(val);
            hl_debug_args mode{};
            mode.op     = GAUDI_HL_DEBUG_OP_SET_MODE;
            mode.enable = 1;
            hlthunk_debug(session_->fd(), &mode);
            rd.op          = GAUDI_HL_DEBUG_OP_READBLOCK;
            rd.input_ptr   = (uint64_t) (uintptr_t) &rb;
            rd.input_size  = sizeof(rb);
            const bool got = hlthunk_debug(session_->fd(), &rd) == 0;
            fprintf(stderr, "[s26-sob] qid %u off 0x%08x -> 0x%08x%s (pass %llu, expected generation %u)\n",
                    order_dbg_qid_, off, got ? val : 0, got ? "" : " [read failed]", (unsigned long long) batch_passes_,
                    smsync::fence_generation(batch_passes_));
        }
        if (ok && batch_trace_) {
            int32_t        probe_words[8] = { 0 };
            const uint64_t at = mail_va_ + (uint64_t) (mail_pos() * batch_max_ops) * batch_max_slots * sizeof(int32_t);
            if (session_->copy_d2h_direct(probe_words, at, sizeof(probe_words))) {
                GGML_LOG_INFO("ggml-gaudi: batch words after pass: %d %d %d %d %d %d %d %d\n", probe_words[0],
                              probe_words[1], probe_words[2], probe_words[3], probe_words[4], probe_words[5],
                              probe_words[6], probe_words[7]);
            }
        }
        // The words this pass published are consumed by this pass's waits, and
        // a ring slot is only reused batch_ring passes later, so the whole ring
        // is re-zeroed once per cycle. Clearing every pass costs a blocking CS
        // (~ms) for a few KiB — on the card that was the entire batch win — so
        // it happens on the pass that opens a cycle, when nothing is running:
        // for the per-pass form that is right after this pass retired (below),
        // with the overlap it is the deferred wait above, before this pass is
        // submitted. This is the per-pass-IMAGE form only (`zero_ready_` is
        // allocated when the arena is off); depth 2 requires the arena, so it
        // never runs with a queued pass.
        if (ok && !batch_pipe_ && zero_ready_ && batch_passes_ % batch_ring == 0) {
            const uint64_t ring_bytes = (uint64_t) batch_ring * batch_max_ops * batch_max_slots * sizeof(int32_t);
            ok                        = session_->staging_upload(zero_buf_, mail_va_, ring_bytes);
        }
        // L10 multi-pass: stage this finished pass. A graph that flushed
        // mid-build is several passes; each flush stages its own chunk list and
        // ranges here, and the flush that closes an ARMED store (the graph's own
        // end_graph under a successful build) commits all of them as one ordered
        // entry. A mid-graph flush leaves pass_store_key 0: it stages but never
        // commits. `pass_cache_ranges_cur_` was captured before the wait above.
        if (ok && pass_cache_stage_eligible_ && !batch_chunks_.empty()) {
            // Record this pass's arena stamp: the first staged pass fixes it, a
            // later pass under a different one means a reset split the graph.
            if (pass_cache_stage_.empty()) {
                pass_cache_gen_first_  = arena_resets_;
                pass_cache_base_first_ = arena_sram_va_;
            } else if (arena_resets_ != pass_cache_gen_first_ || arena_sram_va_ != pass_cache_base_first_) {
                pass_cache_gen_mixed_ = true;
            }
            prepared_pass_table::pass sp;
            sp.ops         = batch_ops_;
            sp.chunks      = batch_chunks_;                     // includes this pass's tail signals
            sp.wait_at     = batch_wait_at_;                    // h1331: the round starts, for a replay's flags
            sp.prefixed_at = batch_prefixed_at_;                // h1326: the prefix layout, for a replay's key
            sp.ranges      = std::move(pass_cache_ranges_cur_);
            sp.words       = std::move(pass_cache_words_cur_);  // h1294: replay waits these
            // h1357/h1391: this pass's merged MME records, if it carried any
            // (captured by batch_flush before the submit). The cursor never
            // outlives the pass; the full ordered vector is stored.
            sp.mmes              = std::move(pass_cache_mme_cur_);
            pass_cache_mme_cur_.clear();
            pass_cache_stage_.push_back(std::move(sp));
            pass_cache_ranges_cur_.clear();
            pass_cache_words_cur_.clear();
            if (pass_store_key != 0) {
                // The graph's closing flush: commit the whole graph, or refuse.
                commit_prepared_store(pass_store_key, std::move(pass_store_words));
            }
        }
        pass_cache_flushes_++;
        batch_passes_++;
        batch_region_++;  // next pass takes the other image region
        // measurement knob: does a device write into host-mapped memory (the
        // -nkvo 1 KV cache) become visible to the CPU before the CS retires?
        if (batch_delay_us_ != 0) {
            usleep(batch_delay_us_);
        }
        batch_chunks_.clear();
        batch_wait_at_.clear();      // h1331: its round-start indices go with it
        batch_prefixed_at_.clear();  // h1326: its prefix-layout indices go with it
        batch_sram_used_  = 0;
        batch_ops_        = 0;
        batch_max_cb_     = 0;
        batch_prev_parts_ = 0;
        batch_prev_slots_ = 0;
        batch_op_recs_.clear();
        batch_build_words_.clear();  // h667
        batch_writers_.clear();
        batch_waited_.clear();
        order_launch_idx_.clear();
        order_q_gate_live_.clear();
        order_drv_waits_.clear();
        order_arms_.clear();    // h66: its arm CB slots are free once this pass is submitted
        order_pass_edge_ = 0;   // h68: the 8-bit edge values restart every pass (registers are zeroed)
        order_op_end_.clear();
        order_arm_max_sod_.clear();
        order_launch_chunk_.clear();
        order_fence_pos_.clear();
        order_arm_seq_ = 0;
        order_dbg_all_.clear();
        order_chunk_kind_.clear();  // §27.34: the stall dump owns its own copy
        order_chunk_arg_.clear();
        batch_pub_pending_.clear();
        batch_pub_op_.clear();
        batch_ranges_.clear();  // S20: on submit it moved into inflight_ranges_
        batch_so_next_[0] = batch_so_next_[1] = batch_so_next_[2] = batch_so_next_[3] = 0;
        batch_ring_pos_ = (batch_ring_pos_ + 1) % batch_ring;
        launches_++;
        timing_->launches++;
        return ok ? 0 : -1;
    }

    // one SRAM slot for the launch CB (the program is ~2 KB). Launches are
    // synchronous, so reusing the slot across ops is safe.
    bool ensure_sram_cb() {
        if (sram_cb_va_ != 0) {
            return true;
        }
        const auto & hw = session_->hw_ip();
        if (hw.sram_base_address == 0 || hw.sram_size < 0x10000) {
            GGML_LOG_ERROR("ggml-gaudi: no user SRAM for the launch CB\n");
            return false;
        }
        // one CB slot per TPC partition: slots start at sram+0x1000 and are
        // 0x2000 apart. On the CI stub SRAM is small, so clamp the fan-out to
        // what actually fits instead of failing the launch.
        sram_cb_va_ = hw.sram_base_address + 0x1000;

        // H4 Phase 3: every enabled TPC across dcore0-3, TPC indices 0..23.
        // Index 24 (qid 44) is the isolated 25th TPC where a CB never runs, so
        // it is excluded outright (notes §27.5: parts=8 lost its last slices).
        uint32_t mask = hw.tpc_enabled_mask_ext != 0 ? hw.tpc_enabled_mask_ext : hw.tpc_enabled_mask;
        mask &= (1u << 24) - 1u;

        // GGML_GAUDI_TPC_DCORE_MASK selects dcores; dcore = tpc_index / 6.
        //
        // Default is 0xf (all 24 TPCs *available*), and how many of them a
        // launch actually uses is decided per phase in launch() (S7b): prefill
        // takes every TPC, decode stops at 12. e2e on Llama-3.2-1B Q8_0
        // (`-p 32 -n 16 -ngl 99 -nkvo 1`, h4-oracle-notes §22.7/§22.9):
        //
        //   parts  6 (mask 0x1)  pp32 102.2  tg16 39.10
        //   parts 12             pp32 170.7  tg16 38.71
        //   parts 24             pp32 219.1  tg16 34.15
        //
        // Prefill scales with the partition count; decode is flat from 6 to 12
        // and falls past that, because a partition is a chunk plus its
        // sync/publish and decode is chunk-bound (§22.2/§22.9) -- not because
        // anything runs out: user SRAM is 48 MiB and the launch ring keeps its
        // 64-slot cap at every mask. Multi-dcore is safe since S9/N1 gave every
        // partition its own SOB slot and each launch resets it (§7/§9/§13).
        const uint32_t dcore_mask = session_knobs::instance().tpc_dcore_mask();

        // Launch/pass image slot granule. Every staged byte crosses PCIe
        // (the image lives in host memory mapped into the device MMU) at
        // ~4-5 GB/s, so padding is pure cost: a partition CB is the full
        // 0x5DC-byte descriptor plus a few control packets (~1.7 KiB), which
        // used to sit in an 8 KiB (per-launch) or 4 KiB (batch) slot. Packing
        // to 64 B -- the alignment every CB already has, `align_to(64)` --
        // took the 1B's stage bucket 215 -> 76 us/pass, tg16 36.8 -> 45.6 and
        // pp32 250 -> 274 t/s, and 27B Q4_0 3.74 -> 4.09 / 27.7 -> 29.1; the
        // op gate stays 387/387 and the determinism hash stays the CPU's
        // (2026-10-30). The knob widens the granule for A/B on the CB fetch.
        if (const uint32_t slot = session_knobs::instance().img_slot(); slot != 0) {
            img_slot_ = slot;
        }

        tpc_ids_.clear();
        for (uint32_t t = 0; t < 24; t++) {
            if (((mask >> t) & 1u) != 0 && ((dcore_mask >> (t / GAUDI2_TPC_PER_DCORE)) & 1u) != 0) {
                tpc_ids_.push_back(t);
            }
        }
        if (tpc_ids_.empty()) {
            tpc_ids_.push_back(0);  // unknown geometry: dcore0/tpc0, the historic default
        }
        sram_parts_ = (uint32_t) tpc_ids_.size();

        if (hw.sram_size <= 0x1000) {
            GGML_LOG_ERROR("ggml-gaudi: no SRAM for launch slots\n");
            return false;
        }
        const uint32_t fit = (hw.sram_size - 0x1000) / 0x2000;
        if (fit < sram_parts_) {
            sram_parts_ = fit > 0 ? fit : 1;
            tpc_ids_.resize(sram_parts_);
        }
        // S8/S11-lite: pipeline mode keeps several launch images in SRAM at
        // once. Ring as many as fit (capped) so a queued launch never sees its
        // CB overwritten; the oldest CS is waited before a slot is reused.
        {
            const uint64_t per_launch = (uint64_t) sram_parts_ * 0x2000;
            const uint64_t fit_slots  = (hw.sram_size - 0x1000) / per_launch;
            sram_ring_                = (uint32_t) std::min<uint64_t>(fit_slots, 64);
            if (sram_ring_ == 0) {
                sram_ring_ = 1;
            }
        }
        GGML_LOG_INFO(
            "ggml-gaudi: TPC launch CB slots at SRAM 0x%llx (%u TPCs, %u launch slots,"
            " dcore mask 0x%x, SRAM %u KiB)\n",
            (unsigned long long) sram_cb_va_, sram_parts_, sram_ring_, dcore_mask, hw.sram_size / 1024);

        // S4/S5: one long-lived staging image + its LIN_DMA CB. The per-launch
        // map/map/unmap/unmap sequence used to cost 384 us of a 700 us launch
        // at N=K=4096 (h4-oracle-notes §9); the mapping is per-address, so
        // holding it removes those ioctls from the steady state entirely.
        staging_ready_ = session_->staging_alloc(stage_buf_, (size_t) sram_parts_ * 0x2000);
        if (!staging_ready_) {
            GGML_LOG_WARN(
                "ggml-gaudi: persistent staging buffer unavailable — "
                "falling back to a per-launch map/DMA/unmap (+~0.4 ms/launch)\n");
        }
        return true;
    }

    int                            fd_      = -1;
    bool                           owns_fd_ = false;
    hlthunk_session *              session_ = nullptr;  // shared with the backend when fd >= 0
    kernel_loader *                kernels_ = nullptr;  // one per fd, shared by all launchers (h455)
    std::unique_ptr<kernel_loader> own_kernels_;        // GGML_GAUDI_KERNEL_CACHE=0: per-launcher

    struct scratch_alloc {
        uint64_t handle;               // hlthunk handle (0 when scal-backed)
        uint64_t va;
        void *   scal_buff = nullptr;  // h700: opaque global_hbm buffer (seam-on)
    };

    // h900: the bump arenas the scratch entries are sub-ranges of. Kept alive
    // for the launcher's lifetime because a sub-range's VA must not move; the
    // driver rounds each arena once to its 768 MiB page instead of once per
    // distinct size, which is what exhausted the device in the full op suite.
    struct scratch_arena {
        uint64_t handle    = 0;  // hlthunk handle (0 when scal-backed)
        uint64_t va        = 0;  // base; entries point inside
        void *   scal_buff = nullptr;
        size_t   capacity  = 0;
        size_t   used      = 0;
    };

    std::vector<scratch_arena>                  scratch_arenas_;
    std::unordered_map<uint64_t, scratch_alloc> scratch_;  // keyed by (op,size) in batch mode, else size
    uint64_t                                    scratch_epoch_ = 0;
    uint64_t                                    sram_cb_va_    = 0;
    uint32_t                                    sram_parts_    = 1;  // TPCs used to split the index space
    std::vector<uint32_t>                       tpc_ids_;            // linear TPC indices (0..23) in use
    hlthunk_session::staging_buffer             stage_buf_;          // persistent launch staging image
    bool                                        staging_ready_       = false;
    size_t                                      launches_            = 0;
    FILE *                                      img_hash_f_          = nullptr;  // S13 probe (GGML_GAUDI_IMG_HASH)
    const char *                                img_hash_path_       = nullptr;  // h1327: read once at init
    const char *                                img_dump_dir_        = nullptr;
    const char *                                img_dump_range_      = nullptr;
    bool                                        batch_trace_         = false;    // cached GGML_GAUDI_BATCH_TRACE
    bool                                        op_trace_            = false;    // cached GGML_GAUDI_OP_TRACE
    bool                                        q8_trace_            = false;    // cached GGML_GAUDI_Q8_TRACE
    const char *                                dump_desc_           = nullptr;  // cached GGML_GAUDI_DUMP_DESC
    bool                                        batch_alldeps_       = false;    // cached GGML_GAUDI_BATCH_ALLDEPS
    bool                                        pub_chunk_forced_    = false;    // cached GGML_GAUDI_BATCH_PUB_CHUNK
    bool                                        batch_scratch_epoch_ = false;  // cached GGML_GAUDI_BATCH_SCRATCH_EPOCH
    bool                                        cs_single_           = true;   // cached GGML_GAUDI_CS_SINGLE
    bool                                        so_per_part_         = true;   // cached GGML_GAUDI_SO_PER_PART
    int64_t                                     decode_parts_knob_   = -1;     // GGML_GAUDI_DECODE_PARTS, -1 = unset
    int64_t                                     tpc_parts_knob_      = -1;     // GGML_GAUDI_TPC_PARTS, -1 = unset
    uint64_t                                    so_fixed_knob_       = 0;      // GGML_GAUDI_SO_FIXED
    useconds_t                                  batch_delay_us_      = 0;      // GGML_GAUDI_BATCH_DELAY_US
    uint64_t                                    img_hash_passes_     = 0;
    // S13 chunk diet: minimum work items per partition for non-GEMV decode
    // launches (GGML_GAUDI_MIN_ITEMS_PER_PART, 0 disables). 8 is the value that
    // improves BOTH card models; 16 buys the 27B another 4 % but costs the 1B
    // 1.4 % (below its acceptance gate) — see h9 §10.
    uint32_t                                    min_items_per_part_  = 8;
    // S8/S11-lite pipeline: one SRAM launch image per in-flight launch, oldest
    // CS waited before its slot is reused; synchronize() drains the rest.
    bool                                        pipeline_            = false;
    uint32_t                                    sram_ring_           = 1;
    uint32_t                                    sram_ring_next_      = 0;
    std::deque<uint64_t>                        pending_;  // submitted, not yet waited

    // S13 item 2 (host/device overlap inside one graph_compute): batch_flush()
    // stages the pass image and submits the compute CS, but leaves the wait to
    // the next flush, so this pass's host build and staging DMA run while the
    // device executes the previous one. Exactly one compute CS is in flight at
    // a time, so nothing needs a cross-pass dependency edge: the next pass is
    // submitted only after the previous one retired.
    //
    // Two SRAM image regions are required because the chunks carry absolute
    // VAs: pass N stages into region N&1 while pass N-1 executes from the
    // other. The region is picked when the pass starts (its first op), so the
    // dep-index blocks batch_push_data() hands to the kernels land in the same
    // region as the chunks that reference them.
    bool                  batch_pipe_   = true;  // GGML_GAUDI_BATCH_PIPE=0 disables
    uint32_t              batch_region_ = 0;     // region the *next* pass will use
    std::vector<uint64_t> batch_inflight_;       // submitted, not yet waited compute CSs (item 1: N)
    // R2/R3: the launch queue's depth and the submitted-but-not-retired passes.
    // Depth 1 keeps exactly one pending pass (the shipped behaviour); depth 2
    // (GGML_GAUDI_SCAL_PASS_QUEUE on the scal route) submits pass N before
    // retiring N-1. `batch_inflight_*` below are the entry currently being
    // retired (loaded from the queue in batch_wait_inflight).
    pending_pass_queue    batch_pending_{ 1 };
    uint32_t              queue_depth_     = 1;  // GGML_GAUDI_SCAL_PASS_QUEUE (read once)
    uint64_t              batch_pass_sram_ = 0;  // this pass's image base (region-selected)

    // h667 — the pass's completion-wait target. GGML_GAUDI_BATCH_WAIT=words
    // replaces the legacy CS-status wait (batch_wait_inflight -> session_->wait
    // -> hlthunk_wait_for_cs) with a wait on the completion words the pass
    // itself publishes, one per op partition. A word is written by the TPC
    // signal chunk (or a later chunk's prologue, publish-on-behalf) on the
    // producer's own queue, so it cannot be observed before that queue's
    // producer kernel retires (S11 ordering) — the one completion left when the
    // compute CS is accepted and executes but never retires (scal_init,
    // h656/h660). The words are read back over the copy qid, whose CS does
    // retire under scal_init (h666). Default on: unset/empty mean `words`; an
    // explicit value other than `words` keeps the CS wait byte-identical.
    // h1294: `batch_word` now lives at file scope (above prepared_pass_table),
    // so the prepared-pass table can carry the word list through a replay.
    bool                                   batch_wait_words_   = false;  // GGML_GAUDI_BATCH_WAIT (unset/empty = words)
    bool                                   batch_wait_trace_   = false;  // GGML_GAUDI_BATCH_WAIT_TRACE=1
    bool                                   batch_wait_clock_throttle_ = false;  // h1377: GGML_GAUDI_WAIT_CLOCK_THROTTLE
    bool                                   publish_witness_    = false;  // GGML_GAUDI_PUBLISH_WITNESS (h861)
    bool                                   claim_scoped_drain_ = false;  // GGML_GAUDI_CLAIM_SCOPED_DRAIN=1 (h840)
    int32_t                                batch_one_          = 1;      // the non-arena publish target
    std::vector<batch_word>                batch_build_words_;           // words appended while building the pass
    std::unordered_map<uint32_t, uint64_t> batch_last_word_;  // h1298: per queue, the last word published this pass
    std::vector<batch_word>                batch_inflight_words_;         // ... of the pass in flight (waited)
    int32_t                                batch_inflight_expected_ = 0;  // the value those words must reach
    int32_t                                batch_inflight_seq_  = 0;  // R3: the retiring pass's own sequence (reports)
    uint64_t                               word_waits_          = 0;  // census: words waited, total
    // h1297: GGML_GAUDI_MAILBOX_HOST (default on; "0" is off). The closer's signal writes
    // this pass's sequence into `mirror_page_`; the host polls it with a load.
    bool                                   batch_mailbox_host_  = false;
    bool                                   batch_mirror_closed_ = false;  // the closer is in this pass's chunk list
    bool                                   batch_inflight_mirror_    = false;  // the in-flight pass carries a closer
    uint64_t                               batch_inflight_mail_base_ = 0;      // the flat mailbox base (witness reads)
    bool                                   batch_replay_active_ = false;  // pass_cache_replay's chunk list is prebuilt
    // h1317 Item 6: GGML_GAUDI_BATCH_WITNESS adds one signal chunk to the
    // closer's queue (after the tail signals, before the closer wait) that
    // publishes whatever a TPC reads from the args page into unused op 0 slot 23.
    // After a mailbox miss the host reads that slot and prints one line. Off
    // (unset/empty/exactly "0") adds no chunk and prints nothing.
    bool                                   batch_witness_       = false;
    uint64_t                        batch_inflight_pass_   = 0;  // index of the pass in flight (for the witness line)
    uint64_t                        witness_reported_pass_ = UINT64_MAX;  // one witness line per pass
    // h1317 Item 8: GGML_GAUDI_BATCH_SIGNAL_RETRY makes the publish chunks use
    // signal_retry (a bounded retry on a 0 read); GGML_GAUDI_BATCH_WITNESS_PRE
    // adds one signal chunk immediately after the closer queue's last op and
    // before its tail signals, publishing op 0 slot 22, printed after a miss.
    // Both are off on unset/empty/exactly "0".
    bool                            batch_signal_retry_    = false;
    bool                            batch_witness_pre_     = false;
    uint64_t                        witness_pre_reported_pass_      = UINT64_MAX;  // one witness-pre line per pass
    // h1317 Item 14: GGML_GAUDI_BATCH_TAIL_WITNESS adds one signal_const chunk
    // on the tail signal's queue immediately after it (word = op 0 slot 22; the
    // host pre-writes 0x5A5A5A5A each pass and prints it after a miss). Off on
    // unset/empty/exactly "0".
    bool                            batch_tail_witness_             = false;
    bool                            tail_witness_engaged_           = false;  // one engagement line at the first pass
    uint64_t                        tail_witness_reported_pass_     = UINT64_MAX;
    // h1317 Item 23: GGML_GAUDI_BATCH_CLOSER_WITNESS inserts a signal_const
    // chunk between the closer wait and the closer signal (slot 23), so slot 23
    // = 1 means the closer wait chunk dispatched and retired. Off on
    // unset/empty/exactly "0".
    bool                            batch_closer_witness_           = false;
    bool                            closer_witness_engaged_         = false;  // one engagement line at the first pass
    uint64_t                        closer_witness_reported_pass_   = UINT64_MAX;
    // h1317 Item 24: GGML_GAUDI_BATCH_CLOSER_DEVICE retargets the closer
    // signal's store from the host mirror page (mirror_page_.host_va) to a
    // DEVICE mailbox word, op 0 slot 24 (mail_va_ + 24*4). Everything else in
    // the pass is unchanged. Off on unset/empty/exactly "0" — the closer stores
    // the host page exactly as before and no command buffer changes.
    bool                            batch_closer_device_            = false;
    // h1317 Item 9: GGML_GAUDI_BATCH_SIGNAL_DUAL makes the publish chunks use
    // signal_dual (the same value stored into slot 0 and op 0 slot 21, printed
    // as `witness-dual` after a miss); GGML_GAUDI_BATCH_WAIT_FLUSH makes the
    // closer's wait_idx chunk use wait_idx_flush. Both off on unset/empty/"0".
    bool                            batch_signal_dual_              = false;
    bool                            batch_wait_flush_               = false;
    // h1317 Item 19: GGML_GAUDI_BATCH_WAIT_RSTPREF makes the closer wait use
    // wait_idx_rstpref (Synapse's SW_D | SW_RST_D_PREF invalidate). Off on
    // unset/empty/"0"; mutually exclusive with BATCH_WAIT_FLUSH.
    bool                            batch_wait_rstpref_             = false;
    // h1317 Item 22: GGML_GAUDI_BATCH_CLOSER_NOP gives the closer wait the
    // wait_nop body (diagnostic: does not poll) while keeping MAILBOX_HOST and
    // the closer signal; mutually exclusive with the other wait selectors.
    bool                            batch_closer_nop_               = false;
    // h1372 C1: GGML_GAUDI_BATCH_CLOSER_FUSED (default ON: unset/empty = ON,
    // the literal "0" = OFF). When ON (and no closer diagnostic blocks it) the
    // closer is one closer_fused chunk instead of wait_idx + host-page signal.
    bool                            batch_closer_fused_             = true;
    // h1381 (C-A): GGML_GAUDI_BATCH_CLOSER_EARLY -- placement of the fused
    // closer on a TPC launch queue no chunk of the pass uses (depth 1 only;
    // falls back to the shipped last-op queue when every queue is used).
    // Default ON since h1386; exactly "0" is the same-binary opt-out.
    bool                            batch_closer_early_             = true;
    // h1382 (C-C): GGML_GAUDI_BATCH_CLOSER_TAILFOLD -- strict opt-in fold of
    // the closer queue's own tail signal into the tailfold closer's prologue
    // (its own ELF; mutually exclusive with C-A, C-A wins). Per-pass record of
    // the folded queue and its pending completion word; UINT32_MAX / 0 = not
    // folded.
    bool                            batch_closer_tailfold_          = false;
    uint32_t                        closer_tailfold_qid_            = UINT32_MAX;
    uint64_t                        closer_tailfold_va_             = 0;
    // h1381: the stream-0 launch queue of each enabled TPC (tpc_ids_ mapped),
    // built once in ensure_batch for C-A's idle-queue pick.
    std::vector<uint32_t>           batch_tpc_qids_;
    // h1381/h1382 run census, printed at teardown beside the pass cache.
    uint64_t                        closer_early_passes_            = 0;
    uint64_t                        closer_early_fallbacks_         = 0;
    uint64_t                        closer_tailfold_passes_         = 0;
    uint64_t                        closer_tailfold_fallbacks_      = 0;
    bool                            closer_early_logged_            = false;
    bool                            closer_early_fallback_logged_   = false;
    bool                            closer_tailfold_logged_         = false;
    uint64_t                        witness_dual_reported_pass_     = UINT64_MAX;  // one witness-dual line per pass
    // h1317 Item 10: GGML_GAUDI_BATCH_PUBLISH_CONST selects the constant-flag
    // protocol (signal_const / wait_idx_const, per-pass mailbox zeroing);
    // GGML_GAUDI_BATCH_SIGNAL_SENTINEL selects the sentinel publish (op 0 slot
    // 20 holds 0x5A5A5A5A, printed as `witness-sentinel` after a miss). Both off
    // on unset/empty/exactly "0". batch_inflight_host_want_ is the host page's
    // target (the SEQUENCE); batch_inflight_expected_ is the mailbox words'
    // target (1 under const, the sequence otherwise).
    bool                            batch_publish_const_            = false;
    bool                            batch_signal_sentinel_          = false;
    uint64_t                        witness_sentinel_reported_pass_ = UINT64_MAX;  // one witness-sentinel line per pass
    // h1317 Item 11: GGML_GAUDI_BATCH_SIGNAL_SELFWITNESS selects the
    // self-witnessing publish (store into the word, invalidate + read it back,
    // copy what was read into op 0 slot 21); the host pre-writes slot 21 =
    // 0x5A5A5A5A before each pass and prints slot 21 and slot 0 after a miss as
    // `witness-self`. Off on unset/empty/exactly "0".
    bool                            batch_signal_selfwitness_       = false;
    uint64_t                        witness_self_reported_pass_     = UINT64_MAX;  // one witness-self line per pass
    // h1317 Item 13: GGML_GAUDI_BATCH_SIGNAL_FENCE selects the fence publish
    // for mailbox-word chunks (the closer signal keeps `signal`); off on
    // unset/empty/exactly "0".
    bool                            batch_signal_fence_             = false;
    int32_t                         batch_inflight_host_want_       = 0;
    bool                            mirror_ready_                   = false;
    size_t                          mirror_host_success_            = 0;
    size_t                          mirror_host_fallbacks_          = 0;
    size_t                          mirror_host_polls_              = 0;
    hlthunk_session::staging_buffer mirror_page_{};  // the host completion page (mapped once)

    // S20 — the graph boundary is not a barrier (see end_graph). The only new
    // state a deferred pass needs is the set of byte ranges it still touches:
    // a host copy into or out of one of them has to drain first, everything
    // else the host does between graphs is CPU-only. `byte_range` itself is at
    // file scope now: L10's table names it too.
    bool                    cross_graph_ = true;   // GGML_GAUDI_CROSS_GRAPH=0 -> drain every graph
    bool                    probe_done_  = false;  // GGML_GAUDI_ALLOC_PROBE fired
    std::vector<byte_range> batch_ranges_;         // this pass's operand ranges
    std::vector<byte_range> inflight_ranges_;      // ... of the pass in flight

    // ---- L10: the prepared pass (GGML_GAUDI_PASS_CACHE) ----
    //
    // The table and its rules live in `prepared_pass_table` (see the top of the
    // file). What stays here is the per-graph arming state and the counters the
    // census prints, because both belong to this launcher's submission, not to
    // the table.
    prepared_pass_table                    pass_cache_;
    uint64_t                               pass_cache_key_ = 0;        // store armed for this key (0 = none)
    std::vector<uint64_t>                  pass_cache_words_;          // ... and its record
    uint32_t                               pass_cache_flushes_   = 0;  // batch_flush() calls this graph
    uint64_t                               pass_cache_gen_begin_ = 0;  // repack generation at graph entry
    // h1446: this graph's build read a per-token cast plane (set by the
    // dispatch through pass_cache_note_token_cache_read, cleared at graph
    // entry). The store decision refuses such a graph.
    bool                                   pass_cache_token_cache_read_ = false;
    // L10 multi-pass: this graph's finished passes, staged at each flush and
    // committed as one ordered entry by the graph-closing flush of an armed
    // store. `pass_cache_ranges_cur_` is the in-progress pass's ranges, captured
    // before the wait empties inflight_ranges_; `gen_first_`/`base_first_` are
    // the arena stamp of the first staged pass, and `gen_mixed_` flags a later
    // pass that saw a different one (a reset split the graph -- not cacheable).
    std::vector<prepared_pass_table::pass> pass_cache_stage_;
    std::vector<prepared_pass_table::fill> pass_cache_fills_;      // h1188: host fills, by pass
    std::vector<byte_range>                pass_cache_ranges_cur_;
    std::vector<batch_word>                pass_cache_words_cur_;  // h1294: words of the pass being staged
    // h1357: the merged MME the pass being flushed carries, captured from the
    // live pending members before the submit and moved into the staged pass.
    std::vector<prepared_pass_table::mme_record> pass_cache_mme_cur_;
    bool                                   pass_cache_stage_eligible_ = false;
    uint64_t                               pass_cache_gen_first_      = 0;
    uint64_t                               pass_cache_base_first_     = 0;
    bool                                   pass_cache_gen_mixed_      = false;
    uint64_t                               pass_cache_hits_           = 0;
    uint64_t                               pass_cache_misses_         = 0;
    uint64_t                               pass_cache_stores_         = 0;
    bool                                   pass_cache_announced_      = false;
    // h1256: the first-hit detail, captured at the hit and printed at teardown.
    size_t                                 pc_first_npass_            = 0;
    size_t                                 pc_first_nchunks_          = 0;
    size_t                                 pc_first_words_            = 0;
    size_t                                 pc_first_fills_            = 0;
    uint64_t                               pc_first_pass_no_          = 0;

    // h935: the op count of the graph currently being computed (0 = none
    // announced). Read by decode_parts_for_graph() on every quantized GEMV
    // dispatch. The rule separates the two models' graph-size DISTRIBUTIONS --
    // 27B <= 15 ops per device graph, 1B = 310 -- which is what h922's mean-based
    // `n_nodes <= 12` failed to do. Kept a plain constant on purpose: h910
    // measured 27B peak 16 (-nkvo 1) / 12 (-nkvo 0), and 16 is the only value
    // that is not a loss on the two 27B regimes; the 1B keeps the shipped 8.
    static constexpr uint32_t kDecodePartsSmallGraph = 16;  // n_nodes <= kSmallGraphMax
    static constexpr uint32_t kSmallGraphMax         = 64;  // the gap is 15 .. 310
    uint32_t                  graph_nodes_           = 0;

    // h1361: the announced-graph predicate shared by the decode partition rule
    // and the op-count cut's guard. graph_nodes_ is set by graph_begin() from
    // ggml-gaudi.cpp:1336 (cgraph->n_nodes of the backend graph being
    // computed); 0 = no graph announced (mock, probe paths), never small.
    bool decode_small_graph() const {
        return graph_nodes_ != 0 && graph_nodes_ <= kSmallGraphMax;
    }

    uint32_t decode_parts_for_graph() const {
        return decode_small_graph() ? kDecodePartsSmallGraph : 8;
    }

    uint64_t                              defer_graphs_  = 0;  // end_graph() calls that deferred
    mutable uint64_t                      drain_queries_ = 0;  // host copies that asked
    mutable uint64_t                      drain_hits_    = 0;  // ... and had to drain
    uint64_t                              drains_        = 0;  // host copies that had to drain (debug_dump)
    // profiler bookkeeping for a pass span that closes at the deferred wait
    double                                batch_pass_t0_ = 0.0;
    std::chrono::steady_clock::time_point pass_pre_t0_;       // h1331: timing only
    std::chrono::steady_clock::time_point pass_submit_done_;  // h1331: timing only
    long                                  batch_pass_ops_    = 0;
    long                                  batch_pass_chunks_ = 0;
    // h28: chunk census for the S23 carrier work — every chunk pushed, and the
    // publish/wait halves of the ordering carrier. The remainder is op chunks.
    uint64_t                              chunks_all_        = 0;
    uint64_t                              pub_chunks_        = 0;
    uint64_t                              wait_chunks_       = 0;
    long                                  batch_pass_bytes_  = 0;
};

// h1455: the resident-table sink for this launcher: pages come from the
// dedicated global_hbm arena, uploads are the session's synchronous h2d copy.
uint64_t hlthunk_launcher::mme_resident_sink_impl::allocate_page() {
    return owner_->reserve_mme_cb_resident_page();
}

bool hlthunk_launcher::mme_resident_sink_impl::upload(uint64_t va, const uint8_t * data, size_t n) {
    return owner_->session_ != nullptr && data != nullptr && n != 0 && owner_->session_->copy_h2d(va, data, n);
}

void hlthunk_launcher::mme_resident_sink_impl::discard_page(uint64_t va) {
    (void) va;  // the arena cursor only moves forward: a discarded page is never handed out again
}

// h1455: dense MME claim command-block residency bridges. A launcher that is
// not the scal-backed hlthunk one (mock, CI stub, scal seam off) or has the
// knob opted out (GGML_GAUDI_MME_CB_RESIDENT=0) answers false / token 0, so
// every caller keeps the shared slot-3 path byte for byte.
bool gaudi_launcher_mme_cb_resident_enabled(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_cb_resident_enabled();
}

mme::mme_cb_resident_result gaudi_launcher_mme_cb_resident_acquire(launcher & l,
                                                                   const mme::mme_cb_resident_key & key,
                                                                   mme::mme_cb_resident_builder & builder) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    if (h == nullptr) {
        return {};
    }
    return h->acquire_mme_cb(key, builder);
}

bool gaudi_launcher_mme_cb_resident_validate(launcher & l, uint64_t token, uint64_t cb_dev_va,
                                             uint32_t recipe_base_offset, uint64_t digest) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->validate_mme_cb_token(token, cb_dev_va, recipe_base_offset, digest);
}

bool gaudi_launcher_mme_resident_pending(launcher & l, uint64_t token, uint64_t digest) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->stash_mme_resident(token, digest);
}

// h1337 Item 1: the launcher-side bridges the MME claim uses to fold its
// dispatch into the pass's program. Defined after hlthunk_launcher so the
// concrete type is complete; a launcher that is not the real hlthunk one (the
// mock) has no pending pass and answers false, so the claim keeps the shipped
// drain + submit path.
bool gaudi_launcher_mme_in_pass_ready(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    // h1337 Item 3 fix: MODE, not the full readiness — the claim's `merged`
    // decision and its cast signal precede the first ensure_batch().
    return h != nullptr && h->mme_in_pass_mode();
}

bool gaudi_launcher_queue_mme(launcher & l, const gaudi_raw_dispatch & raw) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->queue_mme_in_pass(raw);
}

bool gaudi_launcher_mme_images(launcher & l, const uint8_t * cb0, uint32_t cb0_bytes, const uint8_t * cb1,
                               uint32_t cb1_bytes) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->stash_mme_images(cb0, cb0_bytes, cb1, cb1_bytes);
}

void gaudi_launcher_clear_pending_mme(launcher & l) {
    if (hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l)) {
        h->clear_pending_mme();
    }
}

bool gaudi_launcher_mme_cast_signal(launcher & l, uint32_t sob32) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_cast_signal(sob32);
}

bool gaudi_launcher_mme_cast_chain_fence(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_cast_chain_fence();
}

bool gaudi_launcher_mme_cast_shared(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_cast_shared();
}

bool gaudi_launcher_mme_fence_widen(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_fence_widen();
}

bool gaudi_launcher_mme_fence_widen_fanout(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_fence_widen_fanout();
}

bool gaudi_launcher_mme_cumulative(launcher & l, bool on, bool plant) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_cumulative_chain(on, plant);
}

bool gaudi_launcher_moe_batch_begin(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->moe_batch_begin();
}

void gaudi_launcher_moe_batch_end(launcher & l) {
    if (hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l)) {
        h->moe_batch_end();
    }
}

bool gaudi_launcher_moe_batch_active(const launcher & l) {
    const hlthunk_launcher * h = dynamic_cast<const hlthunk_launcher *>(&l);
    return h != nullptr && h->moe_batch_active();
}

void gaudi_launcher_moe_chunk_begin(launcher & l) {
    if (hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l)) {
        h->moe_chunk_begin();
    }
}

void gaudi_launcher_moe_chunk_place(launcher & l, uint32_t tpc_offset, uint32_t parts_cap) {
    if (hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l)) {
        h->moe_chunk_place(tpc_offset, parts_cap);
    }
}

void gaudi_launcher_moe_batch_set_drop_prevdep(launcher & l, bool drop) {
    if (hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l)) {
        h->moe_batch_set_drop_prevdep(drop);
    }
}

uint32_t gaudi_launcher_pass_chunks_left(const launcher & l) {
    const hlthunk_launcher * h = dynamic_cast<const hlthunk_launcher *>(&l);
    return h != nullptr ? h->pass_chunks_left() : 0xFFFFFFFFu;
}

bool gaudi_launcher_mme_claim_slot(launcher & l, mme_claim_slot * slot) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    if (h == nullptr || slot == nullptr) {
        return false;
    }
    uint32_t mme_sob = 0, cast_sob = 0, bytes = 0, tpc_off = 0, pcap = 0;
    uint64_t cb_va = 0;
    if (!h->mme_claim_slot(mme_sob, cast_sob, cb_va, bytes, tpc_off, pcap)) {
        return false;
    }
    slot->mme_sob_id    = mme_sob;
    slot->cast_sob_id   = cast_sob;
    slot->cb_va         = cb_va;
    slot->cb_slot_bytes = bytes;
    slot->tpc_offset    = tpc_off;
    slot->parts_cap     = pcap;
    return true;
}

bool gaudi_launcher_moe_scratch_reserve(launcher & l, size_t bytes) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->moe_scratch_reserve(bytes);
}

uint64_t gaudi_launcher_claim_scratch(launcher & l, uint32_t tag, size_t bytes) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    if (h == nullptr) {
        return l.scratch_slot(tag, bytes);
    }
    return h->moe_record_scratch(tag, bytes);
}

void gaudi_launcher_moe_group_reset(launcher & l) {
    if (hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l)) {
        h->moe_group_reset();
    }
}

bool gaudi_launcher_mme_buffers_fenced(launcher & l) {
    hlthunk_launcher * h = dynamic_cast<hlthunk_launcher *>(&l);
    return h != nullptr && h->mme_buffers_fenced();
}

launcher * create_hlthunk_launcher(int fd) {
    auto * l = new hlthunk_launcher(fd);
    if (!l->ready()) {
        delete l;
        return nullptr;
    }
    return l;
}

}  // namespace ggml::gaudi
